"""Конспектор: локальный интерфейс (Gradio на 127.0.0.1).

Запись -> транскрипт (WhisperX, отдельным процессом, чтобы VRAM освобождалась полностью)
-> смыслы (LLM в Ollama по шаблону сценария). Режимы «Экспресс» и «Обычный», очередь файлов.
Запуск: .venv\\Scripts\\python.exe app.py
"""
import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import bisect
import csv
import difflib
import glob
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from datetime import date, datetime
from pathlib import Path

import gradio as gr

import sverka as sv  # сверка файлов: что обработано в папке записей и как (кнопка «Сверка» в UI)

HERE = Path(__file__).parent
OUT = HERE / "out"
SCEN = HERE / "scenarios"
RUNS = HERE / "runs.csv"
SETTINGS = HERE / "настройки.json"   # локальные настройки вне git (папка последней сверки и т.п.)
OLLAMA = "http://127.0.0.1:11434"
DEFAULT_LLM = "qwen3.5:9b"
CHUNK_SEC = 12 * 60          # длина куска для первого прохода LLM
CTX_CAP = 12288              # потолок окна LLM: на 8 ГБ VRAM при 28672 часть модели уходит на CPU (40 -> 6 ток/с)
NOTES_GROUP_CHARS = 9500     # сколько знаков заметок сводим за один проход сжатия (иначе окно > 8192 и часть модели на CPU)
NOTES_MAX_TOKENS = 4000      # минимальный предел ответа при сжатии (модель игнорирует лимиты «в знаках», обрыв теряет конец записи)
NOTE_ITEM_TOKENS = 120        # токенов на один пункт сжатых заметок: предел ответа = max(NOTES_MAX_TOKENS, k * это)
NOTES_MAX_LEVELS = 3
CHARS_PER_TOKEN = 2.7        # русский текст в токенайзере qwen: по замерам 2,8-2,95 знака на токен, берём с запасом
FINAL_SHORT_TOKENS = 1200    # лимит итогового ответа, когда разделы по отрезкам собрал код (остаются резюме и названия)
FINAL_ANSWER_TOKENS = 4500  # запас окна под итоговый ответ (замер: до 3300 токенов, при длинных списках больше)
NOTE_ITEM_CHARS = 150        # длина одного пункта сжатых заметок (по ней считаем число пунктов на группу)
# Паузы между кусками LLM: режим и длительность rest() перечитывает при каждом куске — менять в интерфейсе можно на лету
PAUSE_MODE = "thermal"     # manual — пауза PAUSE_SECONDS; thermal — только при перегреве
PAUSE_SECONDS = 10         # длительность паузы (manual)
# анонсы «Программы вебинара», найденные рядом с записями: путь видео -> {"txt": путь, "text": текст}
# (текст в значении — отредактированный в интерфейсе; у каждого файла очереди свой анонс)
PROGRAM_TEXTS = {}
_SELECTED_PROGRAM = [None]  # запись, чей текст сейчас в поле «Программа вебинара»
_PAUSE_DIAG = []            # журнал изменений настроек пауз (время, источник, режим, длительность) — отладка
THROTTLE_SHARE = 0.2        # вызов LLM «шёл при троттлинге», если драйвер замедлял видеокарту дольше этой доли времени
COOL_TARGET_C = 67           # в режиме thermal ждём остывания до этой температуры (но не дольше COOL_MAX_S)
COOL_HARD_C = 88             # в режиме thermal пауза, если карта не холоднее
COOL_MAX_S = 600
TERM_MIN_COUNT = 3           # слово попадает в список имён и названий, если встретилось в записи столько раз
TERM_MAX = 40

RUNS_HEADER = ["дата", "файл", "длительность_с", "ffmpeg_с", "загрузка_asr_с", "asr_с", "align_с",
               "диаризация_с", "всего_с", "x_реального_времени",
               "режим", "whisper", "llm", "спикеров", "llm_проходов", "llm_с", "итого_с", "пик_vram_гб"]

SYSTEM = "Ты — деловой ассистент. Работаешь только с переданным текстом записи, ничего не выдумываешь."

MODES = {
    "Экспресс": {"whisper": "large-v3 int8_float16", "args": ["--express"], "diarize": False, "two_pass": False},
    "Обычный": {"whisper": "large-v3 float16 + выравнивание", "args": [], "diarize": True, "two_pass": True},
}


def hms(sec) -> str:
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def find_ffmpeg_dir():
    if shutil.which("ffmpeg"):
        return None
    hits = glob.glob(str(Path.home() / "AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg*/*/bin/ffmpeg.exe"))
    if not hits:
        raise RuntimeError("ffmpeg не найден: установите его или добавьте в PATH")
    return str(Path(hits[0]).parent)


def scenario_names():
    return sorted(p.stem for p in SCEN.glob("*.md") if not p.stem.startswith("_"))


def ollama_models():
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=3) as r:
            names = [m["name"] for m in json.load(r)["models"]]
    except Exception:
        names = []
    return names or [DEFAULT_LLM]


class VramSampler(threading.Thread):
    """Фоновый замер пика занятой видеопамяти (nvidia-smi раз в секунду)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
                self.peak = max(self.peak, int(out.strip().splitlines()[0]))
            except Exception:
                pass
            self._halt.wait(1.0)

    def stop(self):
        self._halt.set()


def ask_llm(model, user, ctx, keep_alive, log=None, max_tokens=None):
    body = {"model": model, "stream": False, "think": False, "keep_alive": keep_alive,
            "options": {"num_ctx": ctx, "temperature": 0.2, **({"num_predict": max_tokens} if max_tokens else {})},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
    req = urllib.request.Request(f"{OLLAMA}/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            data = json.load(r)
    except urllib.error.URLError as e:
        raise RuntimeError(f"Ollama недоступна ({e.reason}). Запустите приложение Ollama.") from e
    if log:  # тайминги Ollama (нс -> с): где уходит время
        ns = lambda k: data.get(k, 0) / 1e9
        log(f"    окно {ctx}: загрузка {ns('load_duration'):.1f} с, чтение {data.get('prompt_eval_count', 0)} ток. "
            f"за {ns('prompt_eval_duration'):.1f} с, ответ {data.get('eval_count', 0)} ток. "
            f"за {ns('eval_duration'):.1f} с, всего {ns('total_duration'):.1f} с")
        if data.get("done_reason") == "length":
            log("    ⚠ ответ обрезан по лимиту длины: часть записи могла выпасть")
    return data["message"]["content"].strip()


def ctx_for(text, reserve=2500):
    """Окно под текст (знаки на токен: CHARS_PER_TOKEN) + запас reserve на ответ. Не влезло в окно -> ответ обрывается."""
    need = int(len(text) / CHARS_PER_TOKEN) + reserve
    return min(CTX_CAP, max(8192, -(-need // 4096) * 4096))


class ThermalMonitor(threading.Thread):
    """Раз в секунду снимает температуру видеокарты и признак теплового замедления, который выставляет драйвер."""

    QUERY = ("temperature.gpu,clocks_throttle_reasons.sw_thermal_slowdown,"
             "clocks_throttle_reasons.hw_thermal_slowdown")

    def __init__(self):
        super().__init__(daemon=True)
        self.temp = 0
        self._flags = []
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            try:
                out = subprocess.run(["nvidia-smi", f"--query-gpu={self.QUERY}", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
                temp, sw, hw = [x.strip() for x in out.strip().splitlines()[0].split(",")]
                self.temp = int(temp)
                self._flags.append(sw == "Active" or hw == "Active")  # «Not Active» не считается
            except Exception:
                pass
            self._halt.wait(1.0)

    def mark(self):
        self._flags = []

    def share(self):
        """Доля секунд с тепловым замедлением с момента mark()."""
        flags = list(self._flags)
        return sum(flags) / len(flags) if flags else 0.0

    def stop(self):
        self._halt.set()


class LlmSession:
    """Вызовы LLM со слежением за троттлингом: если во время вызова видеокарта заметно замедлялась,
    перед следующим вызовом делается пауза до COOL_TARGET_C (паузы только при реальном замедлении)."""

    def __init__(self, model, log):
        self.model, self.log = model, log
        self.mon = ThermalMonitor()
        self.mon.start()
        self.share, self.calls, self.slow_calls, self.paused_s = 0.0, 0, 0, 0.0

    def ask(self, prompt, ctx, keep_alive="2m", max_tokens=None):
        self.mon.mark()
        t0 = time.time()
        try:
            return ask_llm(self.model, prompt, ctx, keep_alive, self.log, max_tokens)
        finally:
            self.share = self.mon.share()
            self.calls += 1
            self.slow_calls += self.share > THROTTLE_SHARE

    def rest(self):
        """Генератор (yield None — «обновить журнал»): пауза между кусками по режиму PAUSE_MODE.
        Глобалы PAUSE_MODE/PAUSE_SECONDS обработчики интерфейса обновляют на лету — сюда попадают со следующего куска."""
        global PAUSE_SECONDS
        if PAUSE_MODE == "manual":
            if PAUSE_SECONDS > 0:
                self.log(f"  пауза {PAUSE_SECONDS:.0f} с (manual)…")
                t0 = time.time()
                while time.time() - t0 < PAUSE_SECONDS:
                    time.sleep(min(2.0, PAUSE_SECONDS - (time.time() - t0)))
                    yield None
                self.paused_s += time.time() - t0
            return
        if PAUSE_MODE == "thermal":
            if self.mon.temp >= COOL_HARD_C:
                self.log(f"  GPU {self.mon.temp} °C ≥ {COOL_HARD_C} — пауза до {COOL_TARGET_C} °C…")
                t0 = time.time()
                while self.mon.temp > COOL_TARGET_C and time.time() - t0 < COOL_MAX_S:
                    time.sleep(2.0)
                    yield None
                self.paused_s += time.time() - t0
                self.log(f"  пауза {time.time() - t0:.0f} с, видеокарта {self.mon.temp} °C")
            return

    def close(self):
        self.mon.stop()


_LATIN = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-.][A-Za-z0-9]+)*")
_CYR_NAME = re.compile(r"(?<=[а-яёa-z,] )[А-ЯЁ][а-яё]{3,}")  # слово с заглавной посреди предложения
_CYR_INFLECTED = ("ии", "ой", "ей", "ых", "их", "ого")      # «России», «Российской»: обычные слова, не имена


def extract_terms(segs):
    """Имена и названия из самой записи: латиница и слова с заглавной посреди предложения, не реже TERM_MIN_COUNT раз."""
    counts = {}
    for s in segs:
        text = s["text"]
        for w in _LATIN.findall(text) + _CYR_NAME.findall(text):
            if len(w) < 3 or w.endswith(_CYR_INFLECTED):
                continue
            forms = counts.setdefault(w.lower(), {})
            forms[w] = forms.get(w, 0) + 1
    ranked = sorted(((sum(f.values()), max(f, key=f.get)) for f in counts.values()), reverse=True)
    return [w for n, w in ranked if n >= TERM_MIN_COUNT][:TERM_MAX]


def terms_line(terms):
    if not terms:
        return ""
    return ("\n\nИмена и названия, которые встречаются в записи; пиши их именно в такой форме (это подсказка по написанию, списком в ответ её не выводи): "
            + ", ".join(terms) + ".")


def relabel(segs, names):
    """SPEAKER_xx -> имена по порядку первого появления (без имён: «Спикер N»)."""
    order = []
    for s in segs:
        sp = s.get("speaker")
        if sp and sp not in order:
            order.append(sp)
    title = {sp: (names[i] if i < len(names) else f"Спикер {i + 1}") for i, sp in enumerate(order)}
    for s in segs:
        if s.get("speaker"):
            s["who"] = title[s["speaker"]]
    return segs


def transcript_lines(segs):
    return [f"[{hms(s['start'])}] {s['who'] + ': ' if s.get('who') else ''}{s['text'].strip()}" for s in segs]


def split_chunks(segs):
    chunks, cur, start = [], [], None
    for s in segs:
        if start is None:
            start = s["start"]
        if s["start"] - start > CHUNK_SEC and cur:
            chunks.append(cur)
            cur, start = [], s["start"]
        cur.append(s)
    if cur:
        chunks.append(cur)
    return chunks


def read_part(name):
    return (SCEN / f"{name}.md").read_text(encoding="utf-8").strip()


# Категории заметок по куску записи. Темы сжимаются, остальные категории собираются из всех кусков отдельно,
# чтобы вопросы, задачи и решения не терялись при сжатии (сжатие «всё в один список» их выбрасывало).
CATS = ["темы", "решения", "задачи", "вопросы", "факты"]
CAT_TITLES = {"темы": "Темы по ходу записи", "решения": "Решения и договорённости", "задачи": "Задачи",
              "вопросы": "Вопросы, возражения, проблемы", "факты": "Названия, цифры, цитаты"}
CAT_LIMITS = {"темы": 6000, "решения": 2000, "задачи": 2500, "вопросы": 3000, "факты": 2000}  # знаков в итоговом проходе
_CAT_KEYS = [("факты", ("цифр", "назван", "термин", "цитат")), ("решения", ("решен", "договор")),
             ("задачи", ("задач",)), ("вопросы", ("вопрос", "возраж", "проблем", "потребност")),
             ("темы", ("тем", "говорил"))]
_HEADING = re.compile(r"^(#{1,6}\s+|\*\*)")


def parse_notes(text):
    """Раскладывает заметки по куску на категории CATS по заголовкам. Нераспознанные заголовки игнорируются,
    текст до первого заголовка относится к темам."""
    cats = {c: [] for c in CATS}
    cur = "темы"
    for line in text.splitlines():
        s = line.strip()
        if _HEADING.match(s):
            low = s.lower()
            for cat, keys in _CAT_KEYS:
                if any(k in low for k in keys):
                    cur = cat
                    break
            continue
        if s:
            cats[cur].append(s)
    return {c: "\n".join(v) for c, v in cats.items()}


def note_title(n):
    one = n["i0"] == n["i1"]
    span = f"{n['i0']}" if one else f"{n['i0']}–{n['i1']}"
    return f"{'Часть' if one else 'Части'} {span} ({hms(n['a'])}–{hms(n['b'])})"


def notes_body(notes):
    return "\n\n".join(f"### {note_title(n)}\n{n['text']}" for n in notes)


def thin_items(text, budget):
    """Оставляет строки text так, чтобы они уложились в budget знаков: равномерно по всему тексту, порядок сохраняется."""
    lines = [l for l in text.splitlines() if l.strip()]
    if len(text) <= budget or len(lines) < 2:
        return text
    avg = len(text) / len(lines)
    keep = max(1, int(budget / avg))
    idx = sorted({round(i * (len(lines) - 1) / (keep - 1)) for i in range(keep)}) if keep > 1 else [0]
    return chr(10).join(lines[i] for i in idx)


def condense_notes(notes, llm, scenario, common, limit, part, label=""):
    """Сжимает заметки группами, пока вместе они не уложатся в limit знаков.

    notes: список {i0, i1, a, b, text}. part: имя файла-промпта сжатия в scenarios/. Генератор: yield None —
    «обновить журнал»; в конце возвращает (список заметок, число проходов LLM).
    """
    passes = 0
    for level in range(1, NOTES_MAX_LEVELS + 1):
        if len(notes_body(notes)) <= limit or len(notes) < 2:
            break
        groups, cur, size = [], [], 0
        for n in notes:
            if cur and size + len(n["text"]) > NOTES_GROUP_CHARS:
                groups.append(cur)
                cur, size = [], 0
            cur.append(n)
            size += len(n["text"])
        groups.append(cur)
        if len(groups) == len(notes):  # объединять нечего
            break
        k = max(5, int(limit / NOTE_ITEM_CHARS / len(groups)))  # пунктов на группу, чтобы уложиться в limit
        llm.log(f"  «{label}»: {len(notes_body(notes))} знаков > {limit}, сжатие, уровень {level}: "
                f"{len(notes)} -> {len(groups)} (до {k} пунктов)")
        merged = []
        for g in groups:
            if len(g) == 1:
                merged.append(g[0])
                continue
            n = {"i0": g[0]["i0"], "i1": g[-1]["i1"], "a": g[0]["a"], "b": g[-1]["b"]}
            llm.log(f"  LLM, сжатие «{label}»: {note_title(n)}…")
            yield from llm.rest()
            yield None
            prompt = (common + "\n\n"
                      + read_part(part).replace("{тип}", scenario).replace("{категория}", label)
                          .replace("{k}", str(k)).replace("{знаков}", str(NOTE_ITEM_CHARS))
                      + "\n\nЗаметки:\n" + notes_body(g))
            cap = min(max(NOTES_MAX_TOKENS, k * NOTE_ITEM_TOKENS), 5000)
            n["text"] = llm.ask(prompt, ctx_for(prompt, cap), "2m", cap)
            passes += 1
            merged.append(n)
        notes = merged
    if len(notes_body(notes)) > limit:  # модель не уложилась: прореживаем пункты равномерно, чтобы не потерять ни начало, ни конец
        before = len(notes_body(notes))
        total = sum(len(n["text"]) for n in notes)
        room = limit - (before - total)
        for n in notes:
            n["text"] = thin_items(n["text"], int(room * len(n["text"]) / total))
        llm.log(f"  «{label}»: после сжатия {before} знаков > {limit}, пункты прорежены до {len(notes_body(notes))}")
    return notes, passes


def assemble_notes(chunk_notes, llm, scenario, common):
    """Собирает заметки всех кусков в блоки по категориям; каждый блок сжимается отдельно до своего лимита.
    Генератор; возвращает (текст блоков для итогового запроса, число проходов LLM)."""
    passes, blocks = 0, []
    for cat in CATS:
        items = [{"i0": n["i0"], "i1": n["i1"], "a": n["a"], "b": n["b"], "text": n["cats"][cat]}
                 for n in chunk_notes if len(n["cats"][cat]) >= 25]
        if not items:
            continue
        part = "_сжатие" if cat == "темы" else "_сжатие_списка"
        items, extra = yield from condense_notes(items, llm, scenario, common, CAT_LIMITS[cat], part, CAT_TITLES[cat])
        passes += extra
        blocks.append(f"## Блок «{CAT_TITLES[cat]}»\n{notes_body(items)}")
    return "\n\n".join(blocks), passes


def snap_marks(text, segs):
    """Метки [ЧЧ:ММ:СС] в итоге, которых нет среди начал реплик транскрипта (придуманные или округлённые моделью),
    заменяет ближайшим настоящим началом реплики. Возвращает (текст, число исправленных меток)."""
    starts = sorted({int(s["start"]) for s in segs})
    have = set(starts)
    fixed = 0

    def fix(m):
        nonlocal fixed
        t = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])
        if t in have or not starts:
            return m[0]
        i = bisect.bisect_left(starts, t)
        near = min(starts[max(i - 1, 0):i + 1], key=lambda x: abs(x - t))
        fixed += 1
        return f"[{hms(near)}]"

    return re.sub(r"\[(\d\d):(\d\d):(\d\d)\]", fix, text), fixed


LAST_RAW = ""        # см. summarize
LAST_CHUNKS = []     # сырые ответы «Инструкции» по кускам записи (llm_rerun сохраняет их в .chunks.json)
PARTS_MIN, PARTS_MAX = 6, 12  # на сколько отрезков делим запись для разделов, собираемых по частям (при 3 модель брала только начало каждой)
PART_SECONDS = 1200           # целевая длина отрезка: ~20 минут (3 ч 12 мин -> 10 отрезков)
# Разделы итога, которые собираются отдельными проходами по отрезкам записи: итоговая модель из общего списка заметок
# берёт пункты только с хвоста. Поля: начало заголовка в сценарии, промпт в scenarios/, категории заметок,
# предел пунктов на отрезок (знаков заметок на один пункт, максимум пунктов), отсекать ли рекламу вебинара,
# текст, если пунктов нет. Число пунктов в отрезке зависит от объёма его заметок (items_limit).
PART_SECTIONS = [("## Ключевые тезисы", "_тезисы", ("темы",), (500, 5), True, "не обсуждалось"),
                 ("## Вопросы слушателей", "_вопросы", ("вопросы",), (500, 4), True, "не было"),
                 ("## Что сделать", "_действия", ("задачи", "решения"), (500, 3), True, "не обсуждалось")]
_AD_WORDS = re.compile(r"подар|заявк|рассрочк|vip|менеджер|абонемент|скидк|промокод|оплат", re.I)  # рекламные призывы вебинара
# «тезисы-заголовки» без содержания («Представление спикера…», «Информация о…»): модель их пишет вопреки промпту
_WEAK_THESIS = re.compile(r"(представлени|знакомств|информаци[яи] о|обсужда|обсуждени|приглашени|кем работает"
                          r"|курс\w* (состоит|включает)|программа курса|обучение (включает|проводится)|тариф\w* курс)", re.I)
# Имена людей в списке названий: частые русские имена, фамилии по окончанию и фамилии, стоящие в записи сразу после имени
_FIRST_NAMES = set("""Александр Александра Алексей Анастасия Анатолий Андрей Анна Антон Артём Артем Борис Вадим Валентина
Валерий Василий Виктор Виктория Виталий Владимир Владислав Галина Георгий Григорий Даниил Денис Дмитрий Евгений Евгения
Екатерина Елена Елизавета Иван Игорь Илья Инна Ирина Кирилл Константин Ксения Лариса Лев Леонид Лиза Людмила Максим Марина
Мария Михаил Надежда Наталья Наталия Никита Николай Ольга Олег Павел Пётр Петр Полина Роман Руслан Светлана Сергей Софья
София Станислав Татьяна Тимур Ульяна Фёдор Юлия Юрий Яна Ярослав Эмили
Алёна Алена Алла Вера Вероника Дарья Тамара Нина Илона Ксюша Саша Лена Катя Маша Даша Оля Таня Наташа Света Юля Настя
Дима Миша Паша Серёжа Сережа Женя Вика Лера Лёша Алёша Коля Вася Витя Костя Андрюша Макс Влад Жора Гриша Ваня""".split())
_SURNAME_END = ("ов", "ова", "ев", "ева", "ёв", "ёва", "ин", "ина", "ский", "ская", "енко", "онко")
_NEXT_CAP = re.compile(r"(?:%s)\s+([А-ЯЁ][а-яё]{3,})" % "|".join(sorted(_FIRST_NAMES)))


def person_tokens(segs):
    """Слова, которые считаем именами людей: имена из словаря и слова с заглавной, стоящие в записи сразу после имени
    («Кирилл Пшенник»; с учётом падежей — по первым 5 буквам)."""
    seen = {m[1][:5].lower() for s in segs for m in _NEXT_CAP.finditer(s["text"])}
    return _FIRST_NAMES, seen


def is_person(item, first, surname_stems):
    words = re.findall(r"[А-ЯЁа-яё]+", item)
    if not words or re.search(r"[A-Za-z0-9.]", item):
        return False
    return all(w in first or w[:5].lower() in surname_stems
               or (len(w) > 4 and w[0].isupper() and w.endswith(_SURNAME_END)) for w in words)
_MARK_LINE = re.compile(r"\s*[-*]?\s*\[\d\d:\d\d:\d\d\]")


def scenario_sections(scenario):
    """Заголовки «## …» сценария по порядку."""
    return re.findall(r"(?m)^## [^\n]*$", read_part(scenario))


def part_sections(scenario):
    """Разделы сценария, которые собираются по отрезкам записи: [(заголовок, параметры из PART_SECTIONS)]."""
    heads = scenario_sections(scenario)
    return [(h, s) for s in PART_SECTIONS for h in heads if h.startswith(s[0])]


def parts_count(chunk_notes):
    """Число отрезков записи: по одному на PART_SECONDS, но от PARTS_MIN до PARTS_MAX и не больше числа кусков."""
    dur = chunk_notes[-1]["b"] - chunk_notes[0]["a"]
    return min(len(chunk_notes), max(PARTS_MIN, min(PARTS_MAX, round(dur / PART_SECONDS))))


def items_limit(volume, per_chars, max_items):
    """Сколько пунктов разрешить в отрезке: по одному на per_chars знаков заметок, от 1 до max_items."""
    return max(1, min(max_items, round(volume / per_chars)))


def pick_even(items, k):
    """Не больше k элементов списка, равномерно по всему списку (первый и последний сохраняются)."""
    if len(items) <= k:
        return items
    if k == 1:
        return items[:1]
    return [items[i] for i in sorted({round(j * (len(items) - 1) / (k - 1)) for j in range(k)})]


def section_by_parts(chunk_notes, llm, scenario, common, heading, spec):
    """Раздел итога отдельным проходом по каждому из отрезков записи (заметки нужных категорий); число пунктов
    в отрезке зависит от объёма его заметок, пустой отрезок даёт «нет». Пункты склеиваются кодом.
    Генератор; возвращает (текст пунктов, число проходов LLM, число убранных рекламных)."""
    _, prompt_name, cats, (per_chars, max_items), no_ads, _ = spec
    title = heading[3:].strip().lower()
    n, count = len(chunk_notes), parts_count(chunk_notes)
    bounds = [round(i * n / count) for i in range(count + 1)]
    out, passes, ads = [], 0, 0
    for p in range(count):
        group = chunk_notes[bounds[p]:bounds[p + 1]]
        parts = []
        for c in group:
            t = "\n".join(c["cats"][cat] for cat in cats if len(c["cats"][cat]) >= 25)
            if t:
                parts.append(f"### {hms(c['a'])}–{hms(c['b'])}\n{t}")
        if not parts:
            continue
        k = items_limit(sum(len(x) for x in parts), per_chars, max_items)
        body = thin_items("\n\n".join(parts), NOTES_GROUP_CHARS)
        span = f"{hms(group[0]['a'])}–{hms(group[-1]['b'])}"
        llm.log(f"  LLM, «{title}» {p + 1}/{count} ({span}), пунктов до {k}…")
        yield from llm.rest()
        yield None
        prompt = (common + "\n\n" + read_part(prompt_name).replace("{часть}", span)
                  .replace("{тип}", scenario).replace("{k}", str(k)) + "\n\nЗаметки:\n" + body)
        cap = 1200
        ans = llm.ask(prompt, ctx_for(prompt, cap), "2m", cap)
        passes += 1
        # единый формат «- [ЧЧ:ММ:СС] — текст»: модель иногда пропускает тире; строки без метки (вступление) отбрасываем
        got = []
        for l in ans.splitlines():
            if not _MARK_LINE.match(l):
                continue
            if no_ads and _AD_WORDS.search(l):
                ads += 1
                continue
            if prompt_name == "_тезисы" and _WEAK_THESIS.match(re.sub(r"^\W*\[[\d:]+\]\W*", "", l)):
                continue
            got.append(re.sub(r"^\s*[-*]?\s*(\[\d\d:\d\d:\d\d\])\s*[—–:-]?\s*", r"- \1 — ", l.strip()))
        # модель игнорирует «до N» (в v14 отдала ~100 тезисов): лишнее отбираем сами, равномерно по отрезку, по времени
        got.sort(key=lambda l: l[3:11])
        out += pick_even(got, k)
    return "\n".join(out), passes, ads


def clean_actions(text):
    """Из раздела «Что сделать…» убирает рекламные призывы вебинара (подарки, заявки, рассрочка и т. п.).
    Возвращает (текст, число убранных пунктов)."""
    m = re.search(r"(?ms)^## Что сделать[^\n]*\n(.*?)(?=^## |\Z)", text)
    if not m:
        return text, 0
    lines = m[1].splitlines()
    kept = [l for l in lines if not (l.lstrip().startswith("-") and _AD_WORDS.search(l))]
    return text[:m.start(1)] + "\n".join(kept) + ("\n" if m[1].endswith("\n") else "") + text[m.end(1):], len(lines) - len(kept)


def clean_names(text, segs=None, terms=()):
    """В разделе «Упомянутые названия…» убирает повторы (без учёта регистра) и одиночные слова строчными буквами
    латиницей («use», «key», «secret»): названия продуктов так не пишутся. Возвращает (текст, число убранных)."""
    m = re.search(r"(?m)^## Упомянутые названия[^\n]*\n+([^\n#][^\n]*)$", text)
    if not m:
        return text, 0
    first, stems = person_tokens(segs or [])
    kept, seen, dropped = [], set(), 0
    for item in (x.strip(" .") for x in m[1].split(",")):
        key = item.lower()
        if not item:
            continue
        if key in seen or re.fullmatch(r"[a-z]+", item) or is_person(item, first, stems):
            dropped += 1
            continue
        seen.add(key)
        kept.append(item)
    return text[:m.start(1)] + ", ".join(kept) + "." + text[m.end(1):], dropped


def summarize(segs, full, two_pass, opts, log):
    """LLM-часть конвейера: куски -> заметки по категориям -> итог. Генератор; возвращает (текст итога, число проходов)."""
    model, scenario = opts["model"], opts["scenario"]
    terms = extract_terms(segs)
    common = read_part("_общее") + terms_line(terms)
    if terms:
        log(f"  имён и названий из записи: {len(terms)} ({', '.join(terms[:12])}…)")
    passes = 0
    instr_head = next((h for h in scenario_sections(scenario) if h.startswith(INSTR_HEAD)), None)
    if instr_head:
        two_pass = True  # карточки выписываются по кускам записи, даже если она короткая
    if not two_pass and len(full) / CHARS_PER_TOKEN + 2500 > CTX_CAP:
        two_pass = True
        log("  запись не помещается в окно LLM — экспресс переходит на два прохода")
    chunks = split_chunks(segs) if two_pass else []
    injected, ads = {}, 0  # разделы, собранные кодом по отрезкам (заголовок -> текст), и число убранной рекламы
    llm = LlmSession(model, log)
    try:
        if len(chunks) > 1 or (instr_head and chunks):
            chunk_notes = []
            for i, ch in enumerate(chunks, 1):
                log(f"  LLM, часть {i}/{len(chunks)} ({hms(ch[0]['start'])}–{hms(ch[-1]['start'])})…")
                yield from llm.rest()
                yield None
                text = "\n".join(transcript_lines(ch))
                if instr_head:  # «Инструкция»: карточки выписываются прямо из транскрипта куска, заметки не нужны
                    span = f"{hms(ch[0]['start'])}–{hms(ch[-1]['start'])}"
                    prompt = (common + "\n\n" + read_part("_инструкция").replace("{часть}", span)
                              .replace("{тип}", scenario) + "\n\nФрагмент:\n" + text)
                    cap = INSTR_ANSWER_TOKENS
                    ans = llm.ask(prompt, ctx_for(prompt, cap), "2m", cap)
                    chunk_notes.append({"i0": i, "i1": i, "a": ch[0]["start"], "b": ch[-1]["start"],
                                        "cats": {c: "" for c in CATS}, "instr": ans})
                else:
                    prompt = (common + "\n\n" + read_part("_части").replace("{тип}", scenario)
                              + "\n\nФрагмент:\n" + text)
                    chunk_notes.append({"i0": i, "i1": i, "a": ch[0]["start"], "b": ch[-1]["start"],
                                        "cats": parse_notes(llm.ask(prompt, ctx_for(prompt)))})
                passes += 1
            notes_mode = True
            retell_head = next((h for h in scenario_sections(scenario) if h.startswith(RETELL_HEAD)), None)
            if instr_head:  # итог: карточки и «кратко упомянуто» собирает код, модель пишет только «О чём запись»
                # сцены демонстрации (диалог агента с «клиентом») — не инструкции: карточки и упомянутое внутри них убираем
                removed, extra = yield from mark_demos(chunks, chunk_notes, llm, scenario)
                passes += extra
                log(f"  демонстрационных сцен найдено: {sum(len(c['demos']) for c in chunk_notes)}")
                LAST_CHUNKS[:] = [{k: c[k] for k in ('a', 'b', 'instr', 'demos')} for c in chunk_notes]
                cards, mentions, titles = instruction_cards(chunk_notes, segs)
                log(f"  инструкций: {len(cards)}, кратко упомянуто: {len(mentions)}")
                if len(cards) > 1:
                    cards, merged, extra = yield from merge_cards(cards, llm, scenario)
                    passes += extra
                    titles = [_CARD_HEAD.match(c.splitlines()[0])[2] for c in cards]
                    log(f"  склейка дублей: объединено карточек {merged}, осталось {len(cards)}")
                injected[instr_head] = "\n\n".join(cards) or "не найдено"
                for h in scenario_sections(scenario):
                    if h.startswith(MENTION_HEAD):
                        injected[h] = "\n".join(mentions) or "нет"
                body = INSTR_BODY_LABEL + "\n" + "\n".join(f"- {t}" for t in titles)
            elif retell_head:  # «Пересказ»: связный текст по каждому куску; итог (главное, что касается вас) пишется по нему
                removed, extra = yield from mark_demos(chunks, chunk_notes, llm, scenario)
                passes += extra
                log(f"  демонстрационных сцен найдено: {sum(len(c['demos']) for c in chunk_notes)}, "
                    f"пунктов убрано из заметок: {removed}")
                text, watch, extra = yield from retell_blocks(chunk_notes, llm, scenario, common)
                passes += extra
                text, junk = clean_latin(text, segs)
                text, persons = strip_persons(text)
                if junk or persons:
                    log(f"  пересказ: убрано слов латиницей вне записи {len(junk)} ({', '.join(junk[:15])}), "
                        f"имён людей {persons}")
                injected[retell_head] = text or "не удалось собрать"
                for h in scenario_sections(scenario):
                    if h.startswith(OFFER_HEAD):  # предложения и условия курса отбирает код по ключевым словам
                        injected[h] = "\n".join(offer_items(chunk_notes)) or "не обсуждалось"
                body = RETELL_BODY_LABEL + "\n\n" + text
                if watch:  # «Что стоит посмотреть» выбирает итоговый проход: пометки блоков идут ему подсказкой
                    body += "\n\nМоменты, которые пересказчик отметил как «лучше посмотреть»:\n" + "\n".join(sorted(watch))
            else:
                body, extra = yield from assemble_notes(chunk_notes, llm, scenario, common)
                passes += extra
                if len(chunk_notes) >= PARTS_MIN:
                    for heading, spec in part_sections(scenario):
                        text, extra, dropped_ads = yield from section_by_parts(chunk_notes, llm, scenario, common,
                                                                               heading, spec)
                        injected[heading] = text or spec[5]
                        passes += extra
                        ads += dropped_ads
        else:
            body, notes_mode = full, False
        log("  LLM, итоговый проход…")
        yield from llm.rest()
        yield None
        prompt = build_final_prompt(scenario, opts["own_side"], opts["context"], body, notes_mode, terms,
                                    skip=list(injected))
        # итоговый ответ длинный (до ~3500 токенов): запас больше, иначе он обрывается на границе окна;
        # если большую часть разделов собрал код, остаются резюме и названия: жёсткий лимит не даёт модели
        # продолжить и переписать заметки в виде новых разделов
        answer_tokens = FINAL_ANSWER_TOKENS if not injected else FINAL_SHORT_TOKENS
        if len(prompt) / CHARS_PER_TOKEN + answer_tokens > CTX_CAP:
            log(f"  ⚠ итоговый запрос ({len(prompt)} знаков) вместе с ответом не помещается в окно {CTX_CAP}: "
                "ответ может оборваться")
        result = llm.ask(prompt, ctx_for(prompt, answer_tokens), 0, answer_tokens)  # 0: выгрузить модель, освободить VRAM
        passes += 1
        global LAST_RAW
        LAST_RAW = result  # ответ модели до постобработки (для отладки; llm_rerun сохраняет его рядом с итогом)
        result, cut = cut_repeats(result)
        if cut:
            log(f"  ⚠ итог зациклился: повторяющиеся разделы отброшены ({cut} знаков)")
        if injected:
            result = assemble_sections(scenario, result, injected)
        result, fixed = snap_marks(result, segs)
        if fixed:
            log(f"  исправлено меток времени, которых нет в транскрипте: {fixed}")
        result, dropped = clean_names(result, segs, terms)
        if any(h.startswith(RETELL_HEAD) for h in injected):  # «Пересказ»: итоговый проход мог вернуть выдуманные слова
            result, junk = clean_latin(result, segs)
            result, persons = strip_persons(result)
            if junk or persons:
                log(f"  итог: убрано слов латиницей вне записи {len(junk)}, имён людей {persons}")
        result, more_ads = clean_actions(result)
        ads += more_ads
        if dropped or ads:
            log(f"  убрано: из названий {dropped}, рекламных пунктов из «Что сделать» {ads}")
        log(f"  видеокарта: вызовов LLM {llm.calls}, с тепловым замедлением {llm.slow_calls}, "
            f"паузы {llm.paused_s:.0f} с")
        return result, passes
    finally:
        llm.close()


INSTR_HEAD = "## Инструкции"             # разделы сценария «Инструкция», которые собирает код
MENTION_HEAD = "## Кратко упомянуто"
INSTR_BODY_LABEL = "Названия инструкций, найденных в записи (сами инструкции в итог добавит программа)"
INSTR_ANSWER_TOKENS = 1800               # карточки с шагами длиннее заметок
_CARD_HEAD = re.compile(r"^###\s*\[(\d\d:\d\d:\d\d)\]\s*[—–-]?\s*(.+?)\s*$")
_MENTION = re.compile(r"^\W*УПОМЯНУТО:\s*\[(\d\d:\d\d:\d\d)\]\s*[—–-]?\s*(.+?)\s*$", re.I)


def _name_key(title):
    return re.sub(r"[^0-9a-zа-яё]+", "", title.lower().replace("ё", "е"))


INSTR_MIN_STEPS = 2                      # меньше шагов — это объяснение, а не инструкция
_STEP = re.compile(r"^\d+[.)]\s")
MENTION_MAX = 60                         # «кратко упомянуто»: не больше пунктов, равномерно по записи
MENTION_NAME_WORDS, MENTION_DESC_WORDS = 4, 14
# подсказки из промпта, которые модель иногда возвращает буквально, и подписи, которых в карточках быть не должно
_ECHO = re.compile(r"что это и для чего|без вводных слов|^\d+[.)]\s*шаг\s*$|в одной фразе из записи|^Как делают:?$", re.I)
_LABEL = re.compile(r"^(Одна фраза|Что это и для чего)\s*:\s*|^(\d+[.)]\s*)Шаг\s*:\s*", re.I)
_CARD_AD = re.compile(r"тариф|подписк|абонемент|подар|скидк|рассрочк|vip|промокод|бонус|оплат|сертификат|урок \d", re.I)  # реклама курса
_TITLE_AD = re.compile(r"\bкурс(?!ор)|\bурок|\bсертификат|\bпакет", re.I)  # «Курс „…"», «Пакет «Стандарт»», «Сертификат»: реклама продающего вебинара — только в названии карточки: в тексте «на курсе»/«пакет документов» бывает по делу
_MENTION_JUNK = re.compile(_CARD_AD.pattern + r"|\bкурс(?!ор)|\bурок|депозит|вакан|заявк|менеджер", re.I)  # реклама курса и реплики демонстраций; «пакет» сюда намеренно не входит («пакет документов» в пояснении бывает по делу)


def _clean_card_line(line):
    out = _LABEL.sub(lambda m: m[2] or "", line).strip()
    if out != line:  # после срезанной подписи предложение начинаем с заглавной
        out = re.sub(r"^(\d+[.)]\s*)?(\w)", lambda m: (m[1] or "") + m[2].upper(), out, count=1)
    return out


def _tidy_mention(text):
    """«Название — пояснение» для строки «кратко упомянуто»: название 1–4 слова, пояснение одна фраза до 14 слов.
    None, если это не название (целое предложение), реклама или реплика демонстрации. Одиночное слово без пояснения
    — почти всегда мусор из транскрипта («тариф», «нейрокот») — тоже None; название из 2+ слов без пояснения оставляем."""
    if _MENTION_JUNK.search(text) or _ECHO.search(text):
        return None
    name, _, desc = text.partition(" — ")
    name = name.strip(" .*«»\"")
    if not name or len(name.split()) > MENTION_NAME_WORDS or name.endswith((".", "?", "!")):
        return None
    desc = re.split(r"(?<=[.!?])\s", desc.strip())[0].strip(" .")
    words = desc.split()
    desc = " ".join(words[:MENTION_DESC_WORDS]) + ("…" if len(words) > MENTION_DESC_WORDS else "")
    if not desc:
        return name if len(name.split()) >= 2 else None  # одиночное слово без пояснения не информативно
    return f"{name} — {desc}"
STEP_WINDOW = (-30, 240)                 # окно речи вокруг метки карточки, где ищем опору её шагов (секунды)
STEP_MIN_SUPPORT = 0.34                  # доля значимых слов шага, найденных в речи окна; ниже — шаг выдуман моделью
_GENERIC = {"агент", "чата", "проек", "промт", "промп", "файл", "настр", "систе", "данны", "запус", "созда", "выбер",
            "укажи", "откро", "нажми", "перей", "задай", "добав", "подкл", "проче", "режим", "раздел", "сервис", "работ"}


def supported_steps(lines, mark, segs):
    """Выбрасывает шаги, слов которых почти нет в речи рядом с меткой карточки (модель дописала «обычные» действия).
    Строки не из шагов остаются; без транскрипта ничего не проверяется; шаг с меньше чем двумя значимыми словами не трогаем."""
    if not segs:
        return lines
    t0 = to_sec(mark)
    speech = _words(" ".join(s["text"] for s in segs if t0 + STEP_WINDOW[0] <= s["start"] <= t0 + STEP_WINDOW[1]))
    out = []
    for l in lines:
        w = _words(l) - _GENERIC
        if _STEP.match(l) and len(w) >= 2 and len(w & speech) / len(w) < STEP_MIN_SUPPORT:
            continue
        out.append(l)
    return renumber(out)


_FILLER = re.compile(r"в тексте (не|нет)|не описан|не указан|не упомина|детали .{0,20}не", re.I)  # заглушки вместо шагов


def instruction_cards(chunk_notes, segs=None):
    """Разбирает ответы _инструкция.md по кускам записи в карточки. Карточки с одним названием из разных кусков
    склеиваются (продолжение идёт блоком «Дополнение [метка]»), упомянутое, на что есть карточка, отбрасывается.
    Возвращает (карточки текстом, строки «кратко упомянуто», названия карточек)."""
    cards, order, mentions = {}, [], {}
    demos = [(a, b) for c in chunk_notes for a, b, *_ in c.get("demos", [])]
    in_demo = lambda mark: any(a <= to_sec(mark) <= b for a, b in demos)
    for c in chunk_notes:
        cur = None
        for raw in c.get("instr", "").splitlines():
            line = raw.strip()
            if not line or line.lower().strip(". ") == "нет":
                continue
            m = _CARD_HEAD.match(line)
            if m:
                key = _name_key(m[2].strip(" *"))
                if not key or in_demo(m[1]) or _TITLE_AD.search(m[2]):
                    cur = None
                    continue
                if key in cards:  # то же название, что в прошлом куске: дополнение
                    cards[key]["extra"].append((m[1], []))
                    cur = cards[key]["extra"][-1][1]
                else:
                    cards[key] = {"mark": m[1], "title": m[2].strip(" *"), "lines": [], "extra": []}
                    order.append(key)
                    cur = cards[key]["lines"]
                continue
            m = _MENTION.match(line)
            if m:
                key = _name_key(re.split(r"\s[—–-]\s", m[2])[0])
                if key and not in_demo(m[1]):
                    mentions.setdefault(key, (m[1], m[2].strip(" *")))
                cur = None
                continue
            if cur is not None and not line.startswith("#"):
                line = _clean_card_line(line)
                if line and not _ECHO.search(line):
                    cur.append(line)
    first, stems = person_tokens(segs or [])
    out, titles = [], []
    for key in sorted(order, key=lambda k: cards[k]["mark"]):
        card = cards[key]
        # заглушки вместо шагов («в тексте не описано») выбрасываем, оставшиеся шаги нумеруем заново
        body = supported_steps([l for l in card["lines"] if not _FILLER.search(l)], card["mark"], segs)
        extra = [(mk, supported_steps([l for l in ls if not _FILLER.search(l)], mk, segs)) for mk, ls in card["extra"]]
        steps = sum(bool(_STEP.match(l)) for l in body + [l for _, ls in extra for l in ls])
        if _CARD_AD.search(card["title"] + " " + next((l for l in body if not _STEP.match(l)), "")):
            continue  # тарифы, подписки, подарки и т. п. — реклама курса, не инструкция (и не «упомянуто»)
        if steps < INSTR_MIN_STEPS:
            # объяснение без настоящих шагов — не инструкция: в «кратко упомянуто» одной строкой
            desc = next((l for l in body if not _STEP.match(l) and not l.startswith("Важно")), "")
            mentions.setdefault(key, (card["mark"], f"{card['title']} — {desc}" if desc else card["title"]))
            continue
        text = f"### [{card['mark']}] — {card['title']}\n" + "\n".join(body)
        for mark, lines in extra:
            if lines:
                text += f"\nДополнение [{mark}]:\n" + "\n".join(lines)
        out.append(text)
        titles.append(card["title"])
    kept = {_name_key(t) for t in titles}
    lines = []
    for k, (m, t) in sorted(mentions.items(), key=lambda kv: kv[1][0]):
        t = _tidy_mention(t)
        if k in kept or not t or _FILLER.search(t) or is_person(t.partition(" — ")[0], first, stems):
            continue
        lines.append(f"- [{m}] — {t}")
    lines = pick_even(lines, MENTION_MAX)  # равномерно по записи, порядок по времени сохраняется
    return out, lines, titles


MERGE_LLM_OVERLAP, MERGE_DUP_OVERLAP = 0.5, 0.7   # доля общих слов шагов: для группы от модели / для дублей без неё
_TITLE_STOP = {"созда", "получ", "настр", "испол", "подкл", "устан", "запус", "работ", "режим", "выбор", "перех"}


def _words(text, n=5):
    return {w[:n] for w in re.findall(r"[0-9a-zа-яё]{4,}", text.lower())}


def title_share(a, b):
    """Есть ли в названиях общее значимое слово (без «создание», «получение», «режим» и т. п.)."""
    return bool((_words(a) & _words(b)) - _TITLE_STOP)


def step_overlap(a, b):
    """Доля общих слов в шагах двух карточек (от меньшего набора); 0, если шагов нет."""
    sa, sb = ({w for l in c.splitlines() if _STEP.match(l) for w in _words(l)} for c in (a, b))
    return len(sa & sb) / min(len(sa), len(sb)) if sa and sb else 0.0


def merge_cards(cards, llm, scenario):
    """Один проход LLM по списку карточек: группы, описывающие одну вещь под разными названиями. В группе главная
    карточка — с наибольшим числом шагов (при равенстве ранняя), метка у неё самая ранняя, шаги остальных идут
    блоками «Дополнение [метка] — название». Генератор; возвращает (карточки, число убранных карточек, число проходов)."""
    heads = [_CARD_HEAD.match(c.splitlines()[0]) for c in cards]
    listing = "\n".join(f"{i}. {h[2]} — {(c.splitlines() + ['', ''])[1]}" for i, (c, h) in enumerate(zip(cards, heads), 1))
    prompt = read_part("_склейка").replace("{тип}", scenario).replace("{список}", listing)
    llm.log("  LLM, склейка дублей…")
    yield from llm.rest()
    yield None
    cap = 600
    ans = llm.ask(prompt, ctx_for(prompt, cap), "2m", cap)
    steps = lambda i: sum(bool(_STEP.match(l)) for l in cards[i].splitlines())
    used, groups = set(), []
    for line in ans.splitlines():
        ids = [int(x) - 1 for x in re.findall(r"\d+", line)]
        ids = [i for i in dict.fromkeys(ids) if 0 <= i < len(cards) and i not in used]
        if len(ids) < 2:
            continue
        # предложение модели принимаем, только если у карточки с главной общее значимое слово в названии или половина
        # шагов: иначе она склеивает разные вещи («Создание API-ключа» + «Режим работы с промптами»)
        main = max(ids, key=lambda i: (steps(i), -i))
        ids = [main] + [i for i in ids if i != main and (title_share(heads[main][2], heads[i][2])
                                                         or step_overlap(cards[main], cards[i]) >= MERGE_LLM_OVERLAP)]
        if len(ids) > 1:
            used.update(ids)
            groups.append(ids)
    # дубли, которые модель пропустила: почти одинаковые шаги (соседние «Получение ключа» и «Создание ключа»)
    for a in range(len(cards)):
        for b in range(a + 1, len(cards)):
            if a not in used and b not in used and step_overlap(cards[a], cards[b]) >= MERGE_DUP_OVERLAP:
                used.update((a, b))
                groups.append([a, b])
    drop = set()
    for ids in groups:
        main = max(ids, key=lambda i: (steps(i), len(cards[i]), -i))
        lines = cards[main].splitlines()
        lines[0] = f"### [{min(heads[i][1] for i in ids)}] — {heads[main][2]}"
        text = "\n".join(lines)
        for i in sorted(set(ids) - {main}):
            rest = [l for l in cards[i].splitlines()[1:] if _STEP.match(l) or l.startswith("Важно")]
            if step_overlap(cards[main], cards[i]) >= MERGE_DUP_OVERLAP:
                rest = [l for l in rest if l.startswith("Важно") and l not in cards[main]]  # шаги те же — только новое «Важно»
            if rest:
                text += f"\nДополнение [{heads[i][1]}] — {heads[i][2]}:\n" + "\n".join(rest)
            drop.add(i)
        cards[main] = text
    kept = [c for i, c in enumerate(cards) if i not in drop]
    return sorted(kept, key=lambda c: _CARD_HEAD.match(c.splitlines()[0])[1]), len(drop), 1


def renumber(lines):
    """Нумерованные строки получают номера подряд (после выброса заглушек в нумерации бывают дыры)."""
    n, out = 0, []
    for l in lines:
        if _STEP.match(l):
            n += 1
            l = f"{n}. " + _STEP.sub("", l)
        out.append(l)
    return out



RETELL_HEAD = "## Пересказ по ходу"      # разделы сценария «Пересказ вебинара», которые собирает код
WATCH_HEAD = "## Что стоит посмотреть"
WATCH_MAX = 6
OFFER_HEAD = "## Что касается вас"
RETELL_BODY_LABEL = "Пересказ записи по фрагментам (метки времени в нём настоящие)"
_RETELL_HEADER = re.compile(r"(?m)^###\s*\[(\d\d:\d\d:\d\d)\]\s*[—–-]?\s*(.*)$")
_WATCH_LINE = re.compile(r"(?i)\bсмотреть:\s*(\[\d\d:\d\d:\d\d\][^\n]*)")  # в любом месте строки, не только в начале


def retell_blocks(chunk_notes, llm, scenario, common):
    """Пересказ записи: по каждому куску связный текст (заголовок с меткой и 5–8 предложений) по всем категориям его
    заметок; модель может добавить строку «СМОТРЕТЬ: [метка] — что там». Генератор; возвращает
    (текст блоков, список строк «что стоит посмотреть», число проходов LLM)."""
    blocks, watch, passes = [], [], 0
    for i, c in enumerate(chunk_notes, 1):
        body = "\n\n".join(f"{CAT_TITLES[cat]}:\n{c['cats'][cat]}" for cat in CATS if len(c["cats"][cat]) >= 25)
        if not body:
            continue
        span = f"{hms(c['a'])}–{hms(c['b'])}"
        llm.log(f"  LLM, пересказ {i}/{len(chunk_notes)} ({span})…")
        yield from llm.rest()
        yield None
        demos = c.get("demos") or []  # демонстрационные сцены куска (mark_demos): их реплики из заметок убраны
        demo_text = ""
        if demos:
            # правила сцен живут только здесь, а не в статичном _пересказ.md: иначе модель эхом вставляет
            # «в демонстрации агент…» в записи без единой сцены (Ветлугина 1, 2026-12-17)
            demo_text = ("\n\nДемонстрационные сцены во фрагменте (их реплики и данные в заметки не включены):\n"
                         + "\n".join(f"- [{hms(a)}]–[{hms(b)}] — {d}" for a, b, d in demos)
                         + "\nСоблюдай: отделяй сцены от фактов вебинара — пиши, что ведущий показывал сценку или "
                           "диалог с нейросетью, но реплики и данные из сцен не выдавай за утверждения о мире и не "
                           "пересказывай их содержание; имена, телефоны и данные людей из сцен и третьих лиц не называй.")
            watch += [f"- [{hms(a)}] — демонстрация: {d}" for a, _, d in demos]
        prompt = (common + "\n\n" + read_part("_пересказ").replace("{часть}", span).replace("{тип}", scenario)
                  + "\n\nЗаметки:\n" + thin_items(body, NOTES_GROUP_CHARS) + demo_text)
        cap = 900
        ans = llm.ask(prompt, ctx_for(prompt, cap), "2m", cap)
        passes += 1
        watch += ["- " + re.sub(r"^(\[[\d:]+\])\s*[—–:-]?\s*", r"\1 — ", m[1].strip()) for m in _WATCH_LINE.finditer(ans)]
        text = _WATCH_LINE.sub("", ans).strip()
        h = _RETELL_HEADER.search(text)
        mark, title = (h[1], h[2].strip(" *")) if h else (hms(c["a"]), "")
        if h:
            text = text[h.end():]
        text = "\n".join(l.strip() for l in text.splitlines() if l.strip() and not l.lstrip().startswith("#"))
        if text:
            blocks.append(f"### [{mark}] — {title or 'Фрагмент'}\n{text}")
    return "\n\n".join(blocks), watch, passes


DEMO_MAX_SEC = 900   # демонстрационная сцена длиннее 15 минут — скорее ошибка модели
_DEMO_LINE = re.compile(r"\[(\d\d:\d\d:\d\d)\]\s*[–—-]+\s*\[(\d\d:\d\d:\d\d)\]\s*[—–:-]*\s*([^\n]*)")
_MARK_ANY = re.compile(r"\[(\d\d:\d\d:\d\d)\]")


def to_sec(mark):
    h, m, s = (int(x) for x in mark.split(":"))
    return h * 3600 + m * 60 + s


def mark_demos(chunks, chunk_notes, llm, scenario):
    """Проход-классификатор: в каждом куске записи ищет демонстрационные сцены (голосовой агент говорит с «клиентом»,
    тестовый заказ, вымышленные данные). Пункты заметок с метками внутри сцены удаляются (это не факты и не советы),
    сами сцены остаются в chunk_notes[i]["demos"] как (начало, конец, описание). Генератор; возвращает
    (число убранных пунктов, число проходов LLM)."""
    removed = passes = 0
    for i, (ch, c) in enumerate(zip(chunks, chunk_notes), 1):
        lo, hi = ch[0]["start"], ch[-1]["start"]
        llm.log(f"  LLM, демонстрации {i}/{len(chunks)} ({hms(lo)}–{hms(hi)})…")
        yield from llm.rest()
        yield None
        prompt = (read_part("_демо").replace("{часть}", f"{hms(lo)}–{hms(hi)}").replace("{тип}", scenario)
                  + "\n\nФрагмент:\n" + "\n".join(transcript_lines(ch)))
        cap = 300
        ans = llm.ask(prompt, ctx_for(prompt, cap), "2m", cap)
        passes += 1
        c["demos"] = []
        for m in _DEMO_LINE.finditer(ans):
            a, b = to_sec(m[1]), to_sec(m[2])
            if lo <= a <= b <= hi + 1 and b - a <= DEMO_MAX_SEC:
                c["demos"].append((a, b, m[3].strip(" .*")))
        for cat in CATS:
            keep = []
            for l in c["cats"][cat].splitlines():
                mk = _MARK_ANY.search(l)
                if mk and any(a <= to_sec(mk[1]) <= b for a, b, _ in c["demos"]):
                    removed += 1
                    continue
                keep.append(l)
            c["cats"][cat] = "\n".join(keep)
    return removed, passes


# Предложения организаторов вебинара (условия курса, скидки, подарки, возврат денег): «Что касается вас» берёт такие
# пункты заметок кодом, без LLM: модель подставляла в этот раздел обычные советы и цены ChatGPT
_OFFER = re.compile(r"промокод|скидк|рассрочк|подар|возврат|верн[ёе]т|гаранти|абонемент|\bvip\b|\bвип\b|навсегда|бонус"
                    r"|менеджер|заявк|акци[яиюе]\b|созвон|тариф\w*\s+[«\"]?(?:бизнес|vip|вип)", re.I)
OFFER_MAX = 8


def offer_items(chunk_notes, limit=OFFER_MAX):
    """Пункты заметок со словами предложений и условий, по времени, без близких повторов; не больше limit,
    равномерно по записи. Формат «- [ЧЧ:ММ:СС] — текст»."""
    items = []
    for c in chunk_notes:
        for cat in CATS:
            for l in c["cats"][cat].splitlines():
                if _MARK_LINE.match(l) and _OFFER.search(l):
                    items.append(re.sub(r"^\s*[-*]?\s*(\[\d\d:\d\d:\d\d\])\s*[—–:-]?\s*", r"- \1 — ", l.strip()))
    items.sort(key=lambda l: l[3:11])
    kept, stems = [], []
    for l in items:
        st = {w[:5].lower() for w in re.findall(r"[А-Яа-яЁёA-Za-z0-9]{5,}", re.sub(r"\[[\d:]+\]", "", l))}
        if any(st and s and len(st & s) / min(len(st), len(s)) >= 0.5 for s in stems):
            continue
        kept.append(l)
        stems.append(st)
    return pick_even(kept, limit)


_LAT_SKEL = {**dict.fromkeys("bp", "P"), **dict.fromkeys("vwf", "F"), **dict.fromkeys("gkcqh", "K"),
             **dict.fromkeys("dt", "T"), **dict.fromkeys("szj", "S"), "l": "L", "r": "R", "m": "M", "n": "N"}
_CYR_SKEL = {**dict.fromkeys("бп", "P"), **dict.fromkeys("вф", "F"), **dict.fromkeys("гкх", "K"),
             **dict.fromkeys("дт", "T"), **dict.fromkeys("сзжцчшщ", "S"), "л": "L", "р": "R", "м": "M", "н": "N"}


def sound_skeleton(word):
    """Согласные звуки слова латиницей или кириллицей в общих классах: «blender» и «блендер» дают одно и то же.
    Так находим в записи английское слово, которое распознавание написало по-русски."""
    w = word.lower()
    for a, b in (("sch", "s"), ("sh", "s"), ("ch", "s"), ("zh", "s"), ("ts", "s"), ("th", "t"), ("ph", "f"),
                 ("ck", "k"), ("x", "ks"), ("q", "k")):
        w = w.replace(a, b)
    out = [(_LAT_SKEL.get(ch) or _CYR_SKEL.get(ch) or "") for ch in w]
    return re.sub(r"(.)\1+", r"\1", "".join(out))


def clean_latin(text, segs):
    """Убирает из пересказа латинские слова, которых нет в записи (ни латиницей, ни в русской записи по звучанию):
    «Neronko», «Code-Coder» — выдумки или искажения. Короткие слова, аббревиатуры и числа остаются.
    Возвращает (текст, список убранных слов)."""
    heard = " ".join(s["text"] for s in segs)
    known = {p.lower() for t in _LATIN.findall(heard) for p in re.split(r"[-.]", t)}
    skels = {sound_skeleton(w) for w in re.findall(r"[А-Яа-яЁё]{4,}", heard)}

    def part_ok(p):
        if len(p) <= 2 or p.isdigit() or (p.isupper() and len(p) <= 5) or p.lower() in known:
            return True
        sk = sound_skeleton(p)
        if len(sk) < 4:
            return False
        return sk in skels or any(abs(len(sk) - len(x)) <= 1 and x[:1] == sk[:1]
                                  and difflib.SequenceMatcher(None, sk, x).ratio() >= 0.85 for x in skels)

    removed = []

    def repl(m):
        tok = m[2]
        if all(part_ok(p) for p in re.split(r"[-.]", tok) if p):
            return m[0]
        removed.append(tok)
        return ""

    text = re.sub(r"(\(\s*)?(%s)(\s*\))?" % _LATIN.pattern, repl, text)
    if removed:  # оставшиеся пустые скобки и двойные пробелы/запятые
        text = re.sub(r"\(\s*[,;]?\s*\)", "", text)
        text = re.sub(r"([(\[«])[ ,;]+", r"\1", text)
        text = re.sub(r"[ \t]+([,.;:)])", r"\1", text)
        text = re.sub(r"(?<=[^\W\d_]),\s*,", ",", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
    return text, removed


_PERSON_PAIR = re.compile(r"\b(?:%s)(?:а|у|ом|е|ы|ой)?\s+[А-ЯЁ][а-яё]{3,}\b" % "|".join(sorted(_FIRST_NAMES)))


def strip_persons(text):
    """Убирает из пересказа пары «Имя Фамилия» («Кирилл Пшенник»): распознавание искажает фамилии, а читателю
    достаточно роли («ведущий»). Возвращает (текст, число убранных)."""
    text, n = _PERSON_PAIR.subn("", text)
    if n:
        text = re.sub(r"[ \t]+(?:от|у|для|с|к|об?|про)(?=[ \t]*[,.;:])", "", text)  # «от Кирилла Пшенника,» -> «,»
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"[ \t]+([,.;:])", r"\1", text)
    return text, n


def cut_repeats(text):
    """Модель иногда зацикливается и повторяет последние разделы до лимита токенов: обрезаем ответ перед первым
    повтором заголовка «## …». Возвращает (текст, число отброшенных знаков)."""
    seen = set()
    for m in re.finditer(r"(?m)^## [^\n]*$", text):
        key = m[0].strip().lower()
        if key in seen:
            return text[:m.start()].rstrip() + "\n", len(text) - m.start()
        seen.add(key)
    return text, 0


BRIEF_SETS = (("## Резюме", "## Ключевые тезисы"),  # короткая версия итога: эти разделы подряд (первый набор, найденный целиком)
              ("## Главное за 2 минуты", "## Что стоит посмотреть", "## Что касается вас"))


def brief_version(result):
    """Короткая версия итога вырезкой из готового текста, без LLM (для «Вебинара» резюме и ключевые тезисы,
    для «Пересказа» главное, что посмотреть и что касается вас). None, если ни один набор разделов не найден."""
    chunks = re.split(r"(?m)^(## [^\n]*)$", result)
    blocks = {h.strip(): b.strip() for h, b in zip(chunks[1::2], chunks[2::2])}
    for wanted in BRIEF_SETS:
        picked = [f"{h}\n{blocks[h]}" for want in wanted for h in blocks if h.startswith(want)]
        if len(picked) == len(wanted):
            return "\n\n".join(picked)
    return None


def assemble_sections(scenario, result, injected):
    """Собирает итог в порядке разделов сценария: разделы из injected (заголовок -> текст) берём из кода,
    остальные — из ответа модели (заголовок сопоставляется по первым 14 знакам, без регистра).
    Разделы ответа, которых нет в сценарии (модель иногда переписывает заметки в виде новых «## …»), отбрасываются."""
    chunks = re.split(r"(?m)^(## [^\n]*)$", result)
    blocks = {h.strip(): b.strip() for h, b in zip(chunks[1::2], chunks[2::2])}
    out, used = [], set()
    for h in scenario_sections(scenario):
        key = next((k for k in blocks if k.lower()[:14] == h.lower()[:14]), None)
        if key is not None:
            used.add(key)  # в том числе когда раздел взят из injected: свой вариант модели отбрасываем
        if h in injected:
            body = injected[h]
        elif key is None:
            continue
        else:
            body = blocks[key]
        out.append(f"{h}\n{body}")
    return "\n\n".join(out) + "\n"


def build_final_prompt(scenario, own_side, context, body, notes_mode, terms=(), skip=()):
    # пустое own_side — письмо без конкретного лица: шаблон сам решает, как вписать "{своя_сторона}"
    tmpl = read_part(scenario).replace("{своя_сторона}", f" от лица {own_side}" if own_side else "")
    for h in skip:  # эти разделы собирает код (section_by_parts), модели их писать не нужно
        tmpl = re.sub(rf"(?ms)^{re.escape(h)}[^\n]*\n.*?(?=^## |\Z)", "", tmpl)
    head = read_part("_общее") + terms_line(terms) + "\n\n" + tmpl
    if context.strip():
        head += "\n\nКонтекст от пользователя (участники, термины, глоссарий):\n" + context.strip()
    head += "\n\nВыдай только разделы сценария. Заметки и транскрипт в ответе не повторяй."
    if body.startswith(RETELL_BODY_LABEL):  # сценарий «Пересказ»: вместо блоков заметок готовый пересказ
        label = "Опирайся только на пересказ ниже, ничего не добавляй от себя."
    elif body.startswith(INSTR_BODY_LABEL):  # сценарий «Инструкция»: только список названий инструкций
        label = "Опирайся только на этот список, ничего не добавляй от себя."
    else:
        label = None
    label = label or ("Заметки по записи (не сам транскрипт), сгруппированные в блоки: темы, решения, задачи, вопросы, "
             "названия и цифры. Для каждого раздела сценария бери подходящие блоки (например, вопросы слушателей "
             "из блока вопросов, шаги и задачи из блоков задач и решений, названия из блока названий). "
             "Метки времени в заметках настоящие, из записи:" if notes_mode else "Транскрипт:")
    tail = ("\n\nТеперь выполни сценарий, описанный в начале запроса: выдай ровно его разделы по этим заметкам, "
            "в указанном формате. Заметки в ответе не повторяй." if notes_mode else "")
    return f"{head}\n\n{label}\n{body}{tail}"


def append_run(row: dict):
    rows = []
    if RUNS.exists():
        with open(RUNS, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f, delimiter=";"))
    header, data = (rows[0], rows[1:]) if rows else (RUNS_HEADER, [])
    if header != RUNS_HEADER:  # старый файл пилота без новых столбцов
        data = [r + [""] * (len(RUNS_HEADER) - len(r)) for r in data]
    data.append([row.get(c, "") for c in RUNS_HEADER])
    with open(RUNS, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(RUNS_HEADER)
        w.writerows(data)


def run_worker(src, workdir, mode, diarize, nspk, max_min, pause_s, env):
    """Запускает transcribe.py отдельным процессом; отдаёт строки журнала, в конце — статистику."""
    cmd = [sys.executable, "-I", str(HERE / "transcribe.py"), str(src), "--out", str(workdir),
           "--stats", str(workdir / "stats.json"), "--no-runs", *MODES[mode]["args"]]
    if diarize:
        cmd.append("--diarize")
        if nspk:
            cmd += ["--num-speakers", str(int(nspk))]
    if max_min:
        cmd += ["--max-min", str(max_min)]
    if diarize and pause_s:
        cmd += ["--pause-before-diarize", str(pause_s)]
    log = workdir / "worker.log"
    with open(log, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=HERE,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            while proc.poll() is None:
                time.sleep(1.0)
                yield None
        finally:  # отмена из интерфейса закрывает генератор — гасим процесс, чтобы не держал видеокарту
            if proc.poll() is None:
                proc.kill()
                proc.wait()  # дождаться, пока убитый процесс отпустит wav и видеокарту (kill асинхронен)
    if proc.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-6:]
        raise RuntimeError("Распознавание завершилось с ошибкой:\n" + "\n".join(tail))
    yield json.loads((workdir / "stats.json").read_text(encoding="utf-8"))


SRC_MARK = "источник.json"   # рядом с готовым распознаванием: чей это транскрипт и с какими параметрами


def src_key(src, mode, diarize, nspk, max_min):
    """Что определяет транскрипт: файл (имя и размер) и параметры распознавания. Сценарий, имена спикеров и LLM
    на него не влияют."""
    return {"имя": Path(src).name, "размер": Path(src).stat().st_size, "режим": mode, "диаризация": bool(diarize),
            "спикеров": int(nspk or 0), "минут": int(max_min or 0)}


def find_transcript(key, stem):
    """Ищет в out\ папку прогона с готовым распознаванием того же файла с теми же параметрами (новые — первыми).
    Возвращает папку или None."""
    for d in sorted(OUT.glob("*/"), key=lambda p: p.stat().st_mtime, reverse=True):
        mark = d / SRC_MARK
        try:
            if mark.exists() and json.loads(mark.read_text(encoding="utf-8")) == key                     and (d / f"{stem}.json").exists() and (d / "stats.json").exists():
                return d
        except (OSError, ValueError):
            continue
    return None


def process_file(src, opts, env, log, journal=None):
    """Один файл целиком. Генератор: yield None — «обновить журнал», в конце возвращает строку таблицы.
    journal — список из одного пути (или None): сюда кладётся Журнал.txt папки прогона,
    чтобы run_batch мог писать каждую строку журнала в файл по ходу обработки."""
    mode, scenario = opts["mode"], opts["scenario"]
    prof = MODES[mode]
    stem = Path(src).stem
    workdir = OUT / f"{opts['date']}_{stem}_{datetime.now():%H%M%S}"
    workdir.mkdir(parents=True, exist_ok=True)
    if journal is not None:  # журнал этого прогона теперь пишется в файл построчно
        journal[0] = str(workdir / "Журнал.txt")
        if journal[1]:  # строки, накопившиеся до создания папки (шапка очереди), переносим в файл
            try:
                with open(journal[0], "a", encoding="utf-8") as f:
                    f.writelines(l + "\n" for l in journal[1])
            except OSError:
                pass
            journal[1].clear()
    else:  # журнал не ведётся (не из run_batch): заглушка, чтобы log() ниже не трогал файл
        journal = [None, []]
    diarize = prof["diarize"] and opts["multi"]
    sampler = VramSampler()
    sampler.start()
    t_all = time.time()
    try:
        log(f"▶ {Path(src).name}: режим «{mode}», сценарий «{scenario}»")
        key = src_key(src, mode, diarize, opts["nspk"], opts["max_min"])
        ready = find_transcript(key, stem)
        stats = None
        if ready:  # та же запись с теми же параметрами уже распознавалась: берём готовый транскрипт
            for f in (f"{stem}.json", f"{stem}.md", "stats.json"):
                if (ready / f).exists():
                    shutil.copy2(ready / f, workdir / f)
            stats = json.loads((workdir / "stats.json").read_text(encoding="utf-8"))
            tm, duration = {}, stats["duration"]
            stats["total"] = 0.0  # распознавание не выполнялось: в таблице и статистике 0 с
            log(f"  распознавание пропущено: готовый транскрипт взят из {ready.name}")
        else:
            log("  распознавание…")
            wav = workdir / f"{stem}.wav"
            try:
                for item in run_worker(src, workdir, mode, diarize, opts["nspk"], opts["max_min"], opts["pause"], env):
                    if item is None:
                        yield None
                    else:
                        stats = item
            finally:  # сбой или отмена из интерфейса: wav (сотни МБ на длинной записи) не должен оставаться
                try:
                    wav.unlink(missing_ok=True)
                except OSError as e:  # проблему удаления не подмешиваем к исходной ошибке
                    log(f"  не удалось удалить {wav.name}: {e}")
            tm, duration = stats["timings"], stats["duration"]
            log(f"  распознано: {hms(duration)} аудио за {stats['total']:.0f} с "
                f"(×{duration / stats['total']:.1f} от реального времени)")
            (workdir / SRC_MARK).write_text(json.dumps(key, ensure_ascii=False), encoding="utf-8")

        segs = json.loads((workdir / f"{stem}.json").read_text(encoding="utf-8"))
        segs = relabel(segs, opts["names"])
        lines = transcript_lines(segs)
        head = f"# Транскрипт: {Path(src).name}\n\nДата встречи: {opts['date']}. Режим: {mode}.\n\n"
        (workdir / "транскрипт.md").write_text(head + "\n\n".join(lines) + "\n", encoding="utf-8")
        full = "\n".join(lines)

        model = opts["model"]
        t_llm = time.time()
        result, passes = yield from summarize(segs, full, prof["two_pass"], opts, log)
        if opts["program"].strip():  # анонс дан: раздел «Программа вебинара» (места пунктов + ответы ведущего)
            try:
                import program_webinar
                log("  программа вебинара: разбор анонса и привязка к записи…")
                yield None
                gen = program_webinar.program_section(segs, opts["program"], workdir, model, log)
                while True:  # генератор: кадры журнала во время привязки/верификации/ответов
                    try:
                        next(gen)
                        yield None
                    except StopIteration as stop:
                        prog_md, prog_passes = stop.value
                        break
                if prog_md:
                    result = result.rstrip() + "\n\n" + prog_md + "\n"
                    passes += prog_passes
            except Exception as e:  # сбой программы не должен ронять основной итог
                log(f"  ⚠ программа вебинара: не удалось ({e})")
        else:
            log(f"  анонс ({Path(src).stem}.txt рядом с записью) не найден — раздел «Программа вебинара» пропущен")
        llm_s = time.time() - t_llm
        total = time.time() - t_all
        sampler.stop()

        meta = (f"Дата встречи: {opts['date']}. Обработано: {datetime.now():%Y-%m-%d %H:%M}. "
                f"Режим: {mode} (Whisper {prof['whisper']}), LLM: {model}, проходов LLM: {passes}.")
        summary = (f"# {stem} — {scenario}\n\n{meta}\n\n"
                   "> Черновик от локальной LLM. Имена, цифры и сроки проверяйте по транскрипту.\n\n"
                   f"{result}\n")
        (workdir / "итог.md").write_text(summary, encoding="utf-8")
        brief = brief_version(result)
        if brief:
            (workdir / "итог_кратко.md").write_text(
                f"# {stem} — {scenario} (кратко)\n\n{meta}\n\n{brief}\n", encoding="utf-8")

        append_run({
            "дата": datetime.now().isoformat(timespec="seconds"), "файл": Path(src).name,
            "длительность_с": round(duration), "ffmpeg_с": round(tm.get("ffmpeg", 0), 1),
            "загрузка_asr_с": round(tm.get("load_asr", 0), 1), "asr_с": round(tm.get("asr", 0), 1),
            "align_с": round(tm.get("align", 0), 1), "диаризация_с": round(tm.get("diarize", 0), 1),
            "всего_с": round(stats["total"], 1), "x_реального_времени": round(duration / stats["total"], 2) if stats["total"] else "",
            "режим": mode, "whisper": prof["whisper"], "llm": model,
            "спикеров": len({s.get("speaker") for s in segs if s.get("speaker")}),
            "llm_проходов": passes, "llm_с": round(llm_s, 1), "итого_с": round(total, 1),
            "пик_vram_гб": round(sampler.peak / 1024, 1)})
        log(f"✔ готово за {total:.0f} с, LLM {llm_s:.0f} с ({passes} прох.), пик VRAM {sampler.peak / 1024:.1f} ГБ")
        return [Path(src).name, mode, hms(duration), round(stats["total"]), round(llm_s), round(total),
                "готово", str(workdir)], workdir
    finally:
        sampler.stop()


def _read_sidecar(path):
    """Текст .txt: utf-8, при неудаче cp1251 (Блокнот); не читается — None."""
    for enc in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return Path(path).read_text(encoding=enc).strip()
        except (UnicodeDecodeError, OSError):
            continue
    return None


def scan_programs(file_list):
    """После выбора записей: ищем <имя записи>.txt рядом с каждой, готовим список выбора.
    Уже прочитанные тексты (в т.ч. отредактированные) сохраняются; устаревшие записи убираются."""
    keep = [getattr(f, "name", f) for f in (file_list or [])]
    for src in list(PROGRAM_TEXTS):
        if src not in keep:
            del PROGRAM_TEXTS[src]
    _SELECTED_PROGRAM[0] = None
    choices = []
    for src in keep:
        if src not in PROGRAM_TEXTS:
            cand = Path(src).with_name(Path(src).stem + ".txt")
            text = _read_sidecar(cand) if cand.exists() else None
            if text is not None:
                PROGRAM_TEXTS[src] = {"txt": str(cand), "text": text}
        if src in PROGRAM_TEXTS:
            choices.append((f"{Path(src).name} — {Path(PROGRAM_TEXTS[src]['txt']).name}", src))
        else:
            choices.append((f"{Path(src).name} — анонса нет", src))
    return gr.update(choices=choices, value=None)


def show_program(src):
    """Выбор записи в списке: её анонс -> текстовое поле (просмотр и правка)."""
    _SELECTED_PROGRAM[0] = src
    return (PROGRAM_TEXTS.get(src) or {}).get("text", "")


def load_sver_folder():
    """Папка последней сверки из настройки.json (вне git); нет файла — пусто."""
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8")).get("папка_сверки", "")
    except (OSError, ValueError):
        return ""


def save_sver_folder(path):
    """Запомнить папку последней сверки; сбой записи не роняет сверку."""
    try:
        try:
            data = json.loads(SETTINGS.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        data["папка_сверки"] = path
        SETTINGS.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass


def save_program_edit(text):
    """Правка текста в поле — в анонс выбранной записи (change срабатывает при уходе из поля)."""
    src = _SELECTED_PROGRAM[0]
    if src and src in PROGRAM_TEXTS:
        PROGRAM_TEXTS[src]["text"] = (text or "").strip()


def run_batch(files, mode, scenario, meet_date, multi, nspk, names, own_side, context, program, model,
              max_min, pause_s, pause_mode="thermal", pause_input=None):
    global PAUSE_MODE, PAUSE_SECONDS
    if not files:
        raise gr.Error("Добавьте хотя бы один файл записи")
    # настройки пауз применяются на ходу: rest() перечитывает глобалы перед каждым куском
    PAUSE_MODE = pause_mode or "thermal"
    PAUSE_SECONDS = max(0, int(pause_input or 0))
    _PAUSE_DIAG.append((f"{datetime.now():%H:%M:%S}", "run_batch старт", PAUSE_MODE, PAUSE_SECONDS))
    # последняя правка текста анонса могла не успеть уйти через program.change — фиксируем на старте
    if _SELECTED_PROGRAM[0] and _SELECTED_PROGRAM[0] in PROGRAM_TEXTS:
        PROGRAM_TEXTS[_SELECTED_PROGRAM[0]]["text"] = (program or "").strip()
    names_list = [n.strip() for n in (names or "").split(",") if n.strip()]
    opts = {"mode": mode, "scenario": scenario, "date": (meet_date or str(date.today())).strip(),
            "multi": multi, "nspk": nspk, "names": names_list, "own_side": (own_side or "").strip(),
            "context": context or "", "model": model, "max_min": max_min or None,
            "pause": pause_s or 0}
    ff = find_ffmpeg_dir()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if ff:
        env["PATH"] = ff + os.pathsep + env["PATH"]
    log_lines, rows, outputs, preview = [], [], [], ""
    paths = [getattr(f, "name", f) for f in files]
    journal_file = [None, []]  # [путь к Журнал.txt папки прогона, строки до его создания]

    def log(msg):
        log_lines.append(f"{datetime.now():%H:%M:%S} {msg}")
        if journal_file[0]:  # и в файл сразу: журнал переживёт сбой/отмену и виден без браузера
            try:
                with open(journal_file[0], "a", encoding="utf-8") as f:
                    f.write(log_lines[-1] + "\n")
            except OSError:
                pass

    def state():
        return "\n".join(log_lines), rows, outputs, preview

    log(f"В очереди файлов: {len(paths)}")
    t_queue = time.time()  # общее время обработки всей очереди — в строку «Очередь обработана»
    yield state()
    gen, done_n = None, 0  # генератор текущего файла; сколько файлов дошло до конца (для строки обрыва)
    try:
        for n, src in enumerate(paths, 1):
            log(f"— файл {n} из {len(paths)} —")
            opts["program"] = PROGRAM_TEXTS.get(src, {}).get("text", "").strip()  # у каждой записи свой анонс
            try:
                gen = process_file(src, opts, env, log, journal_file)
                while True:
                    try:
                        next(gen)
                        yield state()
                    except StopIteration as stop:
                        row, workdir = stop.value
                        break
                rows.append(row)
                outputs += [str(workdir / "итог.md"), str(workdir / "транскрипт.md")]
                if (workdir / "итог_кратко.md").exists():
                    outputs.append(str(workdir / "итог_кратко.md"))
                preview = (workdir / "итог.md").read_text(encoding="utf-8")
            except Exception as e:  # сбой одной записи не останавливает очередь
                log(f"✘ {Path(src).name}: {e}")
                rows.append([Path(src).name, mode, "", "", "", "", "ошибка", ""])
            yield state()
            done_n = n
    except GeneratorExit:
        # Chrome замораживает/выгружает неактивную вкладку (уснувший ПК рвёт соединение тем более):
        # Gradio молча закрывает генератор очереди, а except Exception GeneratorExit не ловит —
        # очередь умирала без единой строки в журнале (случилось 2026-12-17 01:55, файл 3 из 3).
        # Пишем обрыв в Журнал.txt; yield после GeneratorExit запрещён, поэтому только close()+raise.
        log(f"✘ очередь остановлена: соединение с вкладкой потеряно (кнопка «Стоп», заморозка/выгрузка "
            f"вкладки Chrome или сон ПК). Не дообработано файлов: {len(paths) - done_n} из {len(paths)}; "
            f"дозапустите их — готовые транскрипты возьмутся из кэша.")
        if gen:  # process_file сразу выполнит свои finally (удаление wav), не дожидаясь сборки мусора
            try:
                gen.close()
            except Exception as e:
                log(f"  (при закрытии process_file: {e})")
        raise
    spent = time.time() - t_queue
    log(f"Очередь обработана, затрачено {spent // 3600:.0f} ч {spent % 3600 // 60:.0f} мин")
    yield state()


def build_ui():
    scen = scenario_names()
    models = ollama_models()
    # записи выбираются системным диалогом и обрабатываются с места (в Temp\gradio копий нет);
    # delete_cache оставлен на случай будущих загрузок через gr.File (результаты, outs)
    with gr.Blocks(title="Конспектор", delete_cache=(3600, 86400)) as demo:
        gr.Markdown("# Конспектор\nЗапись → транскрипт с метками времени → смыслы. Всё локально, "
                    "файлы никуда не отправляются.")
        with gr.Row():
            with gr.Column(scale=2):
                # путь к оригиналу нужен для автопоиска <имя>.txt: браузер его не передаёт,
                # поэтому выбор записей — системный диалог Windows (и записи не копируются в Temp\gradio)
                files_state = gr.State([])
                with gr.Row():
                    add_files = gr.Button("Добавить записи…")
                    clear_files = gr.Button("Очистить список")
                files_box = gr.Textbox(label="Записи в очереди (обрабатываются по порядку)", lines=3,
                                       interactive=False, placeholder="Нажмите «Добавить записи…»")
                with gr.Row():
                    mode = gr.Radio(list(MODES), value="Обычный", label="Режим",
                                    info="Экспресс: быстро, без выравнивания и спикеров, один проход LLM. "
                                         "Обычный: полная точность, спикеры, два прохода LLM.")
                    scenario = gr.Dropdown(scen, value="Пересказ вебинара" if "Пересказ вебинара" in scen else scen[0],
                                           label="Сценарий (тип записи)")
                with gr.Row():
                    meet_date = gr.Textbox(value=str(date.today()), label="Дата встречи")
                    model = gr.Dropdown(models, value=DEFAULT_LLM if DEFAULT_LLM in models else models[0],
                                        label="Модель LLM (Ollama)")
                with gr.Row():
                    multi = gr.Checkbox(value=False, label="Несколько голосов (разметить спикеров)",
                                        info="Только в режиме «Обычный»")
                    nspk = gr.Number(value=None, precision=0, label="Число спикеров (если известно)")
                names = gr.Textbox(label="Имена спикеров через запятую, по порядку первого появления",
                                   placeholder="Екатерина, Дмитрий",
                                   info="Для очереди из нескольких файлов имена общие; пусто — «Спикер 1, 2…»")
                own_side = gr.Textbox(label="От чьего лица письмо клиенту (сценарий «Переговоры»)",
                                      placeholder="Василий")
                context = gr.Textbox(label="Контекст и глоссарий (необязательно)", lines=3,
                                     placeholder="Участники, компании, термины, как правильно писать названия")
                program_list = gr.Dropdown(label="Программа вебинара — анонс для записи",
                                           choices=[], value=None, interactive=True,
                                           info="При загрузке записей ищется <имя записи>.txt в той же папке. "
                                                "Выберите запись — текст анонса откроется в поле ниже, можно править "
                                                "(несколько дополнительных LLM-проходов)")
                program = gr.Textbox(label="Текст анонса выбранной записи", lines=6,
                                     placeholder="Заявленные пункты, вопросы, цены и промокоды. "
                                                 "В итог добавится раздел: где каждый пункт в записи и что ведущий ответил",
                                     info="У каждой записи очереди свой анонс; пусто — раздел не добавляется")
                max_min = gr.Number(value=0, precision=0, label="Только первые N минут (0 — вся запись)",
                                    info="Для проб; по умолчанию обрабатывается вся запись")
                pause_s = gr.Number(value=60, precision=0, label="Пауза перед разметкой спикеров, с",
                                    info="0 — без паузы. Замеры показали: пик температуры от паузы не падает")

                pause_mode = gr.Dropdown(choices=["manual", "thermal"], value="thermal",
                                         label="Режим паузы между кусками",
                                         info="Сменить можно и во время обработки — применится со следующего куска. "
                                              "manual — фиксированная пауза; thermal — пауза только при перегреве GPU")
                pause_input = gr.Number(value=10, precision=0, label="Длительность паузы, с",
                                        info="Только для manual: фиксированная пауза между кусками")

                with gr.Row():
                    go = gr.Button("Запустить", variant="primary")
                    stop = gr.Button("Остановить")

                with gr.Accordion("Сверка файлов — что обработано и как", open=False):
                    sver_pick = gr.Button("Выбрать папку…")
                    sver_folder = gr.Textbox(label="Папка с записями", lines=1,
                                             value=load_sver_folder(),
                                             placeholder="Нажмите «Выбрать папку…» или впишите путь",
                                             info="Сканируется рекурсивно; файлы не изменяются. Папка запоминается "
                                                  "в настройки.json (вне git). Отчёт: out\\сверка.md и сверка.csv")
                    sver_btn = gr.Button("Сверка")
                    sver_summary = gr.Markdown()
                    sver_table = gr.Dataframe(headers=sv.HEADERS, interactive=False, wrap=True)
            with gr.Column(scale=3):
                logbox = gr.Textbox(label="Журнал", lines=12, max_lines=12, autoscroll=True, interactive=False)
                table = gr.Dataframe(
                    headers=["Файл", "Режим", "Длит.", "Распозн., с", "LLM, с", "Всего, с", "Статус", "Папка"],
                    interactive=False, wrap=True)
                outs = gr.File(label="Результаты (итог.md, итог_кратко.md и транскрипт.md)", file_count="multiple",
                               interactive=False)
                preview = gr.Markdown(label="Последний итог")
        ev = go.click(run_batch, [files_state, mode, scenario, meet_date, multi, nspk, names, own_side, context,
                                  program, model, max_min, pause_s, pause_mode, pause_input], [logbox, table, outs, preview])

        def pick_files(current):
            """Системный диалог Windows: полные пути к оригиналам (для автопоиска <имя>.txt рядом)."""
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            try:
                picked = filedialog.askopenfilenames(
                    parent=root, title="Выберите записи",
                    filetypes=[("Аудио и видео", "*.mp4 *.wmv *.mkv *.webm *.mov *.avi *.flv "
                                               "*.m4a *.mp3 *.wav *.aac *.flac *.opus *.ogg"),
                               ("Все файлы", "*.*")])
            finally:
                root.destroy()
            if not picked:
                return current, gr.update(), gr.update()
            merged = list(dict.fromkeys(list(current) + list(picked)))  # без дублей, порядок сохранён
            return merged, "\n".join(merged), scan_programs(merged)

        def clear_queue():
            return [], "", scan_programs([])

        def pick_sver_folder():
            """Системный диалог выбора папки (как «Добавить записи…») — чтобы не вбивать путь руками."""
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            try:
                picked = filedialog.askdirectory(title="Папка с записями для сверки")
            finally:
                root.destroy()
            if picked:
                save_sver_folder(picked)
            return picked or gr.update()

        def run_sverka(folder):
            """Сверка папки записей с прогонами: таблица в UI + сверка.md/csv в out\."""
            path = (folder or "").strip().strip('"')
            if not path or not Path(path).is_dir():
                raise gr.Error("Папка не найдена — нажмите «Выбрать папку…» или впишите существующий путь")
            try:
                rows, summary = sv.sverka(path)
            except Exception as e:  # настоящая причина в всплывашке, трейс — в окне CMD
                traceback.print_exc()
                raise gr.Error(f"Сверка не удалась: {e}")
            save_sver_folder(path)
            return summary, rows

        add_files.click(pick_files, inputs=[files_state],
                        outputs=[files_state, files_box, program_list])
        clear_files.click(clear_queue, outputs=[files_state, files_box, program_list])
        sver_btn.click(run_sverka, inputs=[sver_folder], outputs=[sver_summary, sver_table])
        sver_pick.click(pick_sver_folder, outputs=[sver_folder])
        program_list.change(show_program, inputs=program_list, outputs=program)
        program.change(save_program_edit, inputs=program, outputs=None)

        def _set_pause_mode(m):
            global PAUSE_MODE
            _PAUSE_DIAG.append((f"{datetime.now():%H:%M:%S}", "change-режим", m, PAUSE_SECONDS))
            PAUSE_MODE = m

        def _set_pause_seconds(v):
            global PAUSE_SECONDS
            _PAUSE_DIAG.append((f"{datetime.now():%H:%M:%S}", "change-длительность", PAUSE_MODE, int(v or 0)))
            PAUSE_SECONDS = max(0, int(v or 0))

        pause_mode.change(_set_pause_mode, inputs=pause_mode, outputs=None)
        pause_input.change(_set_pause_seconds, inputs=pause_input, outputs=None)

        stop.click(None, cancels=[ev])
    demo.queue(default_concurrency_limit=1)
    return demo


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    build_ui().launch(server_name="127.0.0.1", server_port=7860, inbrowser=True, allowed_paths=[str(OUT)])
