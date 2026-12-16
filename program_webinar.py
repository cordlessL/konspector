"""Программа вебинара: анонс организаторов -> пункты -> места в записи и ответы ведущего.
Перенос program_assign.py + program_check.py (разбор анонса) в конвейер app.py.

Поток: анонс -> parse_program (LLM, temp 0) -> пункты; запись -> окна с перекрытием ->
assign_window (LLM, temp 0) по некоммерческим окнам + якоря (дословные фразы, без LLM) ->
chains -> verify_chain (LLM) -> ask_answer (LLM) по главной цепочке, с map-reduce для
длинных цепочек. Кэш items/marks/verify в папке прогона: повторный прогон не пересчитывает.

Вход со стороны app.py: program_section(segs, program_text, workdir, model, log) -> (markdown, passes).
"""
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

# ВАЖНО: работаем с ТЕМ ЖЕ экземпляром app, что исполняется (python app.py -> __main__).
# Обычный «import app» загрузил бы файл второй раз с собственными глобалами:
# PAUSE_SECONDS/_PAUSE_DIAG/PREV_CALL_S были бы разными для UI и этого модуля
# (баг «паузы 20 с превращались в 10»: rest() читал дефолт второй копии).
app = sys.modules["__main__"]

WINDOW = 180      # длина окна привязки, секунды
STEP = 90         # окна идут внахлёст: обсуждение на стыке окон не рвётся
AD_HITS = 2       # столько разных рекламных слов делают окно рекламным: пунктом быть не может
INTRO_T = 15 * 60  # вступление: цепочка, НАЧИНАЮЩАЯСЯ здесь, — обещание, не разбор
ANSWER_MAX_CHARS = 16000   # предел текста цепочек пункта в запросе ответа
REDUCE_CHUNK = 12000       # цепочка длиннее этого -> map-reduce: куски -> сжатия -> итог
NO_ANSWER = re.compile(r"^\W*нет\s+ответа", re.I)

PARSE_PROMPT = """Ниже анонс вебинара. Каждый заявленный пункт программы (то, что ведущий покажет, разберёт, сравнит, расскажет) выведи отдельной строкой строго в формате:
ПУНКТ: <короткое название> | СЛОВА: <5-10 слов и названий через запятую, по которым именно этот пункт узнают в речи и отличают от соседних пунктов; не повторяй в каждом пункте одни и те же общие названия; название продукта дай и латиницей, и так, как его произнесут по-русски> | ТИП: тезис или вопрос

Пример строки:
ПУНКТ: Сравнение Excel и Google Таблиц | СЛОВА: Excel, Эксель, Google Sheets, Гугл таблицы, формулы, сравнение | ТИП: тезис

Название пункта пиши КОНКРЕТНО: какие именно инструменты, продукты или тема — возьми их из текста анонса. Пустые обобщения («другие возможности», «разбор по задачам», «прочие инструменты») запрещены: по такому названию непонятно, о чём пункт, а слова-якоря для поиска в записи получаются никудышными. Если в анонсе пункт сформулирован размыто, названием делай конкретизацию по его тексту (например, «покажет другие возможности ChatGPT и Codex» → «Возможности ChatGPT и Codex»).

Если в анонсе есть вводный абзац с общей темой, выведи его первым пунктом «Общая тема». Строку ФАКТ: <что именно> пиши только для цен, дат, промокодов и условий оплаты (если их в анонсе нет — не пиши ничего). Ничего не выдумывай.

Анонс:
{text}"""
_PUNKT = re.compile(r"^\W*(?:ПУНКТ:\s*)?(.+?)\s*\|\s*СЛОВА:\s*(.+?)\s*\|\s*ТИП:\s*(.+?)\s*$", re.I)
_FACT = re.compile(r"^\W*ФАКТ:\s*(.+?)\s*$", re.I)

ASSIGN_PROMPT = """Программа вебинара:
{items}

Ниже фрагмент записи вебинара (автоматическая расшифровка, слова могут быть искажены). Определи, какой ОДИН пункт программы ведущий в этом фрагменте разбирает по существу (объясняет, показывает, отвечает на вопрос пункта).
Пиши 0, если во фрагменте: реклама курса или школы, организационные вопросы, приветствие и представление, обещание «сегодня расскажу…», вопросы из чата без ответа по пункту, другая тема.
Выбирай пункт, который подходит лучше всех остальных, а не просто связан по теме.

Ответ строго в двух строках:
ПУНКТ: <номер пункта или 0>
ЦИТАТА: <одна реплика из фрагмента, дословно, которая это подтверждает; при 0 напиши «-»>

Фрагмент:
{fragment}"""
_NUM = re.compile(r"ПУНКТ:\s*(\d+)", re.I)
_QUOTE = re.compile(r"ЦИТАТА:\s*(.+)", re.I)

VERIFY_PROMPT = """Пункт программы вебинара: «{title}»

Ниже фрагмент записи вебинара (автоматическая расшифровка). Проверь: ведущий в этом фрагменте РАЗБИРАЕТ именно этот пункт по существу (объясняет, показывает, отвечает на вопрос пункта) — или это другая тема / упоминание пункта мельком (в списке тем, обещании, чужом разборе)?

Ответ строго в двух строках:
ВЕРДИКТ: ДА или НЕТ
ПРИЧИНА: <одна фраза>

Фрагмент:
{fragment}

Теперь задание: дай вердикт по правилам выше. Не повторяй фрагмент. Если пункт лишь упоминается среди других тем или обещается «расскажем позже» — НЕТ. Если ведущий именно этот пункт объясняет/показывает — ДА."""
_VERDICT = re.compile(r"ВЕРДИКТ:\s*(ДА|НЕТ)", re.I)

_CONDENSE_PROMPT = """Ты сжимаешь часть длинного фрагмента записи вебинара (автоматическая расшифровка).
Ведущий разбирает пункт программы «{title}». Выпиши из фрагмента ВСЁ по существу этого пункта:
факты, цифры, названия, порядок действий, выводы — без воды и повторов, до 10 пунктов списка.

Фрагмент:
{fragment}

Теперь задание: сделай сжатие по правилам выше. Не повторяй фрагмент, начни сразу со списка."""

_ANSWER_HEAD = {"вопрос": "Ведущий вебинара отвечает на вопрос «{title}».",
                "тезис": "Ведущий вебинара разбирает тезис «{title}»."}
_ANSWER_TASK = {"вопрос": "Сформулируй ответ, который дал ведущий: 2-6 предложений, только на основе фрагмента, ничего не добавляй от себя. В ответе отражай именно специфику вопроса (его предмет), не общие советы по теме вебинара.",
                "тезис": "Сформулируй суть того, что ведущий фактически показал и рассказал по этому тезису: 2-6 предложений, только на основе фрагмента, ничего не добавляй от себя. В ответе отражай именно специфику тезиса (его предмет), не общие советы по теме вебинара."}
ANSWER_PROMPT = """{head}

Ниже фрагмент его речи (автоматическая расшифровка, слова могут быть искажены). Числа, названия и условия бери дословно из фрагмента.

Фрагмент:
{fragment}

Теперь задание: {task}
Если во фрагменте нет разбора по существу (только обещание рассказать, реклама курса, речь о другом) — напиши ровно: НЕТ ОТВЕТА.
Не повторяй фрагмент и задание в ответе. Начни сразу с ответа по существу."""


def ask0(llm, user, max_tokens, ctx):
    """Ollama с температурой 0 и окном нужного размера (детерминированные проверки и ответы).

    Считает вызовы для adaptive-режима (app.LlmSession.prev_call_s/prev2_call_s) — общая
    статистика с основной LLM-частью конвейера."""
    body = {"model": llm, "stream": False, "think": False, "keep_alive": "5m",
            "options": {"num_ctx": ctx, "temperature": 0, "num_predict": max_tokens},
            "messages": [{"role": "system", "content": app.SYSTEM}, {"role": "user", "content": user}]}
    req = urllib.request.Request(f"{app.OLLAMA}/api/chat", json.dumps(body).encode("utf-8"),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.load(r)["message"]["content"].strip()
    # длительности двух последних вызовов — общий счётчик с app.LlmSession (adaptive-режим rest())
    app.PREV_CALL_S, app.PREV2_CALL_S = time.time() - t0, app.PREV_CALL_S
    return out


# --- разбор анонса ---

def parse_program(text, llm):
    raw = ask0(llm, PARSE_PROMPT.format(text=text), 900, 4096)
    items, facts = [], []
    for line in raw.splitlines():
        m = _PUNKT.match(line)
        if m:
            words = [w.strip() for w in re.split(r"[,;]", m.group(2)) if w.strip()]
            items.append({"title": m.group(1), "words": words, "kind": m.group(3)})
        elif _FACT.match(line):
            facts.append(_FACT.match(line).group(1))
    return items, facts


def load_items(program_text, cache_file, llm):
    """Пункты из кэша, если анонс совпадает; иначе разбор LLM + запись кэша.
    Двухуровневый кэш: (1) общий по хэшу текста анонса — разбор не зависит от папки прогона,
    пункты воспроизводятся между прогонами; (2) копия в папке прогона — самодостаточность."""
    ann = program_text.strip()
    shared = app.OUT / "_анонсы" / f"{hashlib.sha1(ann.encode('utf-8')).hexdigest()[:16]}.items.json"
    for f in (shared, cache_file):
        try:
            if f.exists():
                d = json.loads(f.read_text(encoding="utf-8"))
                if d.get("анонс") == ann:
                    if f != cache_file:  # нашли в общем кэше — оседлать и в папку прогона
                        cache_file.write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
                    return d["items"], d.get("facts", [])
        except (OSError, ValueError, KeyError):
            pass
    items, facts = parse_program(program_text, llm)
    data = {"анонс": ann, "items": items, "facts": facts}
    for f in (shared, cache_file):
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass  # общий кэш мог не записаться (нет прав) — копия в папке прогона обязательна
    return items, facts


# --- привязка окон ---

def items_text(items):
    return "\n".join(f"{i}. {it['title']} (слова: {', '.join(it['words'])})" for i, it in enumerate(items, 1))


def _win_words(text):
    return {w.lower().strip(".,!?;:") for w in re.split(r"\s+", text) if w}


def anchor_hit(items, text, full_text):
    """Номер пункта, чья дословная опознавательная фраза есть в окне, или None.
    Одиночные слова — только редкие (<=10 упоминаний за запись); фразы сильнее слов;
    при конфликте побеждает самый редкий якорь (детерминированно, без LLM)."""
    low = text.lower()
    best, best_key = None, (0, 10**9)
    for i, it in enumerate(items, 1):
        for w in it["words"]:
            parts = [p.strip().lower() for p in re.split(r"\.{3}|…", w) if p.strip()]
            if len(parts) > 1:  # фраза: все части подряд в одном окне
                joined = " ".join(low.split())
                if all(p in joined for p in parts):
                    key = (2, 0)
                    if key[0] > best_key[0]:
                        best, best_key = i, key
                continue
            word = parts[0]
            if " " in word:  # многословная опознавательная фраза (не через многоточие)
                if word in low:
                    key = (2, 0)
                    if key[0] > best_key[0]:
                        best, best_key = i, key
                continue
            if word in low:  # одиночное слово — только редкое во всей записи
                rare = full_text.count(word)
                if rare <= 10:
                    key = (1, rare)
                    if key[0] > best_key[0] or (key[0] == best_key[0] and key[1] < best_key[1]):
                        best, best_key = i, key
    return best


def assign_window(items, segs, t, llm, full_text):
    """(номер пункта или 0, цитата). Номер без цитаты, которая есть во фрагменте, не принимается."""
    frag = item_text(segs, t, t + WINDOW)
    if len(frag) < 200:
        return 0, ""
    ads = {m.group(0).lower() for m in app._AD_WORDS.finditer(frag)}
    if len(ads) >= AD_HITS:  # рекламный блок: пункт программы в нём не разбирается, LLM не зовём
        return 0, ""
    hit = anchor_hit(items, frag, full_text)
    if hit:  # опознавательная фраза пункта звучит дословно: тема определена без LLM
        in_win = [s for s in segs if t <= s["start"] < t + WINDOW]
        its_words = {p.lower().strip(".,!?;:") for w in items[hit - 1]["words"] for p in re.split(r"\s+", w) if p}
        its_words |= {p.lower().strip(".,!?;:") for p in re.split(r"\s+", items[hit - 1]["title"]) if p}
        quote = max(in_win, key=lambda s: len(its_words & _win_words(s["text"])))["text"].strip()
        return hit, quote
    raw = ask0(llm, ASSIGN_PROMPT.format(items=items_text(items), fragment=frag), 200,
               min(16384, int(len(frag) / app.CHARS_PER_TOKEN) + 1200))
    m = _NUM.search(raw)
    num = int(m.group(1)) if m else 0
    if not 1 <= num <= len(items):
        return 0, ""
    q = _QUOTE.search(raw)
    quote = re.sub(r"^\[\d\d:\d\d:\d\d\]\s*", "", q.group(1).strip().strip("«»\"")) if q else ""
    norm_frag = re.sub(r"[\W_]+", " ", frag.lower())
    parts = [p_.strip() for p_ in re.split(r"\.{3}|…", quote) if len(p_.strip()) >= 8]
    if not any(re.sub(r"[\W_]+", " ", p_.lower()).strip() in norm_frag for p_ in parts):
        return 0, f"({quote}) - цитаты нет в записи"
    return num, quote


def chains(marks, step):
    """{номер: [(начало, конец_последнего_окна, число окон, цитата первой)]}.
    Цепочка — окна одного пункта подряд (в терминах сетки шага step); разрыв в одно окно склеивается."""
    per = {}
    for t, num, q in marks:
        if num:
            per.setdefault(num, []).append((t, q))
    out = {}
    for num, tw in per.items():
        tw.sort()
        runs = []
        start_t, prev_t, n, q = tw[0][0], tw[0][0], 1, tw[0][1]
        for t, tq in tw[1:]:
            if t - prev_t <= 2 * step:
                prev_t, n = t, n + 1
            else:
                runs.append((start_t, prev_t, n, q))
                start_t, prev_t, n, q = t, t, 1, tq
        runs.append((start_t, prev_t, n, q))
        out[num] = runs
    return out


def is_intro(run):
    """Цепочка начинается во вступлении: обещание «сегодня расскажу…» — не разбор пункта.
    Разбор, случившийся во вступлении, продолжился бы позже и попал в нормальную цепочку."""
    return run[0] < INTRO_T


def item_text(segs, lo, hi):
    """Текст записи в диапазоне [lo, hi) с метками времени."""
    return "\n".join(f"[{app.hms(s['start'])}] {s['text'].strip()}" for s in segs if lo <= s["start"] < hi)


def item_fragment(segs, runs_of_item):
    """Текст цепочек пункта для запроса ответа. Основа — главная (самая длинная) цепочка: она и есть
    разбор пункта, остальные часто ошибочно прилипшие соседние темы. Если главная короткая (<=2 окон),
    добавляем остальные цепочки по убыванию длины, суммарно до ANSWER_MAX_CHARS.
    Диапазон цепочки тянется до конца её последнего окна. Обещания вступления не входят никогда.
    Негабаритный span усекается (начало + хвост), а не отбрасывается целиком."""
    real = [r for r in runs_of_item if not is_intro(r)]
    if not real:
        return ""
    real.sort(key=lambda r: -r[2])
    take = [real[0]]
    if real[0][2] <= 2:  # короткая главная цепочка — есть риск, что часть разбора ушла в другие цепочки
        for r in real[1:]:
            if len("\n".join(item_text(segs, lo, hi + WINDOW) for lo, hi, n, q in take)) \
                    + len(item_text(segs, r[0], r[1] + WINDOW)) <= ANSWER_MAX_CHARS:
                take.append(r)
    spans = sorted((lo, hi + WINDOW) for lo, hi, n, q in take)
    parts, total = [], 0
    for lo, hi in spans:
        text = "\n".join(f"[{app.hms(s['start'])}] {s['text'].strip()}" for s in segs if lo <= s["start"] < hi)
        if not text:
            continue
        if total + len(text) > ANSWER_MAX_CHARS:  # усекаем span, а не отбрасываем целиком:
            room = ANSWER_MAX_CHARS - total        # цепочка 11 окон с метками > лимита -> пустой фрагмент -> «нет ответа»
            if room <= 0:
                continue
            text = text[:room * 2 // 3] + "\n…\n" + text[-(ANSWER_MAX_CHARS // 5):]  # начало + хвост разбора
        parts.append(text)
        total += len(text)
    return "\n…\n".join(parts)


def verify_chain(items, i, run, segs, llm):
    """(True/False, причина). Цепочка подтверждена, если ведущий разбирает пункт по существу."""
    frag = item_text(segs, run[0], run[1] + WINDOW)
    if len(frag) < 200:
        return True, "короткий фрагмент"
    prompt = VERIFY_PROMPT.format(title=items[i - 1]["title"], fragment=frag)
    ctx = min(16384, int(len(prompt) / app.CHARS_PER_TOKEN) + 500)
    raw = ask0(llm, prompt, 150, ctx)
    m = _VERDICT.search(raw)
    if not m:
        return True, "нет вердикта — оставляем"  # сбой проверки не выбрасывает цепочку
    return m.group(1).upper() == "ДА", (re.search(r"ПРИЧИНА:\s*(.+)", raw, re.I).group(1).strip()
                                        if re.search(r"ПРИЧИНА:\s*(.+)", raw, re.I) else "")


def condense_fragment(title, fragment, llm):
    """Сжатие одного куска длинной цепочки (map-reduce): до 10 пунктов по существу."""
    prompt = _CONDENSE_PROMPT.format(title=title, fragment=fragment)
    ctx = min(16384, int(len(prompt) / app.CHARS_PER_TOKEN) + 600)
    return ask0(llm, prompt, 600, ctx)


def ask_answer(item, fragment, llm):
    """Ответ по пункту. Длинный фрагмент -> map-reduce: куски -> сжатия -> итог по сжатиям."""
    kind = item["kind"] if item["kind"] in _ANSWER_HEAD else "тезис"
    if len(fragment) > REDUCE_CHUNK + 2000:  # map-reduce: сжатия по куску и ответ по ним
        pieces = []
        for off in range(0, len(fragment), REDUCE_CHUNK):
            pieces.append(condense_fragment(item["title"], fragment[off:off + REDUCE_CHUNK], llm))
        squeezed = "\n\n".join(pieces)
        head = _ANSWER_HEAD[kind].format(title=item["title"])
        prompt = (f"{head}\n\nНиже сжатые выдержки из длинного фрагмента его речи "
                  f"(автоматическая расшифровка). Числа, названия и условия бери дословно.\n\n"
                  f"Выдержки:\n{squeezed}\n\nТеперь задание: {_ANSWER_TASK[kind]}\n"
                  "Если в выдержках нет разбора по существу — напиши ровно: НЕТ ОТВЕТА.\n"
                  "Не повторяй выдержки и задание в ответе. Начни сразу с ответа по существу.")
        ctx = min(16384, int(len(prompt) / app.CHARS_PER_TOKEN) + 800)
        return ask0(llm, prompt, 500, ctx), len(pieces)
    prompt = ANSWER_PROMPT.format(head=_ANSWER_HEAD[kind].format(title=item["title"]),
                                  task=_ANSWER_TASK[kind], fragment=fragment)
    ctx = min(16384, int(len(prompt) / app.CHARS_PER_TOKEN) + 1500)
    return ask0(llm, prompt, 500, ctx), 0


# --- сборка раздела ---

def program_section(segs, program_text, workdir, model, log):
    """Раздел «Программа вебинара» для итога: ГЕНЕРАТОР, yield None — «обновить журнал»
    (кадры UI во время длинных LLM-этапов: пункты, каждые 10 окон, вердикты, ответы).
    Паузы между вызовами LLM — те же режимы, что и в основной части (app.PAUSE_MODE),
    через сессию llm_s.rest() перед каждым вызовом.
    Возвращает (markdown, проходов LLM) через StopIteration.
    Кэш items/marks/verify лежит в папке прогона — работает как кэш транскрипта."""
    llm_s = app.LlmSession(model, log)  # только rest() и монитор температур; вызовы — свои (temp 0)
    try:
        return (yield from _program_section(segs, program_text, workdir, model, log, llm_s))
    finally:
        llm_s.close()


def _program_section(segs, program_text, workdir, model, log, llm_s):
    cache = Path(workdir)
    full_text = " ".join(s["text"] for s in segs)  # для оценки редкости одиночных якорных слов
    passes = 0

    items, facts = load_items(program_text, cache / "программа.items.json", model)
    items = [it for it in items if not it["title"].lower().startswith("общая тема")]
    if not items:
        log("  программа: пунктов не найдено в анонсе")
        return "", 0
    passes += 1
    log(f"  программа: {len(items)} п. из анонса" + (f", факты: {'; '.join(facts)}" if facts else ""))
    yield None

    marks_file = cache / "программа.marks.json"
    if marks_file.exists():  # карта окон от прошлого прогона этой записи (в новой папке её нет)
        marks = [tuple(m) for m in json.loads(marks_file.read_text(encoding="utf-8"))]
        log(f"  программа: карта окон из кэша ({len(marks)} окон)")
    else:
        marks = []
        n_win = 0
        n_llm = 0  # вызовы LLM внутри привязки (якорные и рекламные окна не считаются)
        n_zero = 0  # окна без пункта (реклама, тишина, LLM не нашла разбор) — в сводке раз в 10 окон
        for t in range(0, int(segs[-1]["end"]), STEP):
            frag_len = len(item_text(segs, t, t + WINDOW))
            ads = len({m.group(0).lower() for m in app._AD_WORDS.finditer(item_text(segs, t, t + WINDOW))}) \
                if frag_len >= 200 else 0
            if frag_len >= 200 and ads < AD_HITS:  # окно дойдёт до LLM (не реклама/не короткое/не якорь):
                if not anchor_hit(items, item_text(segs, t, t + WINDOW), full_text):
                    if n_llm:
                        yield from llm_s.rest()  # пауза по режиму (manual/adaptive/thermal)
                        yield None
                    n_llm += 1
            num, quote = assign_window(items, segs, t, model, full_text)
            marks.append((t, num, quote))
            passes += 1
            n_win += 1
            n_zero += not num
            if num:
                log(f"    [{app.hms(t)}] -> пункт {num}")
            if n_win % 10 == 0:  # кадр каждые 10 окон: во время привязки журнал в UI живой
                log(f"    [{app.hms(t)}] окон обработано {n_win}, из них без пункта: {n_zero}")
                n_zero = 0
                yield None
        marks_file.write_text(json.dumps(marks, ensure_ascii=False), encoding="utf-8")
    by_item = chains(marks, STEP)
    yield None

    verify_file = cache / "программа.verify.json"
    verify = {}
    if verify_file.exists():
        verify = {tuple(int(x) for x in k.split("|")): v
                  for k, v in json.loads(verify_file.read_text(encoding="utf-8")).items()}
    n_new = 0
    for i in range(1, len(items) + 1):
        for r in by_item.get(i, []):
            key = (i, r[0])
            if key in verify:
                continue
            frag = item_text(segs, r[0], r[1] + WINDOW)
            if len(frag) >= 200:  # короткий фрагмент verify_chain не зовёт LLM
                if n_new:
                    yield from llm_s.rest()
                    yield None
            ok, why = verify_chain(items, i, r, segs, model)
            verify[key] = [ok, why]
            passes += 1
            n_new += 1
            log(f"    [{app.hms(r[0])}] пункт {i} (окон {r[2]}): "
                f"{'ПОДТВЕРЖДЕНО' if ok else 'ОТКЛОНЕНО'}" + (f" — {why}" if why else ""))
            yield None  # вердикт — кадр: ход проверки виден в UI
    if n_new:
        verify_file.write_text(json.dumps({f"{i}|{t}": v for (i, t), v in verify.items()},
                                          ensure_ascii=False), encoding="utf-8")

    lines = ["## Программа вебинара", ""]
    if facts:
        lines.append("Заявленные факты (цены, промокоды, условия): " + "; ".join(facts))
        lines.append("")
    for i, it in enumerate(items, 1):
        rs = by_item.get(i, [])
        ver_ok = [r for r in rs if verify.get((i, r[0]), [True])[0]]
        ver_no = [r for r in rs if not verify.get((i, r[0]), [True])[0]]
        real = [r for r in ver_ok if not is_intro(r)]
        if not rs:
            lines += [f"- **{it['title']}** — не найдено в записи", ""]
            continue
        if not real:
            if not ver_ok:
                why = (f"все найденные места не подтвердились проверкой "
                       f"({', '.join(f'[{app.hms(r[0])}]' for r in rs)})")
            else:
                why = (f"упоминается только во вступлении "
                       f"({', '.join(f'[{app.hms(r[0])}]x{r[2]}' for r in rs)}): обещание, не разбор")
            lines += [f"- **{it['title']}** — {why}", ""]
            continue
        main_run = max(real, key=lambda r: (r[2], -r[0]))
        others = ", ".join(f"[{app.hms(r[0])}]x{r[2]}" for r in rs if r is not main_run and r in ver_ok)
        span = f"≈[{app.hms(main_run[0])}]-[{app.hms(main_run[1] + WINDOW)}]"
        log(f"  программа: ответ по пункту {i} «{it['title']}»…")
        yield None
        fragment = item_fragment(segs, real)
        if fragment:
            yield from llm_s.rest()  # пауза перед ответом пункта
            yield None
        answer, extra = ask_answer(it, fragment, model) if fragment else ("", 0)
        passes += 1 + extra
        if not answer or NO_ANSWER.match(answer):
            lines.append(f"- **{it['title']}** — место в записи: {span}, но разбора по существу нет")
        else:
            lines += [f"- **{it['title']}** — {span}", f"  Ответ: {answer}"]
        if others:
            lines.append(f"  Также обсуждалось: {others}")
        if ver_no:
            lines.append(f"  Проверка не подтвердила: {', '.join(f'[{app.hms(r[0])}]x{r[2]}' for r in ver_no)}")
        lines.append("")
        yield None  # кадр после ответа пункта
    return "\n".join(lines), passes
