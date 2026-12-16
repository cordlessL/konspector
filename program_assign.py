"""Программа вебинара -> запись: каждому окну записи LLM назначает один пункт программы (или 0),
затем по найденным местам LLM формулирует ответ ведущего на каждый вопрос программы (и суть — для тезисов).

Пункты конкурируют между собой, поэтому разговор о площадках не засчитывается «зарубежным заказчикам».
Окна идут с перекрытием (шаг меньше окна), рекламные блоки пропускаются без вызова LLM,
цепочки с разрывом в одно окно склеиваются.
Запуск: python program_assign.py <анонс.txt> <транскрипт.json> <итог.md>   (разбор анонса берётся из <итог>.items.json, если он есть)
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

import app
import program_check as pc

WINDOW = 180      # длина окна привязки, секунды
STEP = 90         # окна идут внахлёст: обсуждение на стейке окон не рвётся
AD_HITS = 2       # столько разных рекламных слов делают окно рекламным: пунктом быть не может
INTRO_T = 15 * 60  # вступление: цепочка, НАЧИНАЮЩАЯСЯ здесь, — обещание «сегодня расскажу…», а не разбор;
                  # меткой пункта и фрагментом ответа быть не может (остаётся в «также обсуждалось»)
ANSWER_MAX_CHARS = 16000   # предел текста цепочек пункта в запросе ответа
NO_ANSWER = re.compile(r"^\W*нет\s+ответа", re.I)  # модель так отвечает, когда по существу не разобрано
FULL_TEXT = [""]  # полный текст записи: нужен якорю для оценки редкости одиночных слов (заполняется в main)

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

# формулировка запроса ответа зависит от типа пункта
_ANSWER_HEAD = {"вопрос": "Ведущий вебинара отвечает на вопрос «{title}».",
                "тезис": "Ведущий вебинара разбирает тезис «{title}»."}
_ANSWER_TASK = {"вопрос": "Сформулируй ответ, который дал ведущий: 2-6 предложений, только на основе фрагмента, ничего не добавляй от себя.",
               "тезис": "Сформулируй суть того, что ведущий фактически показал и рассказал по этому тезису: 2-6 предложений, только на основе фрагмента, ничего не добавляй от себя."}
ANSWER_PROMPT = """{head}

Ниже фрагмент его речи (автоматическая расшифровка, слова могут быть искажены). Числа, названия и условия бери дословно из фрагмента.

Фрагмент:
{fragment}

Теперь задание: {task}
Если во фрагменте нет разбора по существу (только обещание рассказать, реклама курса, речь о другом) — напиши ровно: НЕТ ОТВЕТА.
Не повторяй фрагмент и задание в ответе. Начни сразу с ответа по существу."""


def ask0(llm, user, max_tokens, ctx):
    """Ollama с температурой 0 и окном нужного размера (фрагменты ответа длиннее окна оконной привязки)."""
    body = {"model": llm, "stream": False, "think": False, "keep_alive": "5m",
            "options": {"num_ctx": ctx, "temperature": 0, "num_predict": max_tokens},
            "messages": [{"role": "system", "content": app.SYSTEM}, {"role": "user", "content": user}]}
    req = urllib.request.Request(f"{app.OLLAMA}/api/chat", json.dumps(body).encode("utf-8"),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)["message"]["content"].strip()


def items_text(items):
    return "\n".join(f"{i}. {it['title']} ({', '.join(it['words'][:6])})" for i, it in enumerate(items, 1))


def _win_words(text):
    """Нормализованные слова окна (lowercase, без пунктуации)."""
    return set(pc._NORM.split(text.lower()))


def anchor_hit(items, text, full_text=None):
    """Пункт, чей якорь звучит в окне ДОСЛОВНО: фраза из 2+ слов («личный бренд», «первые заказы»)
    или название пункта; одиночное слово — только редкое для всей записи («сарафан» ок,
    «телеграм»/«заказчик», звучащие по всему вебинару, — нет).
    При нескольких совпадениях берём пункт с более длинной фразой (реже = сильнее).
    Якорь опознаёт тему без LLM: окно «личный бренд» не может принадлежать соседней теме."""
    norm = pc._NORM.sub(" ", text.lower())
    full_norm = pc._NORM.sub(" ", full_text.lower()) if full_text else None
    best, best_key = 0, (0, 10 ** 9)  # (фраза(1)/слово(0), редкость во всей записи: меньше = сильнее)
    for i, it in enumerate(items, 1):
        for w in it["words"] + [it["title"]]:
            parts = [p.lower().strip(".,!?;:") for p in re.split(r"\s+", w) if p]
            joined = " ".join(parts)
            if len(parts) >= 2:
                if not norm.count(joined):
                    continue
                key = (1, full_norm.count(joined) if full_norm else 0)
            else:
                if not (len(parts[0]) >= 6 and norm.count(parts[0])
                        and full_norm is not None and full_norm.count(parts[0]) <= 10):
                    continue
                key = (0, full_norm.count(parts[0]))
            if key[0] > best_key[0] or (key[0] == best_key[0] and key[1] < best_key[1]):
                best, best_key = i, key
    return best


def assign_window(items, segs, t, llm):
    """(номер пункта или 0, цитата). Номер без цитаты, которая есть во фрагменте, не принимается."""
    frag = "\n".join(f"[{app.hms(s['start'])}] {s['text'].strip()}" for s in segs if t <= s["start"] < t + WINDOW)
    if len(frag) < 200:
        return 0, ""
    ads = {m.group(0).lower() for m in app._AD_WORDS.finditer(frag)}
    if len(ads) >= AD_HITS:  # рекламный блок: пункт программы в нём не разбирается, LLM не зовём
        return 0, ""
    hit = anchor_hit(items, frag, FULL_TEXT[0])
    if hit:  # опознавательная фраза пункта звучит дословно: тема определена без LLM
        in_win = [s for s in segs if t <= s["start"] < t + WINDOW]
        its_words = {p.lower().strip(".,!?;:") for w in items[hit - 1]["words"] for p in re.split(r"\s+", w) if p}
        its_words |= {p.lower().strip(".,!?;:") for p in re.split(r"\s+", items[hit - 1]["title"]) if p}
        quote = max(in_win, key=lambda s: len(its_words & _win_words(s["text"])))["text"].strip()
        return hit, quote
    raw = pc.ask_zero(llm, ASSIGN_PROMPT.format(items=items_text(items), fragment=frag), 200)
    m = _NUM.search(raw)
    num = int(m.group(1)) if m else 0
    if not 1 <= num <= len(items):
        return 0, ""
    q = _QUOTE.search(raw)
    quote = re.sub(r"^\[\d\d:\d\d:\d\d\]\s*", "", q.group(1).strip().strip("«»\"")) if q else ""
    norm_frag = pc._NORM.sub(" ", frag.lower())
    parts = [p_.strip() for p_ in re.split(r"\.{3}|…", quote) if len(p_.strip()) >= 8]
    if not any(pc._NORM.sub(" ", p_.lower()).strip() in norm_frag for p_ in parts):
        return 0, f"({quote}) - цитаты нет в записи"
    return num, quote


def chains(marks, step):
    """{номер: [(начало, конец_последнего_окна, число окон, цитата первой)]}. Цепочка — окна одного
    пункта подряд (в терминах сетки шага step); разрыв в одно окно внутри цепочки склеивается."""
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
            if t - prev_t <= 2 * step:   # соседнее окно или пропуск ровно одного — та же цепочка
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
    разбор пункта, остальные часто ошибочно прилипшие соседние темы. Если главная короткая (≤2 окон),
    добавляем остальные цепочки по убыванию длины, суммарно до ANSWER_MAX_CHARS.
    Диапазон цепочки тянется до конца её последнего окна. Обещания вступления не входят никогда."""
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
        if total + len(text) > ANSWER_MAX_CHARS:  # усекаем span, а не отбрасываем целиком (дефект OpenAI п.1:
            room = ANSWER_MAX_CHARS - total        # цепочка 11 окон с метками > лимита -> пустой фрагмент -> «нет ответа»)
            if room <= 0:
                continue
            text = text[:room * 2 // 3] + "\n…\n" + text[-(ANSWER_MAX_CHARS // 5):]  # начало + хвост разбора
        parts.append(text)
        total += len(text)
    return "\n…\n".join(parts)


def ask_answer(item, fragment, llm):
    kind = item["kind"] if item["kind"] in _ANSWER_HEAD else "тезис"
    prompt = ANSWER_PROMPT.format(head=_ANSWER_HEAD[kind].format(title=item["title"]),
                                  task=_ANSWER_TASK[kind], fragment=fragment)
    ctx = min(16384, int(len(prompt) / app.CHARS_PER_TOKEN) + 1500)
    return ask0(llm, prompt, 500, ctx)


VERIFY_PROMPT = """Пункт программы вебинара: «{title}»

Ниже фрагмент записи вебинара (автоматическая расшифровка). Проверь: ведущий в этом фрагменте РАЗБИРАЕТ именно этот пункт по существу (объясняет, показывает, отвечает на вопрос пункта) — или это другая тема / упоминание пункта мельком (в списке тем, обещании, чужом разборе)?

Ответ строго в двух строках:
ВЕРДИКТ: ДА или НЕТ
ПРИЧИНА: <одна фраза>

Фрагмент:
{fragment}

Теперь задание: дай вердикт по правилам выше. Не повторяй фрагмент. Если пункт лишь упоминается среди других тем или обещается «расскажем позже» — НЕТ. Если ведущий именно этот пункт объясняет/показывает — ДА."""
_VERDICT = re.compile(r"ВЕРДИКТ:\s*(ДА|НЕТ)", re.I)


def verify_chain(items, i, run, segs, llm):
    """(True/False, причина). Цепочка подтверждена, если ведущий разбирает пункт по существу.
    Фрагмент — текст цепочки (диапазон до конца её последнего окна), не соседние окна."""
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


def main():
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ann = Path(args[0]).read_text(encoding="utf-8")
    segs = json.loads(Path(args[1]).read_text(encoding="utf-8"))
    out = Path(args[2])
    items, facts, raw = pc.load_items(ann, out.with_suffix(".items.json"))
    items = [it for it in items if not it["title"].lower().startswith("общая тема")]
    FULL_TEXT[0] = " ".join(s["text"] for s in segs)  # для оценки редкости одиночных якорных слов
    marks_file = out.with_suffix(".marks.json")
    verify_file = out.with_suffix(".verify.json")

    # --- карта окон: либо сохранённая (+якоря), либо полная LLM-привязка ---
    if "--rebuild" in flags and marks_file.exists():
        marks = [tuple(m) for m in json.loads(marks_file.read_text(encoding="utf-8"))]
        # карта — результат LLM и от прогона к прогону гуляет (GPU недетерминирован);
        # якоря восстанавливают детерминированную часть: дословные опознавательные слова пункта
        # важнее решения LLM — окно «личный бренд» не может принадлежать соседней теме
        fixed = 0
        for j, (t, num, q) in enumerate(marks):
            frag = item_text(segs, t, t + WINDOW)
            if len(frag) < 200:
                continue
            ads = {m.group(0).lower() for m in app._AD_WORDS.finditer(frag)}
            if len(ads) >= AD_HITS:  # рекламное окно пунктом не бывает (как и при полной привязке)
                if marks[j][1]:
                    marks[j] = (t, 0, q)
                continue
            hit = anchor_hit(items, frag, FULL_TEXT[0])
            if hit and hit != num:
                marks[j] = (t, hit, q)
                fixed += 1
        print(f"карта окон из {marks_file.name}: {len(marks)} окон, якорем переназначено {fixed}", file=sys.stderr)
    else:
        marks = []
        for t in range(0, int(segs[-1]["end"]), STEP):
            num, quote = assign_window(items, segs, t, app.DEFAULT_LLM)
            marks.append((t, num, quote))
            print(f"[{app.hms(t)}] -> {num or '-'}", file=sys.stderr, flush=True)  # прогресс
        marks_file.write_text(json.dumps(marks, ensure_ascii=False), encoding="utf-8")
    by_item = chains(marks, STEP)

    # --- режим --verify: LLM-проверка цепочек (разбирает ли ведущий пункт по существу), отчёт не строится ---
    if "--verify" in flags:
        verify = {}
        if verify_file.exists():  # вердикты прошлой проверки: {"номер|начало": [ok, причина]}
            verify = json.loads(verify_file.read_text(encoding="utf-8"))
        n_calls = 0
        for i, it in enumerate(items, 1):
            for r in by_item.get(i, []):
                key = f"{i}|{r[0]}"
                if key in verify:
                    continue
                ok, why = verify_chain(items, i, r, segs, app.DEFAULT_LLM)
                verify[key] = [ok, why]
                n_calls += 1
                print(f"[{app.hms(r[0])}] пункт {i} (окон {r[2]}): "
                      f"{'ПОДТВЕРЖДЕНО' if ok else 'ОТКЛОНЕНО'} — {why}", file=sys.stderr, flush=True)
        verify_file.write_text(json.dumps(verify, ensure_ascii=False), encoding="utf-8")
        print(f"вызовов LLM: {n_calls}; всего вердиктов {len(verify)}", file=sys.stderr)
        return

    # --- отчёт: вердикты (если есть) отсекают неподтверждённые цепочки ---
    verify = {}
    if verify_file.exists():
        verify = {tuple([int(x) for x in k.split("|")]): v
                  for k, v in json.loads(verify_file.read_text(encoding="utf-8")).items()}

    lines = ["## Программа вебинара -> ответы и места в записи", ""]
    for label, want in (("Вопросы программы", "вопрос"), ("Тезисы программы", "тезис")):
        lines += [f"### {label}", ""]
        for i, it in enumerate(items, 1):
            if it["kind"] != want:
                continue
            rs = by_item.get(i, [])
            ver_ok = [r for r in rs if verify.get((i, r[0]), [True])[0]]      # подтверждённые LLM-верификатором
            ver_no = [r for r in rs if not verify.get((i, r[0]), [True])[0]]  # отклонённые
            real = [r for r in ver_ok if not is_intro(r)]  # обещания вступления меткой пункта не считаются
            if not rs:
                lines.append(f"- **{it['title']}** — не найдено в записи")
                lines.append("")
                continue
            if not real:
                why_not = ("упоминается только во вступлении "
                           f"({', '.join(f'[{app.hms(r[0])}]x{r[2]}' for r in rs)}): обещание «сегодня расскажу…», "
                           "не разбор" if not ver_ok else
                           "все найденные места не подтвердились проверкой "
                           f"({', '.join(f'[{app.hms(r[0])}]' for r in rs)})")
                lines.append(f"- **{it['title']}** — {why_not}")
                lines.append("")
                continue
            main_run = max(real, key=lambda r: (r[2], -r[0]))
            others = ", ".join(f"[{app.hms(r[0])}]x{r[2]}" for r in rs if r is not main_run and r in ver_ok)
            span = f"≈[{app.hms(main_run[0])}]-[{app.hms(main_run[1] + WINDOW)}]"
            fragment = item_fragment(segs, real)
            answer = ask_answer(it, fragment, app.DEFAULT_LLM) if fragment else ""
            if not answer or NO_ANSWER.match(answer):
                lines.append(f"- **{it['title']}** — место в записи: {span}, но разбора по существу нет")
            else:
                lines.append(f"- **{it['title']}** — {span}")
                lines.append(f"  Ответ: {answer}")
            if others:
                lines.append(f"  Также обсуждалось: {others}")
            if ver_no:
                lines.append(f"  Проверка не подтвердила: "
                             f"{', '.join(f'[{app.hms(r[0])}]x{r[2]}' for r in ver_no)}")
            lines.append("")
    lines += ["### Карта окон", ""]
    lines += [f"- [{app.hms(t)}] {num or '-'}" for t, num, q in marks]
    text = "\n".join(lines)
    out.write_text(text, encoding="utf-8")
    sys.stdout.buffer.write((text + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
