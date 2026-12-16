"""Офлайн-проверка идеи «программа вебинара»: разбор анонса и привязка пунктов к готовому транскрипту.

Запуск: python program_check.py <анонс.txt> <транскрипт.json> [out.md]
LLM: разбор анонса (один вызов) и проверка окон-кандидатов (по ~4 коротких вызова на пункт), поиск кандидатов — код.
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

import app

PARSE_PROMPT = """Ниже анонс вебинара. Каждый заявленный пункт программы (то, что ведущий покажет, разберёт, сравнит, расскажет) выведи отдельной строкой строго в формате:
ПУНКТ: <короткое название> | СЛОВА: <5-10 слов и названий через запятую, по которым именно этот пункт узнают в речи и отличают от соседних пунктов; не повторяй в каждом пункте одни и те же общие названия; название продукта дай и латиницей, и так, как его произнесут по-русски> | ТИП: тезис или вопрос

Пример строки:
ПУНКТ: Сравнение Excel и Google Таблиц | СЛОВА: Excel, Эксель, Google Sheets, Гугл таблицы, формулы, сравнение | ТИП: тезис

Если в анонсе есть вводный абзац с общей темой, выведи его первым пунктом «Общая тема». Строку ФАКТ: <что именно> пиши только для цен, дат, промокодов и условий оплаты (если их в анонсе нет — не пиши ничего). Ничего не выдумывай.

Анонс:
{text}"""

_PUNKT = re.compile(r"^\W*(?:ПУНКТ:\s*)?(.+?)\s*\|\s*СЛОВА:\s*(.+?)\s*\|\s*ТИП:\s*(.+?)\s*$", re.I)
_FACT = re.compile(r"^\W*ФАКТ:\s*(.+?)\s*$", re.I)
WINDOW = 180      # окно привязки, секунды
STEP = 60
CANDIDATES = 4    # сколько окон на пункт проверяет LLM


def stem(word):
    """Основа по звучанию: «Blender» и «блендер», «Claude» и «Клод» дают один ключ, падежные окончания отрезаны."""
    sk = app.sound_skeleton(word)
    return sk[:4] if len(sk) >= 3 else word.lower().replace("ё", "е")[:5]


def tokens(text):
    return [stem(w) for w in re.findall(r"[A-Za-zА-Яа-яЁё0-9]{3,}", text)]


def ask_zero(llm, user, max_tokens):
    """Вызов Ollama с температурой 0: проверка окна должна давать один и тот же ответ на один и тот же фрагмент."""
    body = {"model": llm, "stream": False, "think": False, "keep_alive": "5m",
            "options": {"num_ctx": 4096, "temperature": 0, "num_predict": max_tokens},
            "messages": [{"role": "system", "content": app.SYSTEM}, {"role": "user", "content": user}]}
    req = urllib.request.Request(f"{app.OLLAMA}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["message"]["content"].strip()


def parse_program(text, llm):
    raw = app.ask_llm(llm, PARSE_PROMPT.format(text=text), 4096, "5m", max_tokens=900)
    items, facts = [], []
    for line in raw.splitlines():
        m = _PUNKT.match(line)
        if m:
            words = [w.strip() for w in re.split(r"[,;]", m.group(2)) if w.strip()]
            items.append({"title": m.group(1), "words": words, "kind": m.group(3)})
        elif _FACT.match(line):
            facts.append(_FACT.match(line).group(1))
    return items, facts, raw


def windows(segs):
    """Окна записи: (начало, набор основ слов). Считаем один раз на запись."""
    end = segs[-1]["end"]
    return [(t, {x for s in segs if t <= s["start"] < t + WINDOW for x in tokens(s["text"])})
            for t in range(0, int(end), STEP)]


def candidates(item, wins, k=CANDIDATES):
    """k лучших окон для пункта, не ближе WINDOW друг к другу: (оценка, начало). Слово, которое есть почти в каждом окне
    (Codex, ChatGPT), почти ничего не весит."""
    keys = [set(tokens(w)) for w in item["words"]]
    keys = [k_ for k_ in keys if k_]
    if not keys:
        return []
    weights = [max(0.0, 1.0 - sum(1 for _, win in wins if key <= win) / len(wins)) for key in keys]
    total = sum(weights) or 1.0
    scored = sorted(((sum(w for key, w in zip(keys, weights) if key <= win) / total, t) for t, win in wins), reverse=True)
    picked = []
    for score, t in scored:
        if score > 0 and all(abs(t - t2) >= WINDOW for _, t2 in picked):
            picked.append((score, t))
        if len(picked) == k:
            break
    return picked


CHECK_PROMPT = """Пункт программы вебинара: «{title}» ({kind}). Ключевые слова: {words}.

Ниже фрагмент записи вебинара (автоматическая расшифровка, слова могут быть искажены). Оцени, насколько ведущий именно в этом фрагменте разбирает этот пункт.
ОЦЕНКА — число от 0 до 10:
0-3: не об этом (реклама, организационные вопросы, другая тема; названия из пункта звучат, но по ним ничего не объясняют; анонс и представление спикера вроде «сегодня расскажу…», «нас ждёт…», «будем разбирать…» — это обещание, а не разбор);
4-6: пункт упомянут вскользь или обсуждается близкая тема;
7-10: пункт разбирается по существу (показ, объяснение, ответ на вопрос из пункта).
ЦИТАТА: одна реплика из фрагмента, дословно, которая лучше всего подтверждает оценку (при оценке 0-3 напиши «-»).

Ответ строго в двух строках:
ОЦЕНКА: ...
ЦИТАТА: ...

Фрагмент:
{fragment}"""
_SCORE = re.compile(r"ОЦЕНКА:\s*(\d+)", re.I)
_QUOTE = re.compile(r"ЦИТАТА:\s*(.+)", re.I)
_NORM = re.compile(r"[\W_]+")
SURE, MENTION = 7, 4      # оценка LLM: «разбирается по существу» / «упомянут»
NO_QUOTE_CAP = MENTION   # цитата, которой нет во фрагменте, не даёт оценку выше


def fragment_text(segs, t):
    return "\n".join(f"[{app.hms(s['start'])}] {s['text'].strip()}" for s in segs if t <= s["start"] < t + WINDOW)


def check_window(item, segs, t, llm):
    """Короткий вызов LLM: (оценка 0-10, цитата). Оценка выше NO_QUOTE_CAP без цитаты, которая есть во фрагменте, не принимается."""
    frag = fragment_text(segs, t)
    prompt = CHECK_PROMPT.format(title=item["title"], kind=item["kind"], words=", ".join(item["words"]), fragment=frag)
    raw = ask_zero(llm, prompt, 200)
    m = _SCORE.search(raw)
    score = min(int(m.group(1)), 10) if m else 0
    q = _QUOTE.search(raw)
    quote = q.group(1).strip().strip("«»\"") if q else ""
    quote = re.sub(r"^\[\d\d:\d\d:\d\d\]\s*", "", quote)
    norm_frag = _NORM.sub(" ", frag.lower())
    parts = [p_.strip() for p_ in re.split(r"\.{3}|…", quote) if len(p_.strip()) >= 8]  # склеенные реплики проверяем по частям
    if score > NO_QUOTE_CAP and not any(_NORM.sub(" ", p_.lower()).strip() in norm_frag for p_ in parts):
        score = NO_QUOTE_CAP
        quote = f"{quote} (цитаты нет в записи)"
    return score, quote


def verify(item, segs, wins, llm):
    """Оценки по окнам-кандидатам: [(оценка, начало, цитата, оценка по словам)] и подтверждение лучшего окна.
    Подтверждение: окно, сдвинутое на полокна в любую сторону, тоже получает оценку не ниже SURE. Настоящее обсуждение
    длится дольше одного окна, а случайная реплика со словами пункта в соседнем окне пропадает."""
    rows = []
    for words_score, t in candidates(item, wins):
        score, quote = check_window(item, segs, t, llm)
        rows.append((score, t, quote, words_score))
    confirmed = False
    if rows:
        best = max(rows, key=lambda r: (r[0], -r[1]))
        if best[0] >= SURE:
            for t2 in (best[1] - WINDOW // 2, best[1] + WINDOW // 2):
                if t2 >= 0 and check_window(item, segs, t2, llm)[0] >= SURE:
                    confirmed = True
                    break
    return rows, confirmed


def summarize_item(rows, confirmed):
    """Строка итога по пункту: подтверждено / звучало в одном окне / упоминается, место не определено / не найдено."""
    if not rows:
        return "не найдено"
    best = max(rows, key=lambda r: (r[0], -r[1]))
    if best[0] >= SURE:
        label = "подтверждено" if confirmed else "звучало в одном окне, не подтверждено соседним"
        return f"{label}, [{app.hms(best[1])}]; «{best[2]}»"
    marks = ", ".join(f"[{app.hms(r[1])}]" for r in sorted(rows, key=lambda r: r[1]) if r[0] >= MENTION)
    if marks:
        return f"упоминается, место не определено (возможно: {marks})"
    return "не найдено"


def load_items(ann, cache):
    """Разбор анонса сохраняется рядом с результатом: пункты одни и те же при перезапусках, их можно поправить руками."""
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        return d["items"], d["facts"], d["raw"]
    items, facts, raw = parse_program(ann, app.DEFAULT_LLM)
    cache.write_text(json.dumps({"items": items, "facts": facts, "raw": raw}, ensure_ascii=False, indent=1), encoding="utf-8")
    return items, facts, raw


def main():
    ann = Path(sys.argv[1]).read_text(encoding="utf-8")
    segs = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    out = Path(sys.argv[3])
    items, facts, raw = load_items(ann, out.with_suffix(".items.json"))
    lines = ["## Разбор анонса (ответ модели)", "```", raw, "```", "", "## Привязка к записи"]
    wins = windows(segs)
    for it in items:
        if it["title"].lower().startswith("общая тема"):  # заголовок, а не проверяемое утверждение: метка по нему случайна
            lines.append(f"- **{it['title']}**: контекст, не проверяется")
            continue
        rows, confirmed = verify(it, segs, wins, app.DEFAULT_LLM)
        lines.append(f"- **{it['title']}** ({it['kind']}): {summarize_item(rows, confirmed)}")
        for score, t, quote, words_score in sorted(rows, key=lambda r: r[1]):
            lines.append(f"    - [{app.hms(t)}] слова {words_score:.0%}, оценка LLM {score}/10")
    lines += ["", "## Факты из анонса"] + [f"- {f}" for f in facts]
    text = "\n".join(lines)
    out.write_text(text, encoding="utf-8")
    sys.stdout.buffer.write((text + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
