"""Пилот Конспектора, шаг 3: сравнение LLM из Ollama на сценарии «Переговоры».

Запуск: python compare_llm.py <транскрипт.md> <модель> [<модель> ...]
Результат каждой модели: out/llm_<модель>.md, замеры дописываются в llm_runs.csv.
"""
import csv
import json
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
SYSTEM = "Ты — деловой ассистент. Работаешь только с переданным транскриптом, ничего не выдумываешь."
PROMPT = """Ниже транскрипт записи разговора с метками времени и именами участников.
Сценарий: «Переговоры». Сделай по-русски, в формате markdown, ровно четыре раздела:

## Резюме
5–7 предложений: о чём договорились и в каком настроении шёл разговор.

## Решения
Список принятых решений. К каждому — метка времени [ЧЧ:ММ:СС] из транскрипта.

## Задачи
Таблица: Кто | Что | Срок | Метка времени. Если срок не назван — пиши «не указан». Не придумывай задач, которых не было.

## Письмо клиенту
Нейтральное деловое письмо от лица Марины второму участнику (Александру): благодарность за встречу, итоги, договорённости, следующие шаги. Без лишней эмоциональности, до 150 слов.

Транскрипт:
{transcript}
"""


def ask(model, transcript):
    body = {
        "model": model, "stream": False, "think": False,
        "options": {"num_ctx": 12288, "temperature": 0.2},
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": PROMPT.format(transcript=transcript)}],
    }
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def main():
    src = Path(sys.argv[1])
    transcript = src.read_text(encoding="utf-8")
    out = HERE / "out"
    runs = HERE / "llm_runs.csv"
    for model in sys.argv[2:]:
        t = time.time()
        r = ask(model, transcript)
        dt = time.time() - t
        text = r["message"]["content"]
        (out / f"llm_{model.replace(':', '_')}.md").write_text(
            f"<!-- модель {model}, {dt:.0f} с -->\n\n{text}\n", encoding="utf-8")
        new = not runs.exists()
        with open(runs, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            if new:
                w.writerow(["дата", "модель", "файл", "вход_токенов", "выход_токенов", "всего_с"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), model, src.name,
                        r.get("prompt_eval_count"), r.get("eval_count"), round(dt, 1)])
        print(model, f"{dt:.0f}s", r.get("prompt_eval_count"), r.get("eval_count"), flush=True)


main()
