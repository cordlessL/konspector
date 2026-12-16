"""Повтор LLM-части на готовом json (без распознавания): те же функции, что в приложении.

Запуск: python llm_rerun.py <json> [--scenario Вебинар] [--model qwen3.5:9b] [--context "..."] [--out итог.md]
"""
import argparse
import json
import time
from pathlib import Path

import app

ap = argparse.ArgumentParser()
ap.add_argument("json_path")
ap.add_argument("--scenario", default="Вебинар")
ap.add_argument("--model", default=app.DEFAULT_LLM)
ap.add_argument("--own-side", default="")
ap.add_argument("--context", default="")
ap.add_argument("--out", default="")
A = ap.parse_args()

log = lambda m: print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)
segs = app.relabel(json.loads(Path(A.json_path).read_text(encoding="utf-8")), [])
full = "\n".join(app.transcript_lines(segs))
opts = {"model": A.model, "scenario": A.scenario, "own_side": A.own_side, "context": A.context}
t = time.time()
gen = app.summarize(segs, full, True, opts, log)
while True:
    try:
        next(gen)
    except StopIteration as stop:
        result, passes = stop.value
        break
log(f"готово: {passes} проходов, {time.time() - t:.0f} с, ответ {len(result)} симв.")
if A.out:
    Path(A.out).write_text(result, encoding="utf-8")
    Path(A.out).with_suffix(".raw.md").write_text(app.LAST_RAW, encoding="utf-8")  # ответ модели до постобработки
    if app.LAST_CHUNKS:  # «Инструкция»: ответы по кускам, чтобы править разбор без повторного прогона LLM
        Path(A.out).with_suffix(".chunks.json").write_text(json.dumps(app.LAST_CHUNKS, ensure_ascii=False, indent=1), encoding="utf-8")
    brief = app.brief_version(result)  # как итог_кратко.md в приложении
    if brief:
        Path(A.out).with_suffix(".кратко.md").write_text(brief + "\n", encoding="utf-8")
