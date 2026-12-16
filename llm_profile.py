"""Прогон только LLM-части конвейера на готовом json (без распознавания): где уходит время.

Запуск: python llm_profile.py <json> [--scenario Переговоры] [--model qwen3.5:9b] [--out файл.md]
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import app

ap = argparse.ArgumentParser()
ap.add_argument("json_path")
ap.add_argument("--scenario", default="Переговоры")
ap.add_argument("--model", default=app.DEFAULT_LLM)
ap.add_argument("--own-side", default="Марины Богачёвой")
ap.add_argument("--out", default="")
A = ap.parse_args()

log = lambda m: print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)
segs = app.relabel(json.loads(Path(A.json_path).read_text(encoding="utf-8")), ["Марина", "Александр"])
t0 = time.time()
notes = []
chunks = app.split_chunks(segs)
log(f"сегментов {len(segs)}, кусков {len(chunks)}")
for i, ch in enumerate(chunks, 1):
    text = "\n".join(app.transcript_lines(ch))
    prompt = (app.read_part("_общее") + "\n\n" + app.read_part("_части").replace("{тип}", A.scenario)
              + "\n\nФрагмент:\n" + text)
    log(f"часть {i}/{len(chunks)}: {len(prompt)} симв.")
    notes.append(f"### Часть {i} ({app.hms(ch[0]['start'])}–{app.hms(ch[-1]['start'])})\n"
                 + app.ask_llm(A.model, prompt, app.ctx_for(prompt), "2m", log))
body = "\n\n".join(notes)
t1 = time.time()
prompt = app.build_final_prompt(A.scenario, A.own_side, "", body, True)
log(f"итоговый проход: заметки {len(body)} симв., запрос {len(prompt)} симв.")
result = app.ask_llm(A.model, prompt, app.ctx_for(prompt), "2m", log)
t2 = time.time()
log(f"куски {t1 - t0:.0f} с, итог {t2 - t1:.0f} с, всего {t2 - t0:.0f} с")
print(subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout)
if A.out:
    Path(A.out).write_text(result, encoding="utf-8")
