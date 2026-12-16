"""Пересобирает разделы «Инструкции» и «Кратко упомянуто» из сохранённых ответов по кускам (без LLM).

Запуск: python instr_offline.py out\instr_3h_v3.chunks.json [транскрипт.json]
"""
import json
import sys
from pathlib import Path

import app

chunks = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
segs = app.relabel(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), []) if len(sys.argv) > 2 else []
cards, mentions, titles = app.instruction_cards(chunks, segs)
print(f"инструкций: {len(cards)}, кратко упомянуто: {len(mentions)}")
print("\n\n".join(cards))
print("\n## Кратко упомянуто\n" + "\n".join(mentions))
