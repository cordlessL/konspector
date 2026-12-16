"""Пересборка md из сохранённого json с именами спикеров (без повторной транскрибации).

Запуск: python render_md.py <json> --names "SPEAKER_00=Марина,SPEAKER_01=Александр" [--fix "00:00:30=Марина"]
--fix меняет спикера у одного сегмента по метке времени (поправка ошибки диаризации).
"""
import argparse
import json
from pathlib import Path


def hms(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


ap = argparse.ArgumentParser()
ap.add_argument("json_path")
ap.add_argument("--names", default="")
ap.add_argument("--fix", default="")
a = ap.parse_args()
names = dict(kv.split("=", 1) for kv in a.names.split(",") if "=" in kv)
fixes = dict(kv.split("=", 1) for kv in a.fix.split(",") if "=" in kv)
p = Path(a.json_path)
segs = json.loads(p.read_text(encoding="utf-8"))
lines = [f"# Транскрипт: {p.stem}", ""]
for s in segs:
    t = hms(s["start"])
    who = fixes.get(t) or names.get(s.get("speaker"), s.get("speaker"))
    lines += [f"[{t}] {who}: {s['text'].strip()}", ""]
p.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
print("OK", p.with_suffix(".md"))
