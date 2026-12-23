"""Сверка файлов: какие записи в папке обработаны и как.

Сканирует папку с записями (рекурсивно), сопоставляет каждую с прогонами в out\\
(по имени и размеру файла из источника.json), пишет out\\сверка.md и сверка.csv.
Файлы записей не изменяются, GPU и LLM не затрагиваются.

Запуск:  .venv\\Scripts\\python.exe sverka.py "J:\\папка с записями"
В UI:    блок «Сверка файлов» внизу левой колонки.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

VIDEO_EXTS = {".mp4", ".wmv", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".mpg", ".mpeg", ".ts", ".flv"}
AUDIO_EXTS = {".m4a", ".mp3", ".wav", ".aac", ".flac", ".opus", ".ogg"}
EXTENSIONS = VIDEO_EXTS | AUDIO_EXTS

HEADERS = ["Файл", "Длит.", "Размер", "Создан", "Статус", "Дата прогона", "Режим", "Сценарий",
           "Анонс", "Программа", "Папка прогона", "Примечание"]

# «▶ <имя>: режим «Обычный», сценарий «Пересказ вебинара»» — первая строка прогона в Журнал.txt
_SCENARIO_RE = re.compile(r"режим «([^»]+)», сценарий «([^»]+)»")
# старые прогоны без Журнал.txt: угадывание сценария по разделам итога
_SCENARIO_MARKS = (
    ("Главное за 2 минуты", "Пересказ вебинара"),
    ("## Инструкции", "Инструкция"),
    ("Письмо клиенту", "Переговоры"),
)


def hms(sec) -> str:
    sec = int(round(sec or 0))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def size_str(n) -> str:
    for unit, k in (("ТБ", 1024 ** 4), ("ГБ", 1024 ** 3), ("МБ", 1024 ** 2)):
        if n >= k:
            return f"{n / k:.1f} {unit}"
    return f"{n / 1024:.0f} КБ"


def has_sidecar(video: Path) -> bool:
    """Анонс — <имя записи>.txt рядом (существование, без чтения)."""
    return video.with_name(video.stem + ".txt").exists()


def created_str(f: Path) -> str:
    """Дата записи файла (st_mtime): у скачанных — дата скачивания,
    у скопированных сохраняет исходную дату (ctime на новом диске = дата копирования)."""
    try:
        return datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    except OSError:
        return ""


def run_info(d: Path):
    """Что сделано в папке прогона: параметры распознавания + что готово.
    Нет stats.json — не папка прогона (кэш-кэш _анонсы и т.п.): None.
    Нет источника.json (кэш-копии, старые llm_rerun) — имя берём по json транскрипта,
    размер остаётся неизвестным, сопоставление потом идёт по имени записи."""
    if not (d / "stats.json").exists():
        return None
    try:
        mark = json.loads((d / "источник.json").read_text(encoding="utf-8"))
        stem = Path(mark.get("имя", "")).stem
        size = mark.get("размер", 0)
    except (OSError, ValueError):
        mark, stem, size = None, "", None
    if mark is None:
        js = [f for f in d.glob("*.json")
              if f.name not in ("stats.json", "источник.json") and not f.name.startswith("программа")]
        if not js:
            return None
        stem = js[0].stem
    try:
        stats = json.loads((d / "stats.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stats = {}
    scenario = ""
    try:
        for line in (d / "Журнал.txt").read_text(encoding="utf-8", errors="replace").splitlines():
            m = _SCENARIO_RE.search(line)
            if m:
                scenario = m.group(2)
                break
    except OSError:
        pass
    itog = d / "итог.md"
    program = (d / "программа.marks.json").exists()
    if itog.exists():
        try:
            head = itog.read_text(encoding="utf-8", errors="replace")[:20000]
        except OSError:
            head = ""
        if not scenario:
            scenario = next((name for needle, name in _SCENARIO_MARKS if needle in head), "")
        program = program or "Программа вебинара" in head
    return {"имя": mark.get("имя", "") if mark else "", "размер": size, "стем": stem,
            "режим": mark.get("режим", "") if mark else "", "диар": bool(mark.get("диаризация")) if mark else False,
            "спикеров": mark.get("спикеров", 0) if mark else 0, "сценарий": scenario,
            "длит": stats.get("duration", 0), "итог": itog.exists(),
            "кратко": (d / "итог_кратко.md").exists(),
            "транскрипт": (d / f"{stem}.json").exists(),
            "программа": program, "папка": d.name, "время": _result_time(d, itog)}


def _result_time(d: Path, itog: Path) -> float:
    """Когда готов результат: по mtime итога (кратко/raw), иначе по папке."""
    cand = [p.stat().st_mtime for p in (itog, d / "итог_кратко.md", d / "итог.raw.md") if p.exists()]
    return max(cand) if cand else d.stat().st_mtime


def mode_str(r: dict) -> str:
    s = r["режим"]
    if r["диар"]:
        s += f", спикеров: {r['спикеров']}" if r["спикеров"] else ", спикеры"
    return s


def status_str(r: dict) -> str:
    if r["итог"]:
        return "итог"
    if r["транскрипт"]:
        return "транскрипт"
    return "неполный"


def build_index(out_dir=OUT):
    """Индекс прогонов: с меткой — [(имя, размер)] -> прогоны; без метки — по имени записи (stem).
    Отдельно размер -> прогоны (для «переименован?»)."""
    runs = [i for d in sorted(Path(out_dir).glob("*/")) if (i := run_info(d))]
    by_key, by_stem, by_size = {}, {}, {}
    for r in runs:
        if r["размер"] is not None:
            by_key.setdefault((r["имя"], r["размер"]), []).append(r)
            by_size.setdefault(r["размер"], []).append(r)
        else:
            by_stem.setdefault(r["стем"], []).append(r)
    return runs, by_key, by_stem, by_size


def _md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(x) or "—" for x in r) + " |" for r in rows]
    return out


def sverka(folder, out_dir=OUT):
    """Сверка папки записей с прогонами. Возвращает (строки таблицы, строка-сводка),
    пишет сверка.md и сверка.csv (utf-8-sig, разделитель «;») в out_dir."""
    root = Path(folder)
    runs, by_key, by_stem, by_size = build_index(out_dir)
    rows, matched_keys, matched_stems = [], set(), set()
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS
             and Path(out_dir) not in p.parents]
    for f in sorted(files, key=lambda p: str(p).lower()):
        name, size = f.name, f.stat().st_size
        matched_keys.add((name, size))
        matched_stems.add(f.stem)
        rel = str(f.relative_to(root))
        anon = "да" if has_sidecar(f) else "—"
        created = created_str(f)
        note = ""
        # точные совпадения по (имя, размер) + безметочные папки того же имени записи
        fresh = lambda r: r["время"]
        group = sorted(by_key.get((name, size), []) + by_stem.get(f.stem, []),
                       key=fresh, reverse=True)
        if not group:  # не обрабатывался; не совпало имя — вдруг переименован (ищем по размеру)
            same = [r for r in by_size.get(size, []) if r["имя"] != name]
            if same:
                note = f"совпал размер с «{same[0]['имя']}» ({same[0]['папка']}) — файл переименован?"
            rows.append([rel, "", size_str(size), created, "не обработан", "", "", "", anon, "", "", note])
            continue
        if group[0]["размер"] is None:  # лучший прогон без метки: размер не сверён
            note = "папка прогона без источника.json — совпал по имени, размер не сверён"
        if len(group) > 1:
            note = (note + "; " if note else "") + f"прогонов ещё: {len(group) - 1}"
        best = group[0]  # свежий прогон; остальные — в примечание
        rows.append([rel, hms(best["длит"]), size_str(size), created, status_str(best),
                     datetime.fromtimestamp(best["время"]).strftime("%Y-%m-%d %H:%M"),
                     mode_str(best), best["сценарий"] or "—", anon,
                     "да" if best["программа"] else "—", best["папка"], note])
    orphans = [r for r in runs
               if (r["размер"] is not None and (r["имя"], r["размер"]) not in matched_keys)
               or (r["размер"] is None and r["стем"] not in matched_stems)]
    n_itog = sum(1 for r in rows if r[4] == "итог")
    n_tr = sum(1 for r in rows if r[4] == "транскрипт")
    summary = (f"Записей в папке: {len(rows)} — итог: {n_itog}, транскрипт без итога: {n_tr}, "
               f"не обработано: {len(rows) - n_itog - n_tr}; в out\\ с прогонами, файла в папке нет: {len(orphans)}. "
               f"Отчёт: out\\сверка.md, сверка.csv")

    md = [f"# Сверка файлов — {root}", "",
          f"Сформировано {datetime.now():%Y-%m-%d %H:%M}. " + summary.replace("Отчёт", "Отчёт"), ""]
    md += _md_table(HEADERS, rows)
    if orphans:  # распознавалось, но файла с таким именем и размером в папке нет (другой диск, удалён, переименован)
        md += ["", "## Прогоны, чьих файлов нет в этой папке", ""]
        md += _md_table(["Файл", "Размер", "Статус", "Прогон", "Папка"],
                        [[r["имя"] if r["размер"] is not None else f'{r["стем"]} (без источника.json)',
                          size_str(r["размер"]) if r["размер"] is not None else "—", status_str(r),
                          datetime.fromtimestamp(r["время"]).strftime("%Y-%m-%d %H:%M"), r["папка"]]
                         for r in sorted(orphans, key=lambda r: r["время"], reverse=True)])
    (Path(out_dir) / "сверка.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(Path(out_dir) / "сверка.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(HEADERS)
        w.writerows(rows)
    return rows, summary


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Укажите папку с записями: python sverka.py \"J:\\папка\"")
        sys.exit(2)
    folder = Path(sys.argv[1].strip().strip('"'))
    if not folder.is_dir():
        print(f"Папка не найдена: {folder}")
        sys.exit(2)
    _, summary = sverka(folder)
    print(summary)
