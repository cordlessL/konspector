"""Пилот Конспектора, шаг 1: файл -> транскрипт с метками [ЧЧ:ММ:СС] + замеры в runs.csv.

Запуск: python transcribe.py <вход> [--out <папка>] [--max-min N]
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ["HF_HOME"] = r"D:\huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import huggingface_hub.file_download as _fd
# Windows без Developer Mode не даёт создавать симлинки
_fd.are_symlinks_supported = lambda *args, **kwargs: False

HERE = Path(__file__).parent
FFMPEG = "ffmpeg"


def hms(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--max-min", type=float, default=None, help="взять только первые N минут")
    ap.add_argument("--diarize", action="store_true", help="разметить спикеров")
    ap.add_argument("--num-speakers", type=int, default=None)
    ap.add_argument("--names", default="", help='имена: "SPEAKER_00=Анна,SPEAKER_01=Пётр"')
    ap.add_argument("--express", action="store_true",
                    help="быстрый профиль: int8_float16, без выравнивания по словам и без спикеров")
    ap.add_argument("--pause-before-diarize", type=float, default=0,
                    help="секунд простоя видеокарты перед диаризацией (остыть)")
    ap.add_argument("--stats", default=None, help="записать замеры этапов в этот json")
    ap.add_argument("--no-runs", action="store_true", help="не писать строку в runs.csv (пишет приложение)")
    args = ap.parse_args()
    if args.express:
        args.diarize = False
    names = dict(kv.split("=", 1) for kv in args.names.split(",") if "=" in kv)

    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = src.stem
    wav = out / f"{stem}.wav"
    timings = {}

    t = time.time()
    cmd = [FFMPEG, "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000"]
    if args.max_min:
        cmd += ["-t", str(int(args.max_min * 60))]
    subprocess.run(cmd + [str(wav)], check=True, capture_output=True)
    timings["ffmpeg"] = time.time() - t

    import torch
    import whisperx

    audio = whisperx.load_audio(str(wav))
    duration = len(audio) / 16000

    t = time.time()
    compute_type = "int8_float16" if args.express else "float16"
    model = whisperx.load_model("large-v3", "cuda", compute_type=compute_type, language="ru")
    timings["load_asr"] = time.time() - t

    t = time.time()
    result = model.transcribe(audio, batch_size=8, language="ru")
    timings["asr"] = time.time() - t
    del model
    torch.cuda.empty_cache()

    if not args.express:
        t = time.time()
        align_model, meta = whisperx.load_align_model(language_code="ru", device="cuda")
        result = whisperx.align(result["segments"], align_model, meta, audio, "cuda",
                                return_char_alignments=False)
        timings["align"] = time.time() - t
        del align_model
        torch.cuda.empty_cache()

    pause = 0.0
    if args.diarize:
        if args.pause_before_diarize > 0:
            torch.cuda.empty_cache()
            time.sleep(args.pause_before_diarize)
            pause = args.pause_before_diarize
        t = time.time()
        token = Path("D:/huggingface/token").read_text().strip()
        from whisperx.diarize import DiarizationPipeline
        dia = DiarizationPipeline(token=token, device="cuda")
        diar = dia(audio, num_speakers=args.num_speakers)
        result = whisperx.assign_word_speakers(diar, result)
        timings["diarize"] = time.time() - t

    (out / f"{stem}.json").write_text(
        json.dumps(result["segments"], ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    lines = [f"# Транскрипт: {src.name}", "",
             f"Длительность: {hms(duration)}. Сделано: {datetime.now():%Y-%m-%d %H:%M}.", ""]
    for seg in result["segments"]:
        spk = seg.get("speaker")
        who = f" {names.get(spk, spk)}:" if spk else ""
        lines.append(f"[{hms(seg['start'])}]{who} {seg['text'].strip()}")
        lines.append("")
    md = out / f"{stem}.md"
    md.write_text("\n".join(lines), encoding="utf-8")

    total = sum(timings.values())
    if args.stats:
        Path(args.stats).write_text(
            json.dumps({"duration": duration, "timings": timings, "total": total, "pause": pause}),
            encoding="utf-8")
    runs = HERE / "runs.csv"
    new = not runs.exists()
    with open(runs, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        if new:
            w.writerow(["дата", "файл", "длительность_с", "ffmpeg_с", "загрузка_asr_с",
                        "asr_с", "align_с", "диаризация_с", "всего_с", "x_реального_времени"])
        if not args.no_runs:
            w.writerow([datetime.now().isoformat(timespec="seconds"), src.name, round(duration),
                        *(round(timings.get(k, 0), 1) for k in ("ffmpeg", "load_asr", "asr", "align")),
                        round(timings.get("diarize", 0), 1),
                        round(total, 1), round(duration / total, 2)])
    print(f"OK {md}\nsegments={len(result['segments'])} duration={duration:.0f}s "
          f"total={total:.0f}s timings={ {k: round(v, 1) for k, v in timings.items()} }")


if __name__ == "__main__":
    main()
