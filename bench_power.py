"""Замер нагрузки на видеокарту: одна и та же обработка + выборка nvidia-smi раз в секунду.

Запуск: python bench_power.py <метка> ; результат дописывается в bench_power.csv
"""
import csv
import glob
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
SRC = (r"E:\Учебные курсы пройденные\Нейросети\Промпт-инжиниринг3.0"
       r"\Марина Богачёва Рук клиентского отдела.Video_2025-12-19_175851.wmv")
import argparse
ap = argparse.ArgumentParser()
ap.add_argument("label", nargs="?", default="без метки")
ap.add_argument("--pause", type=float, default=0, help="пауза перед диаризацией, с")
ap.add_argument("--cooldown", type=int, default=0, help="после прогона мерить остывание N секунд")
A = ap.parse_args()
label = A.label

samples, stop = [], threading.Event()


def sampler():
    q = "power.draw,temperature.gpu,clocks.gr,utilization.gpu,power.limit"
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip().split(", ")
        try:
            samples.append([float(x) for x in out[:4]] + [out[4]])
        except ValueError:
            pass
        stop.wait(1.0)


env = dict(os.environ, PYTHONIOENCODING="utf-8")
if not shutil.which("ffmpeg"):
    ff = glob.glob(str(Path.home() / "AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg*/*/bin"))[0]
    env["PATH"] = ff + os.pathsep + env["PATH"]
out = HERE / "out" / "bench"
th = threading.Thread(target=sampler, daemon=True)
th.start()
t = time.time()
r = subprocess.run([sys.executable, "-I", str(HERE / "transcribe.py"), SRC, "--out", str(out), "--no-runs",
                    "--max-min", "10", "--diarize", "--num-speakers", "2",
                    "--stats", str(out / "stats.json"), "--pause-before-diarize", str(A.pause)],
                   env=env, capture_output=True, text=True)
dt = time.time() - t
t_end = len(samples)  # индекс выборки в момент конца процесса
if A.cooldown:
    time.sleep(A.cooldown)
stop.set()
th.join()
if r.returncode:
    sys.exit(r.stderr[-800:])
import json
st = json.loads((out / "stats.json").read_text(encoding="utf-8"))
tm = st["timings"]
# границы этапов отсчитываем от конца процесса назад: [align][pause][diarize]
d_end = t_end
d_start = d_end - round(tm.get("diarize", 0))
p_start = d_start - round(st.get("pause", 0))
a_start = p_start - round(tm.get("align", 0))
def seg(a, b, name):
    part = samples[max(a, 0):max(b, 0)]
    if part:
        print(f"  {name}: темп ср {sum(x[1] for x in part)/len(part):.1f} макс {max(x[1] for x in part):.0f} °C, "
              f"мощность ср {sum(x[0] for x in part)/len(part):.0f} Вт, {len(part)} с")
seg(0, a_start, "до выравнивания (ASR)")
seg(a_start, p_start, "выравнивание")
seg(p_start, d_start, "пауза")
seg(d_start, d_end, "диаризация")
if A.cooldown:
    print("  остывание после прогона, °C по секундам:", [int(x[1]) for x in samples[t_end:][::5]])
busy = [s for s in samples[:t_end] if s[3] > 50]  # только моменты под нагрузкой
avg = lambda i: sum(s[i] for s in busy) / max(len(busy), 1)
row = [datetime.now().isoformat(timespec="seconds"), label, samples[-1][4] if samples else "", round(dt, 1),
       round(avg(0), 1), max(s[0] for s in samples), round(avg(1), 1), max(s[1] for s in samples),
       round(avg(2)), round(avg(3))]
new = not (HERE / "bench_power.csv").exists()
with open(HERE / "bench_power.csv", "a", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f, delimiter=";")
    if new:
        w.writerow(["дата", "метка", "лимит_Вт", "время_с", "ср_мощность_Вт", "макс_мощность_Вт",
                    "ср_темп_C", "макс_темп_C", "ср_частота_МГц", "ср_загрузка_%"])
    w.writerow(row)
print(label, "время", row[3], "с | мощность ср/макс", row[4], row[5], "Вт | темп ср/макс", row[6], row[7],
      "°C | частота", row[8], "МГц | загрузка", row[9], "%")
