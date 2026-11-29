"""FPS (+ optional mAP) benchmark across model variants on CPU and GPU.

python scripts/benchmark.py --models yolov8n.pt yolov8n.onnx yolov8n_int8.onnx --images data/calib
"""
import argparse, csv, time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--images", required=True)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--threads", type=int, default=0, help="CPU threads (0=default)")
ap.add_argument("--csv", default="results/benchmark.csv")
a = ap.parse_args()

if a.threads:
    torch.set_num_threads(a.threads)
files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"})
imgs = [cv2.imread(str(f)) for f in files[: a.n]]
imgs = (imgs * (a.n // len(imgs) + 1))[: a.n]
devices = ["cpu"] + (["0"] if torch.cuda.is_available() else [])
rows = []
for w in a.models:
    for dev in devices:
        if w.endswith(".onnx") and dev != "cpu":
            continue  # ORT-CPU build; use TensorRT/onnxruntime-gpu on Jetson
        m = YOLO(w, task="detect")
        for im in imgs[:5]:
            m.predict(im, imgsz=a.imgsz, device=dev, verbose=False)   # warm-up
        lat = []
        for im in imgs:
            t = time.perf_counter()
            m.predict(im, imgsz=a.imgsz, device=dev, verbose=False)
            lat.append((time.perf_counter() - t) * 1000)
        lat = np.array(lat)
        size = Path(w).stat().st_size / 1e6
        rows.append(dict(model=Path(w).name, device="cpu" if dev == "cpu" else "gpu", size_mb=round(size, 1),
                         mean_ms=round(lat.mean(), 1), p95_ms=round(np.percentile(lat, 95), 1),
                         fps=round(1000 / lat.mean(), 1)))
        print(rows[-1])
Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
with open(a.csv, "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=rows[0].keys()); wr.writeheader(); wr.writerows(rows)
print("| model | device | size MB | mean ms | p95 ms | FPS |\n|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['model']} | {r['device']} | {r['size_mb']} | {r['mean_ms']} | {r['p95_ms']} | {r['fps']} |")
