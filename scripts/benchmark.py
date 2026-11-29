"""FPS benchmark across model variants on CPU and (if available) GPU FP32 / FP16.

python scripts/benchmark.py --models weights/navdet_v8n.pt results/models/navdet_v8n_int8.onnx \
    --images bench_images --imgsz 416

Latency is end-to-end per image (pre-process + inference + NMS), batch size 1,
after 30 warm-up images (cuDNN/CUDA init), median reported; GPU timings are synchronised.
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
gpu = torch.cuda.is_available()
if gpu:
    print("GPU:", torch.cuda.get_device_name(0))
# (device, half, label)
configs = [("cpu", False, "cpu")] + ([("0", False, "gpu-fp32"), ("0", True, "gpu-fp16")] if gpu else [])
rows = []
for w in a.models:
    for dev, half, label in configs:
        if w.endswith(".onnx") and dev != "cpu":
            continue  # ONNX Runtime CPU build; use TensorRT / onnxruntime-gpu for GPU INT8
        m = YOLO(w, task="detect")
        for im in (imgs * 4)[:30]:
            m.predict(im, imgsz=a.imgsz, device=dev, half=half, verbose=False)   # warm-up
        lat, inf = [], []
        for im in imgs:
            if dev != "cpu":
                torch.cuda.synchronize()
            t = time.perf_counter()
            r = m.predict(im, imgsz=a.imgsz, device=dev, half=half, verbose=False)
            if dev != "cpu":
                torch.cuda.synchronize()
            lat.append((time.perf_counter() - t) * 1000)
            inf.append(r[0].speed["inference"])   # model forward only (ms)
        lat = np.array(lat)
        rows.append(dict(model=Path(w).name, device=label, size_mb=round(Path(w).stat().st_size / 1e6, 1),
                         mean_ms=round(float(lat.mean()), 1), median_ms=round(float(np.median(lat)), 1),
                         p95_ms=round(float(np.percentile(lat, 95)), 1),
                         infer_ms=round(float(np.median(inf)), 1),
                         fps=round(1000 / float(np.median(lat)), 1)))
        print(rows[-1])
Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
with open(a.csv, "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=rows[0].keys()); wr.writeheader(); wr.writerows(rows)
print("| model | device | size MB | e2e median ms | p95 ms | e2e FPS | model-only ms |\n|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['model']} | {r['device']} | {r['size_mb']} | {r['median_ms']} | {r['p95_ms']} | {r['fps']} | {r['infer_ms']} |")
