"""Run detection + distance on an image / folder / video and save annotated output."""
import argparse, sys
sys.path.insert(0, ".")
from pathlib import Path

import cv2

from navdet.bev import draw_bev
from navdet.pipeline import NavDetector, annotate, load_config

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True, help="image, folder, or video")
ap.add_argument("--weights", default="yolov8n.pt")
ap.add_argument("--config", default="configs/nav.yaml")
ap.add_argument("--device", default="cpu")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--method", default=None, choices=[None, "height", "ground", "fused"])
ap.add_argument("--bev", action="store_true", help="also save bird's-eye-view")
ap.add_argument("--out", default="results/annotated")
a = ap.parse_args()

cfg = load_config(a.config)
det = NavDetector(a.weights, cfg, a.device, conf=a.conf)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
src = Path(a.source)

if src.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(3)), int(cap.get(4))
    vw = cv2.VideoWriter(str(out / (src.stem + "_out.mp4")), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        vw.write(annotate(fr, det(fr, a.method)))
    vw.release()
else:
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for p in files:
        fr = cv2.imread(str(p))
        dets = det(fr, a.method)
        for d in dets:
            print(f"{p.name}: {d.cls_name:10s} conf={d.conf:.2f} dist={d.distance_m:.2f} m")
        if a.bev:
            cv2.imwrite(str(out / (p.stem + "_bev.jpg")), draw_bev(fr, dets, det.camera_for(fr.shape[1], fr.shape[0])))
        cv2.imwrite(str(out / p.name), annotate(fr, dets))
print("saved to", out)
