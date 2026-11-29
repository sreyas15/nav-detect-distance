"""Before/after accuracy of model variants on a GT csv (image,cls,true_dist_m,x1..y2).
Reports recall@IoU0.5 and distance MAPE for matched boxes, per variant.
Only classes the model can output are scored (COCO model => stop_sign only)."""
import argparse, csv, sys
from collections import defaultdict
sys.path.insert(0, ".")
import cv2
import numpy as np
from navdet.pipeline import NavDetector, load_config

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--gt", default="data/synthetic/ground_truth.csv")
ap.add_argument("--images", default="data/synthetic")
ap.add_argument("--classes", nargs="+", default=["stop_sign"])
a = ap.parse_args()
cfg = load_config()
gt = defaultdict(list)
for r in csv.DictReader(open(a.gt)):
    if r["cls"] in a.classes:
        gt[r["image"]].append(r)


def iou(p, q):
    x1, y1, x2, y2 = max(p[0], q[0]), max(p[1], q[1]), min(p[2], q[2]), min(p[3], q[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((p[2]-p[0])*(p[3]-p[1]) + (q[2]-q[0])*(q[3]-q[1]) - i + 1e-9)


print("| model | recall@0.5 | dist MAPE % |\n|---|---|---|")
for w in a.models:
    det = NavDetector(w, cfg, "cpu")
    hit = tot = 0
    err = []
    for img, objs in gt.items():
        ds = det(cv2.imread(f"{a.images}/{img}"))
        for o in objs:
            tot += 1
            b = [float(o[k]) for k in ("x1", "y1", "x2", "y2")]
            best = max((d for d in ds if d.cls_name == o["cls"]), key=lambda d: iou(d.box, b), default=None)
            if best and iou(best.box, b) >= 0.5:
                hit += 1
                err.append(abs(best.distance_m - float(o["true_dist_m"])) / float(o["true_dist_m"]))
    print(f"| {w.split('/')[-1]} | {hit}/{tot} = {hit/tot:.2f} | {100*np.mean(err) if err else float('nan'):.1f} |")
