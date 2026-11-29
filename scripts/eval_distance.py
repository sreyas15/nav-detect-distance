"""Distance error vs ground truth (CSV with image,cls,true_dist_m,x1,y1,x2,y2).
Reports mean abs / relative error per method. Works on the synthetic set or any
real set where you measured distances with a tape / LiDAR."""
import argparse, csv, sys
sys.path.insert(0, ".")
import numpy as np
import yaml
from navdet.distance import CameraModel, estimate_distance

ap = argparse.ArgumentParser()
ap.add_argument("--gt", default="data/synthetic/ground_truth.csv")
ap.add_argument("--config", default="configs/nav.yaml")
ap.add_argument("--size", nargs=2, type=int, default=[1280, 720])
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
c = cfg["camera"]
cam = CameraModel.from_fov(*a.size, c["hfov_deg"], height_m=c["height_m"])
rows = list(csv.DictReader(open(a.gt)))
print(f"{'method':8s} {'n':>3s} {'MAE(m)':>7s} {'MAPE(%)':>8s}")
for m in ("height", "ground", "fused"):
    e, r = [], []
    for x in rows:
        b = [float(x[k]) for k in ("x1", "y1", "x2", "y2")]
        z = float(x["true_dist_m"])
        d = estimate_distance(b, x["cls"], cfg["real_heights_m"], cam, m)
        if d == d:
            e.append(abs(d - z)); r.append(abs(d - z) / z)
    print(f"{m:8s} {len(e):3d} {np.mean(e):7.3f} {100*np.mean(r):8.2f}")
