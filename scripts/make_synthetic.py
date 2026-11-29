"""Synthetic road scenes with objects rendered at KNOWN distances via the pinhole model.

Used to sanity-check the distance maths and to provide calibration/benchmark images
when no real data is at hand. Writes images + ground_truth.csv.
NOTE: this validates the geometry code only; it is not a substitute for real data.
"""
import csv, math, random, sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, ".")
from navdet.distance import CameraModel

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic")
out.mkdir(parents=True, exist_ok=True)
cfg = yaml.safe_load(open("configs/nav.yaml"))
H_REAL = cfg["real_heights_m"]
W, H = 1280, 720
cam = CameraModel.from_fov(W, H, cfg["camera"]["hfov_deg"], height_m=cfg["camera"]["height_m"])
random.seed(0)
rows = []
for i in range(40):
    img = np.full((H, W, 3), (200, 180, 150), np.uint8)               # sky
    cv2.rectangle(img, (0, int(cam.cy)), (W, H), (70, 70, 70), -1)    # road
    for _ in range(3000):                                              # texture
        x, y = random.randrange(W), random.randrange(int(cam.cy), H)
        img[y, x] = (random.randrange(40, 120),) * 3
    for _ in range(random.randint(1, 3)):
        cls = random.choice(["cone", "stop_sign"])
        Z, X = random.uniform(3, 15), random.uniform(-3, 3)
        h = cam.fy * H_REAL[cls] / Z
        u = cam.fx * X / Z + cam.cx
        if cls == "cone":
            v_bot = cam.cy + cam.fy * cam.height_m / Z
            w = h * 0.55
            pts = np.array([[u - w / 2, v_bot], [u + w / 2, v_bot],
                            [u + w * .12, v_bot - h], [u - w * .12, v_bot - h]], np.int32)
            cv2.fillPoly(img, [pts], (0, 100, 255))
            yb = int(v_bot - h * .45)
            cv2.line(img, (int(u - w * .3), yb), (int(u + w * .3), yb), (255, 255, 255), max(1, int(h / 12)))
            box = (u - w / 2, v_bot - h, u + w / 2, v_bot)
        else:
            cy_ = cam.cy + cam.fy * (cam.height_m - 2.0) / Z          # sign centre ~2 m up
            r = h / 2
            ang = np.deg2rad(22.5 + 45 * np.arange(8))
            k = r / math.cos(math.radians(22.5))
            pts = np.stack([u + k * np.cos(ang), cy_ + k * np.sin(ang)], 1).astype(np.int32)
            cv2.fillPoly(img, [pts], (30, 30, 200))
            cv2.polylines(img, [pts], True, (255, 255, 255), max(1, int(h / 20)))
            cv2.putText(img, "STOP", (int(u - r * .7), int(cy_ + r * .18)),
                        cv2.FONT_HERSHEY_SIMPLEX, max(.3, h / 90), (255, 255, 255), max(1, int(h / 25)))
            box = (u - r, cy_ - r, u + r, cy_ + r)
        rows.append([f"s{i:03d}.jpg", cls, round(Z, 2), *[round(b, 1) for b in box]])
    cv2.imwrite(str(out / f"s{i:03d}.jpg"), img)
with open(out / "ground_truth.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image", "cls", "true_dist_m", "x1", "y1", "x2", "y2"])
    w.writerows(rows)
print(len(rows), "objects in 40 images ->", out)
