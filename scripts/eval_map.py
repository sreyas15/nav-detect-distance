"""mAP50 / mAP50-95 of model variants on the validation split (ultralytics val)."""
import argparse
from ultralytics import YOLO
ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--data", default="data/navdet/data.yaml")
ap.add_argument("--imgsz", type=int, default=416)
a = ap.parse_args()
print("| model | mAP50 | mAP50-95 | cone AP50 | barrier AP50 | stop_sign AP50 |\n|---|---|---|---|---|---|")
for w in a.models:
    r = YOLO(w, task="detect").val(data=a.data, imgsz=a.imgsz, device="cpu", verbose=False, plots=False, batch=1 if w.endswith(".onnx") else 16)
    ap50 = r.box.ap50
    print(f"| {w.split('/')[-1]} | {r.box.map50:.3f} | {r.box.map:.3f} | {ap50[0]:.3f} | {ap50[1]:.3f} | {ap50[2]:.3f} |")
