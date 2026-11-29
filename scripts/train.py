"""Transfer learning: fine-tune COCO-pretrained YOLO on cone/barrier/stop_sign."""
import argparse
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/navdet/data.yaml")
ap.add_argument("--weights", default="yolov8n.pt", help="any pretrained detector (yolov8n/s, yolo11n ...)")
ap.add_argument("--epochs", type=int, default=50)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--freeze", type=int, default=10, help="freeze first N layers (backbone) for fast transfer")
ap.add_argument("--device", default="0")
ap.add_argument("--name", default="navdet_v8n")
a = ap.parse_args()

m = YOLO(a.weights)
m.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, freeze=a.freeze,
        device=a.device, project="runs", name=a.name, patience=15, cos_lr=True)
print(m.val())
