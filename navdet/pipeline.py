"""Detector wrapper + annotation. Backend-agnostic: .pt, .onnx, TensorRT all work via ultralytics."""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import yaml

from .distance import CameraModel, estimate_distance


def load_config(path: str = "configs/nav.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


@dataclass
class Detection:
    cls_name: str
    conf: float
    box: tuple          # x1,y1,x2,y2 (px)
    distance_m: float


class NavDetector:
    def __init__(self, weights: str, cfg: dict, device: str = "cpu", imgsz: int = 640,
                 conf: float = 0.25):
        from ultralytics import YOLO
        self.model = YOLO(weights, task="detect")
        self.cfg, self.device, self.imgsz, self.conf = cfg, device, imgsz, conf
        self.heights = cfg["real_heights_m"]
        self.aliases = cfg.get("class_aliases", {})   # e.g. COCO 'stop sign' -> 'stop_sign'
        self.keep = set(self.heights)
        self._cam = None

    def camera_for(self, w: int, h: int) -> CameraModel:
        c = self.cfg["camera"]
        if self._cam is None or (self._cam.cx * 2, self._cam.cy * 2) != (w, h):
            kw = dict(height_m=c.get("height_m", 1.2), pitch_rad=c.get("pitch_deg", 0.0) * 3.14159265 / 180)
            if "focal_mm" in c:
                self._cam = CameraModel.from_sensor(w, h, c["focal_mm"], c["pixel_size_um"], **kw)
            else:
                self._cam = CameraModel.from_fov(w, h, c.get("hfov_deg", 90.0), **kw)
        return self._cam

    def __call__(self, frame_bgr, method: str | None = None):
        method = method or self.cfg.get("distance_method", "height")
        h, w = frame_bgr.shape[:2]
        cam = self.camera_for(w, h)
        res = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.conf,
                                 device=self.device, verbose=False)[0]
        out = []
        for b in res.boxes:
            raw = res.names[int(b.cls)]
            name = self.aliases.get(raw, raw)
            if name not in self.keep:
                continue
            box = b.xyxy[0].tolist()
            out.append(Detection(name, float(b.conf), tuple(box),
                                 estimate_distance(box, name, self.heights, cam, method)))
        return out


COLORS = {"cone": (0, 140, 255), "barrier": (0, 215, 255), "stop_sign": (0, 0, 230)}


def pretty(name: str) -> str:
    return {"cone": "Cone", "barrier": "Barrier", "stop_sign": "Stop Sign"}.get(name, name)


def annotate(frame, dets):
    """Draw boxes labelled like 'Cone, 1.5m' / 'Stop Sign, 3.2m'."""
    for d in dets:
        x1, y1, x2, y2 = map(int, d.box)
        col = COLORS.get(d.cls_name, (0, 255, 0))
        label = f"{pretty(d.cls_name)}, {d.distance_m:.1f}m" if d.distance_m == d.distance_m else pretty(d.cls_name)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), col, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame


def timed(fn, *a, n=1):
    t = time.perf_counter()
    for _ in range(n):
        r = fn(*a)
    return r, (time.perf_counter() - t) / n
