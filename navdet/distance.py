"""Geometry-based monocular distance estimation.

Two estimators, both pure pinhole-camera geometry (no learned depth):

1. Known-height (similar triangles):   Z = f_px * H_real / h_pixels
   Works for any object whose real-world height is known. Independent of
   camera mounting height, so it is the default.

2. Ground-plane (flat-road assumption): for an object resting on the ground,
   the image row of its bottom edge fixes the viewing ray's depression angle:
       Z = h_cam / tan(pitch + atan((v_bottom - c_y) / f_y))
   Useful for cones/barriers, and as a cross-check for (1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraModel:
    """Pinhole intrinsics in pixels. Use `from_fov` when no calibration exists."""

    fx: float
    fy: float
    cx: float
    cy: float
    height_m: float = 1.2   # camera mounting height above ground
    pitch_rad: float = 0.0  # +ve = camera tilted down

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float = 90.0, **kw):
        """Focal length from horizontal field of view: f = (W/2) / tan(HFOV/2)."""
        f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return cls(fx=f, fy=f, cx=width / 2.0, cy=height / 2.0, **kw)

    @classmethod
    def from_sensor(cls, width: int, height: int, focal_mm: float,
                    pixel_size_um: float, **kw):
        """f_px = focal_mm / pixel_pitch_mm (datasheet values)."""
        f = focal_mm / (pixel_size_um / 1000.0)
        return cls(fx=f, fy=f, cx=width / 2.0, cy=height / 2.0, **kw)

    def scaled(self, sx: float, sy: float) -> "CameraModel":
        """Intrinsics after resizing the image by (sx, sy)."""
        return CameraModel(self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy,
                           self.height_m, self.pitch_rad)


def distance_from_height(box_xyxy, real_height_m: float, cam: CameraModel) -> float:
    """Similar-triangles distance (metres) along the optical axis."""
    h_px = max(float(box_xyxy[3] - box_xyxy[1]), 1e-6)
    return cam.fy * real_height_m / h_px


def distance_from_ground(box_xyxy, cam: CameraModel) -> float:
    """Ground-plane distance (metres); nan if box bottom is at/above the horizon."""
    v = float(box_xyxy[3])
    angle = cam.pitch_rad + math.atan((v - cam.cy) / cam.fy)
    if angle <= 1e-3:
        return float("nan")
    return cam.height_m / math.tan(angle)


def estimate_distance(box_xyxy, cls_name: str, real_heights: dict,
                      cam: CameraModel, method: str = "height") -> float:
    if method == "ground":
        return distance_from_ground(box_xyxy, cam)
    if method == "fused":
        zh = distance_from_height(box_xyxy, real_heights[cls_name], cam)
        zg = distance_from_ground(box_xyxy, cam)
        return zh if np.isnan(zg) else 0.5 * (zh + zg)
    return distance_from_height(box_xyxy, real_heights[cls_name], cam)


def lateral_offset(box_xyxy, z: float, cam: CameraModel) -> float:
    """Sideways offset (m) of the box centre from the optical axis."""
    u = 0.5 * (box_xyxy[0] + box_xyxy[2])
    return (u - cam.cx) * z / cam.fx
