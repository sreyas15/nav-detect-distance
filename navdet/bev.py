"""Extra credit: bird's-eye view via ground-plane homography (flat-road assumption)."""
import cv2
import numpy as np

from .distance import CameraModel


def ground_homography(cam: CameraModel, x_range=(-6, 6), z_range=(2, 30), px_per_m=20):
    """Homography image -> BEV canvas. Ground point (X, Z) projects to
    u = fx*X/Z + cx ; v = fy*h/Z + cy (zero pitch). We map four ground corners
    to their image pixels, then to canvas pixels."""
    h = cam.height_m
    gp = np.float32([[x_range[0], z_range[1]], [x_range[1], z_range[1]],
                     [x_range[1], z_range[0]], [x_range[0], z_range[0]]])
    img = np.float32([[cam.fx * X / Z + cam.cx, cam.fy * h / Z + cam.cy] for X, Z in gp])
    W = int((x_range[1] - x_range[0]) * px_per_m)
    H = int((z_range[1] - z_range[0]) * px_per_m)
    dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    return cv2.getPerspectiveTransform(img, dst), (W, H)


def draw_bev(frame, dets, cam, **kw):
    M, size = ground_homography(cam, **kw)
    bev = cv2.warpPerspective(frame, M, size)
    for d in dets:
        u, v = 0.5 * (d.box[0] + d.box[2]), d.box[3]
        p = M @ np.array([u, v, 1.0])
        cv2.circle(bev, (int(p[0] / p[2]), int(p[1] / p[2])), 6, (0, 0, 255), -1)
    return bev
