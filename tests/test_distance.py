import math

from navdet.distance import CameraModel, distance_from_ground, distance_from_height


def test_height_roundtrip():
    cam = CameraModel.from_fov(1280, 720, 90)
    f = cam.fy
    for z in (2.0, 5.0, 12.5):
        h_px = f * 0.45 / z
        assert abs(distance_from_height((0, 100, 10, 100 + h_px), 0.45, cam) - z) < 1e-6


def test_ground_roundtrip():
    cam = CameraModel.from_fov(1280, 720, 90, height_m=1.2)
    for z in (3.0, 8.0, 20.0):
        v = cam.cy + cam.fy * 1.2 / z
        assert abs(distance_from_ground((0, 0, 1, v), cam) - z) < 1e-6


def test_above_horizon_nan():
    cam = CameraModel.from_fov(640, 480)
    assert math.isnan(distance_from_ground((0, 0, 1, 100), cam))


def test_sensor_focal():
    cam = CameraModel.from_sensor(1920, 1080, focal_mm=4.0, pixel_size_um=2.0)
    assert abs(cam.fx - 2000) < 1e-6
