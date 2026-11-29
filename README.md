# Object Detection + Distance Estimation for Robotics Navigation

**Author:** Sreyas Sanil Kumar
**Assignment:** Machine Learning position, ERIC Robotics

Detects navigation-relevant objects (**cone, barrier, stop sign**), estimates each object's
distance from the camera using pinhole-camera geometry, annotates boxes as `Cone, 1.5m` /
`Stop Sign, 3.2m`, and compares edge optimisations (INT8 quantisation, pruning) with CPU and GPU FPS.

## Contact

| | |
|---|---|
| Name | Sreyas Sanil Kumar |
| Phone | 8637411067 |
| Email | sreyas1508@gmail.com |
| GitHub | [sreyas15](https://github.com/sreyas15) |

## Summary of results

| Item | Result |
|---|---|
| Fine-tuned detector (YOLOv8n, transfer learning from COCO) | mAP50 **0.79**, mAP50-95 0.59 on the validation split (cone 0.99, barrier 0.83, stop sign 0.55) |
| Distance estimation | 3 geometric methods; verified on rendered scenes with known distances (see caveats) |
| INT8 quantisation (ONNX Runtime) | **43 FPS vs 26 FPS** FP32 on CPU, mAP50 0.785 vs 0.792 |
| Pruning (30% L1) | no speedup on CPU, mAP50 0.780 (no fine-tune after pruning) |
| Extra credit | Bird's-eye view via ground-plane homography (`navdet/bev.py`) |
| GPU FPS | RTX 4060 Laptop: 163 FPS (FP32) and 155 FPS (FP16) end to end, vs 33 FPS on the same laptop's CPU |
| Not done | Epipolar geometry, optical flow, backbone comparison on the fine-tuned data |

## Data

BDD100K's 2D detection labels contain no cone, barrier or stop-sign classes (only bus, light, sign, person, bike, truck,
motor, car, train, rider). The assignment lists BDD100K as optional, so I merged three public sources (`scripts/prepare_data.py`):

| Class | Source | Train / val images |
|---|---|---|
| cone | Roboflow "traffic cone public" v2 (public domain) | 804 / 115 |
| barrier | Roboflow "Barrier" v2, utem (CC BY 4.0) | 624 / 130 |
| stop sign | COCO 2017 val images with a `stop sign` annotation | 56 / 13 |

Roboflow valid and test splits were merged into one validation split. The barrier export contains several augmented copies of the same photo, so the
barrier validation images come from only 55 distinct photos and 11 of them share a source photo with the training set. I therefore also
evaluated on a de-duplicated validation set (178 images, one copy per source photo, none shared with training); see the results section. All classes in the barrier export were mapped to `barrier`
(I checked sample images: the placeholder class `0` holds the real barrier boxes).

**Honest limits of the data.** The cone and barrier images are web photos, many with Roboflow augmentations (flips, rotations), not footage
from a robot camera. Stop signs have only 56 training and 14 validation boxes, so the stop-sign AP (0.55) is noisy and
the weakest result. More data (COCO train2017, or a driving dataset) would help.

## Method

### Detection (transfer learning)
YOLOv8n pretrained on COCO, fine-tuned with the first 10 layers frozen, 12 epochs, 416 px, CPU only (about 35 min on 2 vCPUs).
`scripts/train.py`; logs and curves in `results/training/`; weights in `weights/navdet_v8n.pt`.

### Distance estimation (`navdet/distance.py`)
Pure geometry, no learned depth.

1. **Known-height / similar triangles (default):** `Z = f_px * H_real / h_px`. `f_px` comes from the sensor datasheet
   (`f_px = focal_mm / pixel_pitch_mm`) or from the horizontal FOV (`f_px = (W/2)/tan(HFOV/2)`).
   Real heights are in `configs/nav.yaml` (cone 0.45 m, barrier 1.0 m, stop-sign face 0.75 m).
2. **Ground plane:** the bottom edge of the box gives the viewing angle:
   `Z = h_cam / tan(pitch + atan((v_bottom - c_y)/f_y))`. Needs camera height and pitch, assumes a flat road.
3. **Fused:** mean of the two.

**Caveats.** On rendered scenes with known distances (`scripts/make_synthetic.py`, `scripts/eval_distance.py`) the error is 0.1 percent,
but that is only a self-consistency check of the formulas, since the boxes come from the same camera model. On the real
dataset photos the printed distances are **not meaningful** (most are close-up web photos taken with unknown cameras, so the
FOV default of 90 degrees is a guess). On a real robot, calibrate the camera (checkerboard), set `configs/nav.yaml`, and
measure a few true distances with a tape. Other error sources: object size variation (road cones are 0.3 to 0.7 m), box jitter
(1 px of box height at 20 m is about 5 percent), non-flat road, camera pitch.

### Optimisation (`scripts/optimize.py`)
- ONNX export, then **static INT8 (QDQ)** with 100 calibration images. The Detect head is kept in FP32; quantising it
  made an earlier INT8 model detect nothing (a known YOLO pitfall).
- **Global L1 unstructured pruning** (30 percent of conv weights). Unstructured sparsity does not speed up dense CPU kernels.

## Results

### Before vs after optimisation (validation split, 416 px, CPU, 2 vCPU shared machine, timings are noisy)

| model | mAP50 | mAP50-95 | cone | barrier | stop sign | size MB | mean ms | CPU FPS |
|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 (baseline) | 0.792 | 0.594 | 0.990 | 0.832 | 0.554 | 6.5 | 38.6 | 25.9 |
| ONNX FP32 | 0.802 | 0.604 | 0.980 | 0.829 | 0.598 | 12.7 | 30.7 | 32.6 |
| **ONNX INT8** | 0.785 | 0.585 | 0.974 | 0.825 | 0.557 | 6.1 | 23.2 | **43.2** |
| Pruned 30%, no fine-tune | 0.780 | 0.581 | 0.987 | 0.831 | 0.521 | 6.5 | 40.2 | 24.9 |

Per-class columns are AP50 on the full validation split. INT8 gives about 1.7x the FPS of the PyTorch baseline for under 1 point of mAP50. The ONNX and stop-sign differences
(for example 0.598 vs 0.554) are within noise given 14 stop-sign validation boxes. GPU FPS is in the *GPU FPS* section below. Raw tables: `results/accuracy_trained.md`, `results/benchmark_trained.md`.

Earlier COCO-only experiments on synthetic scenes (including a YOLOv8n vs YOLOv8s backbone comparison) are in
`results/accuracy_variants.md` and `results/benchmark.md`: YOLOv8s was about 3x slower than YOLOv8n.

### De-duplicated validation (178 images, no photo shared with training)

| model | mAP50 | mAP50-95 | cone | barrier | stop sign |
|---|---|---|---|---|---|
| PyTorch FP32 | 0.787 | 0.584 | 0.991 | 0.810 | 0.558 |
| ONNX FP32 | 0.801 | 0.597 | 0.980 | 0.816 | 0.606 |
| ONNX INT8 | 0.784 | 0.581 | 0.975 | 0.807 | 0.570 |
| Pruned 30%, no fine-tune | 0.775 | 0.573 | 0.990 | 0.811 | 0.523 |

The numbers barely move (barrier 0.832 to 0.810), so the leakage was mild. Raw table: `results/accuracy_trained_clean.md`.

### GPU FPS
Measured on a laptop with an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), fine-tuned YOLOv8n, 416 px, batch 1, PyTorch (no TensorRT). "End-to-end" is per image including pre-processing, inference and NMS; "model-only" is the network forward pass. Earlier runs varied widely because of CPU throttling, so I reran `scripts/benchmark.py` three times under stable conditions. The values below are the median of those three runs, which agreed within about 5 percent.

| device | end-to-end FPS | end-to-end ms | model-only ms |
|---|---|---|---|
| CPU (same laptop) | 32.7 | 30.5 | 29.1 |
| GPU FP32 | 163.5 | 6.1 | 4.7 |
| GPU FP16 | 155.3 | 6.4 | 5.0 |

The GPU is about 5x faster than the CPU end to end. FP16 gave no gain over FP32 for a model this small. The INT8 and pruning comparison above was measured on a separate 2-core cloud machine without a GPU, so its absolute numbers should not be compared with this table. `notebooks/gpu_benchmark.ipynb` runs the same benchmark on a Colab GPU.

### Examples
`results/annotated_real/` holds detections on validation images with `Cone, x m` labels and bird's-eye views (`*_bev.jpg`); see the distance caveat above.
`results/annotated/` holds rendered scenes with known distances.

## Reproduce

```bash
pip install -r requirements.txt
# data (paths are examples)
python scripts/prepare_data.py --coco-images val2017 --coco-ann annotations/instances_val2017.json \
    --cone-dir "traffic cone public.v2i.yolov8" --barrier-dir Barrier.v2i.yolov8 --out data/navdet
python scripts/train.py --data data/navdet/data.yaml --weights yolov8n.pt --epochs 12 --imgsz 416 --device cpu
# optimise + benchmark
python scripts/optimize.py --weights weights/navdet_v8n.pt --calib data/calib_real --imgsz 416
python scripts/eval_map.py --models weights/navdet_v8n.pt results/models/navdet_v8n_int8.onnx
python scripts/benchmark.py --models weights/navdet_v8n.pt results/models/navdet_v8n_int8.onnx --images data/navdet/images/val --imgsz 416
# inference with distance labels (+ bird's-eye view)
python scripts/infer.py --source <image|folder|video> --weights weights/navdet_v8n.pt --bev
pytest -q tests
```

## Layout

```
navdet/distance.py   geometry (intrinsics, 3 distance methods)
navdet/pipeline.py   detector wrapper + annotation
navdet/bev.py        ground-plane homography / bird's-eye view
configs/nav.yaml     camera, real object heights, class aliases
bench_images/        15 raw images used by the benchmark
notebooks/           gpu_benchmark.ipynb (Colab)
scripts/             prepare_data, train, infer, optimize, benchmark, eval_map, eval_*, make_synthetic
tests/               distance unit tests
weights/             fine-tuned YOLOv8n
results/             tables, training curves, annotated examples
```

## Next steps
Train longer on more stop-sign data (COCO train2017) and on robot-camera footage, calibrate the camera, structured pruning plus fine-tune,
TensorRT FP16/INT8 on a Jetson, YOLOv8s/YOLO11n comparison on the fine-tuned data, optical-flow cone tracking.
