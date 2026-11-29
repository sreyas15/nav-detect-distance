"""Edge optimisation: builds variants of a trained model.

  fp16        half-precision weights (GPU)
  onnx        ONNX export (ONNX Runtime CPU)
  int8        ONNX Runtime static INT8 (QDQ) quantisation w/ calibration images
  pruned      global L1 unstructured pruning of conv weights (then optional fine-tune)
  (lightweight backbones: just train/benchmark yolov8n vs yolov8s vs yolo11n)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.utils.prune as prune
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="yolov8n.pt")
ap.add_argument("--calib", default="data/calib", help="folder of ~100 representative images")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--prune-amount", type=float, default=0.3)
ap.add_argument("--out", default="results/models")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
stem = Path(a.weights).stem


def export_onnx():
    p = YOLO(a.weights).export(format="onnx", imgsz=a.imgsz, simplify=True, opset=17)
    return Path(p)


def quantize_int8(onnx_path: Path):
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    pre = out / f"{stem}_pre.onnx"
    quant_pre_process(str(onnx_path), str(pre))
    files = sorted(Path(a.calib).glob("*.jpg"))[:100]
    assert files, f"put calibration images in {a.calib}"

    class Reader(CalibrationDataReader):
        def __init__(s):
            s.it = iter(files)
        def get_next(s):
            f = next(s.it, None)
            if f is None:
                return None
            im = cv2.resize(cv2.imread(str(f)), (a.imgsz, a.imgsz))[:, :, ::-1]
            x = (im.transpose(2, 0, 1)[None].astype(np.float32)) / 255.0
            return {"images": x}

    import onnx
    # Keep the Detect head (box/cls branches, DFL, decode) in FP32: quantising it
    # collapses confidence scores and is the usual cause of "INT8 detects nothing".
    head = [n.name for n in onnx.load(str(pre)).graph.node if "/model.22/" in n.name]
    dst = out / f"{stem}_int8.onnx"
    quantize_static(str(pre), str(dst), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=True, nodes_to_exclude=head)
    return dst


def prune_model():
    yolo = YOLO(a.weights)
    convs = [(m, "weight") for m in yolo.model.modules() if isinstance(m, torch.nn.Conv2d)]
    prune.global_unstructured(convs, pruning_method=prune.L1Unstructured, amount=a.prune_amount)
    for m, n in convs:
        prune.remove(m, n)
    z = sum((m.weight == 0).sum().item() for m, _ in convs)
    t = sum(m.weight.numel() for m, _ in convs)
    print(f"pruned sparsity: {100*z/t:.1f}%")
    dst = out / f"{stem}_pruned{int(a.prune_amount*100)}.pt"
    yolo.save(dst)
    return dst


if __name__ == "__main__":
    onnx_path = export_onnx()
    print("onnx:", onnx_path)
    try:
        print("int8:", quantize_int8(onnx_path))
    except Exception as e:
        print("int8 skipped:", e)
    print("pruned:", prune_model())
    print("Fine-tune the pruned model with scripts/train.py --weights <pruned.pt> to recover mAP.")
