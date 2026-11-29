"""Build one YOLO dataset for {cone, barrier, stop_sign} from separate sources.

NOTE: BDD100K's 2D detection labels contain no cone / barrier / stop sign, so we
merge: COCO (stop sign), plus Roboflow YOLOv8 exports for cones and barriers.

Example (Windows):
  python scripts/prepare_data.py ^
    --coco-images D:\\eric_robotics\\val2017 ^
    --coco-ann    D:\\eric_robotics\\annotations\\instances_val2017.json ^
    --cone-dir    "D:\\eric_robotics\\traffic cone public.v2i.yolov8" ^
    --barrier-dir "D:\\eric_robotics\\Barrier.v2i.yolov8" ^
    --out data\\navdet

Roboflow exports have train/ valid/ test/ each with images/ and labels/. Every
class in a cone/barrier export is mapped to the single target class (the class
names are printed so you can check). Use --cone-keep / --barrier-keep with class
NAMES to keep only some classes.
Output: <out>/images/{train,val}, <out>/labels/{train,val}, <out>/data.yaml
"""
import argparse, json, random, shutil
from pathlib import Path

import yaml

CLASSES = ["cone", "barrier", "stop_sign"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def write_label(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"{int(r[0])} " + " ".join(f"{v:.6f}" for v in r[1:]) for r in rows))


def add_sample(out: Path, split: str, src_img: Path, tag: str, rows):
    name = f"{tag}_{src_img.name}"
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    shutil.copy(src_img, out / "images" / split / name)
    write_label(out / "labels" / split / (Path(name).stem + ".txt"), rows)


def from_coco(images: Path, ann_json: Path, out: Path, max_images: int, val_frac: float):
    ann = json.loads(ann_json.read_text())
    stop_id = next(c["id"] for c in ann["categories"] if c["name"] == "stop sign")
    imgs = {i["id"]: i for i in ann["images"]}
    per = {}
    for a in ann["annotations"]:
        if a["category_id"] == stop_id and not a.get("iscrowd"):
            per.setdefault(a["image_id"], []).append(a["bbox"])
    ids = sorted(per)
    random.shuffle(ids)
    ids = ids[:max_images]
    n_val = max(1, int(len(ids) * val_frac))
    for k, iid in enumerate(ids):
        im = imgs[iid]
        W, H = im["width"], im["height"]
        rows = [(CLASSES.index("stop_sign"), (x + w / 2) / W, (y + h / 2) / H, w / W, h / H)
                for x, y, w, h in per[iid]]
        add_sample(out, "val" if k < n_val else "train", images / im["file_name"], "coco", rows)
    print(f"coco: {len(ids)} stop-sign images ({n_val} val)")


def from_roboflow(src: Path, out: Path, target: str, keep_names, tag: str):
    names = yaml.safe_load((src / "data.yaml").read_text())["names"]
    names = list(names.values()) if isinstance(names, dict) else list(names)
    print(f"{tag}: classes in export = {names}")
    keep = {i for i, n in enumerate(names) if not keep_names or n in keep_names}
    tid = CLASSES.index(target)
    n = 0
    for split_src, split_dst in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "val")):
        d = src / split_src / "images"
        if not d.exists():
            continue
        for img in d.iterdir():
            if img.suffix.lower() not in IMG_EXT:
                continue
            lab = src / split_src / "labels" / (img.stem + ".txt")
            if not lab.exists():
                continue
            rows = []
            for line in lab.read_text().splitlines():
                p = line.split()
                if len(p) >= 5 and int(float(p[0])) in keep:
                    rows.append([tid] + [float(x) for x in p[1:5]])   # box format; polygons skipped
            if rows:
                add_sample(out, split_dst, img, tag, rows)
                n += 1
    print(f"{tag}: {n} images")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/navdet")
    ap.add_argument("--coco-images", help="folder with COCO images, e.g. val2017")
    ap.add_argument("--coco-ann", help="instances_val2017.json (or train)")
    ap.add_argument("--max-coco", type=int, default=3000)
    ap.add_argument("--cone-dir")
    ap.add_argument("--cone-keep", nargs="*", default=None)
    ap.add_argument("--barrier-dir")
    ap.add_argument("--barrier-keep", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    out = Path(a.out)
    if a.coco_images:
        assert a.coco_ann, "--coco-ann is required with --coco-images"
        from_coco(Path(a.coco_images), Path(a.coco_ann), out, a.max_coco, 0.2)
    if a.cone_dir:
        from_roboflow(Path(a.cone_dir), out, "cone", a.cone_keep, "cone")
    if a.barrier_dir:
        from_roboflow(Path(a.barrier_dir), out, "barrier", a.barrier_keep, "barrier")
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    print("wrote", out / "data.yaml")
