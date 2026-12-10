#!/usr/bin/env python3
"""Prepare FUSeg (MICCAI 2021 Foot Ulcer Segmentation) as YOLO detection data
(mask -> tight bounding box per connected component), train YOLO11n on CPU,
evaluate on the held-out validation split with the assessment evaluator,
and also run the classical HOG/LBP+SVM baseline on a test subset.

Outputs: results/*.json, results/benchmark_table.csv, figures/*.png
"""
import json, shutil, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / "fuseg-src" / "data" / "Foot Ulcer Segmentation Challenge"
DATA = ROOT / "dataset"

def components(mask):
    """Connected components (4-connectivity) via simple flood fill on downsampled? No:
    use scipy if available."""
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    boxes = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(xs) < 50:      # ignore specks <50 px
            continue
        boxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    return boxes

def prepare():
    # discover layout
    print("SRC exists:", SRC.exists(), SRC)
    for p in sorted(SRC.rglob("*"))[:40]:
        print(" ", p.relative_to(SRC))
    # expected: train/images, train/labels|masks, val/..., test/images (no masks)
    splits = {}
    for name in ["train", "val", "validation", "test"]:
        d = SRC / name
        if d.exists():
            splits[name] = d
    print("splits found:", list(splits))
    mapping = {"train": "train", "val": "val", "validation": "val"}
    stats = {}
    for src_name, dst_name in mapping.items():
        if src_name not in splits:
            continue
        d = splits[src_name]
        img_dir = next((d / x for x in ["images", "image", "Images"] if (d / x).exists()), d)
        mask_dir = next((d / x for x in ["labels", "masks", "label", "mask", "Labels"] if (d / x).exists()), None)
        print(src_name, "images:", img_dir, "masks:", mask_dir)
        out_i = DATA / "images" / dst_name; out_l = DATA / "labels" / dst_name
        out_i.mkdir(parents=True, exist_ok=True); out_l.mkdir(parents=True, exist_ok=True)
        n_img = n_box = n_small = 0
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                continue
            stem = img_path.stem
            mask_path = None
            if mask_dir:
                for cand in [mask_dir / (stem + ext) for ext in [".png", ".jpg", ".bmp"]] + \
                            [mask_dir / (stem + "_mask.png"), mask_dir / (stem + "_label.png")]:
                    if cand.exists():
                        mask_path = cand; break
            if mask_path is None:
                continue
            with Image.open(img_path) as im:
                w, h = im.size
                im.convert("RGB").save(out_i / (stem + ".jpg"), quality=92)
            mask = np.asarray(Image.open(mask_path).convert("L")) > 127
            lines = []
            for (x1, y1, x2, y2) in components(mask):
                cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                bw, bh = (x2 - x1) / w, (y2 - y1) / h
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                n_box += 1
                if (x2 - x1) * (y2 - y1) < 32 * 32:
                    n_small += 1
            (out_l / (stem + ".txt")).write_text("\n".join(lines))
            n_img += 1
        stats[dst_name] = {"images": n_img, "boxes": n_box, "small_boxes_lt32x32": n_small}
        print(dst_name, stats[dst_name])
    # test split for our evaluator = val (challenge test has no public masks)
    (DATA / "data.yaml").write_text(
        f"path: {DATA}\ntrain: images/train\nval: images/val\ntest: images/val\nnames:\n  0: ulcer\n")
    (ROOT / "results" / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    return stats

if __name__ == "__main__":
    prepare()
