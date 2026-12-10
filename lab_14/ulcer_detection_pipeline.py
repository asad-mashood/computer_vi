#!/usr/bin/env python3
"""
Computer Vision Final Lab Assessment
Multi-Scale Ulcer Localization and Detection Under Specular Reflections

One reproducible pipeline for all three paradigms in the assessment:

  Stage 1  Classical ML : multi-scale sliding window + HOG/LBP/colour + SVM,
                          greedy NMS, one round of hard-negative mining,
                          specular-glare false-positive counting.
  Stage 2  Deep CNN     : YOLO11 (or YOLOv8) via Ultralytics, mosaic +
                          copy-paste augmentation, 1024 px input so tiny
                          (<32x32) ulcers survive downsampling, APsmall /
                          APlarge breakdown.
  Stage 3  Transformer  : RT-DETR via Ultralytics (learned object queries,
                          Hungarian set prediction, no anchors, no NMS),
                          side-by-side visuals vs the CNN on the 3 hardest
                          test images (most clustered GT / most glare).
  Stage 4  Manual check : IoU / GIoU / NMS worked example, verified in code.

Dataset layout expected (standard YOLO format):

    dataset/
      images/train/*.jpg   images/val/*.jpg   images/test/*.jpg
      labels/train/*.txt   labels/val/*.txt   labels/test/*.txt
      data.yaml            (path/train/val/test/names)

Each label line:  class_id  cx  cy  w  h     (normalised, class 0 = ulcer)

Install (Colab / local GPU machine):
    pip install ultralytics opencv-python scikit-image scikit-learn

Examples:
    python ulcer_detection_pipeline.py manual
    python ulcer_detection_pipeline.py classical --data dataset --out runs
    python ulcer_detection_pipeline.py yolo      --data dataset --out runs
    python ulcer_detection_pipeline.py rtdetr    --data dataset --out runs
    python ulcer_detection_pipeline.py compare   --data dataset --out runs

Every stage writes <out>/<stage>_metrics.json; `compare` merges them into
<out>/benchmark_table.csv in exactly the table format the assessment asks for.
No metric is ever hard-coded: every number comes from your test split.
"""

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SMALL_AREA = 32 * 32          # assessment definition of a tiny ulcer


# --------------------------------------------------------------------------- #
# Geometry: IoU, GIoU, NMS  (Stage 4 lives here too)
# --------------------------------------------------------------------------- #
def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a, b):
    inter = intersection(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def giou(a, b):
    """Generalized IoU: IoU minus the empty fraction of the enclosing box."""
    inter = intersection(a, b)
    union = box_area(a) + box_area(b) - inter
    if union == 0:
        return 0.0
    enc = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
    c = box_area(enc)
    return inter / union - (c - union) / c if c > 0 else inter / union


def nms(boxes, scores, iou_thresh=0.50):
    """Greedy NMS. Returns kept indices, highest score first."""
    order = sorted(range(len(boxes)), key=lambda i: -scores[i])
    kept = []
    while order:
        i = order.pop(0)
        kept.append(i)
        order = [j for j in order if iou(boxes[i], boxes[j]) <= iou_thresh]
    return kept


def manual_verification():
    """Stage 4 worked example (same numbers as the written report)."""
    b_gt = (100, 80, 220, 200)
    b1, s1 = (110, 90, 230, 210), 0.91
    b2, s2 = (118, 96, 238, 216), 0.84
    print("B_gt =", b_gt, " B1 =", b1, f"(score {s1})", " B2 =", b2, f"(score {s2})")
    print(f"IoU(B1,B_gt)  = {iou(b1, b_gt):.4f}   (12100 / 16700)")
    print(f"GIoU(B1,B_gt) = {giou(b1, b_gt):.4f}   (IoU - 200/16900)")
    print(f"IoU(B2,B_gt)  = {iou(b2, b_gt):.4f}")
    print(f"IoU(B1,B2)    = {iou(b1, b2):.4f}   (12768 / 16032) > 0.50")
    kept = nms([b1, b2], [s1, s2], 0.50)
    print("NMS @0.50 keeps:", ["B1" if k == 0 else "B2" for k in kept],
          "-> B1 survives (higher score), B2 suppressed as a duplicate.")


# --------------------------------------------------------------------------- #
# Dataset loading (YOLO format)
# --------------------------------------------------------------------------- #
def load_split(data_root, split):
    """Return list of dicts: {path, w, h, boxes:[(x1,y1,x2,y2), ...]} in pixels."""
    root = Path(data_root)
    img_dir, lab_dir = root / "images" / split, root / "labels" / split
    items = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        with Image.open(p) as im:
            w, h = im.size
        boxes = []
        lab = lab_dir / (p.stem + ".txt")
        if lab.exists():
            for line in lab.read_text().splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                _, cx, cy, bw, bh = map(float, parts[:5])
                boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h,
                              (cx + bw / 2) * w, (cy + bh / 2) * h))
        items.append({"path": str(p), "w": w, "h": h, "boxes": boxes})
    if not items:
        raise FileNotFoundError(f"No images found in {img_dir}")
    return items


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


# --------------------------------------------------------------------------- #
# Evaluation: AP / mAP / APsmall / APlarge / FP-per-image
# --------------------------------------------------------------------------- #
def _ap_at_threshold(dets_by_img, gts_by_img, thresh, size_filter=None):
    """COCO-style 101-point interpolated AP for one class at one IoU threshold.

    dets_by_img / gts_by_img: dict image_id -> list of (box, score) / [box].
    size_filter: None, 'small' (GT area < 32^2) or 'large' (>= 32^2).
    Detections matching a GT outside the size band are ignored, not FP.
    """
    ranked, n_gt = [], 0
    for img, gts in gts_by_img.items():
        keep = [g for g in gts
                if size_filter is None
                or (box_area(g) < SMALL_AREA) == (size_filter == "small")]
        n_gt += len(keep)
        for box, score in dets_by_img.get(img, []):
            ranked.append((score, img, box))
    if n_gt == 0:
        return float("nan")
    ranked.sort(key=lambda t: -t[0])
    matched = {img: [False] * len(gts) for img, gts in gts_by_img.items()}
    tp, fp = [], []
    for _, img, box in ranked:
        gts = gts_by_img[img]
        best, best_i = thresh, -1
        for i, g in enumerate(gts):
            v = iou(box, g)
            if v >= best:
                best, best_i = v, i
        if best_i >= 0 and not matched[img][best_i]:
            g = gts[best_i]
            in_band = (size_filter is None
                       or (box_area(g) < SMALL_AREA) == (size_filter == "small"))
            matched[img][best_i] = True
            if in_band:
                tp.append(1); fp.append(0)
            # matched an out-of-band GT: neither TP nor FP for this band
        elif best_i >= 0:
            tp.append(0); fp.append(1)          # duplicate detection
        else:
            tp.append(0); fp.append(1)          # background / glare FP
    if not tp:
        return 0.0
    tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
    recall = tp_c / n_gt
    precision = tp_c / np.maximum(tp_c + fp_c, 1)
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        p = precision[recall >= r]
        ap += (p.max() if len(p) else 0.0) / 101
    return float(min(ap, 1.0))


def evaluate(dets_by_img, items, fps=None):
    """Full metric bundle for one detector on one split."""
    gts = {it["path"]: it["boxes"] for it in items}
    thresholds = [0.50 + 0.05 * i for i in range(10)]
    m = {
        "mAP@0.50": _ap_at_threshold(dets_by_img, gts, 0.50),
        "mAP@0.50:0.95": float(np.nanmean(
            [_ap_at_threshold(dets_by_img, gts, t) for t in thresholds])),
        "APsmall": _ap_at_threshold(dets_by_img, gts, 0.50, "small"),
        "APlarge": _ap_at_threshold(dets_by_img, gts, 0.50, "large"),
    }
    # FP / image at the operating point: score >= 0.25, IoU < 0.50 to any GT
    fps_count = 0
    for it in items:
        used = [False] * len(it["boxes"])
        dets = sorted(dets_by_img.get(it["path"], []), key=lambda d: -d[1])
        for box, score in dets:
            if score < 0.25:
                continue
            hit = next((i for i, g in enumerate(it["boxes"])
                        if not used[i] and iou(box, g) >= 0.50), None)
            if hit is None:
                fps_count += 1
            else:
                used[hit] = True
    m["False Positives / Image"] = fps_count / max(len(items), 1)
    m["Inference Speed (FPS)"] = fps
    return m


def save_metrics(out_dir, stage, metrics):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    path = out / f"{stage}_metrics.json"
    path.write_text(json.dumps(metrics, indent=2, default=float))
    print(f"[{stage}]", json.dumps(metrics, indent=2, default=float))
    print("saved ->", path)
    return path


# --------------------------------------------------------------------------- #
# Stage 1: Classical ML — HOG + LBP + colour histogram + SVM sliding window
# --------------------------------------------------------------------------- #
PATCH = 64                      # every window is resized to 64x64 for features
WINDOW_SIZES = [32, 48, 64, 96, 128, 160]


def specular_mask(rgb):
    """Bright, low-saturation pixels = specular glare proxy.

    If your dataset ships explicit glare annotations, replace this proxy with
    those masks; the FP-counting code below then becomes exact by construction.
    """
    mx = rgb.max(axis=2).astype(float)
    mn = rgb.min(axis=2).astype(float)
    saturation = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    return (mx > 205) & (saturation < 0.22)


def patch_features(patch_rgb):
    """HOG (shape/edges) + LBP (texture) + colour histogram, L2-normalised."""
    from skimage.feature import hog, local_binary_pattern
    img = np.asarray(Image.fromarray(patch_rgb).resize((PATCH, PATCH)))
    gray = img.mean(axis=2) / 255.0
    hog_f = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                cells_per_block=(2, 2), feature_vector=True)
    lbp = local_binary_pattern((gray*255).astype(np.uint8), P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
    colour = []
    for c in range(3):
        hist, _ = np.histogram(img[:, :, c], bins=16, range=(0, 256), density=True)
        colour.extend(hist)
    feat = np.concatenate([hog_f, lbp_hist, colour]).astype(np.float32)
    n = np.linalg.norm(feat)
    return feat / n if n > 0 else feat


def crop(img, box):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, img.shape[1]), min(y2, img.shape[0])
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return img[y1:y2, x1:x2]


def build_training_patches(items, neg_per_img=6):
    """Positives = GT ulcer boxes (+ jitter). Negatives = healthy tissue AND
    specular-glare regions (the trap), sampled away from any GT box."""
    X, y = [], []
    rng = random.Random(SEED)
    for it in items:
        img = load_rgb(it["path"])
        glare = specular_mask(img)
        for b in it["boxes"]:
            p = crop(img, b)
            if p is not None:
                X.append(patch_features(p)); y.append(1)
            # jittered positive: teaches the SVM imperfect window alignment
            jx, jy = rng.uniform(-0.1, 0.1) * (b[2] - b[0]), rng.uniform(-0.1, 0.1) * (b[3] - b[1])
            p = crop(img, (b[0] + jx, b[1] + jy, b[2] + jx, b[3] + jy))
            if p is not None:
                X.append(patch_features(p)); y.append(1)
        made, tries = 0, 0
        while made < neg_per_img and tries < 80:
            tries += 1
            size = rng.choice(WINDOW_SIZES)
            if size >= min(it["w"], it["h"]):
                continue
            x = rng.randint(0, it["w"] - size); yy = rng.randint(0, it["h"] - size)
            box = (x, yy, x + size, yy + size)
            if any(iou(box, g) > 0.10 for g in it["boxes"]):
                continue
            # half the negatives are forced onto glare when glare exists
            if made % 2 == 0 and glare.any() and not glare[yy:yy + size, x:x + size].any():
                continue
            p = crop(img, box)
            if p is not None:
                X.append(patch_features(p)); y.append(0); made += 1
    return np.array(X), np.array(y)


def train_svm(X, y):
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
    scaler = StandardScaler().fit(X)
    clf = LinearSVC(C=0.5, class_weight="balanced", max_iter=5000, random_state=SEED)
    clf.fit(scaler.transform(X), y)
    return scaler, clf


def sliding_window_detect(img, scaler, clf, score_thresh=0.0):
    """Multi-scale sliding window (image pyramid equivalent: window scales
    over the original image) + greedy NMS at IoU 0.50."""
    h, w = img.shape[:2]
    boxes, scores = [], []
    for size in WINDOW_SIZES:
        if size >= min(w, h):
            continue
        stride = max(16, size // 3)
        for yy in range(0, h - size + 1, stride):
            for x in range(0, w - size + 1, stride):
                feat = patch_features(img[yy:yy + size, x:x + size]).reshape(1, -1)
                s = float(clf.decision_function(scaler.transform(feat))[0])
                if s > score_thresh:
                    boxes.append((x, yy, x + size, yy + size))
                    scores.append(1 / (1 + math.exp(-s)))   # squash to (0,1)
    if not boxes:
        return []
    kept = nms(boxes, scores, 0.50)
    return [(boxes[i], scores[i]) for i in kept]


def run_classical(data, out):
    train = load_split(data, "train")
    test = load_split(data, "test")
    print(f"train images={len(train)}  test images={len(test)}")

    X, y = build_training_patches(train)
    print(f"patches: {int((y == 1).sum())} positive / {int((y == 0).sum())} negative")
    scaler, clf = train_svm(X, y)

    def predict_all(items, scaler, clf):
        dets, t0 = {}, time.time()
        for it in items:
            dets[it["path"]] = sliding_window_detect(load_rgb(it["path"]), scaler, clf)
        fps = len(items) / max(time.time() - t0, 1e-9)
        return dets, fps

    def glare_fp_count(dets, items):
        """FPs whose centre sits on specular glare — the trap, quantified."""
        total_fp = glare_fp = 0
        for it in items:
            img = load_rgb(it["path"]); glare = specular_mask(img)
            used = [False] * len(it["boxes"])
            for box, score in sorted(dets[it["path"]], key=lambda d: -d[1]):
                if score < 0.25:
                    continue
                hit = next((i for i, g in enumerate(it["boxes"])
                            if not used[i] and iou(box, g) >= 0.50), None)
                if hit is None:
                    total_fp += 1
                    cx, cy = int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)
                    if 0 <= cy < glare.shape[0] and 0 <= cx < glare.shape[1] and glare[cy, cx]:
                        glare_fp += 1
                else:
                    used[hit] = True
        return glare_fp, total_fp

    def precision_at(dets, items, thresh=0.5):
        tp = fp = 0
        for it in items:
            used = [False] * len(it["boxes"])
            for box, score in sorted(dets[it["path"]], key=lambda d: -d[1]):
                if score < thresh:
                    continue
                hit = next((i for i, g in enumerate(it["boxes"])
                            if not used[i] and iou(box, g) >= 0.50), None)
                if hit is None:
                    fp += 1
                else:
                    used[hit] = True; tp += 1
        return tp / max(tp + fp, 1)

    # --- before hard-negative mining
    dets, fps = predict_all(test, scaler, clf)
    g_fp, t_fp = glare_fp_count(dets, test)
    prec_before = precision_at(dets, test)
    print(f"BEFORE mining: precision={prec_before:.4f}  glare FPs={g_fp} of {t_fp} total FPs")

    # --- one round of hard-negative mining on the TRAIN split
    hard_X = []
    for it in train:
        img = load_rgb(it["path"])
        for box, score in sliding_window_detect(img, scaler, clf):
            if score >= 0.5 and all(iou(box, g) < 0.30 for g in it["boxes"]):
                p = crop(img, box)
                if p is not None:
                    hard_X.append(patch_features(p))
    print(f"hard negatives mined: {len(hard_X)}")
    if hard_X:
        X2 = np.vstack([X, np.array(hard_X)])
        y2 = np.concatenate([y, np.zeros(len(hard_X), dtype=int)])
        scaler, clf = train_svm(X2, y2)

    # --- after mining: this is the detector that goes in the table
    dets, fps = predict_all(test, scaler, clf)
    g_fp2, t_fp2 = glare_fp_count(dets, test)
    prec_after = precision_at(dets, test)
    print(f"AFTER  mining: precision={prec_after:.4f}  glare FPs={g_fp2} of {t_fp2} total FPs")

    metrics = evaluate(dets, test, fps=fps)
    metrics.update({
        "glare_false_positives_before_mining": g_fp,
        "total_false_positives_before_mining": t_fp,
        "glare_false_positives_after_mining": g_fp2,
        "total_false_positives_after_mining": t_fp2,
        "precision_before_hard_negative_mining": prec_before,
        "precision_after_hard_negative_mining": prec_after,
        "hard_negatives_mined": len(hard_X),
    })
    save_metrics(out, "classical", metrics)
    draw_detections(test, dets, Path(out) / "classical_visuals", "HOG+SVM")
    return metrics


# --------------------------------------------------------------------------- #
# Stages 2 & 3: YOLO (CNN) and RT-DETR (Transformer) via Ultralytics
# --------------------------------------------------------------------------- #
def ensure_data_yaml(data):
    root = Path(data).resolve()
    yaml_path = root / "data.yaml"
    if not yaml_path.exists():
        yaml_path.write_text(
            f"path: {root}\ntrain: images/train\nval: images/val\n"
            f"test: images/test\nnames:\n  0: ulcer\n")
    return str(yaml_path)


def plot_loss_curves(results_csv, out_png, title):
    """Box-regression + classification loss curves from Ultralytics results.csv."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(results_csv)))
    def col(*names):
        for n in names:
            key = next((k for k in rows[0] if k.strip() == n), None)
            if key:
                return [float(r[key]) for r in rows]
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, series, label in [
        (axes[0], [("train/box_loss", "train"), ("val/box_loss", "val")], "Box regression loss"),
        (axes[1], [("train/cls_loss", "train"), ("val/cls_loss", "val")], "Classification loss"),
    ]:
        for name, lab in series:
            vals = col(name)
            if vals:
                ax.plot(range(1, len(vals) + 1), vals, label=lab)
        ax.set_xlabel("epoch"); ax.set_title(f"{title}: {label}"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out_png, dpi=160); plt.close(fig)
    print("loss curves ->", out_png)


def ultralytics_predict(model, items, conf=0.01):
    dets, t0 = {}, time.time()
    for it in items:
        r = model.predict(it["path"], conf=conf, verbose=False)[0]
        dets[it["path"]] = [
            (tuple(map(float, xyxy)), float(c))
            for xyxy, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())
        ]
    fps = len(items) / max(time.time() - t0, 1e-9)
    return dets, fps


def run_ultralytics(stage, data, out, epochs=100, imgsz=1024):
    """stage='yolo' -> YOLO11 CNN detector; stage='rtdetr' -> RT-DETR."""
    from ultralytics import RTDETR, YOLO
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    data_yaml = ensure_data_yaml(data)
    test = load_split(data, "test")

    if stage == "yolo":
        model = YOLO("yolo11s.pt")          # swap yolo11s -> yolov8s if required
        train_kwargs = dict(
            mosaic=1.0, copy_paste=0.3,     # tiny/clustered ulcer augmentation
            close_mosaic=10, mixup=0.1,
            scale=0.5, fliplr=0.5, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
        )
    else:
        model = RTDETR("rtdetr-l.pt")       # object queries, Hungarian matching
        train_kwargs = dict(mosaic=0.0, copy_paste=0.0)   # DETR-family recipe

    results = model.train(
        data=data_yaml, epochs=epochs, imgsz=imgsz, batch=8,
        patience=25, seed=SEED, project=str(out), name=stage, exist_ok=True,
        plots=True, **train_kwargs,
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    plot_loss_curves(Path(results.save_dir) / "results.csv",
                     out / f"{stage}_loss_curves.png", stage.upper())

    model = (YOLO if stage == "yolo" else RTDETR)(str(best))
    dets, fps = ultralytics_predict(model, test)
    metrics = evaluate(dets, test, fps=fps)
    save_metrics(out, stage, metrics)
    draw_detections(test, dets, out / f"{stage}_visuals", stage.upper())
    # keep raw detections for the side-by-side comparison step
    (out / f"{stage}_detections.json").write_text(json.dumps(
        {k: [[list(b), s] for b, s in v] for k, v in dets.items()}))
    return metrics


# --------------------------------------------------------------------------- #
# Visuals: single-detector overlays + CNN-vs-Transformer side-by-side
# --------------------------------------------------------------------------- #
def draw_boxes(img, boxes_scores, colour, label):
    im = Image.fromarray(img).convert("RGB")
    d = ImageDraw.Draw(im)
    for box, score in boxes_scores:
        if score < 0.25:
            continue
        d.rectangle(box, outline=colour, width=3)
        d.text((box[0] + 2, max(box[1] - 14, 0)), f"{label} {score:.2f}", fill=colour)
    return im


def draw_detections(items, dets, out_dir, label, limit=12):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for it in items[:limit]:
        img = load_rgb(it["path"])
        im = draw_boxes(img, [(g, 1.0) for g in it["boxes"]], (0, 200, 0), "GT")
        im = draw_boxes(np.asarray(im), dets.get(it["path"], []), (255, 60, 60), label)
        im.save(out_dir / (Path(it["path"]).stem + ".jpg"))
    print("visuals ->", out_dir)


def hardest_images(items, k=3):
    """Most clustered (GT count) + most specular glare = the assessment's
    3 challenging test images."""
    scored = []
    for it in items:
        glare_frac = float(specular_mask(load_rgb(it["path"])).mean())
        scored.append((len(it["boxes"]) + 20 * glare_frac, it))
    return [it for _, it in sorted(scored, key=lambda t: -t[0])[:k]]


def side_by_side(data, out):
    out = Path(out)
    test = load_split(data, "test")
    cnn = json.loads((out / "yolo_detections.json").read_text())
    trf = json.loads((out / "rtdetr_detections.json").read_text())
    vis = out / "side_by_side"; vis.mkdir(exist_ok=True)
    for n, it in enumerate(hardest_images(test, 3), 1):
        img = load_rgb(it["path"])
        left = draw_boxes(img, [(tuple(b), s) for b, s in cnn[it["path"]]],
                          (255, 60, 60), "YOLO")
        right = draw_boxes(img, [(tuple(b), s) for b, s in trf[it["path"]]],
                           (60, 120, 255), "RT-DETR")
        canvas = Image.new("RGB", (left.width + right.width + 8,
                                   max(left.height, right.height) + 22), "white")
        d = ImageDraw.Draw(canvas)
        d.text((4, 4), "CNN (YOLO)  |  green = ground truth", fill="black")
        d.text((left.width + 12, 4), "Transformer (RT-DETR)", fill="black")
        gt_left = draw_boxes(np.asarray(left), [(g, 1.0) for g in it["boxes"]], (0, 200, 0), "GT")
        gt_right = draw_boxes(np.asarray(right), [(g, 1.0) for g in it["boxes"]], (0, 200, 0), "GT")
        canvas.paste(gt_left, (0, 22)); canvas.paste(gt_right, (left.width + 8, 22))
        path = vis / f"challenging_{n}_{Path(it['path']).stem}.jpg"
        canvas.save(path); print("side-by-side ->", path)


# --------------------------------------------------------------------------- #
# Benchmark table (exact assessment format)
# --------------------------------------------------------------------------- #
def benchmark_table(out):
    out = Path(out)
    rows = [
        ("Classical ML (Sliding Window + HOG/SVM)", "classical"),
        ("Deep CNN Detector (YOLO / Faster R-CNN)", "yolo"),
        ("Vision Transformer Detector (RT-DETR / DETR)", "rtdetr"),
    ]
    cols = ["Detector Paradigm", "mAP@0.50", "mAP@0.50:0.95", "APsmall",
            "APlarge", "False Positives / Image", "Inference Speed (FPS)"]
    table = []
    for label, stage in rows:
        f = out / f"{stage}_metrics.json"
        m = json.loads(f.read_text()) if f.exists() else {}
        table.append([label] + [
            (f"{m[c]:.4f}" if isinstance(m.get(c), (int, float)) and not math.isnan(m[c])
             else "run stage first") for c in cols[1:]])
    with open(out / "benchmark_table.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(cols); w.writerows(table)
    print(" | ".join(cols))
    for r in table:
        print(" | ".join(r))
    print("saved ->", out / "benchmark_table.csv")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["manual", "classical", "yolo", "rtdetr", "compare"])
    ap.add_argument("--data", default="dataset", help="dataset root (YOLO layout)")
    ap.add_argument("--out", default="runs", help="output directory")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=1024,
                    help="1024 keeps <32x32 ulcers alive; drop to 640 if GPU is small")
    args = ap.parse_args()

    if args.stage == "manual":
        manual_verification()
    elif args.stage == "classical":
        run_classical(args.data, args.out)
    elif args.stage in ("yolo", "rtdetr"):
        run_ultralytics(args.stage, args.data, args.out, args.epochs, args.imgsz)
    elif args.stage == "compare":
        side_by_side(args.data, args.out)
        benchmark_table(args.out)


if __name__ == "__main__":
    main()
