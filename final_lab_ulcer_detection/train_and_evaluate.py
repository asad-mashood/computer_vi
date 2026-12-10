#!/usr/bin/env python3
"""Train YOLO11n (CPU) + classical HOG/LBP+SVM baseline on FUSeg-derived
ulcer detection data; evaluate both with the same evaluator; save metrics,
loss curves and prediction figures."""
import json, time, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import ulcer_detection_pipeline as U

DATA = ROOT / "dataset"
RESULTS = ROOT / "results"; FIG = ROOT / "figures"
RESULTS.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

def train_yolo(epochs=18, imgsz=320, fraction=0.4):
    from ultralytics import YOLO
    model = YOLO(str(ROOT / "yolo11n.pt"))
    t0 = time.time()
    res = model.train(
        data=str(DATA / "data.yaml"), epochs=epochs, imgsz=imgsz, batch=16, fraction=fraction,
        freeze=10, mosaic=1.0, copy_paste=0.0, close_mosaic=5,
        patience=12, seed=42, workers=2, device="cpu", amp=False,
        project=str(ROOT / "runs"), name="yolo11n_ulcer", exist_ok=True,
        plots=True, verbose=True,
    )
    train_min = (time.time() - t0) / 60
    best = Path(res.save_dir) / "weights" / "best.pt"
    print("BEST:", best, "train_minutes:", round(train_min, 1))
    # loss curves
    try:
        U.plot_loss_curves(Path(res.save_dir) / "results.csv",
                           FIG / "yolo_loss_curves.png", "YOLO11n")
    except Exception as e:
        print("loss curve plot failed:", e)
    # evaluate on val (= held-out test for reporting; challenge test masks are private)
    items = U.load_split(str(DATA), "val")
    model = YOLO(str(best))
    dets, fps = U.ultralytics_predict(model, items)
    metrics = U.evaluate(dets, items, fps=fps)
    metrics.update({"train_minutes_cpu": round(train_min, 1), "epochs": epochs,
                    "imgsz": imgsz, "train_fraction": fraction, "weights": "yolo11n.pt (COCO pretrained, freeze=10)"})
    (RESULTS / "yolo_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    print("YOLO METRICS", json.dumps(metrics, indent=2, default=float))
    # prediction grid: 6 val images, GT green / pred red
    grid_items = items[:6]
    tiles = []
    for it in grid_items:
        img = U.load_rgb(it["path"])
        im = U.draw_boxes(img, [(g, 1.0) for g in it["boxes"]], (0, 200, 0), "GT")
        im = U.draw_boxes(np.asarray(im), dets[it["path"]], (255, 60, 60), "YOLO")
        tiles.append(im.resize((384, 384)))
    canvas = Image.new("RGB", (384 * 3, 384 * 2), "white")
    for i, t in enumerate(tiles):
        canvas.paste(t, ((i % 3) * 384, (i // 3) * 384))
    canvas.save(FIG / "yolo_predictions_val.png")
    return metrics

def train_classical(max_train=200, max_test=50):
    """HOG+LBP+colour SVM, sliding window, hard-negative mining (subset for CPU)."""
    U.WINDOW_SIZES = [64, 96, 128, 192, 256]
    train = U.load_split(str(DATA), "train")[:max_train]
    test = U.load_split(str(DATA), "val")[:max_test]
    X, y = U.build_training_patches(train, neg_per_img=4)
    print("classical patches", X.shape, "pos", int((y == 1).sum()))
    scaler, clf = U.train_svm(X, y)
    def predict(items, scaler, clf):
        dets, t0 = {}, time.time()
        for it in items:
            dets[it["path"]] = U.sliding_window_detect(U.load_rgb(it["path"]), scaler, clf)
        return dets, len(items) / max(time.time() - t0, 1e-9)
    dets, fps = predict(test, scaler, clf)
    m_before = U.evaluate(dets, test, fps=fps)
    # hard negative mining on train subset
    hard = []
    for it in train[:80]:
        img = U.load_rgb(it["path"])
        for box, score in U.sliding_window_detect(img, scaler, clf):
            if score >= 0.5 and all(U.iou(box, g) < 0.30 for g in it["boxes"]):
                p = U.crop(img, box)
                if p is not None:
                    hard.append(U.patch_features(p))
    print("hard negatives", len(hard))
    if hard:
        X2 = np.vstack([X, np.array(hard)])
        y2 = np.concatenate([y, np.zeros(len(hard), dtype=int)])
        scaler, clf = U.train_svm(X2, y2)
        dets, fps = predict(test, scaler, clf)
    metrics = U.evaluate(dets, test, fps=fps)
    metrics.update({"subset_train_images": len(train), "subset_test_images": len(test),
                    "hard_negatives_mined": len(hard),
                    "mAP@0.50_before_mining": m_before["mAP@0.50"],
                    "FP_per_image_before_mining": m_before["False Positives / Image"]})
    (RESULTS / "classical_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    print("CLASSICAL METRICS", json.dumps(metrics, indent=2, default=float))
    return metrics

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("yolo", "all"):
        train_yolo(epochs=int(sys.argv[2]) if len(sys.argv) > 2 else 30,
                   imgsz=int(sys.argv[3]) if len(sys.argv) > 3 else 384)
    if which in ("classical", "all"):
        train_classical()
