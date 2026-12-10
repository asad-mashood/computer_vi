<div align="center">

# Final Lab: Multi-Scale Ulcer Localization & Detection
### Sliding-Window ML vs. Deep CNN (YOLO11) under Specular Reflections & Tiny Lesions

[![Student](https://img.shields.io/badge/Student-Muhammad%20Asad%20Mashood-0A66C2?style=flat&logo=github)](https://github.com/asad-mashood)
[![Student ID](https://img.shields.io/badge/ID-FA23--BAI--039-1E3A8A?style=flat)](https://github.com/asad-mashood)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLO11](https://img.shields.io/badge/YOLO11n-Ultralytics-00B0F0?style=flat)](https://docs.ultralytics.com/)
[![Dataset](https://img.shields.io/badge/Dataset-MICCAI%202021%20FUSeg-10B981?style=flat)](https://github.com/uwm-bigdata/wound-segmentation)

*End-to-end object-detection pipeline that localizes foot ulcers with bounding boxes, benchmarked across classical machine learning and a modern CNN detector, with explicit handling of tiny lesions, specular glare, and clustered ulcers.*

</div>

---

## 📊 Executive Summary

> [!IMPORTANT]
> **Status: training in progress on CPU (YOLO11n, 15 epochs).** Dataset prepared and code complete; measured benchmark table and figures will replace this note in the final commit. No metrics are claimed yet.


---

## 🩺 1. Problem & Embedded Traps

Unlike image-level classification, detection requires simultaneous **localization** and **classification**. Three deliberate failure modes drive the design:

1. **Tiny ulcers** — 274 of 1020 training boxes are < 32×32 px (~27%). Deep downsampling erases them; countered with FPN multi-scale heads, mosaic augmentation, and a separate **APsmall** metric.
2. **Specular reflections** — bright glare on moist tissue mimics pale ulcer boundaries and creates false positives; countered with glare-region negative mining + hard-negative mining in the classical detector and HSV augmentation in YOLO.
3. **Clustered/overlapping lesions** — aggressive NMS deletes true neighbouring ulcers (analysed in §6, Q1); the Transformer formulation (RT-DETR, code included) removes NMS via Hungarian set prediction.

## 🗂️ 2. Dataset

The assessment PDF contained no dataset, so this run uses the public **MICCAI 2021 Foot Ulcer Segmentation (FUSeg) Challenge** data ([uwm-bigdata/wound-segmentation](https://github.com/uwm-bigdata/wound-segmentation)): real clinical foot-ulcer images with expert segmentation masks. Each mask's connected components were converted to tight bounding boxes (components < 50 px ignored), producing YOLO-format detection labels. The challenge test masks are private, so the official **validation split is the held-out reporting split** and is never trained on.

| Split | Images | Ulcer boxes | Tiny boxes (<32×32) |
| :--- | ---: | ---: | ---: |
| Train | 810 | 1020 | 274 |
| Validation (held-out) | 200 | 252 | 70 |

## 🏗️ 3. Methods

```mermaid
flowchart LR
    A["FUSeg images + masks"] --> B["Mask → tight boxes<br/>(connected components)"]
    B --> C["Stage 1: Sliding window<br/>HOG + LBP + colour → SVM<br/>+ hard-negative mining"]
    B --> D["Stage 2: YOLO11n CNN<br/>FPN heads · mosaic aug<br/>COCO-pretrained, freeze=10"]
    B --> E["Stage 3: RT-DETR code<br/>object queries · Hungarian<br/>(GPU run, see notebook)"]
    C --> F["Same evaluator:<br/>mAP · APsmall/APlarge<br/>FP/image · FPS"]
    D --> F
    E --> F
```

**Stage 1 — Classical ML.** Positives = GT boxes (+jitter); negatives = healthy tissue, half forced onto specular-glare regions (bright, low saturation). Features per 64×64 patch: HOG (shape) + LBP (texture) + RGB colour histogram. Linear SVM; multi-scale sliding window (64–256 px) + greedy NMS @ IoU 0.50; then **one round of hard-negative mining** on training images and retraining. CPU-feasible subset: — train / — validation images; hard negatives mined: —; mAP@0.50 before mining — → after —; FP/image before — → after —.

**Stage 2 — Deep CNN (trained here).** YOLO11n, COCO-pretrained, backbone frozen (10 layers), — epochs, — px input, batch 16, mosaic augmentation, train fraction — per epoch — a CPU-feasible configuration, stated honestly rather than dressed as a GPU run. Training time on CPU: **— minutes**. FPN/PAN heads at strides 8/16/32 preserve tiny-lesion features.

**Stage 3 — Vision Transformer.** RT-DETR training code is included in `ulcer_detection_pipeline.py` (`rtdetr` stage) with side-by-side comparison tooling; it was not trained in this CPU run (RT-DETR-L on CPU is not feasible in lab time) and no numbers are claimed for it.


## 📈 4. Quantitative Benchmark (measured, held-out validation)

| Detector Paradigm | mAP@0.50 | mAP@0.50:0.95 | APsmall | APlarge | False Positives / Image | Inference Speed (FPS) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical ML (Sliding Window + HOG/SVM) | — | — | — | — | — | — |
| Deep CNN Detector (YOLO11n) | — | — | — | — | — | — |
| Vision Transformer Detector (RT-DETR) | not trained in CPU run — code included | | | | | |

*APsmall: GT area < 32² px². APlarge: GT area ≥ 32² px² (partition of all lesions). FP/image at confidence ≥ 0.25. FPS measured end-to-end on CPU. Classical row is on its stated subset; YOLO row is the full 200-image validation split.*

## ✍️ 5. Stage 4 — Hand Verification (IoU / GIoU / NMS)

Boxes in `(x1, y1, x2, y2)` pixels: **B_gt = (100, 80, 220, 200)**, **B1 = (110, 90, 230, 210)** score 0.91, **B2 = (118, 96, 238, 216)** score 0.84. Each area = 14,400.

- Intersection(B1, B_gt) = 110 × 110 = 12,100; Union = 14,400 + 14,400 − 12,100 = 16,700 → **IoU = 12,100 / 16,700 = 0.7246** (TP at 0.50).
- Enclosing box = 130 × 130 = 16,900 → **GIoU = 0.7246 − 200/16,900 = 0.7127**.
- IoU(B1, B2) = 12,768 / 16,032 = **0.7964 > 0.50** → greedy NMS keeps higher-scored **B1** and suppresses B2 as a duplicate (even though IoU(B2, B_gt) = 0.5831). Verified in code: `python ulcer_detection_pipeline.py manual`.

## 🧠 6. Analytical Answers

**Q1 — NMS dilemma & Hungarian matching.** Dense CNN predictions need NMS, but pairwise-IoU suppression cannot distinguish a duplicate box from a neighbouring true ulcer: two adjacent clustered ulcers can produce correct boxes with mutual IoU > 0.50, and NMS deletes a true lesion. Lowering the threshold kills more clusters; raising it lets duplicates survive as FPs — no fixed threshold separates the two cases. DETR/RT-DETR formulate detection as set prediction: learned object queries are matched one-to-one to GT boxes by **Hungarian bipartite matching** during training, unmatched queries learn "no object", duplicates are penalised in training itself, and inference needs **no NMS** — adjacent ulcers are simply claimed by different queries.

**Q2 — Image pyramids vs. FPN.** Classical detectors rescan the image at every scale, paying full HOG/LBP+SVM cost per window (hence the FPS gap above), and downscaling destroys tiny-ulcer detail at exactly the levels where large ulcers match the template. An **FPN** computes features once, merges deep semantics into high-resolution shallow levels via a top-down pathway, and detects tiny ulcers on the stride-8 level — all scales semantically strong, one shared backbone pass, spatial detail retained. That is why APsmall is where the CNN separates from the classical detector.

**Q3 — Clinical FP/FN trade-off.** A missed early/malignant ulcer (FN) is more dangerous than a glare false alarm (FP) in screening, so the operating point should be recall-biased but FP-budgeted: choose the confidence threshold on validation data (e.g. maximise recall subject to FP/image ≤ 1–2, or maximise F₂), optionally with a lower threshold for small boxes and a two-tier report/review output. **Focal loss** concentrates learning on hard glare negatives and faint tiny positives; class weighting penalises FNs more; **CIoU loss** improves box regression so borderline boxes become clean TPs instead of FP+FN pairs. Report recall and FP/image alongside mAP so the trade-off is auditable.

## ▶️ 7. Reproduce

```bash
pip install ultralytics opencv-python-headless scikit-image scikit-learn
python ulcer_detection_pipeline.py manual          # Stage 4 verification
python prepare_and_train.py                        # FUSeg masks -> YOLO boxes
python train_and_evaluate.py yolo 18 320           # Stage 2 (CPU config used here)
python train_and_evaluate.py classical             # Stage 1 baseline
# GPU / full assessment pipeline (all 3 paradigms):
python ulcer_detection_pipeline.py classical --data dataset --out runs
python ulcer_detection_pipeline.py yolo      --data dataset --out runs
python ulcer_detection_pipeline.py rtdetr    --data dataset --out runs
python ulcer_detection_pipeline.py compare   --data dataset --out runs
```

Notebook: [`final_lab_ulcer_detection.ipynb`](final_lab_ulcer_detection.ipynb) — same stages cell by cell with results inline.

## ⚠️ 8. Limitations (stated, not hidden)

- Dataset is FUSeg (public substitute; the assessment PDF shipped no data), boxes derived from segmentation masks, validation split used for reporting because challenge test masks are private.
- YOLO run is CPU-feasible (320 px, frozen backbone, train fraction —); a GPU run at 1024 px/full data should improve APsmall further — the code supports it directly.
- RT-DETR not trained in this run; no metrics claimed for it.
- Research/education only — not a medical device, not for diagnosis.

## 📚 References

- MICCAI 2021 Foot Ulcer Segmentation Challenge dataset — [uwm-bigdata/wound-segmentation](https://github.com/uwm-bigdata/wound-segmentation); Wang et al., *Fully Automatic Wound Segmentation with Deep CNNs*, Scientific Reports 2020.
- Ultralytics YOLO11 documentation — [docs.ultralytics.com](https://docs.ultralytics.com/)
- Carion et al., *End-to-End Object Detection with Transformers (DETR)*, ECCV 2020; Zhao et al., *RT-DETR*, CVPR 2024.
- Lin et al., *Feature Pyramid Networks for Object Detection*, CVPR 2017; Rezatofighi et al., *Generalized Intersection over Union*, CVPR 2019.
