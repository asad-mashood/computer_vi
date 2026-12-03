<div align="center">

# Lab 13: Vision Transformer (ViT) vs. CNN
### Inductive Bias, Patch Shuffling & Self-Attention Dynamics

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/asad-mashood/computer_vi/blob/master/lab_13/Lab13_ViT_vs_CNN_FA23-BAI-039.ipynb)
[![Student](https://img.shields.io/badge/Student-Muhammad%20Asad%20Mashood-0A66C2?style=flat&logo=github)](https://github.com/asad-mashood)
[![Student ID](https://img.shields.io/badge/ID-FA23--BAI--039-1E3A8A?style=flat)](https://github.com/asad-mashood)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu130-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-CIFAR--10%20(4--Class)-10B981?style=flat)](https://www.cs.toronto.edu/~kriz/cifar.html)
[![Device](https://img.shields.io/badge/Compute-CUDA%20GPU-76B900?style=flat&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-zone)
[![License](https://img.shields.io/badge/License-MIT-6B7280?style=flat)](../LICENSE)

*An empirical investigation contrasting **spatial locality bias in Convolutional Neural Networks** against **global token-based self-attention in Vision Transformers** under controlled patch-permutation stress tests.*

</div>

---

## 📊 Executive Summary

> [!IMPORTANT]
> **Headline Finding:** On clean $32 \times 32$ CIFAR-10 images, the **CNN** outperforms the **Mini-ViT** (**77.20%** vs. **69.60%**) thanks to strong local translation equivariance on small datasets ($2{,}000$ training samples). However, under a **$4 \times 4$ patch-shuffling test**, the CNN collapses by **23.40 percentage points** ($77.20\% \to 53.80\%$), whereas the Mini-ViT drops by only **0.80 percentage points** ($69.60\% \to 68.80\%$). Removing positional embeddings (`E_pos = 0`) makes the Mini-ViT mathematically permutation-invariant ($69.60\% \to 69.60\%$, max logit delta $= 9.54 \times 10^{-7}$).

<div align="center">
  <img src="figures/summary_dashboard.png" alt="Lab 13 One-Figure Summary Dashboard" width="100%" />
  <p><em>Figure 1: Unified benchmark dashboard summarizing clean vs. shuffled accuracy, training dynamics, granularity sweep, and learned representations.</em></p>
</div>

---

## ⚙️ 1. Experimental Protocol & Reproducibility

All experimental parameters are deterministically anchored to registration number **FA23-BAI-039**:

| Configuration Parameter | Derivation / Setting | Value |
| :--- | :--- | :--- |
| **Student & Registration ID** | Academic Identifier | Muhammad Asad Mashood (`FA23-BAI-039`) |
| **Derived Digits ($d_1, d_2$)** | Last two non-zero digits of `039` | $d_1 = 3$, $d_2 = 9$ |
| **Random Seed** | $(d_1 \times 10) + d_2$ | `39` |
| **Target Classes (4-Class Subset)** | Stratified CIFAR-10 slice | `airplane`, `automobile`, `bird`, `cat` |
| **Dataset Split** | Balanced sampling across all 4 classes | `2,000` Train / `500` Test ($32 \times 32$ RGB) |
| **Training Hyperparameters** | Identical for CNN & Mini-ViT (`cuda`) | `10` Epochs, Batch Size `64`, `lr = 1e-3`, Weight Decay `1e-4` |
| **Primary Spatial Corruption** | Non-overlapping patch permutation | $4 \times 4$ grid ($8 \times 8$ px blocks) |

<div align="center">
  <img src="figures/dataset_gallery.png" alt="CIFAR-10 4-Class Dataset Gallery" width="92%" />
  <p><em>Figure 2: Stratified sample gallery showing 8 training instances per target class from the CIFAR-10 subset.</em></p>
</div>

---

## 🏗️ 2. Model Architectures Compared

```mermaid
flowchart LR
    X["Input Image<br/>3 × 32 × 32"]

    subgraph Model_A ["Model A: 3-Block CNN (101,444 params)"]
        direction LR
        C1["Conv 3×3 (3→32)<br/>ReLU + MaxPool 2×2"] --> C2["Conv 3×3 (32→64)<br/>ReLU + MaxPool 2×2"]
        C2 --> C3["Conv 3×3 (64→128)<br/>ReLU + MaxPool 2×2"]
        C3 --> CF["Flatten (2048)<br/>Linear → 4 logits"]
    end

    subgraph Model_B ["Model B: Mini-ViT (29,284 params)"]
        direction LR
        P1["PatchEmbed 4×4<br/>64 tokens × D=32"] --> P2["Prepend [CLS] + E_pos<br/>(65 × 32)"]
        P2 --> P3["2× Transformer Encoder<br/>(2 Heads, MLP×4, GELU)"]
        P3 --> PF["LayerNorm([CLS])<br/>Linear → 4 logits"]
    end

    X --> Model_A
    X --> Model_B
```

| Architectural Aspect | Model A (`CNN`) | Model B (`Mini-ViT`) | Model B Ablation (`E_pos = 0`) |
| :--- | :---: | :---: | :---: |
| **Trainable Parameters** | **101,444** | **29,284** | 27,204 (pos embed frozen to `0`) |
| **Training Time (10 Epochs, GPU)** | `5.40 s` | `2.69 s` | `—` |
| **Token / Spatial Structure** | Hierarchical $3\times3$ convolutions | $64$ patches ($4\times4$ px) + `[CLS]` | Unordered bag of $64$ patches |
| **Inductive Bias** | Strong local spatial equivariance | Minimal (learned global attention) | Purely permutation-invariant set |

---

## 🧪 3. Controlled Experiment: Clean vs. Patch-Shuffled Test Set

Test images are evaluated both intact (**Test Set 1**) and after shuffling the $4 \times 4$ grid of $8 \times 8$ pixel patches (**Test Set 2**).

### 3.1 Headline Benchmark Table

| Metric (`seed = 39`, `device = cuda`) | Model A (CNN) | Model B (Mini-ViT) | Winner / Advantage |
| :--- | :---: | :---: | :---: |
| **Total Trainable Parameters** | `101,444` | **`29,284`** | Mini-ViT ($3.46\times$ lighter) |
| **Training Time (10 Epochs)** | `5.40 s` | **`2.69 s`** | Mini-ViT ($2.01\times$ faster) |
| **Accuracy on Original Test Set (%)** | **77.20%** | 69.60% | CNN (`+7.60 pts`) |
| **Accuracy on Patch-Shuffled Test Set (%)** | 53.80% | **68.80%** | Mini-ViT (`+15.00 pts`) |
| **Accuracy Drop ($\Delta\%$)** | `23.40 pts` | **`0.80 pts`** | **Mini-ViT ($29.25\times$ more stable)** |

<div align="center">
  <img src="figures/shuffle_examples.png" alt="Original vs 4x4 Patch-Shuffled Examples" width="90%" />
  <p><em>Figure 3: Original CIFAR-10 test images paired with their 4×4 patch-shuffled counterparts (8×8 pixel blocks).</em></p>
</div>

<div align="center">
  <img src="figures/accuracy_bars.png" alt="Accuracy Comparison Clean vs Shuffled" width="85%" />
  <p><em>Figure 4: Clean vs. patch-shuffled accuracy illustrating the CNN's 23.40% collapse versus the Mini-ViT's 0.80% resilience.</em></p>
</div>

### 3.2 Training Dynamics & Per-Class Breakdown

| Class | CNN (Original) | CNN (Shuffled) | Mini-ViT (Original) | Mini-ViT (Shuffled) |
| :--- | :---: | :---: | :---: | :---: |
| `airplane` | **77.6%** | 54.4% (`-23.2`) | 76.8% | **77.6%** (`+0.8`) |
| `automobile` | **85.6%** | 58.4% (`-27.2`) | 83.2% | **76.8%** (`-6.4`) |
| `bird` | **65.6%** | **49.6%** (`-16.0`) | 46.4% | 48.0% (`+1.6`) |
| `cat` | **80.0%** | 52.8% (`-27.2`) | 72.0% | **72.8%** (`+0.8`) |

<div align="center">
  <img src="figures/learning_curves.png" alt="Training Loss and Accuracy Curves" width="95%" />
  <p><em>Figure 5: 10-epoch training loss, training accuracy, and test accuracy trajectories for CNN, Mini-ViT, and Mini-ViT (E_pos = 0).</em></p>
</div>

<div align="center">
  <img src="figures/confusion_matrices.png" alt="Confusion Matrices Clean vs Shuffled" width="92%" />
  <p><em>Figure 6: Confusion matrices comparing class confusion before and after 4×4 patch shuffling.</em></p>
</div>

---

## 🔍 4. Robustness Sweeps & Ablation Studies

### 4.1 Multi-Seed Shuffle Stability & Granularity Sweep

Evaluated across **5 independent random shuffle permutations**, the Mini-ViT retains tight variance while the CNN degrades consistently:
* **CNN (5-Seed Mean $\pm$ Std):** **`51.96% ± 2.06%`** (`[53.8, 48.2, 52.8, 53.6, 51.4]`)
* **Mini-ViT (5-Seed Mean $\pm$ Std):** **`68.84% ± 0.32%`** (`[68.8, 69.2, 69.2, 68.6, 68.4]`)

| Shuffle Grid | Block Size | CNN Accuracy (%) | Mini-ViT Accuracy (%) | Observations |
| :---: | :---: | :---: | :---: | :--- |
| **`1×1`** *(Clean)* | `32×32 px` | **77.2%** | 69.6% | Intact global & local structure favors CNN |
| **`2×2`** | `16×16 px` | 56.8% | **67.8%** | CNN loses boundary continuity immediately |
| **`4×4`** | `8×8 px` | 53.8% | **68.8%** | Mini-ViT stays within $0.8\text{ pts}$ of clean baseline |
| **`8×8`** | `4×4 px` | 50.2% | **69.0%** | Matches exact ViT patch size — intact tokens |
| **`16×16`** | `2×2 px` | 41.0% | **45.6%** | Sub-patch destruction corrupts local patch embeddings |

<div align="center">
  <img src="figures/granularity_sweep.png" alt="Shuffle Granularity Sweep" width="85%" />
  <p><em>Figure 7: Accuracy degradation across progressively finer spatial shuffling grids (1×1 to 16×16).</em></p>
</div>

### 4.2 Positional Embedding Ablation (`E_pos = 0`)

When positional embeddings are zeroed out (`E_pos = 0`):
* **Clean Accuracy:** `69.60%` | **Shuffled Accuracy:** `69.60%`
* **Maximum Logit Difference under Patch Permutation:** **`9.54 × 10⁻⁷`** (floating-point zero)

> [!TIP]
> Because `MiniViT` processes $4\times4$ patches with an $8\times8$ stride-4 projection and self-attention contains no intrinsic spatial coordinate awareness, setting `E_pos = 0` turns the transformer into an exact set processor (symmetric under any permutation of its $64$ patch tokens).

---

## 🧠 5. Mechanistic Interpretability & Feature Visualizations

### 5.1 How the ViT Sees & Attends

<div align="center">
  <img src="figures/vit_patchify.png" alt="ViT 4x4 Patchification" width="90%" />
  <p><em>Figure 8: Decomposition of a 32×32 image into 64 non-overlapping 4×4 patch tokens processed by PatchEmbed.</em></p>
</div>

<div align="center">
  <img src="figures/cls_attention.png" alt="CLS Token Attention Maps" width="92%" />
  <p><em>Figure 9: [CLS] token attention heatmaps overlaid on original images showing global semantic focus.</em></p>
</div>

<div align="center">
  <img src="figures/vit_attention_all_heads.png" alt="All ViT Heads and 65x65 Matrix" width="92%" />
  <p><em>Figure 10: Layer-by-layer, head-by-head self-attention distributions and the full 65×65 token attention matrix.</em></p>
</div>

<div align="center">
  <img src="figures/pos_embed_similarity.png" alt="Positional Embedding Cosine Similarity" width="82%" />
  <p><em>Figure 11: Cosine similarity of learned positional embeddings (E_pos) across spatial patch coordinates.</em></p>
</div>

### 5.2 CNN Spatial Filters, Feature Maps & Grad-CAM

<div align="center">
  <img src="figures/learned_filters.png" alt="CNN Conv1 vs ViT Patch Filters" width="90%" />
  <p><em>Figure 12: Learned first-layer CNN 3×3 convolutional kernels compared against ViT 4×4 patch-embedding filters.</em></p>
</div>

<div align="center">
  <img src="figures/cnn_feature_maps.png" alt="CNN Feature Maps Original vs Shuffled" width="90%" />
  <p><em>Figure 13: Intermediate activations across CNN Blocks 1–3 illustrating artificial seam responses on patch-shuffled inputs.</em></p>
</div>

<div align="center">
  <img src="figures/cnn_gradcam.png" alt="CNN Grad-CAM Localization" width="90%" />
  <p><em>Figure 14: Grad-CAM spatial saliency highlighting where the CNN focuses before and after patch shuffling.</em></p>
</div>

### 5.3 Confidence Calibration & Feature-Space Geometry

<div align="center">
  <img src="figures/prediction_gallery.png" alt="Prediction Gallery CNN vs ViT" width="92%" />
  <p><em>Figure 15: Qualitative prediction gallery comparing CNN and Mini-ViT classifications on clean and shuffled test samples.</em></p>
</div>

<div align="center">
  <img src="figures/confidence_hist.png" alt="Prediction Confidence Histograms" width="88%" />
  <p><em>Figure 16: Softmax confidence distributions showing how patch shuffling affects model certainty vs. correctness.</em></p>
</div>

<div align="center">
  <img src="figures/feature_pca.png" alt="PCA Feature Space Projection" width="90%" />
  <p><em>Figure 17: 2D PCA projection of penultimate feature representations illustrating cluster separation under patch shuffling.</em></p>
</div>

---

## 📐 6. Theoretical Checks & Hand-Trace Verification

### 6.1 Quadratic Self-Attention Memory Scaling
For $4 \times 4$ patches, doubling spatial resolution from $32 \times 32$ to $64 \times 64$ quadruples token count ($N = 64 \to 256$), causing self-attention matrix entries ($N^2$) to scale quadratically by **$16\times$**:

| Input Resolution | Patch Grid | Patch Tokens ($N$) | Patch-Only Attention Entries ($N^2$) | With `[CLS]` ($T = N + 1$) | Total Matrix Entries ($T^2$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$32 \times 32$** | $8 \times 8$ | `64` | `4,096` | `65` | `4,225` |
| **$64 \times 64$** | $16 \times 16$ | `256` | **`65,536`** ($\mathbf{16\times}$) | `257` | **`66,049`** ($\mathbf{15.63\times}$) |

### 6.2 Part 2 Hand-Trace Verification (`d1 = 3`, `d2 = 9`)
Using $X = \begin{bmatrix} 3 & 0 \\ 0 & 9 \\ 1 & 1 \end{bmatrix}$, $E = \begin{bmatrix} 1 & 1 \\ 2 & 0 \end{bmatrix}$, $W_Q = I_2$, $W_K = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$, and $d_k = 2$:
* **Original `E_pos` `[CLS]` softmax weights:** `[0.00001, 0.00005, 0.99989, 0.00005]`
* **Swapped `E_pos` `[CLS]` softmax weights:** `[0.00000, 0.00001, 0.99996, 0.00002]`

<div align="center">
  <img src="figures/part2_attention_heatmaps.png" alt="Part 2 Self-Attention Hand Trace Heatmaps" width="88%" />
  <p><em>Figure 18: Scaled dot-product attention heatmaps verifying the Part 2 analytical trace with original vs. swapped positional embeddings.</em></p>
</div>

---

## 📂 7. Folder Contents

```text
lab_13/
├── Lab13_ViT_vs_CNN_FA23-BAI-039.ipynb    # Executed Colab/Jupyter notebook (62 cells)
├── README.md                              # Illustrated benchmark report & theoretical analysis
├── figures/                               # 18 high-resolution diagnostic plots
├── models/
│   ├── model_A_cnn.pt                     # Trained 3-block CNN checkpoint (101,444 params)
│   ├── model_B_mini_vit.pt                # Trained Mini-ViT checkpoint (29,284 params)
│   └── model_B_mini_vit_no_pos.pt         # Ablated Mini-ViT checkpoint (E_pos = 0)
└── results/
    ├── metrics.json                       # Full telemetry & 5-seed robustness outputs
    ├── results_table.csv / .md            # Core CNN vs Mini-ViT comparison summary
    ├── granularity_sweep.csv              # 1×1 through 16×16 shuffle accuracy sweep
    ├── per_class_accuracy.csv             # Per-class clean vs shuffled breakdown
    └── training_history.csv               # 10-epoch loss & accuracy logs
```
