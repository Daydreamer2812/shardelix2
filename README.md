<div align="center">

<img src="docs/assets/shardelix-mark.svg" width="92" height="92" alt="Shardelix2 logo">

# Shardelix2

**A 3-scale neuro-symbolic engine for blind image, document, and archaeological fragment reassembly**

Reconstruct shuffled, rotated, noisy, JPEG-compressed, and rim-eroded fragments
by fusing **7 multi-scale ONNX neural models**, a **global set-to-grid Transformer**,
an **Immerkær 2D wavelet noise gate**, and a **C++20 `fl_cycle_bp` graph kernel** —
100% blind, with zero ground-truth or reference leakage.

[![Edition](https://img.shields.io/badge/edition-Shardelix2%20(V5%20Pyramid)-2563eb?style=flat-square)](https://github.com/Daydreamer2812/shardelix2)
[![License: MIT](https://img.shields.io/badge/license-MIT-139b85?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%20CUDA%2012.4-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](requirements-sota.txt)
[![ONNX Models](https://img.shields.io/badge/ONNX%20Suite-7%20Models-005ced?style=flat-square&logo=onnx)](#model-zoo-weights)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20fl__cycle__bp-00599c?style=flat-square&logo=cplusplus)](cpp/core.cpp)
[![Tests](https://img.shields.io/badge/Tests-184%2F184%20PASS-16a34a?style=flat-square)](tests/)

[Why Shardelix2](#-why-shardelix2-differs-from-shardelix-v1) ·
[Architecture](#-architecture) ·
[Model Zoo](#model-zoo-weights) ·
[Benchmarks](#-benchmarks) ·
[Quick Start](#-quick-start) ·
[Project Structure](#-project-structure)

<br>

![Shardelix2 photographic reconstruction showcase](docs/assets/shardelix-photo-showcase.webp)

*Reference photographic reconstruction from the underlying engine core. All Shardelix2 V5 holdout benchmarks below are evaluated independently on unseen test splits with zero training overlap.*

</div>

---

## Overview

**Shardelix2** is a ground-up **neuro-symbolic reassembly framework**, cleanly separated from the original **Shardelix V1** (classical-only) project. Classical boundary metrics excel on crisp digital cuts, yet collapse when fragments suffer sensor noise ($\sigma = 18\text{–}26$), heavy JPEG compression ($Q = 35\text{–}55$), vertical scan jitter, foreign distractors, or physical rim abrasion (e.g., Renaissance frescoes in DAFNE).

Shardelix2 solves this without sacrificing clean-image precision or speed:

| Domain | Challenges handled blindly | Shardelix2 mechanism |
| :--- | :--- | :--- |
| **Noisy & compressed 2D grids** | Heavy Gaussian noise, JPEG ringing, small `28×28` tiles, quarter-turns | 3-scale ONNX fusion (`SeamDualEncoder` + `CrossAttentionSeamNet` + `GlobalCanvasCoViT` + `JPDVTGlobalLayoutViT`) + C++20 `fl_cycle_bp` |
| **Clean digital images** | Exact pixel cuts, high-frequency foliage/gravel textures | Immerkær (1996) 2D wavelet sensor keeps exact 1-px classical MGC3 (`0.00%` regression on clean Cho-432) |
| **Shredded documents (OCR-free)** | Dense 10-pt text, 180° flips, noise $\sigma=28$, `±1 px` scan jitter | High-resolution ink-weighted sliding-window reranker (`32×12` windows) + ATSP / Or-opt |
| **Eroded frescoes & irregular shards** | 1–8 px rim loss, tint shifts, foreign distractor pieces, continuous `SE(2)` | `FastHeteroscedasticRimOutpainter` (RGB + $\sigma^2$) + ConvNeXt-Tiny semantic distractor gate + `FactorGraphSE2` |

---

## Why Shardelix2 Differs from Shardelix V1

**Shardelix2** is not a minor parameter tune on top of Shardelix V1 — it replaces the single-scale classical bottleneck with a **multi-scale learned + geometric pyramid** trained on **934 curated multi-domain images**:

| Capability | Shardelix V1 (Legacy Classical) | **Shardelix2 (V5 Neuro-Symbolic)** |
| :--- | :--- | :--- |
| **Receptive field** | `1–3 px` border profile only (`MGC` / `L1`) | **3 scales**: `12 px` micro-seam + `32×64` joined canvas + global `N`-piece Set Transformer |
| **Candidate retrieval** | Classical `MGC` top-K only | **3-way union**: `MGC3` $\cup$ `SeamDualEncoder` (`InfoNCE`) $\cup$ `WholeTileRetriever` |
| **Clean vs. noisy routing** | None / heuristic edge variance | **Immerkær (1996) 2D diagonal wavelet sensor** (`0.17–0.45` clean vs. `11.4–21.0` noisy) |
| **Flat / ambiguous regions** | Greedy mean-color tie-breaking | **`GlobalCanvasCoViT`** (`ConvNeXt-T` + 2D ViT) + **`JPDVTGlobalLayoutViT`** (co-gravity & 2D pose) |
| **2×2 cycle belief propagation** | Pure Python (slow at 432+ tiles) | **Native C++20 `fl_cycle_bp`** in `_fl_core.dll` (**`36.85 ms`** for 432 tiles, `top_k=6`, 3 iters) |
| **Document strip matching** | Classical fractional $\mathcal{L}_{0.5}$ only | **Ink-weighted sliding-window neural reranker** with `±1 px` jitter tolerance |
| **Eroded frescoes (`DAFNE`)** | EDT / Telea fill, no distractor filter | **Heteroscedastic rim outpainter** + **pretrained `ConvNeXt-T` semantic distractor gate** |
| **Pretrained weights** | `0` learned models | **7 exported ONNX Runtime models** + PyTorch EMA checkpoint included in `weights/` |

---

## Architecture

```mermaid
flowchart TB
    Input["Shuffled Fragments (Strict Blind Firewall)"] --> Sensor{"Immerkær 2D Wavelet Noise Gate (sigma_hat)"}

    Sensor -->|"Clean digital (sigma_hat < 2.8)"| CleanPath["Tier 1: Exact 1-px Classical MGC3"]
    Sensor -->|"Degraded / noisy / eroded (sigma_hat >= 2.8)"| Pyramid

    subgraph Pyramid ["3-Scale Neuro-Symbolic Pyramid (Single-Pass ONNX Fusion)"]
        direction TB
        S1["Scale 1 · Micro (12 px strip): SeamDualEncoder + CrossAttentionSeamNet V4 (18-ch Physics)"]
        S2["Scale 2 · Meso (32×64 canvas): WholeTileRetriever + GlobalCanvasCoViT (ConvNeXt + 2D ViT)"]
        S3["Scale 3 · Macro (All N pieces): JPDVTGlobalLayoutViT (Co-Gravity + 2D Spatial Flow)"]
        S1 --> Fuse["Anti-Leapfrog Cost Fusion + Multi-Hypothesis Alpha"]
        S2 --> Fuse
        S3 --> Fuse
    end

    Fuse --> BP["Native C++20 fl_cycle_bp (36.85 ms / 432 tiles)"]
    CleanPath --> Refine["Consensus Solver + Line / Region / Phase / JPDVT Polish"]
    BP --> Refine

    Input -->|"Document strips"| Doc["Sliding-Window Ink Reranker → ATSP + Or-opt"]
    Input -->|"Eroded SE(2) shards"| Eroded["ConvNeXt Distractor Gate + Rim Outpainter → FactorGraphSE2"]
```

### Key Algorithmic Ideas
1. **Physics-Guided Cross-Attention Seam Network (`CrossAttentionSeamNet` V4)**: Embeds 18 symmetric opponent-color seam-physics channels directly inside the ONNX graph (`0-px` contact, `1-px` MGC, `4-px` least-squares denoising, `2–5 px` erosion-bridging, and along-seam derivative correlation) alongside a 2D ConvNeXt encoder (`dim=128`), 1D learnable positional encoding, and 2-layer pre-norm bidirectional cross-attention. Exact symmetry: `|score(A, B) - score(B, A)| = 0.00e+00`.
2. **Symmetric 180° Joined-Canvas CoViT (`GlobalCanvasCoViT`)**: Inspired by *JPDVT* (CVPR 2024) and *DiffAssemble*, evaluates the joined `32×64` canvas `[T_a | rot180(T_b)]` using an ImageNet-pretrained `ConvNeXt-Tiny` stem and 2-layer 2D Vision Transformer, plus explicit macro illumination-slope continuity physics. Exact 180° symmetry: `0.00e+00`.
3. **Anti-Leapfrog Cost Fusion**: `rerank_cost_matrix` applies a conservative unverified prior outside the 3-way candidate union so unscored rank-`(K+1)+` impostors can never leapfrog verified Top-K candidates.
4. **Zero-Regression Clean Guard**: The Immerkær (1996) 2D diagonal wavelet block-15th-percentile estimator cleanly separates textured sharp photographs (`cho_01`: $\hat{\sigma}=0.17$) from degraded/noisy inputs ($\hat{\sigma}=11.4\text{–}21.0$), locking clean digital puzzles to exact classical precision unless raw energy strictly improves.

---

## Model Zoo (`weights/`)

All 7 ONNX models (opset 17) are trained on an **NVIDIA GeForce RTX 3060 Laptop GPU (CUDA 12.4)** using a strictly **zero-leakage corpus of 934 training images** (`800` `DIV2K_train_HR` + `88` `DIV2K_valid_HR` + `25` official `DAFNE` fresco masterpieces excluding `Resurrection` + `19` even benchmark dev images + `2` repo examples) and **21 held-out validation images**:

| Model | ONNX File | Size | Params | Role & Validation Metric |
| :--- | :--- | :---: | :---: | :--- |
| **`CrossAttentionSeamNet` V4** | `sota_reranker.onnx` | `4.48 MB` | `1,132,097` | Micro-seam pair reranker (Online Hard-Negative Mining, 1.38M pairs) · `HardNegAcc = 81.21%`, `ValRer = 0.1383` |
| **`SeamDualEncoder`** | `sota_edge_encoder.onnx` | `645 KB` | `154,497` | `O(N)` single-edge retriever (Symmetric InfoNCE, 255 neg/pos) · `Val R@1 = 72.1%`, `Val R@8 = 94.3%` |
| **`WholeTileRetriever`** | `sota_tile_retriever.onnx` | `1.76 MB` | `449,137` | `O(N)` whole-tile `32×32` lighting & horizon retriever · **`Val TileR@8 = 95.7%`** |
| **`GlobalCanvasCoViT`** | `sota_global_covit.onnx` | `2.77 MB` | `686,305` | Pretrained `ConvNeXt-T` + 2D ViT on `32×64` joined canvas · **`CoViTHardAcc = 87.42%`** (`0.00e+00` sym) |
| **`JPDVTGlobalLayoutViT`** | `sota_layout_vit.onnx` | `3.27 MB` | `827,364` | Global Set-to-Grid Transformer (`P(upright)` + `(y, x)` + $\sigma^2$) · `UprightAcc = 44.3%`, `PosMAE = 0.239` |
| **`FastHeteroscedasticRimOutpainter`** | `sota_rim_outpainter.onnx` | `3.26 MB` | `843,796` | Dilated UNet predicting extrapolated RGB + uncertainty $\sigma^2$ · **`ValDAFNE_HaloMAE = 20.88/255`** |
| **`PretrainedMultiScaleBackbone`** | `sota_semantic_backbone.onnx` | `47.16 MB` | `ConvNeXt-T` | 576-D rotation-invariant semantic descriptor for blind distractor rejection |

*(PyTorch EMA checkpoint [`sota_reranker_best.pt`](weights/sota_reranker_best.pt) is also included for continued fine-tuning.)*

---

## Benchmarks

All results below are **100% blind** and measured on **unseen holdout splits** with zero training overlap (raw JSON: [`reports/sota_v5_toptier_holdout.json`](reports/sota_v5_toptier_holdout.json)). **DPA** = Direct Position Accuracy; **F1** = Neighboring Adjacency F1.

### 1. End-to-End 6-Suite Holdout Benchmark (`Shardelix2 V5` vs. `Classical V1`)

| Holdout Suite (Unseen) | Classical V1 `F1` | **Shardelix2 V5 `F1`** | Classical V1 `DPA` | **Shardelix2 V5 `DPA`** | Key Highlights |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **DAFNE Eroded Frescoes** *(3 artworks, 6×6 rotated, 1-px erosion, $\sigma=22$, JPEG 55)* | 46.11% | **81.11%** *(+35.00%)* | 28.70% | **67.59%** *(+38.89%, **2.4×**)* | `dafne_26`: **`100%`**, `dafne_27`: **`0.0% → 100.0%`**, `dafne_28`: `21.7% → 43.3% F1` |
| **DIV2K 2K Noisy Photos** *(all 12 unseen, 8×8 rotated, $\sigma=26$, JPEG 50)* | 65.55% | **82.37%** *(+16.82%)* | 51.95% | **78.39%** *(+26.44%)* | **7/12 hit `100.00%`** · `0894`: **`1.6% → 92.2% DPA`**, `0895`: **`1.6% → 100.0%`**, `0896`: **`0% → 48.4%`** |
| **Cho-432 Noisy Holdout** *(5 odd cases × 432 tiles, $\sigma=18$)* | 25.96% | **63.31%** *(**2.4×**)* | 11.07% | **44.77%** *(**4.0×**)* | `cho_05`: **`1.4% → 75.7% DPA`**, `cho_07`: **`16.4% → 69.0% DPA`**, `cho_09`: **`12.7% → 51.6% F1`** |
| **Cho-432 Clean Holdout** *(5 odd cases × 432 tiles, $\sigma=0$)* | 97.32% | **97.32%** *(0.00% drop)* | 97.78% | **97.78%** *(0.00% drop)* | **4/5 perfect `100.00%`** · `cho_01` exact `88.89%` preserved by wavelet gate |
| **LSU Document Strips** *(3 odd docs, 24 rotated strips, $\sigma=28$, JPEG 35, `±1 px` jitter)* | 95.65% | **100.00%** *(3/3)* | 0.00% | **100.00%** *(3/3)* | **3/3 perfect `100.00%`** · Clean check `100.00% → 100.00%` |
| **DAFNE Outpainter & `Resurrection_102`** *(87 genuine + 15 distractors)* | EDT MAE `23.54` | **ONNX MAE `20.94`** | — | **AUROC `88.35%`** | Uncertainty-error corr `r = 0.338` · **11/15 (73.3%) distractors flagged** |

### 2. Version Progression (Same Unseen Holdouts)

| Benchmark (Mean F1 / DPA) | Classical V1 | V3 Dual-Encoder | V4 (920 imgs) | **Shardelix2 V5 (3-Scale)** |
| :--- | :---: | :---: | :---: | :---: |
| **DAFNE Eroded (3 artworks)** | `46.11% / 28.70%` | `75.56% / 68.52%` | `77.22% / 68.52%` | **`81.11% / 67.59%`** |
| **DIV2K Noisy (first 8 unseen)** | `60.83% / 45.51%` | `80.58% / 71.48%` | `80.58% / 74.02%` | **`83.04% / 79.88%`** |
| **Cho-432 Noisy (`cho_03,05,07,09`)** | `26.67% / 13.77%` | `53.35% / 44.04%` | `61.86% / 50.87%` | **`65.00% / 52.43%`** |
| **Cho-432 Clean (`cho_01,03,05,07,09`)** | `97.32% / 97.78%` | — | *(regressed on `cho_01`)* | **`97.32% / 97.78%`** *(0% drop)* |
| **LSU Degraded Strips (3 odd)** | `95.65% / 0.00%` | **`100.00% / 100.00%`** | **`100.00% / 100.00%`** | **`100.00% / 100.00%`** |

### 3. External Baselines & Component Ablation (`7` Unseen Hard Cases)
Mean ± std across 3 unseen eroded `DAFNE` frescoes (`dafne_26..28`) + 4 hard unseen noisy `DIV2K` 2K photos (`div2k_0893..0896`), saved in [`reports/sota_v5_ablation_baselines.json`](reports/sota_v5_ablation_baselines.json):

| Method / Ablation Variant | Adjacency F1 (mean ± std) | Direct Position Acc (mean ± std) | Δ vs Gallagher (2012) |
| :--- | :---: | :---: | :---: |
| Gallagher (CVPR 2012) MGC-MST | `22.69% ± 5.03%` | `2.43% ± 3.02%` | — |
| Paikin & Tal (CVPR 2015) Best-Buddy | `29.14% ± 9.12%` | `3.67% ± 4.19%` | `+6.45 / +1.24` |
| Shardelix V1 (Classical auto-tuned) | `46.29% ± 19.93%` | `21.90% ± 34.16%` | `+23.60 / +19.47` |
| Ablation A: `+Scale-1 Micro` (DualEnc + XAttn) | `75.32% ± 26.93%` | `71.97% ± 33.88%` | `+52.63 / +69.54` |
| Ablation B: `+Scale-1+2 Meso` (+CoViT + TileRet) | `76.18% ± 29.36%` | `66.96% ± 43.05%` | `+53.49 / +64.53` |
| Ablation C: `+Scale-1+2 + C++20 fl_cycle_bp` | `76.15% ± 28.60%` | `66.96% ± 42.75%` | `+53.46 / +64.53` |
| **Full Shardelix2 V5 (+JPDVT + Full Pipeline)** | **`83.87% ± 23.69%`** | **`77.63% ± 35.19%`** | **`+61.18 / +75.20`** |

### 4. Expanded Holdout Coverage (Mean ± Std)
| Expanded Holdout Suite | Classical V1 (F1 / DPA) | **Shardelix2 V5 (F1 / DPA)** | Notes |
| :--- | :---: | :---: | :--- |
| **Cho-432 Clean (`10/10` odd, `cho_01..19`)** | `97.27% ± 4.70% / 97.59% ± 4.13%` | **`97.27% ± 4.70% / 97.59% ± 4.13%`** | Exact **`0.00%`** regression (`7/10` hit `100.00%`) |
| **LSU Degraded Strips (`7/7` odd, `σ=28, JPEG=35, ±1px`)** | `96.89% ± 1.96% / 28.57% ± 45.18%` | **`98.76% ± 1.96% / 71.43% ± 45.18%`** | **`+42.86 pts DPA`** (`5/7` hit `100.00%`; `doc03/17` remain `95.65% / 0%`) |
| **DAFNE Outpainter & `Resurrection_102`** | `23.54` Halo MAE (EDT) | **`20.94` MAE · `88.35%` AUROC** | Verified single-process, **zero OOM** |

### 5. System Validation & Performance
- **Regression Suite**: **184 / 184 unit & integration tests PASSED (`OK`)** in `293.59 s` with native C++20 `_fl_core.dll` and all 7 ONNX models enabled (re-verified `11 / 11` hybrid tests passing in `2.89 s` after the `onnx_utils.py` hardening).
- **Native C++20 `fl_cycle_bp`**: **`36.85 ms`** for `432` tiles (`1,728` directed edges, `top_k=6`, 3 iterations).
- **Immerkær Wavelet Sensor**: Clean `cho_01/03/05` score $\hat{\sigma} \in [0.17, 0.45]$; degraded/noisy suites score $\hat{\sigma} \in [11.39, 21.03]$.

<details>
<summary><strong>Reproduce the V5 document showcase & engine tests</strong></summary>

![Digital document reconstructed from 16 anonymous shuffled strips](docs/assets/shardelix-document-showcase.webp)

```powershell
$env:PYTHONPATH = "src;."
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

</details>

---

## Quick Start

All commands run directly from the repository root (`shardelix2/`).

<details>
<summary><strong>1. Environment Setup & Native C++20 Build</strong></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements-sota.txt
.\.venv\Scripts\python.exe scripts\build_native.py
```

</details>

### 2. Run with Python API
```python
from shardelix.reconstruction.solver import solve
from shardelix.hybrid import HybridPipeline, TierConfig, ExecutionTier

# Automatic V5 3-scale neuro-symbolic solving (Wavelet Gate + 7 ONNX models + C++20 fl_cycle_bp)
poses, diag = solve(pieces, shape, "grid", grid, rotations=True, auto_tune=True)

# Explicit HybridPipeline usage (set SHARDELIX_ONNX_RERANKER=off for pure classical mode)
pipe = HybridPipeline(
    TierConfig(
        tier=ExecutionTier.FULL_HYBRID,
        top_k_rerank=24,
        rerank_alpha=0.55,
        onnx_reranker_path="weights/sota_reranker.onnx",
        onnx_outpainter_path="weights/sota_rim_outpainter.onnx",
    )
)
costs = pipe.compute_tile_costs(pieces, rotations=True)
```

### 3. Re-run Benchmarks & Training
```powershell
$env:PYTHONPATH = "src;."

# 6-suite unseen holdout benchmark
.\.venv\Scripts\python.exe -u scripts\benchmark_sota_v5_toptier.py

# Train Scale-1 micro-seam (DualEncoder + CrossAttentionSeamNet V4)
.\.venv\Scripts\python.exe -u scripts\train_sota_v3_dual.py --epochs 24

# Train Scale-2 & Scale-3 macro-vision (TileRetriever + CoViT + JPDVTLayoutViT)
.\.venv\Scripts\python.exe -u scripts\train_sota_v5_covit_layout.py --epochs 22

# Train DAFNE heteroscedastic rim outpainter
.\.venv\Scripts\python.exe -u scripts\train_sota_outpainter.py --epochs 18
```

---

## Project Structure

```text
shardelix2/
├── .github/                                        # CI/CD workflows, release automation, issue & PR templates
├── src/shardelix/
│   ├── native_core.py                              # ctypes bridge to _fl_core.dll
│   ├── hybrid/
│   │   ├── onnx_utils.py                           # Bounded CUDA arena session manager & persistent CPU fallback
│   │   ├── reranker.py                             # ONNXDualEncoderRetriever, ONNXEdgeReranker, cycle_belief_propagation
│   │   ├── macro_vision.py                         # Immerkær sensor, WholeTileRetriever, GlobalCanvasCoViT, JPDVT polish
│   │   ├── strip_reranker.py                       # Sliding-window ink-weighted document strip reranker
│   │   ├── dafne_enhancer.py                       # ConvNeXt-T semantic distractor gate & curved SE(2) rescorer
│   │   ├── bridge.py                               # ONNXRimOutpainterBridge & UncertaintyEnsembleBridge
│   │   ├── factor_graph.py                         # SE(2) pose-graph optimizer with SDF & must/cannot-link constraints
│   │   └── pipeline.py · registry.py               # 3-Tier HybridPipeline & Plugin Registry
│   └── reconstruction/                             # Core solvers (solver.py, strips/ordering.py, irregular/eroded.py)
├── cpp/core.cpp                                    # C++20 kernels (fl_profiles, fl_loop_votes, fl_arc_votes, fl_cycle_bp)
├── weights/                                        # 7 exported ONNX models + PyTorch EMA checkpoint
├── scripts/                                        # Build, dataset curation, V3–V5 trainers & holdout benchmarks
├── benchmarks/                                     # Classical, DAFNE, Cho-432, LSU & stress benchmark suites
├── tests/                                          # 184 unit & integration tests (184/184 PASS)
├── reports/ · docs/ · examples/ · web/             # Verified benchmark JSONs, docs, fixtures & browser studio
├── pyproject.toml · setup.py · MANIFEST.in         # Standard Python packaging metadata
├── requirements-sota.txt · app.py                  # CUDA/ONNX dependencies & studio entry point
├── CITATION.cff · CONTRIBUTING.md · SECURITY.md    # Academic citation & governance files
├── LICENSE · .gitignore                            # MIT license & clean ignore rules
└── README.md                                       # Shardelix2 documentation
```

---

## Limitations, Reproducibility & License

- **Information-theoretic ceiling**: Uniform flat regions (e.g., blank sky or dark plaster walls) degraded by heavy sensor noise (`dafne_28`, `div2k_0890`, `div2k_0898`) carry little local boundary mutual information. Global layout priors improve placement, but full recovery on zero-texture regions remains fundamentally ambiguous.
- **Bounded GPU memory & zero-OOM execution**: All ONNX Runtime sessions (`reranker.py`, `macro_vision.py`, `strip_reranker.py`, `dafne_enhancer.py`, `bridge.py`) are routed through `onnx_utils.py` with `kSameAsRequested` CUDA arenas, `chunk=128` batching, and persistent CPU fallback—verified single-process zero-OOM on a 6 GB RTX 3060 Laptop GPU across all suites including `DAFNE Outpainter` and `Resurrection_102`.
- **Research inspiration**: *JPDVT* (CVPR 2024), *DiffAssemble* (CVPR), *PuzzleFusion* (NeurIPS), *Immerkær (1996)* noise estimation, and public research datasets *DIV2K*, *DAFNE*, *Cho et al. (MIT 2010)*, and *LSU DocDataset*.
- **License**: Released under the [MIT License](LICENSE).
