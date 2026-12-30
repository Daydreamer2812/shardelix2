# Shardelix2 V6 Upgrade Roadmap & Technical Notes

> **Status:** Planned (saved for next iteration)
> **Current Baseline:** Shardelix2 V5 (`main`, commit `406e367`)
> **Hardware:** NVIDIA GeForce RTX 3060 Laptop GPU (`6 GB VRAM`), CUDA `12.4`, Python `3.11` (`.venv`), C++20 `_fl_core.dll`

---

## 1. Current Verified V5 Baseline (Zero-Leakage Holdouts)

All metrics below are **100% blind** and saved in [`reports/sota_v5_toptier_holdout.json`](../reports/sota_v5_toptier_holdout.json) and [`reports/sota_v5_ablation_baselines.json`](../reports/sota_v5_ablation_baselines.json):

| Suite (Unseen Holdout) | Classical V1 `F1 / DPA` | **Shardelix2 V5 `F1 / DPA`** | Key Gap / Bottleneck |
| :--- | :---: | :---: | :--- |
| **DAFNE Eroded Grids** (`dafne_26..28`, 6×6, 1-px erosion, σ=22, JPEG 55) | `46.11% / 28.70%` | **`81.11% / 67.59%`** | `dafne_26/27` hit `100%`; **`dafne_28`** lags at `43.33% / 2.78%` |
| **DIV2K 2K Noisy** (12 unseen, 8×8, σ=26, JPEG 50) | `65.55% / 51.95%` | **`82.37% / 78.39%`** | `7/12` hit `100%`; low-texture images (`div2k_0896`: `50.0% / 48.4%`) remain hard |
| **Cho-432 Noisy** (5 odd × 432 tiles, σ=18) | `25.96% / 11.07%` | **`63.31% / 44.77%`** | Large `F1–DPA` gap (`18.5 pts`) due to greedy consensus error cascade |
| **Cho-432 Clean** (`10/10` odd `cho_01..19`, σ=0) | `97.27% ± 4.70% / 97.59% ± 4.13%` | **`97.27% ± 4.70% / 97.59% ± 4.13%`** | Exact `0.00%` regression (`7/10` hit `100%`) |
| **LSU Degraded Strips** (`7/7` odd, 24 rotated strips, σ=28, JPEG 35, ±1 px) | `96.89% ± 1.96% / 28.57% ± 45.18%` | **`98.76% ± 1.96% / 71.43% ± 45.18%`** | **`doc03` & `doc17`** stuck at `95.65% F1 / 0.00% DPA` (cyclic wrap or 180° flip) |
| **DAFNE Outpainter & `Resurrection_102`** (87 genuine + 15 distractors) | EDT MAE `23.54` | **ONNX MAE `20.94` · `AUROC 88.35%`** | Uncertainty-error corr `r = 0.338`; blind `SE(2)` only links `2/102` in main group |

### External Baselines & Ablation (`7` Unseen Hard Cases: 3 DAFNE + 4 DIV2K)
| Method / Variant | Adjacency F1 (mean ± std) | Direct Position Acc (mean ± std) |
| :--- | :---: | :---: |
| Gallagher (CVPR 2012) MGC-MST | `22.69% ± 5.03%` | `2.43% ± 3.02%` |
| Paikin & Tal (CVPR 2015) Best-Buddy | `29.14% ± 9.12%` | `3.67% ± 4.19%` |
| Shardelix V1 (Classical auto-tuned) | `46.29% ± 19.93%` | `21.90% ± 34.16%` |
| Ablation A: `+Scale-1 Micro` | `75.32% ± 26.93%` | `71.97% ± 33.88%` |
| Ablation B: `+Scale-1+2 Meso` | `76.18% ± 29.36%` | `66.96% ± 43.05%` |
| Ablation C: `+Scale-1+2 + C++20 fl_cycle_bp` | `76.15% ± 28.60%` | `66.96% ± 42.75%` |
| **Full Shardelix2 V5** | **`83.87% ± 23.69%`** | **`77.63% ± 35.19%`** |

---

## 2. Existing Assets on Disk

### Exported Models (`weights/`)
1. `sota_reranker.onnx` (`4.48 MB`, `1.13M` params) + `sota_reranker_best.pt`
2. `sota_edge_encoder.onnx` (`645 KB`, `154K` params)
3. `sota_tile_retriever.onnx` (`1.76 MB`, `449K` params)
4. `sota_global_covit.onnx` (`2.77 MB`, `686K` params)
5. `sota_layout_vit.onnx` (`3.27 MB`, `827K` params)
6. `sota_rim_outpainter.onnx` (`3.26 MB`, `844K` params)
7. `sota_semantic_backbone.onnx` (`47.16 MB`, pretrained `ConvNeXt-Tiny`, 576-D)

### Local Datasets (gitignored)
- **Official DAFNE archives (`28` ZIPs, ~2.8 GB):** `data/downloads_cache/dafne_*.zip`
  - Downloaded from `https://vision.unipv.it/DAFchallenge/DAFNE_dataset/dataset_download.html`
  - **CRITICAL:** Each ZIP contains **both** the full fresco `.jpg` **AND** real eroded irregular fragments in `frag_eroded/frag_eroded_*.png` + ground-truth poses in `fragments.txt` / `fragments_s.txt`!
  - Current V5 models were trained only on `.jpg` images with synthetic grid cuts — **Phase 2 trains directly on real `frag_eroded/*.png`!**
- **DIV2K HR:** `data/downloads_cache/DIV2K_train_HR.zip` & `DIV2K_valid_HR.zip`
- **Curated split:** `data/sota_corpus/train/` (`934` images) & `data/sota_corpus/val/` (`21` images, including `dafne_26.png`, `dafne_27.png`, `dafne_28.png`)
- **External benchmark dataset:** `C:\Users\vomin\Downloads\Shardelix_Benchmark_Dataset` (`Cho-432`, `LSU DocDataset`, `DAFNE_Resurrection_102.zip`)
- **Strict zero-leakage firewall:** Always exclude `#24` (`Resurrection`) and validation frescoes `#19, #26, #27, #28` from all training.

---

## 3. Five-Phase V6 Upgrade Roadmap

Ordered by **ROI / Compute Cost** on an RTX 3060 Laptop GPU (`6 GB VRAM`).

### Phase 1 — Quick Wins (High ROI, No Heavy Retraining)
**Goal:** Push LSU degraded strips toward `~100% DPA`, fix `Abl_B/C` logit mismatch, and speed up clean images `10–30×`.

1. **LSU Document Strips (`doc03` / `doc17`: `95.65% F1 / 0.00% DPA` → target `~100% / 100%`)**
   - Root cause: 1 bad cut causing cyclic wrap `[Block B | Block A]` or full-page `180°` flip.
   - Add **Boundary / Margin Prior** (`is_left_margin` / `is_right_margin` from white-margin width, paragraph indentation, stroke truncation) in `src/shardelix/hybrid/strip_reranker.py` and `src/shardelix/reconstruction/strips/ordering.py` to anchor ATSP start/end nodes.
   - Add **Global Uprightness Classifier (`0°` vs `180°`)** on the assembled preview page.
     - *Refinement:* Do not rely only on a stroke-centroid heuristic (dense body-text pages without headers/page numbers can hover around `50/50`). If LSU shows borderline cases, train a tiny **4-layer CNN (~100 KB)** classifying text crops `0°` vs `180°` (~2 min on RTX 3060, typically `>99.5%` accuracy, zero OCR).
2. **Temperature / Platt Scaling Calibration for `Abl_B` & `Abl_C`**
   - Create `scripts/calibrate_v6_logits.py` to fit temperature `τ` and bias `b` on the validation set so `MGC3`, `CrossAttentionSeamNet`, `GlobalCanvasCoViT`, and `fl_cycle_bp` operate on a calibrated **log-odds scale**.
   - Re-run `scripts/benchmark_ablation_and_baselines.py` to verify true isolated contribution of each layer.
3. **Immerkær Wavelet Fast-Path inside `HybridPipeline`**
   - Route ultra-clean images ($\hat{\sigma} < 2.0$) directly to `MGC3` + C++20 (`~0.3–0.5s`) without instantiating ONNX sessions.

---

### Phase 2 — Real DAFNE Irregular Fragment Training (`frag_eroded/*.png`)
**Goal:** Move from synthetic grid-only training to real irregular eroded fresco shards. Targets: **Distractor `AUROC > 0.95`**, **Outpainter `uncertainty_error_corr > 0.60`**, substantially more blind joins on `Resurrection_102`.

1. **Real Fragment Dataset Loader (`scripts/prepare_dafne_real_fragments.py`)**
   - Parse `frag_eroded/frag_eroded_*.png` and `fragments.txt` / `fragments_s.txt` across the `25` official training ZIPs in `data/downloads_cache/` (strictly excluding `#24`, `#19`, `#26`, `#27`, `#28`).
   - Build balanced pairs: real adjacent positives, same-fresco hard negatives, and cross-fresco foreign distractors.
2. **Orthogonal Distractor Gate (`src/shardelix/hybrid/dafne_enhancer.py`)**
   - Fuse semantic/texture outlier distance (`DINOv2` + Gram matrix texture) with `SE(2)` geometric compatibility degree:
     $$s_{\text{outlier}}(i) = w_1 \, d_{\text{Mahalanobis}}\big(e_{\text{DINOv2}}(i)\big) + w_2 \, \big(-\max_{j \neq i} \text{geo\_score}(i, j)\big)$$
     - *Pitfall (singular covariance):* `DINOv2 ViT-S/14` has `d = 384`, while a DAFNE case has `N ≈ 30–100` (`N << d`). Computing raw sample covariance `Σ ∈ ℝ^(384×384)` is singular and hurts AUROC. **Fix:** apply **PCA (`16–32` dims) + OAS/Ledoit–Wolf shrinkage**, or fuse with `kNN cosine` distance (`k = 5`).
3. **Multi-Head Heteroscedastic Rim Outpainter V6 (`scripts/train_sota_outpainter.py`)**
   - Train on real `frag_eroded/*.png` with random `1–10 px` erosion masks.
   - *Pitfall (palette overfitting on 25 artworks):* Mix **`50%` real `frag_eroded/*.png` + `50%` synthetic eroded cuts** with strong color/tint jitter so the outpainter learns erosion geometry rather than memorizing the 25 training fresco palettes.
   - Loss: **Gaussian NLL + Perceptual (LPIPS) + Gradient loss**.
   - Architecture: **3-head ensemble / MC-Dropout** so predicted variance $\hat{\sigma}^2(x)$ accurately tracks true error (`r > 0.60`), powering inverse-variance weighting inside `FactorGraphSE2`.
4. **Studio Integration:** Wire `s_outlier` and improved `FactorGraphSE2` directly into `src/shardelix/reconstruction/irregular/eroded.py` so `Auto` mode flags foreign distractors and maximizes verified joins on `DAFNE_Resurrection_102.zip`.

---

### Phase 3 — Pretrained Foundation Backbone (`DINOv2 ViT-S/14`) for Macro & Layout
**Goal:** Break the flat-region ceiling on `dafne_28` (`43.3% / 2.8%`), `div2k_0896` (`50.0% / 48.4%`), and `cho_432_noisy` (`63.3% / 44.8%` → target `>75% F1 / >65% DPA`).

1. **Backbone Choice:** `DINOv2 ViT-S/14` *(preferred over ViT-B/14 for 6 GB VRAM and fast ONNX/CPU deployment)*, frozen with lightweight **LoRA / adapter** layers.
   - *Input resolution trap:* `ViT-S/14` uses `14×14` patches — feeding raw `28×28` `Cho-432` tiles leaves only `2×2 = 4` tokens. **Upsample tiles to `112×112` (`8×8` tokens) or `140×140` (`10×10` tokens).**
   - *Clean-cache trap:* Caching features only on clean images causes `Layout ViT` to overfit and collapse on noisy `Cho-432` (`σ=24`, JPEG `Q=40`). **Fix:** cache **4–8 degraded augmentations** (noise / JPEG / rotation) per image, or unfreeze the last 2 ViT blocks with `fp16` + gradient checkpointing + small-batch grad accumulation.
2. **Multi-Task Set-to-Grid Transformer (`scripts/train_v6_dinov2_layout.py`):**
   $$\mathcal{L} = \mathcal{L}_{\text{InfoNCE}}(\text{4-dir seam}) + \lambda_1 \mathcal{L}_{\text{rel-pos}}(\Delta x, \Delta y, \Delta \theta) + \lambda_2 \mathcal{L}_{\text{global-coord}}(u, v)$$
   - Predicts both normalized global coordinates $(u, v) \in [0, 1]^2$ and pairwise relative displacements $(\Delta x, \Delta y, \Delta \theta)$ across all $N$ tiles.

---

### Phase 4 — Global Solver: Sinkhorn Relaxation + C++20 LNS Block-Swap
**Goal:** Close the `F1–DPA` gap (`63.3%` vs `44.8%`) on `N = 432` noisy puzzles by preventing greedy cascade failures.

1. **Spectral / Sinkhorn-Knopp QAP Relaxation**
   - Run iterative doubly-stochastic scaling on calibrated 4-direction compatibility matrices $(W_R, W_L, W_D, W_U)$ (or lightweight discrete flow matching on $S_N \times \mathbb{Z}_4^N$) before hard placement in `solve_consensus_grid`.
   - *Border dummy sink (critical):* Right-edge and bottom-edge tiles have **no neighbor** in that direction. Standard Sinkhorn forces every row/column to sum to `1` and creates cascade errors. **Fix:** add a **dustbin / slack row & column** with threshold weight $\alpha_{\text{border}}$ (SuperGlue-style unbalanced Sinkhorn) so border tiles dump probability mass into the sink instead of forcing false joins.
2. **C++20 Large Neighborhood Search (LNS) in `cpp/core.cpp`**
   - Replace single-tile swaps with **connected $k \times m$ block-swap / shift-and-reinsert** moves optimizing:
     $$E(\Pi) = \sum_{(i,j)\in\mathcal{E}} c_{\text{seam}}(i,j) + \beta \sum_{i=1}^N \mathcal{L}_{\text{layout}}(\Pi(i))$$

---

### Phase 5 — Latency Optimization & Conference-Grade Benchmarking
1. **2-Stage Cascade + INT8 Quantization:**
   - Fast dot-product Top-K (`K = 8–12`) via `sota_edge_encoder`.
   - Route only **low-margin ambiguous pairs** through **INT8-quantized** `CrossAttentionSeamNet` (`onnxruntime.quantization`).
2. **ONNX Size & Repository Hygiene:**
   - `DINOv2 ViT-S/14` FP32 ONNX is `~85 MB` (`>150 MB` total with existing 7 models). Export as **FP16 / INT8** (`~22 MB` for ViT-S/14) and host large checkpoints on **GitHub Releases / Git LFS** instead of committing directly to Git.
3. **Modern Deep Learning Baselines (`reports/sota_v6_benchmark.json`):**
   - Benchmark on the **exact same unseen splits** against 2–3 modern DL baselines (e.g., `DiffAssemble`, `JPDVT`, `PuzzleFusion++`) with identical protocol (`N`, Type 1 upright vs Type 2 rotated, `σ` / JPEG) and explicitly mark ImageNet/LAION pretraining status.
   - Report all 3 axes: **Accuracy (`DPA / F1`)**, **Zero-shot Robustness (noise / erosion / distractors)**, and **Latency / Peak RAM (CPU vs GPU)**.

---

## 4. Key Engineering Lessons & Gotchas (Do Not Forget)

- **Always run from `.venv` with `PYTHONPATH="src;."`** and **preload `import torch`** before `onnxruntime` on Windows so CUDA 12 / cuDNN 9 DLLs load cleanly:
  ```powershell
  $env:PYTHONPATH = "src;."
  .\.venv\Scripts\python.exe -u app.py
  ```
- **Windows `atomic_json` race:** Fixed in `src/shardelix/studio.py` (`WinError 5` retry loop + `safe_notify`) when browser polls `/api/status` every `600 ms`.
- **ONNX Runtime 6 GB VRAM OOM:** Fixed via `src/shardelix/hybrid/onnx_utils.py` (`arena_extend_strategy="kSameAsRequested"`, `gpu_mem_limit_mb=1024`, `chunk=128`, persistent `_FALLBACK_TO_CPU_KEYS`). Never call raw `.session.run()` outside `onnx_utils.py`.
- **Clean-image regression guard:** In `src/shardelix/reconstruction/solver.py`, keep `run_full_pyramid` (runs full 3-scale ML when noise ≥ `2.8` OR classical anchors `< 85%`) **separate** from `is_degraded` (accepts V5 over classical without `ss_raw < best[0]`). Merging them caused `cho_01_432.zip` clean to drop from `86.62% / 88.89%` to `80.78% / 78.24%`.
- **Windows PyTorch `DataLoader`:** Always pass `--workers 0` to avoid local class pickle errors.
- **Studio JS validation:** Always run `node --check` on the inline `<script>` inside `src/shardelix/studio.html` after editing UI JS.
- **ONNX Runtime GPU version:** Keep `onnxruntime-gpu==1.20.2` (matches PyTorch `2.6.0+cu124`).

---

## 5. Quick Start Commands (Current Repo Root)

```powershell
# Launch Shardelix2 V5 Studio (Auto · V5 Smart Hybrid, ONNX 7/7 · CUDA, C++20 native)
$env:PYTHONPATH = "src;."
.\.venv\Scripts\python.exe -u app.py

# Run hybrid + eroded + layout regression tests
.\.venv\Scripts\python.exe -m unittest tests.algorithms.test_hybrid_framework tests.algorithms.test_eroded_fragments tests.integration.test_repository_layout -v

# Re-run external baselines & component ablation benchmark
.\.venv\Scripts\python.exe -u -c "import torch, runpy; runpy.run_path('scripts/benchmark_ablation_and_baselines.py', run_name='__main__')"
```
