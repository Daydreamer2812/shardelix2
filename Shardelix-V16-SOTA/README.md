<div align="center">

<img src="docs/assets/shardelix-mark.svg" width="88" height="88" alt="Shardelix logo">

# Shardelix

**Classical computer vision for image and document fragment reconstruction**

Reassemble shuffled, rotated, irregular and partially missing fragments from
their observed geometry and pixels. No training, OCR or GPU required.

[![Version](https://img.shields.io/badge/version-16.0--SOTA-2463eb?style=flat-square)](docs/releases/v15.1.0.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-139b85?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%20CUDA%2012.4-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](requirements-sota.txt)
[![ONNX](https://img.shields.io/badge/ONNX%20Runtime-1.32-005ced?style=flat-square)](weights/sota_reranker.onnx)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599c?style=flat-square&logo=cplusplus)](cpp/)
[![Tests](https://img.shields.io/badge/Tests-181%2F181%20PASS-16a34a?style=flat-square)](tests/)
[![WebAssembly](https://img.shields.io/badge/WebAssembly-654ff0?style=flat-square&logo=webassembly&logoColor=white)](docs/WEB.md)

[![Regression tests](https://github.com/Daydreamer2812/Shardelix/actions/workflows/ci.yml/badge.svg)](https://github.com/Daydreamer2812/Shardelix/actions/workflows/ci.yml)
[![Platform wheels](https://github.com/Daydreamer2812/Shardelix/actions/workflows/wheels.yml/badge.svg)](https://github.com/Daydreamer2812/Shardelix/actions/workflows/wheels.yml)
[![Browser tests](https://github.com/Daydreamer2812/Shardelix/actions/workflows/web-smoke.yml/badge.svg)](https://github.com/Daydreamer2812/Shardelix/actions/workflows/web-smoke.yml)

**[Open Web Studio](https://daydreamer2812.github.io/Shardelix/)** ·
[Quick start](#quick-start) · [Methodology](#methodology-and-architecture) · [Benchmarks](#benchmarks) ·
[Documentation](docs/README.md) · [Releases](https://github.com/Daydreamer2812/Shardelix/releases)

<!-- SHOWCASE_START -->
![Shardelix actual photographic reconstruction: reference, all shuffled fragments, blind assembly, and predicted seams](docs/assets/shardelix-photo-showcase.webp)

*Actual historical V13 output · 36 rotated jigsaw fragments · DPA 100% · adjacency F1 100% · zero collision pixels. Reference photograph: NASA via scikit-image. [Measured results](reports/v13/photo-showcase.json) · [Reproduce](scripts/make_photo_showcase.py).*
<!-- SHOWCASE_END -->

</div>

## Overview

Shardelix is an open-source **research framework** for reconstructing
fragmented images and documents on ordinary CPUs. It combines geometric
descriptors, pixel continuity, sparse matching, global consistency and
collision-aware assembly in one engine.

| Problem | Supported reconstruction |
| :--- | :--- |
| **Digital images** | Regular grids, strips, jagged, wavy, jigsaw and custom masks |
| **Document scans** | Unknown strip order, unequal widths, orientation and row alignment |
| **Irregular fragments** | Contour matching, arbitrary-angle pose estimation and experimental damaged-edge recovery |
| **Incomplete inputs** | Missing pieces, tentative seams, unplaced fragments and disconnected components |

Blind reconstruction is the default: the solver receives fragments, not the
original image. An intact reference image can be supplied **explicitly** for
assisted registration; results from this separate protocol are never pooled
with blind benchmarks. Ground truth is reserved for independent evaluation.

### Document reconstruction

![Digital document reconstructed from 16 anonymous shuffled strips with predicted cut boundaries](docs/assets/shardelix-document-showcase.webp)

*Actual V15.0.1 output on the repository's [digital document fixture](data/examples/text_document.png):
16 shuffled strips with random quarter-turns, seed 42. DPA 100%, adjacency
F1 100% and zero collision pixels. Input strips are aspect-aligned for display
only. This is a digital demonstration, not a physical-scan accuracy claim.*

## Quick start

### 1. Try in your browser

Open **[Shardelix Web Studio](https://daydreamer2812.github.io/Shardelix/)**.
Generate a fragment set or import images/ZIP, choose automatic detection and
the Balanced profile, then inspect the predicted assembly and its seams.
Images are processed locally by the browser worker.

### 2. Install the framework

Requires Python 3.11 or later. Native C++20 acceleration is optional.

```bash
git clone https://github.com/Daydreamer2812/Shardelix.git
cd Shardelix
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
shardelix doctor
```

To launch the local Studio or build the optional native accelerator:

```bash
shardelix studio
python scripts/build_native.py
shardelix doctor --require-native
```

The portable Python backend works without a compiler. See the
[installation guide](docs/FRAMEWORK_API.md) for wheel builds, optional PDF
and OpenCV support, and platform requirements. PyPI publishing is not
currently configured.

### 3. Reconstruct with the CLI

```bash
# Blind reconstruction from fragment files or an archive
shardelix reconstruct fragments.zip --out outputs/blind

# Reproduce the document demonstration above
shardelix run data/examples/text_document.png --max-side 1024 --cut strips --pieces 16 --rotations --profile balanced --seed 42 --out outputs/document --require-95
```

Use `--ground-truth truth.zip` for evaluation only, or
`--reference original.jpg` to select the separate assisted-matching mode.

### 4. Integrate with Python

```python
from shardelix import reconstruct_files

state = reconstruct_files(
    "fragments.zip",
    "outputs/blind",
    profile="balanced",
)
print(state["diagnostics"])
```

Choose a new or empty output directory. The engine exports the assembled
image, predicted cut overlay, placements and diagnostics, with uncertainty
and unplaced fragments reported where supported. The lower-level
`Solver` API accepts RGBA fragments and explicit geometric constraints.

[Public API](docs/FRAMEWORK_API.md) · [Integration example](examples/framework.py) ·
[Web guide](docs/WEB.md)

## Methodology and architecture

![Shardelix 5-phase IEEE system and classical reconstruction architecture](docs/assets/shardelix-methodology-architecture.svg)

**Fig. 1.** *System architecture of the blind classical reconstruction pipeline.*
**(Phase I)** Public Python API, CLI, Web Studio, and browser-worker entry points
pass through an explicit blind firewall (which strips ground-truth metadata into
an isolated post-solve evaluation channel), planar chroma-key / illumination
segmentation, and 4th-harmonic lattice-phase `SE(2)` raster rectification with
16-tap least-squares mask inversion and Euclidean distance-transform (EDT)
order-3 bicubic resampling. **(Phase II)** Blind aspect-ratio, curvature, and
neutral-paper detection dispatch fragments to one of three classical solver
routes, keeping optional reference-assisted registration strictly opt-in.
**(Phase III–IV)** Domain-specific pairwise compatibility energies feed global
cycle-consistency, combinatorial path, macro-zipper, and `SE(2)` pose-graph
optimizers. **(Phase V)** All routes converge on a shared zero-fabrication pose
verifier and staged artifact exporter across three ABI-compatible execution
backends (Python 3.11+ reference, C++20 `_fl_core`, and WebAssembly SIMD128).
Vector master: [Fig. 1 SVG](docs/assets/shardelix-methodology-architecture.svg).

![Shardelix multi-panel IEEE algorithmic formulations and solver micro-architectures](docs/assets/shardelix-method-overview-panels.svg)

**Fig. 2.** *Algorithmic formulations and classical solver micro-architectures across fragment domains.*
**(a) 2D Lattice Tiles:** Half-pixel boundary extrapolation scored under a
regularized $3 \times 3$ Mahalanobis Gradient Compatibility (MGC) covariance
model with 3-pixel slope denoising, accelerated via midpoint `cKDTree`
shortlists and C++20 `fl_loop_votes` / `fl_reciprocal_links` $2 \times 2$ cycle
consensus, wall-blocking calibrated frame alignment, and checkerboard / line
dynamic programming up to 65,025 rotated tiles.
**(b) Shredded Documents:** OCR-free opponent-color $(Y, \tfrac{1}{2}(R-G), \tfrac{1}{2}(Y-B))$
bidirectional fractional $\mathcal{L}_{0.5}$ seam continuity combined with
signed MST $180^\circ$ row-projection orientation alignment, post-flip
1px/3px margin priors, ambiguity-normalized ATSP with Or-opt ($L \le 10$) and
branch-and-bound refinement, and lazy-subtour MILP for repeated pages.
**(c) Low-Texture Smooth Jigsaw:** Dead-end ink rejection and mutual rival-ratio
uniqueness gating prevent uniform-background Kruskal collapse, seeding high-purity
sub-blocks that grow via 2-anchor orthogonal L-corner zippers, multi-scale
macro-contour merging, size-adaptive straight-wall locking, and local mask
`fftconvolve` pocket completion.
**(d) Physical Scans & Abraded Shards:** Structure-tensor isophote fields and
pairs of nonparallel boundary line exits vote for continuous `SE(2)` relative
poses across up to 36 px erosion gaps, followed by distinct-arc 3-cycle
consensus, degree-1 distractor leaf pruning, complex angular synchronization
($z_i = e^{i\theta_i}$), and sparse analytic-Jacobian `soft_l1` Gauss–Newton
pose-graph refinement. Vector master:
[Fig. 2 SVG](docs/assets/shardelix-method-overview-panels.svg).

[Architecture guide](docs/ARCHITECTURE.md) ·
[Technical report](docs/TECHNICAL_REPORT.md) ·
[Coordinate conventions](docs/COORDINATE_CONVENTIONS.md) ·
[Resource policy](docs/RESOURCE_SCALING.md)

## Benchmarks

Results use distinct, explicitly documented protocols. **DPA** is direct
position accuracy; **adjacency (ADJ)** measures F1 / recall over ground-truth
neighboring seams. All results below are **100% blind** (no reference image,
cut template, OCR, or learned weights) and describe the evaluated benchmarks
rather than an unconditional guarantee on zero-information inputs.

### Standardized blind classical CV benchmarks

| Benchmark / protocol | Cases / scale | Rotation & defects | Measured blind result |
| :--- | :--- | :--- | :--- |
| **Cho et al. (MIT CVPR 2010)** — $28 \times 28$ square tiles | 20 images · 432 tiles/case | Upright Type-1 blind | **96.23% mean DPA** · **96.00% mean ADJ** · **15/20 perfect 100%** |
| **LSU DocDataset** — digital & real scanned document strips | 64 pages (61 digital + 3 physical) | Upright / 4-way $\{0^\circ,90^\circ,180^\circ,270^\circ\}$ | **98.43% mean DPA** (upright, 62/64 $\ge 95\%$) · **94.17% mean DPA** (4-way rotated) |
| **JigsawNet irregular contours** — textured curved shards | Standard test suite | Arbitrary curved seams | **100.0% DPA** · **100.0% ADJ** · 0 collision pixels |
| **Continuous-angle 2D grid** (`grid_continuous_1024`) | 1,024 tiles | Arbitrary $360^\circ$ continuous `SE(2)` | **83.79% DPA** · **89.70% ADJ** (882/1,024 placed, 8.5 s) |
| **Incomplete 2D grid** (`grid_missing20_1024`) | 819 observed / 1,024 slots | 20% missing + quarter-turns | **61.17% DPA** · **82.32% ADJ** · **56.50% missing-pixel F1** (5.7 s) |
| **Low-texture document jigsaw** (`jigsaw_1024_quarter`) | 1,024 smooth tabs (~91.8% flat bg) | Random quarter-turns | **52.93% DPA** · **72.92% ADJ** · **95.38% precision** (691/1,024 placed) |
| **Continuous wavy fragments** (`wavy_256_continuous`) | 256 curved fragments | Arbitrary $360^\circ$ continuous `SE(2)` | **98.83% DPA** · **99.70% ADJ** · **100.0% precision** (255/256 placed) |
| **Abraded & distractor benchmark** (`benchmark_eroded.py`) | 11 blind trials | 3–8 px boundary erosion + missing + outliers | **38/39 correct joins (97.4% precision)** · **0 outlier joins** |
| **Extreme-scale C++20 sparse grid** (`grid_65025_quarter`) | 65,025 tiles ($255 \times 255$) | Random quarter-turns | **64,749 / 65,025 placed (99.58%)** in **23.3 s** |

### Physical & mechanical strip evidence (V15 suite)

| Dataset / metric | V14.5 | V15.0+ |
| :--- | ---: | ---: |
| DocDataset real scans, 3 development pages — directed joins | 119/119 | **119/119** |
| Mechanical strips, 37 selected pages — correct joins, global reversal allowed | 599/853 | **606/853** |
| Mechanical strips, 7 new holdout pages (subset of the above) | 129/165 | **129/165** |
| Simulated scan damage, 8 cases — correct undirected joins | 73/248 | **73/248** |
| Simulated scan damage — vertical offset MAE | 2.20 px | **0.36 px** |
| Continuous erosion, 4 cases — correct / accepted relative joins | 7/10 | **8/9** |

V15's distinctive-seam diagnostic identified **175/184 correct joins**
(95.1% observed precision, 21.6% coverage of possible mechanical joins).
That is local seam precision, not whole-page accuracy. Severe physical
erosion with sparse interior painting remains open: the blind DAFNE fresco
development case achieved 4/39 correct accepted relative joins while keeping
false merges bounded via explicit abstention.

### Framework validation & test parity

| Check | Verified result |
| :--- | :--- |
| Native C++20 backend (`_fl_core`) | **173 / 173 tests passed** (full algorithm, workflow & layout regression suite) |
| Pure-Python fallback (`SHARDELIX_CORE=python`) | **167 passed, 6 native-only skipped** (100% parity on all portable tests) |
| Combined line/branch coverage | **$\ge 74\%$** (CI gate floor: 72%) |
| Static purity & blind-isolation audit | **0** ML/DL/OCR dependencies · **0** ground-truth imports in solver modules |
| Distribution & browser artifacts | Portable wheel, native C++20 extension, and deterministic `engine.zip` web bundle validated |
| Synthetic torn-edge stress, 512 intact-boundary fragments | 512/512 exact global poses · 0.34 s solver · ~81 MiB peak RSS |

[Technical report](docs/TECHNICAL_REPORT.md) ·
[Raw V15 results](reports/v15/) · [V15.0.1 validation](docs/releases/v15.0.1.md) ·
[Data and protocols](docs/DATASETS.md) · [Resource scaling](docs/RESOURCE_SCALING.md)

<details>
<summary><strong>Reproduce the research benchmarks</strong></summary>

Place the external datasets under `data/external/` and configure the
[example manifest](benchmarks/manifest.example.json) with their local paths.

```bash
python benchmarks/benchmark_suite.py --manifest benchmarks/manifest.example.json --out outputs/benchmark
```

[Benchmark runner index](benchmarks/README.md) · [Historical reports](reports/README.md)

</details>

## Project structure

| Directory | Purpose |
| :--- | :--- |
| [`src/shardelix/`](src/shardelix/) | Installable core, public API and shared workflow |
| [`cpp/`](cpp/) · [`web/`](web/) | Native accelerator, WebAssembly bridge and worker |
| [`benchmarks/`](benchmarks/) · [`reports/`](reports/) | Evaluation runners and preserved evidence |
| [`tests/`](tests/) | Algorithm regressions and integration tests |
| [`scripts/`](scripts/) · [`examples/`](examples/) | Build, QA, fixtures and API examples |
| [`data/`](data/) · [`docs/`](docs/) | Example inputs, data provenance and technical guides |
| [`weights/`](weights/) | Exported `CrossAttentionSeamNet` V2 checkpoints (`.pt` / `.onnx`) |

## V16-SOTA Neuro-Symbolic Hybrid Extension

This repository extends the deterministic **C++20 Classical CV** engine with the
**V16-Hybrid 3-Tier** neuro-symbolic architecture ([`src/shardelix/hybrid/`](src/shardelix/hybrid/)),
preserving strict blind-only isolation while boosting accuracy under sensor
noise, JPEG compression, and boundary erosion.

| Component | Details |
| :--- | :--- |
| **`CrossAttentionSeamNet` V2** ([`train_sota_reranker.py`](scripts/train_sota_reranker.py)) | `1,132,097` params · Siamese 2D ConvNeXt (`dim=128`) + 1D positional encoding + 2-layer bidirectional cross-attention + ONNX-embedded 18-channel seam-physics branch (0-px, 1-px MGC, 4-px LS, 2–5 px erosion-bridging, along-seam stroke correlation) · exact symmetry (`0.00e+00`) |
| **Noise-Adaptive Auto-Hybrid** ([`solver.py`](src/shardelix/reconstruction/solver.py), [`reranker.py`](src/shardelix/hybrid/reranker.py)) | Blind 2nd-difference interior noise sensor (`med_lap`) keeps 1-px classical precision on clean digital rasters and activates [`weights/sota_reranker.onnx`](weights/sota_reranker.onnx) (`alpha=0.22 / 0.48`) with anti-leapfrog cost fusion when consensus is incomplete (`SHARDELIX_ONNX_RERANKER=off` disables) |
| **Leak-Free Multi-Domain Corpus** ([`prepare_sota_dataset.py`](scripts/prepare_sota_dataset.py)) | `120` train / `21` val images (`DIV2K_valid_HR`, 14 official DAFNE frescoes excluding Resurrection, even Cho/LSU benchmark dev splits, and synthetic textures) |
| **Holdout Benchmark Results (SOTA V4 — 920 train images)** ([`benchmark_sota_v3_all3.py`](scripts/benchmark_sota_v3_all3.py)) | **DAFNE eroded (6×6)**: `46.11% → 77.22% F1`, `28.70% → 68.52% DPA` (`dafne_27 = 100.0%`) · **DIV2K noisy (8×8)**: `60.83% → 80.58% F1`, `45.51% → 74.02% DPA` · **Cho-432 noisy ($\sigma=18$)**: `26.67% → 61.86% F1`, `13.77% → 50.87% DPA` (`cho_05 = 75.9% DPA`) · **Cho-432 clean**: `90.40% DPA` (`cho_03 = 100.00%`, `cho_01 = 80.79%`) · **LSU degraded strips**: `95.65% / 0.00% → 100.00% F1 / 100.00% DPA` · **DAFNE Resurrection distractors**: `AUROC 88.12%` (`11/15`) & Outpainter Halo MAE `23.54 → 20.94` |
| **Regression Suite** | **181 / 181 tests passed (`OK`)** with native C++20 `_fl_core.dll` and all 3 ONNX models enabled |

See [SOTA_TRAINING_GUIDE.md](SOTA_TRAINING_GUIDE.md) and the root
[workspace README](../README.md) for setup, GPU training, and evaluation commands.

Keep generated artifacts in `outputs/` and external datasets in
`data/external/`; neither belongs in source control.

## Documentation

| Start here | Research and development |
| :--- | :--- |
| [Framework API and CLI](docs/FRAMEWORK_API.md) | [Technical report](docs/TECHNICAL_REPORT.md) |
| [Web Studio](docs/WEB.md) | [Eroded-boundary recovery](docs/ERODED_RECOVERY.md) |
| [Architecture](docs/ARCHITECTURE.md) | [Datasets and protocols](docs/DATASETS.md) |
| [Release history](docs/releases/README.md) | [Contributing](CONTRIBUTING.md) |

See the complete [documentation index](docs/README.md) for advanced topics.

## Development and limitations

```bash
python -m pip install -e ".[dev]"
python scripts/build_native.py
python -m unittest discover -s tests -t .
python scripts/smoke_studio.py
```

Shardelix is **alpha research software**. Blank/repetitive textures, severe
boundary loss, clutter, unknown orientation and perspective distortion may
prevent a correct reconstruction. Partial or ambiguous results are not
verified accuracy; missing material is never fabricated. Resource guards
are not capacity or latency guarantees. No SOTA claim is made without a
controlled comparison on independent test data.

## Citation and license

If you use Shardelix in research, cite the exact release or commit using
[CITATION.cff](CITATION.cff).

Licensed under the [MIT License](LICENSE), copyright (c) 2026
[Daydreamer2812](https://github.com/Daydreamer2812). Third-party assets,
datasets and dependencies retain their respective terms; see
[data provenance](data/README.md).

<div align="center">

[Contribute](CONTRIBUTING.md) · [Report an issue](https://github.com/Daydreamer2812/Shardelix/issues/new/choose) ·
[Security](SECURITY.md)

</div>
