<div align="center">

<img src="Shardelix-V16-SOTA/docs/assets/shardelix-mark.svg" width="96" height="96" alt="Shardelix2 Logo">

# SHARDELIX 2

### *Next-Generation 3-Scale Neuro-Symbolic Fragment Reassembly Engine*

**Tái ghép mảnh ảnh, tài liệu xé dải và bích họa khảo cổ ở quy mô lớn — hợp nhất 7 mô hình ONNX đa tỷ lệ, Global Set-to-Grid Transformer và nhân tăng tốc C++20.**

[![Repo](https://img.shields.io/badge/Repository-Shardelix2-0f172a?style=for-the-badge&logo=github)](https://github.com/Daydreamer2812/shardelix2)
[![Architecture](https://img.shields.io/badge/Architecture-3--Scale%20Neuro--Symbolic-2563eb?style=for-the-badge)](#kiến-trúc-tháp-3-tầng-v5)
[![ONNX Models](https://img.shields.io/badge/ONNX%20Suite-7%20Models%20Included-005ced?style=for-the-badge&logo=onnx)](#bộ-7-mô-hình-onnx-weights)
[![C++20](https://img.shields.io/badge/C%2B%2B20-fl__cycle__bp%20(36.8ms)-00599c?style=for-the-badge&logo=cplusplus)](#1-cảm-biến-wavelet-immerkær--nhân-c20-fl_cycle_bp)
[![CUDA](https://img.shields.io/badge/PyTorch%202.6-CUDA%2012.4-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](Shardelix-V16-SOTA/requirements-sota.txt)
[![License](https://img.shields.io/badge/License-MIT-139b85?style=for-the-badge)](Shardelix-V16-SOTA/LICENSE)

<br>

[Điểm khác biệt với Shardelix V1](#-khác-biệt-cốt-lõi-shardelix-2-vs-shardelix-v1-cũ) ·
[Kiến trúc Tháp 3 Tầng](#-kiến-trúc-tháp-3-tầng-v5) ·
[Bộ 7 Mô hình ONNX](#-bộ-7-mô-hình-onnx-weights) ·
[Kết quả Thực đo](#-kết-quả-thực-đo) ·
[Cài đặt & Sử dụng](#-cài-đặt--khởi-chạy-nhanh)

</div>

---

## Tổng quan

**Shardelix 2** là thế hệ kiến trúc hoàn toàn mới, được thiết kế tách biệt khỏi nền tảng **Shardelix V1** (vốn chỉ dựa trên các bộ lọc hình học/pixel cổ điển). Thay vì chỉ nhìn dải biên 1–3 pixel cục bộ, **Shardelix 2** giải bài toán tái ghép mù (*100% blind — không sử dụng ảnh gốc hay ground truth khi giải*) thông qua **hệ thống hợp nhất 3 tầng thị giác (Micro – Meso – Macro)** kết hợp cùng **nhân đồ thị C++20**.

Hệ thống xử lý đồng thời 4 dạng dữ liệu khó nhất trong thực tế:
- **Lưới mảnh vuông / chữ nhật bị nhiễu nặng & nén JPEG** ($\sigma = 18..26$, $Q = 35..55$, xoay 4 hướng).
- **Tranh bích họa khảo cổ bị bào mòn biên (DAFNE)** (mất `1–8 px` quanh mép vỡ, lệch sáng cục bộ, kèm mảnh nhiễu ngoại lai *distractor*).
- **Tài liệu xé dải mật độ chữ dày (LSU DocDataset)** (không dùng OCR, chịu nhiễu quét và lệch dòng dọc `±1 px`).
- **Mảnh vỡ đa giác cong `SE(2)` xoay tự do $360^\circ$**.

---

## Khác biệt Cốt lõi: Shardelix 2 vs. Shardelix V1 (Cũ)

> **Lưu ý tách biệt**: `Shardelix 2` không chỉ là bản vá tham số mà là một **hệ sinh thái Neuro-Symbolic hoàn chỉnh** với 7 trọng số mạng nơ-ron ONNX tự huấn luyện trên **934 ảnh đa miền**, cảm biến nhiễu Wavelet và bộ lan truyền chu trình C++20 riêng.

| Tiêu chí kỹ thuật | Shardelix V1 (Cũ — Classical Only) | **Shardelix 2 (Neuro-Symbolic SOTA)** |
| :--- | :--- | :--- |
| **Tầm nhìn khi ghép mảnh** | Chỉ nhìn `1–3 px` ngay sát mép cắt (`MGC` / `L1`) | **Tháp 3 tầng**: Dải biên `12 px` + Khung ghép `32×64` + Toàn cục `N` mảnh (`Set Transformer`) |
| **Truy xuất ứng viên** | Dựa hoàn toàn vào `MGC` cổ điển (rớt recall khi nhiễu) | **3-Way Union**: `MGC3` $\cup$ `SeamDualEncoder` (`InfoNCE`) $\cup$ `WholeTileRetriever` |
| **Nhận diện ảnh sạch / nhiễu** | Heuristic thủ công dễ nhầm ảnh lá cây/sỏi với nhiễu | **Cảm biến Wavelet 2D Immerkær (1996)** tách ảnh sạch (`< 0.5`) khỏi ảnh nhiễu (`11–21`) |
| **Suy luận vùng phẳng / bầu trời** | Suy đoán tham lam theo màu trung bình | **JPDVT Global Layout ViT** + **GlobalCanvasCoViT** (trọng trường 4 hướng + tọa độ $(y,x)$) |
| **Lan truyền vòng lặp `2×2`** | Python thuần (mất hàng chục giây trên 432 mảnh) | **Nhân C++20 `fl_cycle_bp`** tích hợp trong `_fl_core.dll` (**`36.85 ms`** cho 432 mảnh) |
| **Tài liệu xé dải (`Strips`)** | Chỉ dùng đạo hàm $\mathcal{L}_{0.5}$ cổ điển | **Sliding-Window Ink-Weighted Reranker** (`32×12` tại vùng mực đậm + chịu lệch `±1 px`) |
| **Mảnh vỡ mòn biên (`DAFNE`)** | Ngoại suy EDT / Telea mờ, chưa lọc distractor | **`FastHeteroscedasticRimOutpainter`** (RGB + $\sigma^2$) + **ConvNeXt Semantic Distractor Gate** |
| **Kho dữ liệu huấn luyện** | Không có (`0` trọng số học sâu) | **934 ảnh train / 21 ảnh val độc lập** (`DIV2K Train+Val` + `25 kiệt tác DAFNE` + `Dev Splits`) |

---

## Kiến trúc Tháp 3 Tầng (V5)

```mermaid
flowchart TB
    Input["Mảnh đầu vào (Blind Firewall — 0% Ground Truth)"] --> Sensor{"Cảm biến 2D Wavelet Immerkær (sigma_hat)"}

    Sensor -->|"Ảnh số sạch (sigma_hat < 2.8)"| CleanPath["Tier 1: Classical 1-px MGC3 + C++20 fl_cycle_bp"]
    Sensor -->|"Ảnh nhiễu / JPEG / mòn biên (sigma_hat >= 2.8)"| Pyramid["Tháp Thị giác 3 Tầng Neuro-Symbolic"]

    subgraph Pyramid ["Tháp 3 Tầng (Single-Pass ONNX Fusion)"]
        direction TB
        S1["Scale 1 (Micro 12px): SeamDualEncoder + CrossAttentionSeamNet V4 (18-ch Physics)"]
        S2["Scale 2 (Meso 32x64): WholeTileRetriever + GlobalCanvasCoViT (ConvNeXt + 2D ViT)"]
        S3["Scale 3 (Macro Global): JPDVTGlobalLayoutViT (Co-Gravity + 2D Spatial Flow)"]
        S1 --> Fuse["Anti-Leapfrog Cost Fusion + Multi-Hypothesis Alpha"]
        S2 --> Fuse
        S3 --> Fuse
    end

    Fuse --> BP["Nhân C++20 fl_cycle_bp (36.85 ms / 432 mảnh)"]
    CleanPath --> Refine["Consensus Solver + Line/Region/JPDVT Polish"]
    BP --> Refine

    Input -->|"Nhánh Tài liệu (Strips)"| Doc["Sliding-Window Ink Reranker -> ATSP + Or-opt"]
    Input -->|"Nhánh Bích họa mòn (DAFNE SE2)"| Eroded["ConvNeXt Distractor Gate + Rim Outpainter -> FactorGraphSE2"]
```

---

## Bộ 7 Mô hình ONNX (`weights/`)

Tất cả trọng số đã được huấn luyện hoàn chỉnh trên **NVIDIA GeForce RTX 3060 Laptop GPU** và xuất sẵn sang **ONNX Runtime (opset 17)** trong [`Shardelix-V16-SOTA/weights/`](Shardelix-V16-SOTA/weights/):

| Mô hình | File | Dung lượng | Tham số | Vai trò & Chỉ số Validation thực đo |
| :--- | :--- | :---: | :---: | :--- |
| **`CrossAttentionSeamNet` V4** | `sota_reranker.onnx` | `4.48 MB` | `1,132,097` | Chấm cặp biên `12px` + nhánh vật lý 18 kênh + 2 tầng Cross-Attention (`HardNegAcc = 81.21%`, `ValRer = 0.1383`) |
| **`SeamDualEncoder`** | `sota_edge_encoder.onnx` | `645 KB` | `154,497` | Truy xuất cạnh `O(N)` theo Symmetric InfoNCE trên 255 ứng viên (`Val R@1 = 72.1%`, `Val R@8 = 94.3%`) |
| **`WholeTileRetriever`** | `sota_tile_retriever.onnx` | `1.76 MB` | `449,137` | Truy xuất toàn mảnh `32×32` `O(N)` theo gradient ánh sáng/chân trời (**`Val TileR@8 = 95.7%`**) |
| **`GlobalCanvasCoViT`** | `sota_global_covit.onnx` | `2.77 MB` | `686,305` | Pretrained `ConvNeXt-Tiny` + 2D ViT trên khung ghép `32×64` (**`CoViTHardAcc = 87.42%`**, đối xứng `0.00e+00`) |
| **`JPDVTGlobalLayoutViT`** | `sota_layout_vit.onnx` | `3.27 MB` | `827,364` | Global Set-to-Grid Transformer suy luận hướng trọng trường & tọa độ $(y,x)$ (`UprightAcc = 44.3%`, `PosMAE = 0.239`) |
| **`FastHeteroscedasticRimOutpainter`** | `sota_rim_outpainter.onnx` | `3.26 MB` | `843,796` | Dilated UNet ngoại suy vành biên mòn `2–16 px` kèm bản đồ bất định $\sigma^2$ (**`ValDAFNE_HaloMAE = 20.88/255`**) |
| **`PretrainedMultiScaleBackbone`** | `sota_semantic_backbone.onnx` | `47.16 MB` | `ConvNeXt-T` | Trích xuất đặc trưng ngữ nghĩa đa tỷ lệ `576-D` bất biến xoay lọc mảnh nhiễu ngoại lai DAFNE |

*(Ngoài ra có checkpoint PyTorch EMA [`sota_reranker_best.pt`](Shardelix-V16-SOTA/weights/sota_reranker_best.pt) `4.35 MB` để fine-tune tiếp).*

---

## Kết quả Thực đo

### 1. Benchmark Ghép mảnh Đầu–Cuối trên Tập Holdout (SOTA V4, 100% ảnh chưa từng thấy)
Đo trực tiếp qua `solve(...)` mặc định (không dùng ground truth, báo cáo gốc tại [`reports/sota_v3_all3_holdout.json`](Shardelix-V16-SOTA/reports/sota_v3_all3_holdout.json)):

| Bộ Benchmark Holdout (Unseen) | Classical V1 `F1` | **Shardelix 2 `F1`** | Classical V1 `DPA` | **Shardelix 2 `DPA`** | Điểm nhấn thực đo |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **LSU Document Strips** *(24 dải xoay, $\sigma=28$, JPEG 35, ±1px jitter)* | 95.65% | **100.00%** | 0.00% | **100.00%** | **3/3 trang hoàn hảo 100%** (clean `100% → 100%`) |
| **DAFNE Frescoes** *(3 tranh cổ, 6×6 xoay, mòn 1px, $\sigma=22$, JPEG 55)* | 46.11% | **77.22%** *(+31.11%)* | 28.70% | **68.52%** *(**2.4×**)* | `dafne_26`: **`100%`**, `dafne_27`: **`0.0% → 100.0% DPA`** |
| **DIV2K 2K Photos** *(8 ảnh 2K, 8×8 xoay, $\sigma=26$, JPEG 50)* | 60.83% | **80.58%** *(+19.75%)* | 45.51% | **74.02%** *(+28.51%)* | 4/8 ảnh **`100%`**, `0894`: **`1.6% → 87.5% DPA`** |
| **Cho-432 Nhiễu** *(`cho_03, 05, 07, 09` — 432 mảnh, $\sigma=18$)* | 26.67% | **61.86%** *(**2.3×**)* | 13.77% | **50.87%** *(**3.7×**)* | `cho_05`: **`1.4% → 75.9%`**, `cho_07`: **`16.4% → 68.3% DPA`** |
| **DAFNE Outpainter & Distractor** *(`Resurrection_102`: 87 thật + 15 nhiễu)* | EDT MAE `23.54` | **ONNX MAE `20.94`** | — | **AUROC `88.35%`** | Đã nâng cấp lên `sota_semantic_backbone.onnx`; Top-15 lọc đúng `11/15` |

### 2. Kiểm chứng Nâng cấp Tầng V5 & Hệ thống
- **C++20 `fl_cycle_bp`**: `36.85 ms` cho `432` mảnh (`1,728` cạnh, `top_k=6`, `3` vòng lặp).
- **Cảm biến Wavelet 2D Immerkær**: Ảnh sạch `cho_01/03/05` đạt $\hat{\sigma} \in [0.17, 0.45]$; ảnh nhiễu/mòn đạt $\hat{\sigma} \in [11.39, 21.03]$.
- **Kiểm thử hồi quy**: `181 / 181` unit & integration tests đã PASS (`OK`) trước khi bổ sung thêm 3 bài test V5 mới (tổng `184` tests trong [`tests/`](Shardelix-V16-SOTA/tests/)).
- *Ghi chú*: Bộ 3 mô hình V5 (`sota_tile_retriever.onnx`, `sota_global_covit.onnx`, `sota_layout_vit.onnx`) vừa hoàn tất huấn luyện 22 epochs và xác minh shape động (`N = 16..432`); người dùng có thể chạy [`scripts/benchmark_sota_v5_toptier.py`](Shardelix-V16-SOTA/scripts/benchmark_sota_v5_toptier.py) bất cứ lúc nào để ghi nhận bảng điểm tổng kết V5 trên máy.

---

## Cài đặt & Khởi chạy nhanh

Mọi thao tác thực hiện trong thư mục [`Shardelix-V16-SOTA/`](Shardelix-V16-SOTA/):

```powershell
cd Shardelix-V16-SOTA
```

<details>
<summary><strong>1. Dựng môi trường Python 3.11 + PyTorch CUDA + Nhân C++20 (nếu cài mới)</strong></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements-sota.txt
.\.venv\Scripts\python.exe scripts\build_native.py
```

</details>

### 2. Chạy toàn bộ Unit & Integration Tests
```powershell
$env:PYTHONPATH = "src;."
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

### 3. Sử dụng trong Python API
```python
from shardelix.reconstruction.solver import solve
from shardelix.hybrid import HybridPipeline, TierConfig, ExecutionTier

# Cách 1: Gọi solve(...) mặc định — tự động kích hoạt Wavelet Sensor + Tháp 3 Tầng V5 + C++20 fl_cycle_bp
poses, diag = solve(pieces, shape, "grid", grid, rotations=True, auto_tune=True)

# Cách 2: Gọi trực tiếp HybridPipeline (tắt/bật riêng bằng biến môi trường SHARDELIX_ONNX_RERANKER=off)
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

### 4. Tái huấn luyện & Chạy Benchmark Top-Tier
```powershell
$env:PYTHONPATH = "src;."

# Chạy bộ Benchmark Holdout 6 suites (DAFNE, DIV2K 12 ảnh, Cho-432 Sạch/Nhiễu, LSU Strips, Resurrection_102)
.\.venv\Scripts\python.exe -u scripts\benchmark_sota_v5_toptier.py

# Huấn luyện lại tầng Micro-Seam (Dual-Encoder + CrossAttention)
.\.venv\Scripts\python.exe -u scripts\train_sota_v3_dual.py --epochs 24

# Huấn luyện lại tầng Macro-Vision (TileRetriever + GlobalCanvasCoViT + JPDVTLayoutViT)
.\.venv\Scripts\python.exe -u scripts\train_sota_v5_covit_layout.py --epochs 22

# Huấn luyện lại Rim Outpainter cho mảnh vỡ DAFNE
.\.venv\Scripts\python.exe -u scripts\train_sota_outpainter.py --epochs 18
```

---

## Cấu trúc Dự án

```text
shardelix2/
├── README.md                                       # Tài liệu tổng quan Shardelix 2
├── .gitignore                                      # Loại trừ cache tải về & corpus cục bộ lớn
└── Shardelix-V16-SOTA/
    ├── cpp/core.cpp                                # Nhân C++20 (fl_profiles, fl_loop_votes, fl_arc_votes, fl_cycle_bp)
    ├── src/shardelix/
    │   ├── native_core.py                          # Giao tiếp ctypes tới _fl_core.dll
    │   ├── hybrid/
    │   │   ├── reranker.py                         # ONNXDualEncoderRetriever, ONNXEdgeReranker, cycle_belief_propagation
    │   │   ├── macro_vision.py                     # Cảm biến Immerkær, WholeTileRetriever, GlobalCanvasCoViT, JPDVT Polish
    │   │   ├── strip_reranker.py                   # Sliding-Window Ink-Weighted Document Strip Reranker
    │   │   ├── dafne_enhancer.py                   # ConvNeXt Semantic Distractor Gate & Curved SE(2) Rescorer
    │   │   ├── bridge.py                           # ONNXRimOutpainterBridge & UncertaintyEnsembleBridge
    │   │   ├── factor_graph.py                     # Tối ưu đồ thị SE(2) + SDF + ràng buộc must/cannot-link
    │   │   └── pipeline.py · registry.py           # HybridPipeline 3-Tier & Plugin Registry
    │   └── reconstruction/                         # Bộ giải chính (solver.py), strips/ordering.py, irregular/eroded.py
    ├── scripts/                                    # Build C++20, tải corpus, train V3/V4/V5/Outpainter & benchmark
    ├── weights/                                    # 7 mô hình ONNX + checkpoint PyTorch EMA
    ├── tests/                                      # 184 bài kiểm thử đơn vị & tích hợp
    └── reports/ · docs/ · benchmarks/              # Báo cáo thực nghiệm & tài liệu kỹ thuật
```

---

## Giấy phép & Ghi nhận

- Phát hành theo **[MIT License](Shardelix-V16-SOTA/LICENSE)**.
- Cảm hứng học thuật: *JPDVT* (CVPR 2024), *DiffAssemble* (CVPR), *PuzzleFusion* (NeurIPS), *Immerkær (1996)* 2D Noise Estimation, cùng các bộ dữ liệu nghiên cứu *DIV2K*, *DAFNE*, *Cho MIT 2010*, và *LSU DocDataset*.
- Tài liệu chi tiết bên trong package: [`Shardelix-V16-SOTA/README.md`](Shardelix-V16-SOTA/README.md) · [`SOTA_TRAINING_GUIDE.md`](Shardelix-V16-SOTA/SOTA_TRAINING_GUIDE.md).
