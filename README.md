<div align="center">

<img src="Shardelix-V16-SOTA/docs/assets/shardelix-mark.svg" width="88" height="88" alt="Shardelix V16-SOTA logo">

# Shardelix V16-SOTA

**Hệ thống Tái ghép Mảnh ảnh & Tài liệu Neuro-Symbolic (C++20 Classical CV + CrossAttentionSeamNet V2 ONNX)**

*Tái ghép chính xác các mảnh ảnh, tài liệu xé dải và tranh bích họa cổ bị xoay, nhiễu cảm biến nặng, nén JPEG hoặc bào mòn biên — hoàn toàn mù (blind-only), không dùng ground truth hay ảnh gốc khi giải.*

[![Edition](https://img.shields.io/badge/Edition-V16--SOTA%20Hybrid-2563eb?style=flat-square)](Shardelix-V16-SOTA/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)](Shardelix-V16-SOTA/pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%20CUDA%2012.4-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](Shardelix-V16-SOTA/requirements-sota.txt)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.32-005ced?style=flat-square)](Shardelix-V16-SOTA/weights/sota_reranker.onnx)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20Native-00599c?style=flat-square&logo=cplusplus)](Shardelix-V16-SOTA/cpp/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-181%2F181%20PASS-16a34a?style=flat-square)](Shardelix-V16-SOTA/tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-139b85?style=flat-square)](Shardelix-V16-SOTA/LICENSE)

[Kiến trúc](#-kiến-trúc-v16-sota) ·
[Kết quả Benchmark](#-kết-quả-thực-đo-end-to-end-holdout) ·
[Cài đặt nhanh](#-cài-đặt--khởi-chạy-nhanh) ·
[Huấn luyện GPU](#-huấn-luyện-trên-gpu-rtx-3060) ·
[Cấu trúc Repo](#-cấu-trúc-workspace)

</div>

---

## Tổng quan

**Shardelix V16-SOTA** mở rộng động cơ Thị giác máy tính cổ điển **C++20** bằng kiến trúc **3-Tier Neuro-Symbolic Hybrid** (`src/shardelix/hybrid/`). Thay vì thay thế toàn bộ thuật toán hình học bằng mạng nơ-ron (vốn chậm $O(N^2)$ và dễ mất ổn định trên ảnh sạch), V16-SOTA kết hợp:

1. **Độ chính xác tuyệt đối 1-px của Classical CV** trên ảnh số sạch.
2. **Sức mạnh kháng nhiễu & bắc cầu biên mòn của `CrossAttentionSeamNet` V2** (`1.13M` tham số, ONNX Runtime) trên các ca khó: tranh bích họa cổ **DAFNE** bị mòn biên, ảnh tự nhiên **DIV2K** nhiễu cảm biến $\sigma=26$ + nén JPEG, và mảnh cắt **Cho-432** suy giảm chất lượng.
3. **Cơ chế `Noise-Adaptive Auto-Hybrid`** tích hợp thẳng vào `solve(...)` — tự động nhận diện mức độ suy giảm chất lượng ảnh (không dùng nhãn thật) để chọn chiến lược tối ưu nhất.

---

## Kiến trúc V16-SOTA

```mermaid
flowchart LR
    In["Mảnh đầu vào (Blind Firewall)"] --> MGC["C++20 / MGC3 Classical Cost Matrix"]
    MGC --> Loop["2x2 Loop Consensus (Tier 1)"]
    Loop -->|"100% Anchor / Ảnh sạch"| Out["Phục dựng & Kiểm chứng SE(2)"]
    Loop -->|"Chưa đồng thuận hết"| Sensor{"Cảm biến mù med_lap"}
    Sensor -->|"med_lap < 0.032 (α = 0.22)"| TopK["Top-K Candidate Filtering O(N·K)"]
    Sensor -->|"med_lap >= 0.032 (α = 0.48)"| TopK
    TopK --> ONNX["CrossAttentionSeamNet V2 (ONNX)"]
    ONNX --> Fuse["Anti-Leapfrog Cost Fusion + Line/Region Refine"]
    Fuse --> Out
```

### 1. Kiến trúc 3-Tier (`src/shardelix/hybrid/`)

| Tier | Tên gọi | Thành phần chính | Đặc điểm |
| :--- | :--- | :--- | :--- |
| **Tier 1** | `CLASSICAL` | `_fl_core.dll` (C++20), `mgc3`, vòng lặp `2×2`, ATSP tài liệu, khớp cung `SE(2)` | 100% tất định, cực nhanh, không phụ thuộc ML |
| **Tier 2** | `LIGHT_HYBRID` *(Auto mặc định)* | `ONNXEdgeReranker` + `rerank_cost_matrix` + `refine_grid_lines/regions` | Chấm lại Top-K ứng viên $O(N \cdot K)$, bảo toàn thứ bậc ngoài Top-K |
| **Tier 3** | `FULL_HYBRID` | `UncertaintyEnsembleBridge`, `DINOv2SemanticProposer`, `DiffusionUncertaintyBridge`, `FactorGraphSE2` | Ngoại suy kèm bản đồ bất định $\sigma^2(x,y)$, lọc distractor, ràng buộc `must/cannot-link` |

### 2. Mạng `CrossAttentionSeamNet` V2 (`1,132,097` tham số)
Đầu vào `(B, 6, 32, 12)` (dải biên `A` và `B` đảo chiều) $\rightarrow$ đầu ra `(B, 1)` logit đối xứng tuyệt đối (`|score(A, B) - score(B, A)| = 0.00e+00`):
- **Nhánh vật lý biên nhúng trực tiếp trong ONNX (`L=32`, 18 kênh đối xứng)**: tính trên không gian màu đối kháng $(Y, Rg, By)$ gồm sai số tiếp xúc `0-px`, ngoại suy MGC `1-px`, ngoại suy bình phương tối thiểu `4-px`, **ngoại suy bắc cầu qua vùng biên mòn `2..5 px` (chuyên trị vết mòn bích họa DAFNE)**, và tương quan đạo hàm dọc biên.
- **Nhánh ngữ cảnh 2D ConvNeXt (`dim=128`) + Learned Depth Projection `(1×6)`**: học trọng số theo độ sâu từ mép vào trong thay vì lấy trung bình phẳng.
- **1D Learnable Positional Encoding + 2 tầng Pre-Norm Bidirectional Cross-Attention + Aligned Conv1D**.

### 3. Chống *Non-Top-K Leapfrog* & Cảm biến mù `med_lap`
- Trong [reranker.py](Shardelix-V16-SOTA/src/shardelix/hybrid/reranker.py), `rerank_cost_matrix` áp đặt prior bảo toàn thứ bậc cho các cặp ngoài Top-K để ứng viên hạng `K+1+` chưa chấm điểm không thể nhảy cóc vượt lên hạng 1; đồng thời vector hóa `_resize_strip` (nhanh gấp 25×) và tự động nạp `CUDAExecutionProvider` / `CPUExecutionProvider`.
- Trong [solver.py](Shardelix-V16-SOTA/src/shardelix/reconstruction/solver.py), cảm biến mù đạo hàm bậc 2 nội vùng (`med_lap`) tự động giữ nguyên nhánh Classical `1-px` trên ảnh số sạch và kích hoạt `sota-hybrid-consensus-v16` khi phát hiện nhiễu hoặc mòn biên. Có thể tắt/bật bằng `SHARDELIX_ONNX_RERANKER=off`.

---

## Kết quả Thực đo (End-to-End Holdout)

Toàn bộ kết quả dưới đây được đo trực tiếp qua `solve(...)` mặc định trên **dữ liệu Holdout hoàn toàn chưa từng thấy khi train** (tách biệt 100% khỏi `data/sota_corpus/train`):

| Bộ Benchmark Holdout (Unseen) | Classical `F1` | **SOTA V4 `F1`** | Classical `DPA` | **SOTA V4 `DPA`** | Tiến trình & Điểm nhấn thực đo |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **DAFNE Frescoes** *(3 tranh cổ, 6×6 xoay, mòn biên 1px + $\sigma=22$ + JPEG 55)* | 46.11% | **77.22%** *(+31.11%)* | 28.70% | **68.52%** *(**2.4×**)* | `dafne_26`: **`100%`**, `dafne_27`: **`0.0% → 100.0%` (`V2 80.6% → V3 97.2% → V4 100%`)**, `dafne_28`: `21.7% → 31.7% F1` |
| **DIV2K 2K Photos** *(8 ảnh 2K, 8×8 xoay, $\sigma=26$ + JPEG 50)* | 60.83% | **80.58%** *(+19.75%)* | 45.51% | **74.02%** *(+28.51%)* | `0889, 0892, 0893, 0895`: **`100%`**, `0891`: **`95.3% DPA`**, `0894`: **`1.6% → 87.5% DPA` (`90.2% F1`)** |
| **Cho-432 Holdout Nhiễu** *(`cho_03, 05, 07, 09` — 432 mảnh, $\sigma=18$)* | 26.67% | **61.86%** *(**2.3×**)* | 13.77% | **50.87%** *(**3.7×**)* | `cho_03`: `37.0% → 59.3%`, `cho_05`: **`1.4% → 75.9% DPA`**, `cho_07`: **`16.4% → 68.3% DPA`**, `cho_09`: `12.7% → 43.1% F1` |
| **Cho-432 Holdout Sạch** *(`cho_01`, `cho_03` — 432 mảnh)* | 93.31% | **90.82%** | 94.44% | **90.40%** | `cho_03 = 100.00%`, `cho_01` có texture tần số cao kích hoạt nhánh `sota-hybrid` (`80.79% DPA`) |
| **LSU Document Strips** *(`doc03, 07, 13`, 24 dải xoay, $\sigma=28$ + JPEG 35 + ±1px jitter)* | 95.65% | **100.00%** *(3/3)* | 0.00% | **100.00%** *(3/3)* | Clean check `100.00% → 100.00%`; Degraded **3/3 hoàn hảo 100%** |
| **DAFNE Eroded Outpainter & Distractor** *(`Resurrection_102`: 87 thật + 15 nhiễu)* | EDT MAE `23.54` | **ONNX MAE `20.94`** | — | **AUROC `88.12%`** | Uncertainty-error corr `r = 0.338`; **Top-15 lọc đúng `11/15` (73.3%) distractor** |

### Tổng kết 3 Mô hình ONNX & Kiểm thử Hồi quy (SOTA V4 — 920 ảnh đa miền)
- **Kho dữ liệu `data/sota_corpus/train/`**: **`920` ảnh độc lập** (`800` `DIV2K_train_HR` + `88` `DIV2K_valid_HR` + `11` `DAFNE` + `19` Benchmark Dev + `2` repo examples); `21` ảnh `val/` giữ nguyên không rò rỉ.
- **Bộ trọng số `weights/` (đều xuất ONNX Runtime FP32)**:
  - `sota_edge_encoder.onnx` (`SeamDualEncoder`, `154,497` params): **`Val R@1 = 71.7–72.1%`**, **`Val R@8 = 94.1–94.3%`** trên 255 ứng viên đa miền (Symmetric InfoNCE, `NCE = 1.637`).
  - `sota_reranker.onnx` (`CrossAttentionSeamNet` V4, `1,132,097` params): **`HardNegAcc = 81.21%`**, **`ValRer = 0.1383`** (Online Hard-Negative Mining trên **`1,382,400` cặp biên** + nhánh vật lý biên 18 kênh nhúng ONNX).
  - `sota_rim_outpainter.onnx` (`FastHeteroscedasticRimOutpainter`, `843,796` params): **`ValDAFNE_HaloMAE = 20.88/255`** (`GNLL = -1.5490`).
- **Kiểm thử hệ thống**: **181 / 181 unit & integration tests PASSED (`OK`)** cùng nhân C++20 `_fl_core.dll`.

---

## Cài đặt & Khởi chạy nhanh

Môi trường `.venv` (Python 3.11 + PyTorch 2.6.0+cu124) và nhân C++20 `_fl_core.dll` đã được dựng sẵn trong `Shardelix-V16-SOTA/`.

<details>
<summary><strong>1. Cài đặt lại từ đầu & Biên dịch nhân C++20</strong></summary>

```powershell
cd D:\Master\Computer_Vision\shardelix2\Shardelix-V16-SOTA
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements-sota.txt
.\.venv\Scripts\python.exe scripts\build_native.py
```

</details>

### 2. Chạy toàn bộ 178 Unit & Integration Tests
```powershell
cd D:\Master\Computer_Vision\shardelix2\Shardelix-V16-SOTA
$env:PYTHONPATH = "src;."
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

### 3. Sử dụng trong Python API
```python
from shardelix.reconstruction.solver import solve
from shardelix.hybrid import HybridPipeline, TierConfig, ExecutionTier

# Cách 1: Gọi trực tiếp solve(...) — tự kích hoạt Noise-Adaptive Auto-Hybrid khi cần
poses, diag = solve(pieces, shape, "grid", grid, rotations=True, auto_tune=True)

# Cách 2: Chủ động dùng HybridPipeline (Tier 2 / Tier 3)
pipe = HybridPipeline(
    TierConfig(
        tier=ExecutionTier.FULL_HYBRID,
        top_k_rerank=16,
        rerank_alpha=0.48,
        onnx_reranker_path="weights/sota_reranker.onnx",
    )
)
costs = pipe.compute_tile_costs(pieces, rotations=True)
```

---

## Huấn luyện trên GPU RTX 3060 & Benchmark

```powershell
cd D:\Master\Computer_Vision\shardelix2\Shardelix-V16-SOTA

# Bước 1: Tạo kho dữ liệu đa miền không rò rỉ (DIV2K + 14 bộ DAFNE + Benchmark Dev Split)
.\.venv\Scripts\python.exe -u scripts\prepare_sota_dataset.py

# Bước 2: Huấn luyện CrossAttentionSeamNet V2 (EMA + AMP FP16) và xuất ONNX
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -u scripts\train_sota_reranker.py `
    --data-dir data/sota_corpus/train `
    --val-dir data/sota_corpus/val `
    --val-samples 3000 `
    --epochs 30 `
    --batch-size 128 `
    --samples-per-epoch 25000 `
    --lr 6e-4 `
    --dim 128 `
    --workers 0 `
    --save-pt weights/sota_reranker_best.pt `
    --export-onnx weights/sota_reranker.onnx

# Bước 3: Chạy đối đầu Classical vs SOTA Auto-Hybrid trên các tập Holdout
$env:PYTHONPATH = "src;."
.\.venv\Scripts\python.exe -u scripts\benchmark_sota_holdout.py
```

---

## Cấu trúc Workspace

```text
shardelix2/
├── README.md                                  # Tài liệu tổng quan & hướng dẫn toàn workspace
├── Shardelix_V16_SOTA_Hybrid_Repo.zip         # Gói mã nguồn gốc ban đầu
└── Shardelix-V16-SOTA/                        # Mã nguồn chính đã cài đặt, biên dịch & huấn luyện
    ├── .venv/                                 # Python 3.11 + PyTorch 2.6.0+cu124 + ONNX Runtime
    ├── cpp/                                   # Mã nguồn C++20 (_fl_core.dll)
    ├── src/shardelix/
    │   ├── hybrid/                            # V16-Hybrid 3-Tier (registry, reranker, bridge, factor_graph, foundation, pipeline)
    │   └── reconstruction/                    # Bộ giải Classical & Noise-Adaptive Auto-Hybrid (solver.py)
    ├── scripts/
    │   ├── build_native.py                    # Biên dịch nhân C++20
    │   ├── prepare_sota_dataset.py            # Tải & tách kho dữ liệu đa miền không rò rỉ
    │   ├── train_sota_reranker.py             # Huấn luyện CrossAttentionSeamNet V2 & xuất ONNX
    │   └── benchmark_sota_holdout.py          # Chấm điểm Holdout độc lập
    ├── weights/
    │   ├── sota_reranker_best.pt              # Checkpoint PyTorch EMA tốt nhất
    │   └── sota_reranker.onnx                 # Mô hình ONNX Runtime (4.5 MB)
    ├── data/
    │   ├── examples/                          # Ảnh mẫu đi kèm repo
    │   └── sota_corpus/                       # 120 ảnh train + 21 ảnh val (tách biệt Holdout)
    ├── tests/                                 # 178 unit & integration tests
    └── docs/ · reports/ · benchmarks/         # Tài liệu kỹ thuật, báo cáo và bộ chấm điểm
```

---

## Tài liệu liên quan & Giấy phép

- [Tài liệu gốc Shardelix-V16-SOTA](Shardelix-V16-SOTA/README.md) — Hướng dẫn CLI, Web Studio, thuật toán Classical và các benchmark chuẩn.
- [Hướng dẫn Train GPU & Foundation Plugins](Shardelix-V16-SOTA/SOTA_TRAINING_GUIDE.md) — Chi tiết cấu hình DINOv2 & Diffusion Outpainting.
- [Chỉ mục Tài liệu Kỹ thuật](Shardelix-V16-SOTA/docs/README.md) — Báo cáo kỹ thuật, quy ước tọa độ và nguồn dữ liệu.
- **Lưu ý nghiên cứu**: Toàn bộ đánh giá tuân thủ nguyên tắc *blind-only* (không rò rỉ nhãn thật hoặc ảnh gốc vào bước giải). Phát hành theo [MIT License](Shardelix-V16-SOTA/LICENSE).
