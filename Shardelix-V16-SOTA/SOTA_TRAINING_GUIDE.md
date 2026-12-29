# Shardelix V16-Hybrid (SOTA Neuro-Symbolic Edition) — Hướng dẫn tự Train trên GPU

Kho mã nguồn này đã tích hợp sẵn toàn bộ nâng cấp **V16-Classical (C++20)** và kiến trúc **V16-Hybrid 3-Tier** (`src/shardelix/hybrid/`).

## 1. Cài đặt môi trường & biên dịch nhân C++20
```bash
pip install -r requirements-sota.txt
python3 scripts/build_native.py
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py"
```

## 2. Tự huấn luyện SOTA Cross-Attention Edge Reranker (tự sinh nhãn, không cần gán nhãn tay)
Chuẩn bị một thư mục chứa ảnh tự nhiên hoặc tài liệu (ví dụ DIV2K, OpenImages, WikiArt, DocLayNet), sau đó chạy:
```bash
PYTHONPATH=src python3 scripts/train_sota_reranker.py \
    --data-dir /path/to/your/images \
    --epochs 30 \
    --batch-size 64 \
    --samples-per-epoch 40000 \
    --export-onnx weights/sota_reranker.onnx
```
Script sẽ tự động:
- Cắt mảnh ngẫu nhiên, xoay 4 hướng, thêm nhiễu cảm biến ($\sigma \in [4, 36]$), nén JPEG và bào mòn biên 0–2 px.
- Lấy mẫu âm khó (hard negatives) trong cùng bức ảnh để ép mạng học đúng chỗ Classical CV hay nhầm.
- Huấn luyện mạng `CrossAttentionSeamNet` (ConvNeXt + Bidirectional Cross-Attention) bằng Focal BCE Loss + AMP FP16.
- Xuất thẳng ra `weights/sota_reranker.onnx` tương thích 1-1 với `ONNXEdgeReranker`.

## 3. Cắm trọng số SOTA vào Pipeline
```python
from shardelix.hybrid import HybridPipeline, TierConfig, ExecutionTier

pipe = HybridPipeline(
    TierConfig(
        tier=ExecutionTier.FULL_HYBRID,
        top_k_rerank=16,
        rerank_alpha=0.50,
        onnx_reranker_path="weights/sota_reranker.onnx",
    )
)
costs = pipe.compute_tile_costs(pieces, rotations=True)
```

## 4. Kích hoạt DINOv2 + Diffusion Outpainting cho mảnh scan mòn nặng (DAFNE)
Trên máy có GPU, dùng trực tiếp hai plugin trong `src/shardelix/hybrid/foundation.py`:
- `DINOv2SemanticProposer(model_name="dinov2_vitb14")` để lọc mảnh nhiễu và đề xuất cặp đồng ngữ cảnh.
- `DiffusionUncertaintyBridge()` để ngoại suy cầu nối xuyên khe mòn kèm bản đồ bất định $\sigma^2(x, y)$, sau đó đưa vào `FactorGraphSE2` (hỗ trợ cả `pin_pose`, `add_must_link`, `add_cannot_link`).
