"""Safe ONNX Runtime session management with bounded VRAM & automatic CPU fallback.

Prevents `BFCArena::AllocateRawInternal` OOM errors on 4-6 GB laptop GPUs when
multiple Shardelix2 ONNX models (Scale-1, Scale-2, Scale-3, Outpainter, Semantic
Backbone) execute in the same Python process.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

_CPU_FALLBACK_SESSIONS: Dict[str, Any] = {}
_FALLBACK_TO_CPU_KEYS: set[str] = set()


def create_safe_onnx_session(
    model_path: str,
    providers: Optional[List[str]] = None,
    gpu_mem_limit_mb: int = 1536,
) -> Any:
    """Create an ONNX Runtime InferenceSession with bounded CUDA arena growth."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3  # suppress verbose Memcpy/CUDA fallback spam

    force_cpu = os.environ.get("SHARDELIX_ONNX_DEVICE", "").strip().lower() == "cpu"
    if providers is None:
        if force_cpu:
            providers = ["CPUExecutionProvider"]
        else:
            avail = set(ort.get_available_providers())
            if "CUDAExecutionProvider" in avail:
                cuda_opts = {
                    "arena_extend_strategy": "kSameAsRequested",
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "gpu_mem_limit": int(gpu_mem_limit_mb) * 1024 * 1024,
                }
                providers = [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(model_path), sess_options=so, providers=providers)


def run_onnx_safe(session: Any, model_path: str, output_name: str, feed_dict: Dict[str, Any]) -> Any:
    """Run an ONNX session, falling back cleanly and persistently to CPU on CUDA OOM."""
    key = str(model_path)
    if key in _FALLBACK_TO_CPU_KEYS:
        return _CPU_FALLBACK_SESSIONS[key].run([output_name], feed_dict)[0]
    try:
        return session.run([output_name], feed_dict)[0]
    except Exception:
        cpu_sess = _CPU_FALLBACK_SESSIONS.get(key)
        if cpu_sess is None:
            cpu_sess = create_safe_onnx_session(key, providers=["CPUExecutionProvider"])
            _CPU_FALLBACK_SESSIONS[key] = cpu_sess
        _FALLBACK_TO_CPU_KEYS.add(key)
        return cpu_sess.run([output_name], feed_dict)[0]
