"""多视角视觉模型的 ONNX Runtime 会话封装。只在本地权重上运行，不联网。"""

from __future__ import annotations

import hashlib

import onnxruntime as ort


def session(path, threads: int, expected_sha256: str | None = None):
    """校验权重摘要并创建 CPU 会话；返回 (session, input_name)。"""
    weights = path.read_bytes()
    if expected_sha256 and hashlib.sha256(weights).hexdigest() != expected_sha256:
        raise ValueError(f"ONNX 权重校验失败 {path.name}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, int(threads))
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    runner = ort.InferenceSession(weights, options, providers=["CPUExecutionProvider"])
    return runner, runner.get_inputs()[0].name
