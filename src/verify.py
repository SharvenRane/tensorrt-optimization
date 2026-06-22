"""Numerical verification between torch and optimized ONNX models."""

from __future__ import annotations

import numpy as np
import torch

from .optimize import build_session, run_onnx


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Largest absolute elementwise difference between two arrays."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return float(np.max(np.abs(a - b)))


def torch_reference(model: torch.nn.Module, array: np.ndarray) -> np.ndarray:
    """Forward pass of a torch model returned as a float32 numpy array."""
    model = model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(array.astype(np.float32)))
    return out.detach().cpu().numpy().astype(np.float32)


def compare_torch_onnx(
    model: torch.nn.Module,
    onnx_path: str,
    array: np.ndarray,
    prefer_tensorrt: bool = True,
):
    """Run torch and the ONNX model on the same input and return both plus diff.

    Returns a tuple ``(reference, onnx_out, max_abs_diff)``. The caller asserts
    on the diff against a tolerance that suits the precision of the ONNX model.
    """
    reference = torch_reference(model, array)
    session = build_session(onnx_path, prefer_tensorrt=prefer_tensorrt)
    onnx_out = run_onnx(session, array)
    return reference, onnx_out, max_abs_diff(reference, onnx_out)
