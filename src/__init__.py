"""Inference optimization toolkit: torch to ONNX export plus graph and precision passes."""

from .models import TinyConvNet, TinyMLP
from .export import export_to_onnx
from .optimize import (
    OptimizationReport,
    optimize_onnx_model,
    build_session,
    run_onnx,
    count_initializers,
    count_nodes,
)
from .backend import select_providers, tensorrt_available
from .verify import compare_torch_onnx, max_abs_diff

__all__ = [
    "TinyConvNet",
    "TinyMLP",
    "export_to_onnx",
    "OptimizationReport",
    "optimize_onnx_model",
    "build_session",
    "run_onnx",
    "count_initializers",
    "count_nodes",
    "select_providers",
    "tensorrt_available",
    "compare_torch_onnx",
    "max_abs_diff",
]
