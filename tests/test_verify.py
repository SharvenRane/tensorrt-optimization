"""Tests that the optimized ONNX model matches the torch model within tolerance."""

import os

import numpy as np

from src.optimize import optimize_onnx_model
from src.verify import compare_torch_onnx, max_abs_diff


def test_optimized_fp32_matches_torch(conv_model, conv_onnx, conv_input, tmp_path):
    opt_path = os.path.join(str(tmp_path), "conv.opt.onnx")
    optimize_onnx_model(conv_onnx, opt_path, precision="fp32")
    reference, out, diff = compare_torch_onnx(
        conv_model, opt_path, conv_input, prefer_tensorrt=False
    )
    assert reference.shape == out.shape
    # Graph optimization must not change the numerics beyond float noise.
    assert diff < 1e-4


def test_optimized_fp16_matches_torch_loose(conv_model, conv_onnx, conv_input, tmp_path):
    opt_path = os.path.join(str(tmp_path), "conv.opt.onnx")
    fp16_path = os.path.join(str(tmp_path), "conv.fp16.onnx")
    optimize_onnx_model(conv_onnx, opt_path, precision="fp16", fp16_path=fp16_path)
    reference, out, diff = compare_torch_onnx(
        conv_model, fp16_path, conv_input, prefer_tensorrt=False
    )
    assert reference.shape == out.shape
    # Float16 trades precision for speed, so the tolerance is looser but the
    # outputs should still track the float32 reference closely.
    assert diff < 5e-2


def test_max_abs_diff_zero_for_identical():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert max_abs_diff(a, a.copy()) == 0.0


def test_max_abs_diff_shape_mismatch_raises():
    import pytest

    with pytest.raises(ValueError):
        max_abs_diff(np.zeros((2, 2)), np.zeros((3, 2)))


def test_mlp_fp32_matches_torch(mlp_model, mlp_onnx, mlp_input, tmp_path):
    opt_path = os.path.join(str(tmp_path), "mlp.opt.onnx")
    optimize_onnx_model(mlp_onnx, opt_path, precision="fp32")
    reference, out, diff = compare_torch_onnx(
        mlp_model, opt_path, mlp_input, prefer_tensorrt=False
    )
    assert diff < 1e-4
