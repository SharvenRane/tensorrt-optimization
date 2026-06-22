"""Tests for torch to ONNX export."""

import os

import numpy as np
import onnx
import torch

from src.export import export_to_onnx
from src.optimize import build_session, run_onnx
from src.verify import torch_reference, max_abs_diff


def test_export_creates_valid_onnx(conv_onnx):
    assert os.path.exists(conv_onnx)
    model = onnx.load(conv_onnx)
    # check_model raises if the graph is malformed.
    onnx.checker.check_model(model)
    assert len(model.graph.node) > 0
    assert len(model.graph.initializer) > 0


def test_export_dynamic_batch_axis(conv_model, conv_input, tmp_path):
    path = os.path.join(str(tmp_path), "dyn.onnx")
    export_to_onnx(conv_model, torch.from_numpy(conv_input), path, dynamic_batch=True)
    model = onnx.load(path)
    in_dims = model.graph.input[0].type.tensor_type.shape.dim
    # First dim should be a named (dynamic) parameter, not a fixed integer.
    assert in_dims[0].dim_param != ""


def test_export_run_matches_torch(conv_model, conv_onnx, conv_input):
    reference = torch_reference(conv_model, conv_input)
    session = build_session(conv_onnx, prefer_tensorrt=False)
    out = run_onnx(session, conv_input)
    assert out.shape == reference.shape
    assert max_abs_diff(reference, out) < 1e-4


def test_export_accepts_different_batch_size(conv_model, conv_onnx):
    # Exported with batch 2, run with batch 3 thanks to the dynamic axis.
    session = build_session(conv_onnx, prefer_tensorrt=False)
    rng = np.random.default_rng(99)
    big = rng.standard_normal((3, 3, 16, 16)).astype(np.float32)
    out = run_onnx(session, big)
    assert out.shape[0] == 3
