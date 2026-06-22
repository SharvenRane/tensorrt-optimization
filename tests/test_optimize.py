"""Tests for graph and precision optimization passes."""

import os

import numpy as np
import onnx
from onnx import TensorProto

from src.optimize import (
    optimize_onnx_model,
    count_nodes,
    count_initializers,
    build_session,
    run_onnx,
)
from src.verify import torch_reference, max_abs_diff


def test_graph_optimization_runs_and_is_valid(conv_onnx, tmp_path):
    opt_path = os.path.join(str(tmp_path), "conv.opt.onnx")
    report = optimize_onnx_model(conv_onnx, opt_path, precision="fp32")
    assert os.path.exists(opt_path)
    onnx.checker.check_model(onnx.load(opt_path))
    assert report.precision == "fp32"
    assert report.graph_optimization_level == "ORT_ENABLE_ALL"


def test_graph_optimization_fuses_nodes(conv_onnx, tmp_path):
    # Conv plus batchnorm folding and conv plus relu fusion should not increase
    # node count; on this residual conv net it strictly reduces it.
    opt_path = os.path.join(str(tmp_path), "conv.opt.onnx")
    report = optimize_onnx_model(conv_onnx, opt_path, precision="fp32")
    assert report.nodes_after <= report.nodes_before
    assert report.nodes_after == count_nodes(opt_path)
    assert report.node_reduction >= 0


def test_report_as_dict_roundtrip(conv_onnx, tmp_path):
    opt_path = os.path.join(str(tmp_path), "conv.opt.onnx")
    report = optimize_onnx_model(conv_onnx, opt_path, precision="fp32")
    d = report.as_dict()
    assert d["nodes_before"] == report.nodes_before
    assert d["node_reduction"] == report.nodes_before - report.nodes_after
    assert d["precision"] == "fp32"


def test_fp16_precision_conversion(conv_onnx, tmp_path):
    opt_path = os.path.join(str(tmp_path), "conv.opt.onnx")
    fp16_path = os.path.join(str(tmp_path), "conv.fp16.onnx")
    report = optimize_onnx_model(
        conv_onnx, opt_path, precision="fp16", fp16_path=fp16_path
    )
    assert os.path.exists(fp16_path)
    assert report.precision == "fp16"
    assert report.float16_initializer_count > 0
    model = onnx.load(fp16_path)
    dtypes = {init.data_type for init in model.graph.initializer}
    assert TensorProto.FLOAT16 in dtypes


def test_invalid_precision_raises(conv_onnx, tmp_path):
    opt_path = os.path.join(str(tmp_path), "conv.opt.onnx")
    import pytest

    with pytest.raises(ValueError):
        optimize_onnx_model(conv_onnx, opt_path, precision="int8")


def test_mlp_optimization_preserves_outputs(mlp_model, mlp_onnx, mlp_input, tmp_path):
    opt_path = os.path.join(str(tmp_path), "mlp.opt.onnx")
    optimize_onnx_model(mlp_onnx, opt_path, precision="fp32")
    reference = torch_reference(mlp_model, mlp_input)
    session = build_session(opt_path, prefer_tensorrt=False)
    out = run_onnx(session, mlp_input)
    assert max_abs_diff(reference, out) < 1e-4


def test_initializer_count_stable_after_graph_opt(conv_onnx, tmp_path):
    opt_path = os.path.join(str(tmp_path), "conv.opt.onnx")
    report = optimize_onnx_model(conv_onnx, opt_path, precision="fp32")
    assert count_initializers(opt_path) == report.initializers_after
