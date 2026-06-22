"""Export a torch module to ONNX with a clean, checkable graph."""

from __future__ import annotations

import os
from typing import Sequence

import torch
import onnx


def export_to_onnx(
    model: torch.nn.Module,
    sample_input: torch.Tensor,
    path: str,
    input_names: Sequence[str] = ("input",),
    output_names: Sequence[str] = ("output",),
    dynamic_batch: bool = True,
    opset: int = 17,
) -> str:
    """Trace ``model`` on ``sample_input`` and write an ONNX file to ``path``.

    The model is put in eval mode before export so batchnorm runs in its
    inference form. When ``dynamic_batch`` is set the batch dimension of the
    named input and output is marked dynamic so the exported model accepts any
    batch size at inference time. The written graph is validated with
    ``onnx.checker`` before the path is returned.
    """
    model = model.eval()
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)

    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            input_names[0]: {0: "batch"},
            output_names[0]: {0: "batch"},
        }

    with torch.no_grad():
        torch.onnx.export(
            model,
            sample_input,
            path,
            input_names=list(input_names),
            output_names=list(output_names),
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            # Use the TorchScript exporter so the export path has no dependency
            # on onnxscript. It produces a stable, widely supported graph.
            dynamo=False,
        )

    onnx_model = onnx.load(path)
    onnx.checker.check_model(onnx_model)
    return path
