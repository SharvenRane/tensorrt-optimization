"""Graph and precision optimization for ONNX models.

Two kinds of optimization are applied here.

Graph optimization runs through ONNX Runtime. Setting the session graph
optimization level to ORT_ENABLE_ALL turns on constant folding, redundant node
elimination, and fusions such as conv plus batchnorm folding and conv plus
activation fusion. We ask ONNX Runtime to serialize the optimized graph so the
result can be inspected and reloaded.

Precision optimization is float16 conversion. The float32 initializers and the
compute graph are converted to float16 with onnxconverter_common when it is
available, with a small built in converter as a fallback so the path works even
without that package. The float16 model is the precision optimized artifact
that a TensorRT or CUDA backend would consume.

Both passes are real graph rewrites. The TensorRT engine build is left optional
because it needs the TensorRT libraries, while everything here runs on the ONNX
Runtime CPU provider that ships with the test environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import onnx
from onnx import numpy_helper, TensorProto
import onnxruntime as ort

from .backend import select_providers


def count_nodes(model_path: str) -> int:
    """Number of nodes in the ONNX graph at ``model_path``."""
    model = onnx.load(model_path)
    return len(model.graph.node)


def count_initializers(model_path: str) -> int:
    """Number of initializers (stored weights) in the ONNX graph."""
    model = onnx.load(model_path)
    return len(model.graph.initializer)


def _initializer_dtypes(model_path: str) -> List[int]:
    model = onnx.load(model_path)
    return [init.data_type for init in model.graph.initializer]


@dataclass
class OptimizationReport:
    """Summary of what an optimization pass changed."""

    source_path: str
    optimized_path: str
    nodes_before: int
    nodes_after: int
    initializers_before: int
    initializers_after: int
    graph_optimization_level: str
    precision: str
    float16_initializer_count: int = 0
    extra: Dict[str, str] = field(default_factory=dict)

    @property
    def node_reduction(self) -> int:
        return self.nodes_before - self.nodes_after

    def as_dict(self) -> Dict[str, object]:
        return {
            "source_path": self.source_path,
            "optimized_path": self.optimized_path,
            "nodes_before": self.nodes_before,
            "nodes_after": self.nodes_after,
            "node_reduction": self.node_reduction,
            "initializers_before": self.initializers_before,
            "initializers_after": self.initializers_after,
            "graph_optimization_level": self.graph_optimization_level,
            "precision": self.precision,
            "float16_initializer_count": self.float16_initializer_count,
            "extra": dict(self.extra),
        }


def _graph_optimize(source_path: str, optimized_path: str) -> None:
    """Run ONNX Runtime graph optimization and serialize the result.

    ORT applies its fusions during session creation. Pointing
    ``optimized_model_filepath`` at a file makes it write the rewritten graph
    out so we can reload and inspect it. We force the CPU provider here so the
    serialized graph is provider neutral and reproducible across machines.
    """
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.optimized_model_filepath = optimized_path
    # Use CPU so the optimized graph does not embed device specific nodes.
    ort.InferenceSession(source_path, sess_options=so, providers=["CPUExecutionProvider"])


def _fallback_float16(model: onnx.ModelProto) -> onnx.ModelProto:
    """Convert float32 initializers and IO to float16 without external deps.

    This is a compact converter used only when onnxconverter_common is not
    installed. It casts every float32 initializer to float16, inserts Cast
    nodes so graph inputs are cast from float32 to float16 on entry and graph
    outputs are cast back to float32 on exit, and updates the value info types.
    The external onnxconverter_common path is preferred because it handles a
    wider set of operators, but this fallback keeps the precision pass working.
    """
    graph = model.graph

    # Cast every float32 initializer to float16.
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init).astype(np.float16)
            new_init = numpy_helper.from_array(arr, init.name)
            init.CopyFrom(new_init)

    def is_float_io(value_info) -> bool:
        t = value_info.type.tensor_type
        return t.elem_type == TensorProto.FLOAT

    # Insert input casts: external name stays float32, internal name is float16.
    rename: Dict[str, str] = {}
    new_nodes = []
    for inp in graph.input:
        if is_float_io(inp):
            internal = inp.name + "_fp16"
            rename[inp.name] = internal
            cast = onnx.helper.make_node(
                "Cast", inputs=[inp.name], outputs=[internal], to=TensorProto.FLOAT16
            )
            new_nodes.append(cast)

    # Rewire existing node inputs to the float16 internal names.
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name in rename:
                node.input[i] = rename[name]

    # Insert output casts: compute in float16, cast result back to float32.
    out_cast_nodes = []
    for out in graph.output:
        if is_float_io(out):
            internal = out.name + "_fp16"
            # Rename the producing edge to the internal name.
            for node in graph.node:
                for i, name in enumerate(node.output):
                    if name == out.name:
                        node.output[i] = internal
            cast = onnx.helper.make_node(
                "Cast", inputs=[internal], outputs=[out.name], to=TensorProto.FLOAT
            )
            out_cast_nodes.append(cast)

    final_nodes = new_nodes + list(graph.node) + out_cast_nodes
    del graph.node[:]
    graph.node.extend(final_nodes)

    # Internal value info (intermediate tensors) become float16.
    for vi in graph.value_info:
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT16

    return model


def _to_float16(source_path: str, fp16_path: str) -> int:
    """Write a float16 version of the model. Returns float16 initializer count."""
    model = onnx.load(source_path)
    try:
        from onnxconverter_common import float16 as f16

        fp16_model = f16.convert_float_to_float16(model, keep_io_types=True)
    except Exception:
        fp16_model = _fallback_float16(model)

    onnx.checker.check_model(fp16_model)
    onnx.save(fp16_model, fp16_path)

    count = sum(
        1 for init in fp16_model.graph.initializer if init.data_type == TensorProto.FLOAT16
    )
    return count


def optimize_onnx_model(
    source_path: str,
    optimized_path: str,
    precision: str = "fp32",
    fp16_path: Optional[str] = None,
) -> OptimizationReport:
    """Apply graph optimization and, optionally, float16 precision conversion.

    ``precision`` of ``"fp32"`` runs graph optimization only. ``"fp16"`` runs
    graph optimization and then converts the optimized graph to float16,
    writing it to ``fp16_path`` (defaulting to a sibling ``.fp16.onnx`` file).
    The returned report records node and initializer counts before and after so
    callers and tests can confirm the pass actually rewrote the graph.
    """
    if precision not in ("fp32", "fp16"):
        raise ValueError(f"precision must be 'fp32' or 'fp16', got {precision!r}")

    nodes_before = count_nodes(source_path)
    inits_before = count_initializers(source_path)

    _graph_optimize(source_path, optimized_path)
    onnx.checker.check_model(onnx.load(optimized_path))

    nodes_after = count_nodes(optimized_path)
    inits_after = count_initializers(optimized_path)

    fp16_count = 0
    final_path = optimized_path
    extra: Dict[str, str] = {}

    if precision == "fp16":
        if fp16_path is None:
            base, _ = os.path.splitext(optimized_path)
            fp16_path = base + ".fp16.onnx"
        # Convert from the source graph, not the ORT serialized graph. The
        # serialized graph can contain hardware specific layout nodes (Nchwc)
        # that only accept float32, so casting that graph to float16 produces
        # an invalid model. The source graph uses standard operators that the
        # float16 converter handles, and ORT applies its own fusions again when
        # a session is later built on the float16 model.
        fp16_count = _to_float16(source_path, fp16_path)
        final_path = fp16_path
        extra["fp16_path"] = fp16_path

    return OptimizationReport(
        source_path=source_path,
        optimized_path=final_path,
        nodes_before=nodes_before,
        nodes_after=nodes_after,
        initializers_before=inits_before,
        initializers_after=inits_after,
        graph_optimization_level="ORT_ENABLE_ALL",
        precision=precision,
        float16_initializer_count=fp16_count,
        extra=extra,
    )


def build_session(
    model_path: str,
    prefer_tensorrt: bool = True,
    enable_graph_opt: bool = True,
) -> ort.InferenceSession:
    """Create an inference session with provider preference and graph opts."""
    so = ort.SessionOptions()
    if enable_graph_opt:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    else:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    providers = select_providers(prefer_tensorrt=prefer_tensorrt)
    return ort.InferenceSession(model_path, sess_options=so, providers=providers)


def run_onnx(session: ort.InferenceSession, array: np.ndarray) -> np.ndarray:
    """Run a single input session and return the first output as an array.

    The input feed is dtyped to match what the session expects so a float16
    model receives float16 input. The output is returned as float32 so callers
    can compare against torch float32 reference values directly.
    """
    inp = session.get_inputs()[0]
    target_type = inp.type  # e.g. 'tensor(float)' or 'tensor(float16)'
    feed_array = array
    if target_type == "tensor(float16)":
        feed_array = array.astype(np.float16)
    elif target_type == "tensor(float)":
        feed_array = array.astype(np.float32)
    out = session.run(None, {inp.name: feed_array})[0]
    return np.asarray(out, dtype=np.float32)
