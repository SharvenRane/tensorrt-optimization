"""Backend and execution provider selection.

The TensorRT path is optional. When the TensorRT execution provider is present
in the ONNX Runtime build it is preferred, otherwise the code falls back to the
CUDA provider when available and finally to the CPU provider. The CPU provider
is always present, which keeps the test suite runnable on any machine.
"""

from __future__ import annotations

from typing import List

import onnxruntime as ort


def available_providers() -> List[str]:
    """Return the execution providers compiled into this ONNX Runtime build."""
    return list(ort.get_available_providers())


def tensorrt_available() -> bool:
    """True when the TensorRT execution provider is usable in this build."""
    return "TensorrtExecutionProvider" in available_providers()


def cuda_available() -> bool:
    """True when the CUDA execution provider is usable in this build."""
    return "CUDAExecutionProvider" in available_providers()


def select_providers(prefer_tensorrt: bool = True) -> List[str]:
    """Build an ordered execution provider list for a session.

    The order expresses preference. ONNX Runtime assigns each node to the first
    provider in the list that can run it, so listing TensorRT first means it is
    used when present and the rest act as fallbacks. The CPU provider is always
    appended last so a session can always be created.
    """
    providers: List[str] = []
    present = available_providers()

    if prefer_tensorrt and "TensorrtExecutionProvider" in present:
        providers.append("TensorrtExecutionProvider")
    if "CUDAExecutionProvider" in present:
        providers.append("CUDAExecutionProvider")

    providers.append("CPUExecutionProvider")

    # Deduplicate while preserving order.
    seen = set()
    ordered = []
    for p in providers:
        if p not in seen:
            ordered.append(p)
            seen.add(p)
    return ordered
