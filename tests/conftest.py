import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import TinyConvNet, TinyMLP  # noqa: E402
from src.export import export_to_onnx  # noqa: E402


@pytest.fixture(scope="session")
def seeded():
    torch.manual_seed(0)
    np.random.seed(0)
    return True


@pytest.fixture
def conv_model(seeded):
    torch.manual_seed(1)
    return TinyConvNet(in_channels=3, num_classes=10).eval()


@pytest.fixture
def mlp_model(seeded):
    torch.manual_seed(2)
    return TinyMLP(in_features=32, hidden=64, num_classes=4).eval()


@pytest.fixture
def conv_input():
    rng = np.random.default_rng(42)
    return rng.standard_normal((2, 3, 16, 16)).astype(np.float32)


@pytest.fixture
def mlp_input():
    rng = np.random.default_rng(7)
    return rng.standard_normal((5, 32)).astype(np.float32)


@pytest.fixture
def conv_onnx(conv_model, conv_input, tmp_path):
    import torch as _torch

    path = os.path.join(str(tmp_path), "conv.onnx")
    sample = _torch.from_numpy(conv_input)
    export_to_onnx(conv_model, sample, path)
    return path


@pytest.fixture
def mlp_onnx(mlp_model, mlp_input, tmp_path):
    import torch as _torch

    path = os.path.join(str(tmp_path), "mlp.onnx")
    sample = _torch.from_numpy(mlp_input)
    export_to_onnx(mlp_model, sample, path)
    return path
