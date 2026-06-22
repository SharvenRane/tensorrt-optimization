"""Tests for execution provider selection and the TensorRT optional path."""

from src.backend import select_providers, tensorrt_available, available_providers


def test_cpu_provider_always_present():
    providers = select_providers(prefer_tensorrt=True)
    assert "CPUExecutionProvider" in providers
    # CPU is the last resort fallback.
    assert providers[-1] == "CPUExecutionProvider"


def test_provider_list_has_no_duplicates():
    providers = select_providers(prefer_tensorrt=True)
    assert len(providers) == len(set(providers))


def test_tensorrt_preference_ordering():
    providers = select_providers(prefer_tensorrt=True)
    if "TensorrtExecutionProvider" in available_providers():
        assert providers[0] == "TensorrtExecutionProvider"
    else:
        # When TensorRT is absent the fallback path is taken and CPU is present.
        assert "CPUExecutionProvider" in providers


def test_tensorrt_available_is_bool():
    assert isinstance(tensorrt_available(), bool)


def test_disabling_tensorrt_preference():
    providers = select_providers(prefer_tensorrt=False)
    assert "TensorrtExecutionProvider" not in providers
