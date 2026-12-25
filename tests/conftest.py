import pytest

from nlrefute.backend import get_backend


@pytest.fixture(params=["numpy", "torch:cpu", "torch:cuda"])
def xp(request):
    """Each backend that can run here; CI has no GPU, so there torch:cuda is skipped."""
    name, _, device = request.param.partition(":")
    if name == "torch":
        torch = pytest.importorskip("torch")
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("no CUDA device")
    return get_backend(name, device or None)
