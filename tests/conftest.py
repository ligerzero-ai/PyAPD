import os
import pytest
import torch


@pytest.fixture(autouse=True)
def force_cpu(monkeypatch):
    """All unit tests run on CPU regardless of the host GPU.

    Periodic-APD correctness must be device-independent, and CPU tests
    are fast enough at the small N used here (≤ 6 grains, ≤ 64³ voxels).
    """
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        # Already imported torch — disable for this process.
        torch.cuda.is_available = lambda: False  # type: ignore[assignment]
    yield
