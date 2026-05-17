"""Pytest config: force CPU before any torch/KeOps import.

Setting CUDA_VISIBLE_DEVICES at module import time guarantees that torch
and pykeops see no GPU when they initialize. Doing this from an autouse
fixture is too late — torch has already grabbed a CUDA context.
"""
import os

# MUST run before any `import torch` / `import pykeops` in test modules.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402
import pytest  # noqa: E402, F401


# Safety net for code paths that imported torch before this conftest.
if hasattr(torch, "cuda") and torch.cuda.is_available():
    torch.cuda.is_available = lambda: False  # type: ignore[assignment]
