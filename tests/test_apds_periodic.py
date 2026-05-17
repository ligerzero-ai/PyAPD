"""Tests for the periodic-distance patch in apd_system."""
import torch
import pytest

from PyAPD.apds import apd_system


def test_periodic_flag_accepted():
    """apd_system must accept periodic=True without raising."""
    apd = apd_system(N=4, D=3, periodic=True, seed=0)
    assert apd.periodic is True


def test_periodic_single_seed_uniform_labels():
    """A single seed in a periodic box must label every voxel as grain 0,
    regardless of where the seed sits (corner, centre, edge)."""
    L = 1.0
    for seed_pos in [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.99, 0.01, 0.5]]:
        X = torch.tensor([seed_pos])
        apd = apd_system(
            X=X,
            D=3,
            domain=torch.tensor([[0.0, L], [0.0, L], [0.0, L]]),
            periodic=True,
            pixel_params=(16, 16, 16),
        )
        labels = apd.assemble_apd().cpu()
        assert torch.all(labels == 0), f"seed at {seed_pos} produced labels {labels.unique()}"


def test_periodic_grain_wraps_across_seam():
    """Place two seeds at x = 0.0 and x = 0.5 (y, z = 0.5). Under
    periodicity, grain 0 (seed at the seam) owns x ∈ [0, 0.25] ∪ [0.75, 1.0]
    and grain 1 owns x ∈ [0.25, 0.75]. So the corners at x=0 and x=L
    (column 0 and column M-1) must BOTH belong to grain 0 — the grain
    wraps across the periodic seam.
    Without periodicity, column M-1 would be closer to seed 1 (x=0.5) than
    to seed 0 (x=0.0), so it would belong to grain 1 → labels differ.
    This test asserts the periodic behaviour."""
    L = 1.0
    M = 32
    X = torch.tensor([[0.0, 0.5, 0.5], [0.5, 0.5, 0.5]])
    apd = apd_system(
        X=X, D=3,
        domain=torch.tensor([[0.0, L], [0.0, L], [0.0, L]]),
        periodic=True,
        pixel_params=(M, 16, 16),
    )
    labels = apd.assemble_apd().reshape(M, 16, 16).cpu()
    # column 0 and column M-1 (both ~0.016 from the seam at x=0) must be
    # in the same grain under periodicity, and that grain is grain 0.
    assert torch.all(labels[0] == 0)
    assert torch.all(labels[-1] == 0)
    # and the middle column (x ≈ 0.5) must be in grain 1
    assert torch.all(labels[M // 2] == 1)
