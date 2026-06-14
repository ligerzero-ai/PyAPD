"""Tests for the periodic (minimum-image) distance support in apd_system."""

import pytest
import torch

from PyAPD import apd_system


def test_periodic_flag_accepted():
    """apd_system must accept periodic=True without raising."""
    apd = apd_system(N=4, D=3, periodic=True, seed=0, device="cpu")
    assert apd.periodic is True


def test_non_periodic_is_default():
    """periodic defaults to False (backward-compatible)."""
    apd = apd_system(N=4, D=2, seed=0, device="cpu")
    assert apd.periodic is False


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
            device="cpu",
        )
        labels = apd.assemble_apd().cpu()
        assert torch.all(labels == 0), (
            f"seed at {seed_pos} produced labels {labels.unique()}"
        )


def test_periodic_grain_wraps_across_seam():
    """Two seeds at x = 0.0 and x = 0.5 (y, z = 0.5). Under periodicity,
    grain 0 (seed at the seam) owns x in [0, 0.25] u [0.75, 1.0] and grain 1
    owns x in [0.25, 0.75]. So the columns at x=0 and x=L (column 0 and column
    M-1) must BOTH belong to grain 0 -- the grain wraps across the periodic
    seam. Without periodicity, column M-1 would be closer to seed 1 (x=0.5)
    than to seed 0 (x=0.0), so it would belong to grain 1."""
    L = 1.0
    M = 32
    X = torch.tensor([[0.0, 0.5, 0.5], [0.5, 0.5, 0.5]])
    apd = apd_system(
        X=X,
        D=3,
        domain=torch.tensor([[0.0, L], [0.0, L], [0.0, L]]),
        periodic=True,
        pixel_params=(M, 16, 16),
        device="cpu",
    )
    labels = apd.assemble_apd().reshape(M, 16, 16).cpu()
    # column 0 and column M-1 (both ~0.016 from the seam at x=0) must be in
    # the same grain under periodicity, and that grain is grain 0.
    assert torch.all(labels[0] == 0)
    assert torch.all(labels[-1] == 0)
    # and the middle column (x ~ 0.5) must be in grain 1
    assert torch.all(labels[M // 2] == 1)


def test_grain_of_matches_assemble_apd_on_voxel_centres():
    """grain_of() on the pixel centres must reproduce assemble_apd()'s output
    exactly -- same metric, same data, same result."""
    L = 1.0
    apd = apd_system(
        N=5,
        D=3,
        domain=torch.tensor([[0.0, L], [0.0, L], [0.0, L]]),
        periodic=True,
        pixel_params=(16, 16, 16),
        seed=42,
        device="cpu",
    )
    apd.find_optimal_W(verbose=False)
    voxel_labels = apd.assemble_apd().cpu()
    # apd.Y holds the voxel centres (filled by assemble_pixels via assemble_apd).
    point_labels = apd.grain_of(apd.Y).cpu()
    assert torch.equal(voxel_labels, point_labels)


def test_grain_of_continuous_points():
    """grain_of must accept arbitrary (M, 3) torch tensors in the box."""
    L = 1.0
    apd = apd_system(
        N=4,
        D=3,
        domain=torch.tensor([[0.0, L], [0.0, L], [0.0, L]]),
        periodic=True,
        seed=7,
        device="cpu",
    )
    apd.find_optimal_W(verbose=False)
    pts = torch.tensor(
        [
            [0.5, 0.5, 0.5],
            [0.0, 0.0, 0.0],
            [0.99, 0.01, 0.5],
            [0.1, 0.9, 0.7],
        ]
    )
    labels = apd.grain_of(pts)
    assert labels.shape == (4,)
    assert int(labels.min()) >= 0 and int(labels.max()) < 4


def test_grain_of_rejects_wrong_shape():
    """grain_of must validate the (M, D) shape of its input."""
    apd = apd_system(N=4, D=3, periodic=True, seed=1, device="cpu")
    with pytest.raises(ValueError):
        apd.grain_of(torch.zeros(5, 2))  # D=2 points into a D=3 system
