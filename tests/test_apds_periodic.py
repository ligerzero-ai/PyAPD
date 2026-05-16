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


def test_periodic_two_seeds_wrap():
    """Two seeds at (0.1, 0.5, 0.5) and (0.9, 0.5, 0.5). Under periodicity
    the boundary halfway between them in the wrapped sense is at x=0.0=1.0,
    so the grain owning the corner x=0 should be the same as the grain
    owning x=1 (after wrap)."""
    L = 1.0
    X = torch.tensor([[0.1, 0.5, 0.5], [0.9, 0.5, 0.5]])
    apd = apd_system(
        X=X,
        D=3,
        domain=torch.tensor([[0.0, L], [0.0, L], [0.0, L]]),
        periodic=True,
        pixel_params=(32, 16, 16),
    )
    labels = apd.assemble_apd().reshape(32, 16, 16).cpu()
    # x=0 plane and x=L plane should have identical labels under periodicity.
    assert torch.equal(labels[0], labels[-1]), (
        "periodic box: x=0 face labels differ from x=L face labels"
    )
