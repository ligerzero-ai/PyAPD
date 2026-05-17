"""Unit tests for the polycrystal_atomistic module."""
import numpy as np
import pytest

from PyAPD.polycrystal_atomistic import bulk_bcc_positions, shoemake_uniform_so3


def test_bulk_bcc_positions_count_and_bounds():
    a = 2.856
    m = 3
    pos = bulk_bcc_positions(a, m)
    assert pos.shape == (2 * m * m * m, 3), f"expected (54,3), got {pos.shape}"
    L = m * a
    assert np.all(pos >= 0.0)
    assert np.all(pos < L)


def test_bulk_bcc_positions_both_sublattices():
    """BCC has the corner sublattice at (0,0,0) and the body-centre at
    (a/2, a/2, a/2). Both must appear in m=2."""
    a = 2.856
    pos = bulk_bcc_positions(a, m=2)
    # corner atom at origin
    assert np.any(np.all(np.isclose(pos, [0.0, 0.0, 0.0]), axis=1))
    # body-centre atom
    assert np.any(np.all(np.isclose(pos, [a / 2, a / 2, a / 2]), axis=1))


def test_shoemake_uniform_so3_is_rotation():
    rng = np.random.default_rng(0)
    R = shoemake_uniform_so3(rng)
    assert R.shape == (3, 3)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6)


def test_shoemake_uniform_so3_distribution_haar():
    """1000 uniform samples — mean rotation matrix should be ≈ 0 (Haar mean)."""
    rng = np.random.default_rng(1)
    Rs = np.stack([shoemake_uniform_so3(rng) for _ in range(1000)])
    mean = Rs.mean(axis=0)
    # Each entry is the Haar average of a rotation-matrix entry, which is 0.
    assert np.all(np.abs(mean) < 0.1), f"mean rotation has |entries| > 0.1: {mean}"


def test_pbc_pair_cull_removes_only_cross_grain_overlaps():
    """Two atoms at distance 0.5 in a box of edge 10:
        - same grain  → keep both
        - diff grain  → drop one
    Also verifies PBC: atoms at 0.1 and 9.9 with cutoff 0.5 are within MIC."""
    from PyAPD.polycrystal_atomistic import pbc_pair_cull

    L = 10.0
    pos = np.array([
        [1.0, 1.0, 1.0],   # 0
        [1.4, 1.0, 1.0],   # 1  (0.4 from 0, same grain → keep)
        [3.0, 1.0, 1.0],   # 2  (1.6 from 1, far  → keep)
        [3.4, 1.0, 1.0],   # 3  (0.4 from 2, diff grain → cull)
        [0.1, 5.0, 5.0],   # 4  (close to 5 across PBC seam, diff grain → cull)
        [9.9, 5.0, 5.0],   # 5
    ])
    gids = np.array([0, 0, 0, 1, 0, 1])
    kept_pos, kept_gids = pbc_pair_cull(pos, gids, cutoff=0.5, box=L)
    assert len(kept_pos) == 4, f"expected 4 kept atoms, got {len(kept_pos)}: {kept_gids}"
    # The first three atoms (same-grain pair) must still be present.
    for idx in [0, 1, 2]:
        assert np.any(np.all(np.isclose(kept_pos, pos[idx]), axis=1))
