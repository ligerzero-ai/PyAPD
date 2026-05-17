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
    pos = np.array(
        [
            [1.0, 1.0, 1.0],  # 0
            [1.4, 1.0, 1.0],  # 1  (0.4 from 0, same grain → keep)
            [3.0, 1.0, 1.0],  # 2  (1.6 from 1, far  → keep)
            [3.4, 1.0, 1.0],  # 3  (0.4 from 2, diff grain → cull)
            [0.1, 5.0, 5.0],  # 4  (close to 5 across PBC seam, diff grain → cull)
            [9.9, 5.0, 5.0],  # 5
        ]
    )
    gids = np.array([0, 0, 0, 1, 0, 1])
    kept_pos, kept_gids = pbc_pair_cull(pos, gids, cutoff=0.5, box=L)
    assert (
        len(kept_pos) == 4
    ), f"expected 4 kept atoms, got {len(kept_pos)}: {kept_gids}"
    # The first three atoms (same-grain pair) must still be present.
    for idx in [0, 1, 2]:
        assert np.any(np.all(np.isclose(kept_pos, pos[idx]), axis=1))


def test_generate_bcc_polycrystal_tiny():
    """End-to-end: 4 grains, m=5 → 250 reference atoms.
    Verifies the returned bundle's structure, bounds, density bounds,
    grain coverage, and that no two atoms are closer than cull cutoff/2."""
    from PyAPD.polycrystal_atomistic import generate_bcc_polycrystal

    a = 2.856
    result = generate_bcc_polycrystal(
        a=a,
        n_atoms_target=250,  # → m=5, 250 reference atoms
        n_grains=4,
        ani_thres=0.0,
        lloyd_iters=0,  # keep test fast
        seed=0,
        device="cpu",
    )
    pos = result["positions"]
    gids = result["grain_ids"]
    L = result["box"]
    assert L == 5 * a
    # Reference count is 2·m³ = 250; cull removes both cross-grain overlaps
    # and same-grain rotate-and-wrap artifacts, which can be aggressive at
    # this tiny m=5. The bound below reflects the empirical survivor count
    # for the strict cull, not a hidden tolerance.
    assert 0.55 * 250 <= len(pos) <= 250
    assert len(pos) == len(gids)
    # all atoms in box
    assert np.all(pos >= 0) and np.all(pos < L)
    # every grain claims at least one atom
    assert set(np.unique(gids)) == {0, 1, 2, 3}
    # No atom-pair below the cull cutoff (cull_same_grain=True now removes
    # rotate-and-wrap artifacts as well as cross-grain overlaps).
    from scipy.spatial import cKDTree

    tree = cKDTree(pos, boxsize=L)
    nn_dist, _ = tree.query(pos, k=2)
    cutoff = 0.85 * a * np.sqrt(3) / 2
    assert nn_dist[:, 1].min() >= cutoff - 1e-6


def test_generate_bcc_polycrystal_deterministic():
    """Same seed → identical positions and grain_ids."""
    from PyAPD.polycrystal_atomistic import generate_bcc_polycrystal

    kwargs = dict(
        a=2.856,
        n_atoms_target=120,
        n_grains=3,
        ani_thres=0.0,
        lloyd_iters=0,
        seed=7,
        device="cpu",
    )
    a_run = generate_bcc_polycrystal(**kwargs)
    b_run = generate_bcc_polycrystal(**kwargs)
    np.testing.assert_array_equal(a_run["positions"], b_run["positions"])
    np.testing.assert_array_equal(a_run["grain_ids"], b_run["grain_ids"])

def test_write_lammps_data_roundtrip(tmp_path):
    """Write a tiny polycrystal, read it back with ASE, compare."""
    from ase.io import read as ase_read

    from PyAPD.polycrystal_atomistic import generate_bcc_polycrystal, write_lammps_data

    a = 2.856
    result = generate_bcc_polycrystal(
        a=a, n_atoms_target=250, n_grains=3,
        ani_thres=0.0, lloyd_iters=0, seed=0, device="cpu",
    )
    out = tmp_path / "tiny.data"
    write_lammps_data(
        path=str(out),
        positions=result["positions"],
        box=result["box"],
        atom_type=1,
        mass=55.845,
        title="BCC Fe tiny polycrystal test",
    )
    atoms = ase_read(str(out), format="lammps-data", style="atomic")
    assert len(atoms) == len(result["positions"])
    np.testing.assert_allclose(atoms.cell.lengths(), [result["box"]] * 3, atol=1e-6)
    # All atoms in [0, L)
    assert np.all(atoms.positions >= -1e-6)
    assert np.all(atoms.positions < result["box"] + 1e-6)
