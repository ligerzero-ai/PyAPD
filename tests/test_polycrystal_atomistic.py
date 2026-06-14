"""Unit tests for the polycrystal_atomistic module."""

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from PyAPD.polycrystal_atomistic import (
    BCC_BASIS,
    FCC_BASIS,
    HCP_ORTHO_BASIS,
    SC_BASIS,
    bulk_bcc_positions,
    bulk_lattice_positions,
    min_interatomic_distance,
    pbc_pair_cull,
    shoemake_uniform_so3,
)


# --------------------------------------------------------------------------
# Reference lattice builders
# --------------------------------------------------------------------------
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
    assert np.any(np.all(np.isclose(pos, [0.0, 0.0, 0.0]), axis=1))
    assert np.any(np.all(np.isclose(pos, [a / 2, a / 2, a / 2]), axis=1))


def test_bulk_lattice_positions_fcc_count():
    a = 3.6
    pos = bulk_lattice_positions(a, FCC_BASIS, 2)
    assert pos.shape == (4 * 8, 3)
    assert np.all(pos >= 0.0) and np.all(pos < 2 * a)


def test_bulk_lattice_positions_orthorhombic_counts_and_box():
    """Per-axis cell and per-axis counts: box is counts * cell on each axis."""
    cell = (2.0, 3.0, 4.0)
    counts = (2, 3, 1)
    pos = bulk_lattice_positions(cell, SC_BASIS, counts)
    assert pos.shape == (1 * 2 * 3 * 1, 3)
    box = np.asarray(counts) * np.asarray(cell)
    assert np.all(pos[:, 0] < box[0])
    assert np.all(pos[:, 1] < box[1])
    assert np.all(pos[:, 2] < box[2])


# --------------------------------------------------------------------------
# Nearest-neighbour distance
# --------------------------------------------------------------------------
def test_min_interatomic_distance_cubic():
    a = 2.856
    assert math.isclose(min_interatomic_distance(a, SC_BASIS), a, rel_tol=1e-9)
    assert math.isclose(
        min_interatomic_distance(a, BCC_BASIS), a * math.sqrt(3) / 2, rel_tol=1e-9
    )
    assert math.isclose(
        min_interatomic_distance(a, FCC_BASIS), a / math.sqrt(2), rel_tol=1e-9
    )


def test_min_interatomic_distance_orthorhombic_sc():
    """For simple-cubic on an orthorhombic cell the NN is the shortest edge."""
    cell = (2.0, 3.0, 5.0)
    assert math.isclose(min_interatomic_distance(cell, SC_BASIS), 2.0, rel_tol=1e-9)


def test_min_interatomic_distance_hcp_is_a():
    """Ideal HCP nearest-neighbour distance is a (in-plane)."""
    a, c = 3.2, 3.2 * 1.633
    cell = (a, a * math.sqrt(3), c)
    assert math.isclose(
        min_interatomic_distance(cell, HCP_ORTHO_BASIS), a, rel_tol=1e-6
    )


# --------------------------------------------------------------------------
# Rotations
# --------------------------------------------------------------------------
def test_shoemake_uniform_so3_is_rotation():
    rng = np.random.default_rng(0)
    R = shoemake_uniform_so3(rng)
    assert R.shape == (3, 3)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6)


def test_shoemake_uniform_so3_distribution_haar():
    """1000 uniform samples -- mean rotation matrix should be ~ 0 (Haar mean)."""
    rng = np.random.default_rng(1)
    Rs = np.stack([shoemake_uniform_so3(rng) for _ in range(1000)])
    mean = Rs.mean(axis=0)
    assert np.all(np.abs(mean) < 0.1), f"mean rotation has |entries| > 0.1: {mean}"


# --------------------------------------------------------------------------
# PBC pair cull
# --------------------------------------------------------------------------
def test_pbc_pair_cull_removes_only_cross_grain_overlaps():
    """Cross-grain overlaps are dropped, same-grain pairs kept; PBC respected."""
    L = 10.0
    pos = np.array(
        [
            [1.0, 1.0, 1.0],  # 0
            [1.4, 1.0, 1.0],  # 1  (0.4 from 0, same grain -> keep)
            [3.0, 1.0, 1.0],  # 2  (1.6 from 1, far -> keep)
            [3.4, 1.0, 1.0],  # 3  (0.4 from 2, diff grain -> cull)
            [0.1, 5.0, 5.0],  # 4  (close to 5 across PBC seam, diff grain -> cull)
            [9.9, 5.0, 5.0],  # 5
        ]
    )
    gids = np.array([0, 0, 0, 1, 0, 1])
    kept_pos, kept_gids = pbc_pair_cull(pos, gids, cutoff=0.5, box=L)
    assert len(kept_pos) == 4, (
        f"expected 4 kept atoms, got {len(kept_pos)}: {kept_gids}"
    )
    for idx in [0, 1, 2]:
        assert np.any(np.all(np.isclose(kept_pos, pos[idx]), axis=1))


def test_pbc_pair_cull_per_axis_box():
    """pbc_pair_cull accepts a per-axis box (orthorhombic PBC)."""
    box = np.array([4.0, 6.0, 8.0])
    # two atoms close across the x-seam, different grains
    pos = np.array([[0.1, 2.0, 2.0], [3.9, 2.0, 2.0], [2.0, 3.0, 4.0]])
    gids = np.array([0, 1, 0])
    kept_pos, _ = pbc_pair_cull(pos, gids, cutoff=0.5, box=box)
    assert len(kept_pos) == 2


# --------------------------------------------------------------------------
# Box sizing
# --------------------------------------------------------------------------
def test_box_dims_cubic_matches_reference():
    from PyAPD.polycrystal_atomistic import _box_dims_for_atom_count

    counts, box = _box_dims_for_atom_count(2.856, n_basis=2, n_atoms_target=250)
    np.testing.assert_array_equal(counts, [5, 5, 5])
    np.testing.assert_allclose(box, 5 * 2.856)


def test_box_dims_orthorhombic_roughly_cubic():
    from PyAPD.polycrystal_atomistic import _box_dims_for_atom_count

    cell = (2.0, 4.0, 8.0)
    counts, box = _box_dims_for_atom_count(cell, n_basis=1, n_atoms_target=4096)
    # box should be as close to cubic (physically) as the cell allows
    assert np.all(counts >= 1)
    assert box.max() / box.min() < 1.6  # near-cubic physical box
    # atom count is in the right ballpark
    assert 0.5 * 4096 <= int(np.prod(counts)) <= 2.0 * 4096


# --------------------------------------------------------------------------
# End-to-end generation (needs KeOps; CPU-only here)
# --------------------------------------------------------------------------
def _assert_valid_polycrystal(result, n_grains):
    pos = result["positions"]
    gids = result["grain_ids"]
    box = np.asarray(result["box"])
    assert len(pos) == len(gids) and len(pos) > 0
    assert np.all(pos >= 0.0) and np.all(pos < box)
    assert set(np.unique(gids)) == set(range(n_grains))
    # No residual overlaps below the cull cutoff (PBC).
    cutoff = 0.85 * min_interatomic_distance(result["cell"], result["basis"])
    tree = cKDTree(pos, boxsize=box)
    nn_dist, _ = tree.query(pos, k=2)
    assert nn_dist[:, 1].min() >= cutoff - 1e-6


@pytest.mark.parametrize(
    "builder,kwargs,n_basis",
    [
        ("generate_bcc_polycrystal", dict(a=2.856), 2),
        ("generate_fcc_polycrystal", dict(a=3.6), 4),
        ("generate_sc_polycrystal", dict(a=3.0), 1),
    ],
)
def test_generate_cubic_polycrystals(builder, kwargs, n_basis):
    import PyAPD.polycrystal_atomistic as pa

    n_grains = 4
    result = getattr(pa, builder)(
        n_atoms_target=200,
        n_grains=n_grains,
        ani_thres=0.0,
        lloyd_iters=0,
        seed=0,
        device="cpu",
        **kwargs,
    )
    _assert_valid_polycrystal(result, n_grains)
    assert len(result["basis"]) == n_basis


def test_generate_hcp_polycrystal_orthorhombic():
    """HCP exercises the orthorhombic (non-cubic) cell path."""
    from PyAPD.polycrystal_atomistic import generate_hcp_polycrystal

    n_grains = 3
    result = generate_hcp_polycrystal(
        a=3.2,
        c=3.2 * 1.633,
        n_atoms_target=200,
        n_grains=n_grains,
        lloyd_iters=0,
        seed=1,
        device="cpu",
    )
    _assert_valid_polycrystal(result, n_grains)
    # non-cubic box: the three edges are not all equal
    box = np.asarray(result["box"])
    assert not np.allclose(box, box[0])


def test_generate_polycrystal_deterministic():
    """Same seed -> identical positions and grain_ids."""
    from PyAPD.polycrystal_atomistic import generate_polycrystal

    kwargs = dict(
        cell=2.856,
        basis=BCC_BASIS,
        n_atoms_target=120,
        n_grains=3,
        ani_thres=0.0,
        lloyd_iters=0,
        seed=7,
        device="cpu",
    )
    a_run = generate_polycrystal(**kwargs)
    b_run = generate_polycrystal(**kwargs)
    np.testing.assert_array_equal(a_run["positions"], b_run["positions"])
    np.testing.assert_array_equal(a_run["grain_ids"], b_run["grain_ids"])


def test_write_lammps_data_roundtrip(tmp_path):
    """Write a tiny polycrystal, read it back with ASE, compare (orthorhombic box)."""
    pytest.importorskip("ase")
    from ase.io import read as ase_read

    from PyAPD.polycrystal_atomistic import generate_hcp_polycrystal, write_lammps_data

    result = generate_hcp_polycrystal(
        a=3.2,
        c=3.2 * 1.633,
        n_atoms_target=200,
        n_grains=3,
        lloyd_iters=0,
        seed=0,
        device="cpu",
    )
    out = tmp_path / "tiny.data"
    write_lammps_data(
        path=str(out),
        positions=result["positions"],
        box=result["box"],
        atom_type=1,
        mass=47.867,
        title="HCP tiny polycrystal test",
    )
    atoms = ase_read(str(out), format="lammps-data", style="atomic")
    assert len(atoms) == len(result["positions"])
    np.testing.assert_allclose(atoms.cell.lengths(), result["box"], atol=1e-6)
    assert np.all(atoms.positions >= -1e-6)
    assert np.all(atoms.positions < np.asarray(result["box"]) + 1e-6)
