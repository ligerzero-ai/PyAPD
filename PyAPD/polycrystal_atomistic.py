"""Periodic BCC polycrystal generator on top of PyAPD.

Public API (added incrementally across tasks 6-10):
- bulk_bcc_positions(a, m)           : reference BCC lattice in [0, m*a)^3
- shoemake_uniform_so3(rng)          : uniform-random SO(3) rotation matrix
- generate_bcc_polycrystal(...)      : end-to-end driver
- pbc_pair_cull(positions, gids, ...): cross-grain overlap removal
- write_lammps_data(path, ...)       : LAMMPS atomic data-file writer
"""
from __future__ import annotations

import numpy as np


def bulk_bcc_positions(a: float, m: int) -> np.ndarray:
    """Reference BCC lattice tiled m x m x m in [0, m*a)^3.

    Two atoms per conventional cell: corner at (0,0,0) and body-centre
    at (a/2, a/2, a/2). Returns 2*m**3 rows of shape (3,), dtype float64.
    """
    ii, jj, kk = np.meshgrid(
        np.arange(m), np.arange(m), np.arange(m), indexing="ij"
    )
    corners = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1).astype(np.float64) * a
    body = corners + 0.5 * a
    return np.concatenate([corners, body], axis=0)


def shoemake_uniform_so3(rng: np.random.Generator) -> np.ndarray:
    """Uniform-random rotation matrix on SO(3) via Shoemake's quaternion method.

    Shoemake (1992), "Uniform Random Rotations", Graphics Gems III.
    Returns a (3, 3) numpy array with det=+1 and R^T R = I.
    """
    u1, u2, u3 = rng.uniform(0.0, 1.0, size=3)
    q = np.array([
        np.sqrt(1.0 - u1) * np.sin(2.0 * np.pi * u2),
        np.sqrt(1.0 - u1) * np.cos(2.0 * np.pi * u2),
        np.sqrt(u1) * np.sin(2.0 * np.pi * u3),
        np.sqrt(u1) * np.cos(2.0 * np.pi * u3),
    ])
    x, y, z, w = q
    # Standard quaternion-to-rotation-matrix.
    return np.array([
        [1 - 2 * (y * y + z * z),     2 * (x * y - z * w),     2 * (x * z + y * w)],
        [    2 * (x * y + z * w), 1 - 2 * (x * x + z * z),     2 * (y * z - x * w)],
        [    2 * (x * z - y * w),     2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


from scipy.spatial import cKDTree


def pbc_pair_cull(
    positions: np.ndarray,
    grain_ids: np.ndarray,
    cutoff: float,
    box: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove one atom of every cross-grain pair within `cutoff` under PBC.

    Parameters
    ----------
    positions : (N, 3) float ndarray in [0, box)
    grain_ids : (N,) int ndarray, one grain label per atom
    cutoff : float, max distance for an overlap (anything ≤ cutoff is a pair)
    box : float, cubic-box edge length (PBC applied per axis)

    Returns
    -------
    kept_positions, kept_grain_ids — atoms surviving the cull.

    Notes
    -----
    Same-grain pairs are NEVER dropped (would corrupt the lattice).
    Cross-grain pairs: the higher-index atom in each pair is dropped.
    This is order-dependent but deterministic given the input order.
    """
    tree = cKDTree(positions, boxsize=box)
    pairs = tree.query_pairs(r=cutoff, output_type="ndarray")
    if len(pairs) == 0:
        return positions, grain_ids
    cross = grain_ids[pairs[:, 0]] != grain_ids[pairs[:, 1]]
    drop = np.unique(pairs[cross, 1])
    keep_mask = np.ones(len(positions), dtype=bool)
    keep_mask[drop] = False
    return positions[keep_mask], grain_ids[keep_mask]
