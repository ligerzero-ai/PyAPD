"""Periodic atomistic polycrystal generator built on PyAPD.

The generator is crystal-agnostic: a grain map comes from a periodic
anisotropic power diagram, each grain is a randomly oriented copy of a
user-supplied lattice (an orthorhombic conventional cell plus a fractional
basis), and grains are filled in a space-filling way before grain-boundary
overlaps are culled. Cubic crystals (SC / BCC / FCC / diamond / B2 / ...)
use a scalar cell; orthorhombic, tetragonal and HCP (as an orthorhombic
supercell) use a per-axis cell.

Public API
----------
- generate_polycrystal(cell, basis, ...)    : general driver (any lattice)
- generate_bcc_polycrystal(a, ...)          : BCC convenience wrapper
- generate_fcc_polycrystal(a, ...)          : FCC convenience wrapper
- generate_sc_polycrystal(a, ...)           : simple-cubic convenience wrapper
- generate_hcp_polycrystal(a, c, ...)       : HCP wrapper (orthorhombic cell)
- bulk_lattice_positions(cell, basis, counts): un-rotated reference lattice
- bulk_bcc_positions(a, m)                  : BCC reference lattice (compat)
- shoemake_uniform_so3(rng)                 : uniform-random SO(3) rotation
- pbc_pair_cull(positions, gids, ...)       : cross-grain overlap removal
- min_interatomic_distance(cell, basis)     : nearest-neighbour spacing
- write_lammps_data(path, ...)              : LAMMPS atomic data-file writer

Predefined fractional bases: SC_BASIS, BCC_BASIS, FCC_BASIS. HCP needs a
per-axis cell, so use generate_hcp_polycrystal / HCP_ORTHO_BASIS.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import torch
from scipy.spatial import cKDTree

from PyAPD.apds import apd_system

# Fractional bases for cubic conventional cells (use with a scalar cell `a`).
SC_BASIS = np.array([[0.0, 0.0, 0.0]])
BCC_BASIS = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
FCC_BASIS = np.array(
    [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]
)
# HCP as a C-centred orthorhombic supercell: cell = (a, a*sqrt(3), c), 4 atoms.
HCP_ORTHO_BASIS = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 1.0 / 6.0, 0.5],
        [0.0, 2.0 / 3.0, 0.5],
    ]
)


def _as_cell(cell) -> np.ndarray:
    """Coerce a scalar (cubic) or length-3 (orthorhombic) cell to shape (3,)."""
    cell = np.asarray(cell, dtype=np.float64)
    if cell.ndim == 0:
        cell = np.repeat(cell, 3)
    if cell.shape != (3,):
        raise ValueError(f"cell must be a scalar or length-3; got shape {cell.shape}")
    if np.any(cell <= 0):
        raise ValueError(f"cell edge lengths must be positive; got {cell}")
    return cell


def shoemake_uniform_so3(rng: np.random.Generator) -> np.ndarray:
    """Uniform-random rotation matrix on SO(3) via Shoemake's quaternion method.

    Shoemake (1992), "Uniform Random Rotations", Graphics Gems III.
    Returns a (3, 3) numpy array with det=+1 and R^T R = I.
    """
    u1, u2, u3 = rng.uniform(0.0, 1.0, size=3)
    q = np.array(
        [
            np.sqrt(1.0 - u1) * np.sin(2.0 * np.pi * u2),
            np.sqrt(1.0 - u1) * np.cos(2.0 * np.pi * u2),
            np.sqrt(u1) * np.sin(2.0 * np.pi * u3),
            np.sqrt(u1) * np.cos(2.0 * np.pi * u3),
        ]
    )
    x, y, z, w = q
    # Standard quaternion-to-rotation-matrix.
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def bulk_lattice_positions(cell, basis, counts) -> np.ndarray:
    """Un-rotated reference lattice tiled `counts` times along each axis.

    Parameters
    ----------
    cell : scalar or (3,) array
        Orthorhombic conventional-cell edge lengths (scalar = cubic).
    basis : (n_basis, 3) array
        Fractional atom coordinates within the conventional cell, in [0, 1).
    counts : int or (3,) int array
        Number of cells along each axis.

    Returns
    -------
    (n_basis * prod(counts), 3) float ndarray in [0, counts * cell).
    """
    cell = _as_cell(cell)
    basis = np.asarray(basis, dtype=np.float64).reshape(-1, 3)
    counts = np.broadcast_to(np.asarray(counts, dtype=int), (3,))
    ii, jj, kk = np.meshgrid(
        np.arange(counts[0]),
        np.arange(counts[1]),
        np.arange(counts[2]),
        indexing="ij",
    )
    idx = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1).astype(np.float64)
    # (n_cell, 1, 3) + (1, n_basis, 3) -> (n_cell, n_basis, 3), scaled by cell.
    latt = (idx[:, None, :] + basis[None, :, :]) * cell
    return latt.reshape(-1, 3)


def bulk_bcc_positions(a: float, m: int) -> np.ndarray:
    """Reference BCC lattice tiled m x m x m in [0, m*a)^3 (compatibility helper).

    Two atoms per conventional cell: corner at (0,0,0) and body-centre at
    (a/2, a/2, a/2). Returns 2*m**3 rows of shape (3,), dtype float64.
    """
    return bulk_lattice_positions(a, BCC_BASIS, m)


def min_interatomic_distance(cell, basis) -> float:
    """Nearest-neighbour spacing of the infinite lattice (cell, basis).

    Used to set the grain-boundary cull cutoff. Computed by tiling a 3x3x3
    block of cells and taking the smallest non-zero distance from any
    central-cell atom; valid because the nearest neighbour of any site lies
    within one cell along each axis.
    """
    cell = _as_cell(cell)
    basis = np.asarray(basis, dtype=np.float64).reshape(-1, 3)
    offsets = np.array(
        [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
        dtype=np.float64,
    )
    block = ((offsets[:, None, :] + basis[None, :, :]) * cell).reshape(-1, 3)
    ref = basis * cell  # central-cell atoms (a subset of `block`)
    tree = cKDTree(block)
    # k=2: nearest is the atom itself (distance 0), second is the true NN.
    dists, _ = tree.query(ref, k=2)
    return float(dists[:, 1].min())


def pbc_pair_cull(
    positions: np.ndarray,
    grain_ids: np.ndarray,
    cutoff: float,
    box,
    cull_same_grain: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove one atom of every cross-grain pair within `cutoff` under PBC.

    Parameters
    ----------
    positions : (N, 3) float ndarray in [0, box)
    grain_ids : (N,) int ndarray, one grain label per atom
    cutoff : float, max distance for an overlap (anything <= cutoff is a pair)
    box : scalar or (3,) array, per-axis box edge length(s) (PBC per axis)
    cull_same_grain : bool, default False
        If True, all within-cutoff pairs are culled regardless of grain
        membership. Use for rotate-and-wrap constructions where same-grain
        near-overlaps are PBC-seam artifacts, not real lattice bonds.

    Returns
    -------
    kept_positions, kept_grain_ids -- atoms surviving the cull.

    Notes
    -----
    By default (cull_same_grain=False) same-grain pairs are NEVER dropped
    (would corrupt a clean lattice). Set cull_same_grain=True when atoms
    came from a rotate-and-wrap construction where same-grain near-overlaps
    are geometric artifacts, not real lattice bonds.
    """
    boxsize = _as_cell(box)
    tree = cKDTree(positions, boxsize=boxsize)
    pairs = tree.query_pairs(r=cutoff, output_type="ndarray")
    if len(pairs) == 0:
        return positions, grain_ids
    if cull_same_grain:
        # Cull every within-cutoff pair regardless of grain.
        drop = np.unique(pairs[:, 1])
    else:
        cross = grain_ids[pairs[:, 0]] != grain_ids[pairs[:, 1]]
        drop = np.unique(pairs[cross, 1])
    keep_mask = np.ones(len(positions), dtype=bool)
    keep_mask[drop] = False
    return positions[keep_mask], grain_ids[keep_mask]


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        try:
            _ = torch.zeros(1, device="cuda")
            return "cuda"
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"CUDA unusable ({exc!r}); falling back to CPU.")
    return "cpu"


def _box_dims_for_atom_count(cell, n_basis: int, n_atoms_target: int):
    """Return (counts, box) for a roughly-cubic periodic box of ~n_atoms_target.

    counts[d] cells along axis d, box[d] = counts[d] * cell[d]. The physical
    box is kept as close to cubic as the cell allows so grains stay equiaxed.
    """
    cell = _as_cell(cell)
    v_cell = float(np.prod(cell))
    n_cells = max(1.0, n_atoms_target / n_basis)
    target_edge = (n_cells * v_cell) ** (1.0 / 3.0)
    counts = np.maximum(1, np.round(target_edge / cell).astype(int))
    box = counts.astype(np.float64) * cell
    return counts, box


def generate_polycrystal(
    cell,
    basis,
    n_atoms_target: int,
    n_grains: int,
    ani_thres: float = 0.0,
    lloyd_iters: int = 2,
    seed: int = 0,
    device: str = "auto",
    cull_factor: float = 0.85,
    nn_distance: float | None = None,
) -> dict:
    """Build a periodic, space-filling atomistic polycrystal for any lattice.

    Parameters
    ----------
    cell : float or (3,) array
        Orthorhombic conventional-cell edge lengths in Angstrom. A scalar
        means a cubic cell. For HCP use a C-centred orthorhombic supercell,
        e.g. cell = (a, a*sqrt(3), c) with `HCP_ORTHO_BASIS`.
    basis : (n_basis, 3) array
        Fractional atom coordinates within the conventional cell, in [0, 1).
    n_atoms_target : int
        Approximate atom count. The box is snapped to an integer number of
        cells per axis, kept as close to cubic (physically) as possible.
    n_grains : int
        Number of grains in the polycrystal.
    ani_thres : float
        PyAPD anisotropy threshold; 0 = equiaxed grains, larger = elongated.
    lloyd_iters : int
        Number of Lloyd iterations (each calls find_optimal_W + adjust_X).
        0 = pure find_optimal_W with sampled seeds.
    seed : int
        Single integer seeding (a) PyAPD seed-point sampling, (b) anisotropy
        sampling, (c) per-grain SO(3) rotation sampling.
    device : str
        "auto" | "cpu" | "cuda".
    cull_factor : float
        Cross-grain pair-cull cutoff as a fraction of the lattice nearest-
        neighbour distance. Default 0.85 follows the Atomsk convention.
    nn_distance : float, optional
        Nearest-neighbour distance for the cull cutoff. If None, it is
        computed from (cell, basis) via `min_interatomic_distance`.

    Returns
    -------
    dict with keys:
        positions  : (N, 3) float ndarray in [0, box)
        grain_ids  : (N,)   int   ndarray, 0..n_grains-1
        box        : (3,)   float ndarray, per-axis edge lengths
        cells      : (3,)   int   ndarray, cells per axis
        cell       : (3,)   float ndarray, conventional-cell edges used
        basis      : (n_basis, 3) float ndarray, fractional basis used
        rotations  : (n_grains, 3, 3) ndarray, per-grain rotations
        seeds      : (n_grains, 3)    ndarray, grain seed positions
        apd        : apd_system, the optimised system (handy for debugging)
    """
    cell = _as_cell(cell)
    basis = np.asarray(basis, dtype=np.float64).reshape(-1, 3)
    n_basis = len(basis)
    device = _resolve_device(device)
    if nn_distance is None:
        nn_distance = min_interatomic_distance(cell, basis)

    counts, box = _box_dims_for_atom_count(cell, n_basis, n_atoms_target)
    Lx, Ly, Lz = box

    # 1. Periodic APD over the (orthorhombic) box ----------------------------
    domain = torch.tensor([[0.0, Lx], [0.0, Ly], [0.0, Lz]], dtype=torch.float32)
    apd = apd_system(
        N=n_grains,
        D=3,
        domain=domain,
        periodic=True,
        ani_thres=ani_thres,
        device=device,
        seed=seed,
    )
    apd.find_optimal_W(verbose=False)
    if lloyd_iters > 0:
        apd.Lloyds_algorithm(K=lloyd_iters, verbosity_level=0)
    seeds = apd.X.detach().cpu().numpy()

    # 2. Per-grain rotations -------------------------------------------------
    rng = np.random.default_rng(seed)
    rotations = np.stack([shoemake_uniform_so3(rng) for _ in range(n_grains)])

    # 3. Per-grain atom generation (space-filling) ---------------------------
    # Each grain is filled by the lattice block that is the PREIMAGE of the box
    # under that grain's rotation, rotated forward WITHOUT wrapping. Rotating a
    # finite box-sized lattice about the seed and wrapping by the box is NOT
    # space-filling for a generic rotation: it produces seam planes through each
    # grain with paired overlaps (later culled) AND matching gaps, leaving a
    # void equal to the cull fraction distributed through grain interiors. The
    # preimage-block fill below is dense everywhere; only true cross-grain GB
    # overlaps (and the unavoidable periodic-boundary seam) are then culled.
    box_corners = np.array(
        [[x, y, z] for x in (0.0, Lx) for y in (0.0, Ly) for z in (0.0, Lz)]
    )
    chunks_pos = []
    chunks_gid = []
    for g in range(n_grains):
        X_g = seeds[g]
        R_g = rotations[g]
        # Inverse-rotate the 8 box corners to bound the lattice block to build.
        src = (box_corners - X_g) @ R_g + X_g
        lo = np.floor(src.min(axis=0) / cell).astype(int) - 2
        hi = np.ceil(src.max(axis=0) / cell).astype(int) + 2
        ii, jj, kk = np.meshgrid(
            *(np.arange(lo[d], hi[d] + 1) for d in range(3)), indexing="ij"
        )
        idx = np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1).astype(np.float64)
        latt = ((idx[:, None, :] + basis[None, :, :]) * cell).reshape(-1, 3)
        rot = (latt - X_g) @ R_g.T + X_g  # forward rotation about seed, no wrap
        rot = rot[np.all((rot >= 0.0) & (rot < box), axis=1)]  # keep in-box
        rot_t = torch.from_numpy(rot).to(device=apd.device, dtype=apd.dt)
        grain_id = apd.grain_of(rot_t).cpu().numpy()
        mask = grain_id == g
        chunks_pos.append(rot[mask])
        chunks_gid.append(np.full(int(mask.sum()), g, dtype=np.int64))

    positions = np.concatenate(chunks_pos, axis=0)
    grain_ids = np.concatenate(chunks_gid, axis=0)

    # 4. PBC pair-cull --------------------------------------------------------
    positions, grain_ids = pbc_pair_cull(
        positions,
        grain_ids,
        cutoff=cull_factor * nn_distance,
        box=box,
        cull_same_grain=True,
    )

    return {
        "positions": positions,
        "grain_ids": grain_ids,
        "box": box,
        "cells": counts,
        "cell": cell,
        "basis": basis,
        "rotations": rotations,
        "seeds": seeds,
        "apd": apd,
    }


def generate_bcc_polycrystal(a: float, *args, **kwargs) -> dict:
    """Convenience wrapper: BCC polycrystal with cubic cell `a`."""
    return generate_polycrystal(a, BCC_BASIS, *args, **kwargs)


def generate_fcc_polycrystal(a: float, *args, **kwargs) -> dict:
    """Convenience wrapper: FCC polycrystal with cubic cell `a`."""
    return generate_polycrystal(a, FCC_BASIS, *args, **kwargs)


def generate_sc_polycrystal(a: float, *args, **kwargs) -> dict:
    """Convenience wrapper: simple-cubic polycrystal with cubic cell `a`."""
    return generate_polycrystal(a, SC_BASIS, *args, **kwargs)


def generate_hcp_polycrystal(a: float, c: float, *args, **kwargs) -> dict:
    """Convenience wrapper: HCP polycrystal via a C-centred orthorhombic cell.

    Uses cell = (a, a*sqrt(3), c) with the 4-atom orthorhombic HCP basis.
    """
    cell = (a, a * math.sqrt(3.0), c)
    return generate_polycrystal(cell, HCP_ORTHO_BASIS, *args, **kwargs)


def write_lammps_data(
    path: str,
    positions: np.ndarray,
    box,
    atom_type: int = 1,
    mass: float = 55.845,
    title: str = "Polycrystal generated by PyAPD",
) -> None:
    """Write atoms to a LAMMPS 'atomic' style data file.

    `box` may be a scalar (cubic) or a length-3 array of per-axis edge lengths.
    """
    box = _as_cell(box)
    n = len(positions)
    lines = [
        title,
        "",
        f"{n} atoms",
        "1 atom types",
        "",
        f"0.0 {box[0]:.10f} xlo xhi",
        f"0.0 {box[1]:.10f} ylo yhi",
        f"0.0 {box[2]:.10f} zlo zhi",
        "",
        "Masses",
        "",
        f"1 {mass}",
        "",
        "Atoms # atomic",
        "",
    ]
    for i, (x, y, z) in enumerate(positions, start=1):
        lines.append(f"{i} {atom_type} {x:.10f} {y:.10f} {z:.10f}")
    lines.append("")
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


# Crystal presets for the CLI: name -> (build cell from args, basis).
_CLI_CRYSTALS = {
    "sc": SC_BASIS,
    "bcc": BCC_BASIS,
    "fcc": FCC_BASIS,
    "hcp": HCP_ORTHO_BASIS,
}


def _main(argv: list[str] | None = None) -> int:
    import argparse
    import time

    parser = argparse.ArgumentParser(
        prog="python -m PyAPD.polycrystal_atomistic",
        description="Generate a periodic atomistic polycrystal LAMMPS data file via APDs.",
    )
    parser.add_argument(
        "--crystal",
        default="bcc",
        choices=sorted(_CLI_CRYSTALS),
        help="crystal structure (default: bcc)",
    )
    parser.add_argument(
        "--a", type=float, default=2.856, help="lattice parameter a (Angstrom)"
    )
    parser.add_argument(
        "--c",
        type=float,
        default=None,
        help="c lattice parameter (hcp only; default 1.633*a)",
    )
    parser.add_argument(
        "--n-atoms", type=int, default=350_000, help="approximate target atom count"
    )
    parser.add_argument("--n-grains", type=int, default=20)
    parser.add_argument(
        "--ani-thres",
        type=float,
        default=0.0,
        help="0 = equiaxed; >0 = elongated grains",
    )
    parser.add_argument("--lloyd", type=int, default=2, help="Lloyd iterations")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--cull-factor", type=float, default=0.85)
    parser.add_argument("--output", required=True, help="output LAMMPS data file path")
    parser.add_argument("--element", default="Fe", help="element symbol for the title")
    parser.add_argument("--mass", type=float, default=55.845)
    args = parser.parse_args(argv)

    common = dict(
        n_atoms_target=args.n_atoms,
        n_grains=args.n_grains,
        ani_thres=args.ani_thres,
        lloyd_iters=args.lloyd,
        seed=args.seed,
        device=args.device,
        cull_factor=args.cull_factor,
    )

    t0 = time.time()
    if args.crystal == "hcp":
        c = args.c if args.c is not None else 1.633 * args.a
        result = generate_hcp_polycrystal(args.a, c, **common)
    else:
        result = generate_polycrystal(args.a, _CLI_CRYSTALS[args.crystal], **common)
    elapsed = time.time() - t0

    write_lammps_data(
        path=args.output,
        positions=result["positions"],
        box=result["box"],
        atom_type=1,
        mass=args.mass,
        title=(
            f"{args.crystal.upper()} {args.element} polycrystal | a={args.a} | "
            f"N={args.n_grains} grains | seed={args.seed}"
        ),
    )

    box = result["box"]
    print(f"wrote {args.output}")
    print(f"  crystal   : {args.crystal} ({len(result['basis'])} atoms/cell)")
    print(
        f"  box edges : {box[0]:.3f} x {box[1]:.3f} x {box[2]:.3f} Angstrom "
        f"(cells {tuple(int(v) for v in result['cells'])})"
    )
    print(f"  N atoms   : {len(result['positions'])} (target {args.n_atoms})")
    print(f"  grains    : {args.n_grains}")
    print(f"  ani_thres : {args.ani_thres}")
    print(f"  elapsed   : {elapsed:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
