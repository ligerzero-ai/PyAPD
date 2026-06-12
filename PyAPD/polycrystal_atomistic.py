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
    ii, jj, kk = np.meshgrid(np.arange(m), np.arange(m), np.arange(m), indexing="ij")
    corners = (
        np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1).astype(np.float64) * a
    )
    body = corners + 0.5 * a
    return np.concatenate([corners, body], axis=0)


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


from scipy.spatial import cKDTree


def pbc_pair_cull(
    positions: np.ndarray,
    grain_ids: np.ndarray,
    cutoff: float,
    box: float,
    cull_same_grain: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove one atom of every cross-grain pair within `cutoff` under PBC.

    Parameters
    ----------
    positions : (N, 3) float ndarray in [0, box)
    grain_ids : (N,) int ndarray, one grain label per atom
    cutoff : float, max distance for an overlap (anything ≤ cutoff is a pair)
    box : float, cubic-box edge length (PBC applied per axis)
    cull_same_grain : bool, default False
        If True, all within-cutoff pairs are culled regardless of grain
        membership. Use for rotate-and-wrap constructions where same-grain
        near-overlaps are PBC-seam artifacts, not real lattice bonds.

    Returns
    -------
    kept_positions, kept_grain_ids — atoms surviving the cull.

    Notes
    -----
    By default (cull_same_grain=False) same-grain pairs are NEVER dropped
    (would corrupt a clean lattice). Set cull_same_grain=True when atoms
    came from a rotate-and-wrap construction where same-grain near-overlaps
    are geometric artifacts, not real lattice bonds.
    """
    tree = cKDTree(positions, boxsize=box)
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


import math
import warnings

import torch

from PyAPD.apds import apd_system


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


def _box_size_for_atom_count(a: float, n_atoms_target: int) -> tuple[int, float]:
    """Return (m, L) where L = m*a and 2·m³ ≥ n_atoms_target."""
    m = max(1, int(math.ceil((n_atoms_target / 2.0) ** (1.0 / 3.0))))
    return m, m * a


def generate_bcc_polycrystal(
    a: float,
    n_atoms_target: int,
    n_grains: int,
    ani_thres: float = 0.0,
    lloyd_iters: int = 2,
    seed: int = 0,
    device: str = "auto",
    cull_factor: float = 0.85,
) -> dict:
    """Build a periodic BCC polycrystal with curved grain boundaries.

    Parameters
    ----------
    a : float
        Cubic lattice parameter (Å). For BCC Fe use ≈ 2.856.
    n_atoms_target : int
        Approximate atom count. Box edge is snapped to the smallest integer
        multiple of `a` such that 2·m³ ≥ n_atoms_target.
    n_grains : int
        Number of grains in the polycrystal.
    ani_thres : float
        PyAPD anisotropy threshold; 0 = equiaxed grains, larger = more elongated.
    lloyd_iters : int
        Number of Lloyd iterations (each calls find_optimal_W + adjust_X_As).
        0 = pure find_optimal_W with sampled seeds.
    seed : int
        Single integer that seeds (a) PyAPD seed-point sampling, (b) anisotropy
        sampling, (c) per-grain SO(3) rotation sampling.
    device : str
        "auto" | "cpu" | "cuda".
    cull_factor : float
        Cross-grain pair-cull cutoff as a fraction of the BCC NN distance.
        BCC NN = a·√3/2. Default 0.85 follows the Atomsk convention.

    Returns
    -------
    dict with keys:
        positions   : (N, 3) float ndarray in [0, L)
        grain_ids   : (N,)   int   ndarray, 0..n_grains-1
        box         : float, edge length L = m·a
        m           : int, edge cell count
        rotations   : (n_grains, 3, 3) ndarray, per-grain rotations
        seeds       : (n_grains, 3)   ndarray, grain seed positions
        apd         : apd_system, the optimized system (handy for debugging)
    """
    device = _resolve_device(device)
    m, L = _box_size_for_atom_count(a, n_atoms_target)

    # 1. Periodic APD --------------------------------------------------------
    domain = torch.tensor([[0.0, L], [0.0, L], [0.0, L]], dtype=torch.float32)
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
    # finite box-sized lattice about the seed and wrapping `% L` is NOT space-
    # filling for a generic rotation: it produces seam planes through each grain
    # with paired overlaps (later culled) AND matching gaps, leaving a void
    # equal to the cull fraction (~17%) distributed through grain interiors. The
    # preimage-block fill below is dense everywhere; only true cross-grain GB
    # overlaps (and the unavoidable periodic-boundary seam) are then culled.
    box_corners = np.array(
        [[x, y, z] for x in (0.0, L) for y in (0.0, L) for z in (0.0, L)]
    )
    chunks_pos = []
    chunks_gid = []
    for g in range(n_grains):
        X_g = seeds[g]
        R_g = rotations[g]
        # Inverse-rotate the 8 box corners to bound the lattice block to generate.
        src = (box_corners - X_g) @ R_g + X_g
        lo = np.floor(src.min(axis=0) / a).astype(int) - 2
        hi = np.ceil(src.max(axis=0) / a).astype(int) + 2
        ii, jj, kk = np.meshgrid(
            *(np.arange(lo[d], hi[d] + 1) for d in range(3)), indexing="ij"
        )
        cor = (
            np.stack([ii.ravel(), jj.ravel(), kk.ravel()], axis=1).astype(np.float64) * a
        )
        latt = np.concatenate([cor, cor + 0.5 * a], axis=0)  # BCC: corner + body
        rot = (latt - X_g) @ R_g.T + X_g  # forward rotation about the seed, no wrap
        rot = rot[np.all((rot >= 0.0) & (rot < L), axis=1)]  # keep in-box
        rot_t = torch.from_numpy(rot).to(device=apd.device, dtype=apd.dt)
        grain_id = apd.grain_of(rot_t).cpu().numpy()
        mask = grain_id == g
        chunks_pos.append(rot[mask])
        chunks_gid.append(np.full(int(mask.sum()), g, dtype=np.int64))

    positions = np.concatenate(chunks_pos, axis=0)
    grain_ids = np.concatenate(chunks_gid, axis=0)

    # 4. PBC pair-cull --------------------------------------------------------
    nn_bcc = a * math.sqrt(3.0) / 2.0
    positions, grain_ids = pbc_pair_cull(
        positions, grain_ids, cutoff=cull_factor * nn_bcc, box=L,
        cull_same_grain=True,
    )

    return {
        "positions": positions,
        "grain_ids": grain_ids,
        "box": L,
        "m": m,
        "rotations": rotations,
        "seeds": seeds,
        "apd": apd,
    }

def write_lammps_data(
    path: str,
    positions: np.ndarray,
    box: float,
    atom_type: int = 1,
    mass: float = 55.845,
    title: str = "Polycrystal generated by PyAPD",
) -> None:
    """Write atoms to a LAMMPS 'atomic' style data file.

    File structure:
        <title>

        N atoms
        1 atom types

        0.0 <L> xlo xhi
        0.0 <L> ylo yhi
        0.0 <L> zlo zhi

        Masses

        1 <mass>

        Atoms # atomic

        <id> <type> <x> <y> <z>
        ...
    """
    n = len(positions)
    lines = [
        title,
        "",
        f"{n} atoms",
        "1 atom types",
        "",
        f"0.0 {box:.10f} xlo xhi",
        f"0.0 {box:.10f} ylo yhi",
        f"0.0 {box:.10f} zlo zhi",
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


def _main(argv: list[str] | None = None) -> int:
    import argparse
    import time

    parser = argparse.ArgumentParser(
        prog="python -m PyAPD.polycrystal_atomistic",
        description="Generate a periodic BCC polycrystal LAMMPS data file via APDs.",
    )
    parser.add_argument("--a", type=float, default=2.856, help="lattice parameter (Å)")
    parser.add_argument("--n-atoms", type=int, default=350_000,
                        help="approximate target atom count")
    parser.add_argument("--n-grains", type=int, default=20)
    parser.add_argument("--ani-thres", type=float, default=0.0,
                        help="0 = equiaxed; >0 = elongated grains")
    parser.add_argument("--lloyd", type=int, default=2, help="Lloyd iterations")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--cull-factor", type=float, default=0.85)
    parser.add_argument("--output", required=True, help="output LAMMPS data file path")
    parser.add_argument("--element", default="Fe", help="element symbol for the title")
    parser.add_argument("--mass", type=float, default=55.845)
    args = parser.parse_args(argv)

    t0 = time.time()
    result = generate_bcc_polycrystal(
        a=args.a,
        n_atoms_target=args.n_atoms,
        n_grains=args.n_grains,
        ani_thres=args.ani_thres,
        lloyd_iters=args.lloyd,
        seed=args.seed,
        device=args.device,
        cull_factor=args.cull_factor,
    )
    elapsed = time.time() - t0

    write_lammps_data(
        path=args.output,
        positions=result["positions"],
        box=result["box"],
        atom_type=1,
        mass=args.mass,
        title=f"BCC {args.element} polycrystal | a={args.a} | "
              f"N={args.n_grains} grains | seed={args.seed}",
    )

    print(f"wrote {args.output}")
    print(f"  box edge  : {result['box']:.4f} Å  (m={result['m']} unit cells per side)")
    print(f"  N atoms   : {len(result['positions'])} (target {args.n_atoms})")
    print(f"  grains    : {args.n_grains}")
    print(f"  ani_thres : {args.ani_thres}")
    print(f"  elapsed   : {elapsed:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
