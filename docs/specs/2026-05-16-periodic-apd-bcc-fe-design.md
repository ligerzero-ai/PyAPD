# Periodic APD + BCC-Fe polycrystal generator

| Field | Value |
|---|---|
| Status | Draft |
| Date | 2026-05-16 |
| Repo | `mbuze/PyAPD` (feature branch `feat/periodic-apd-bcc-fe-polycrystal`) |
| Scope | (a) periodic minimum-image patch to `apd_system`; (b) new `polycrystal_atomistic` module that emits a curved-GB BCC-Fe LAMMPS data file for a user-given lattice parameter and atom count |
| Out of scope (v1) | non-cubic / triclinic boxes, textured (non-uniform) orientation distributions, multi-element alloys, restart / structure-import from EBSD, GPU compilation troubleshooting on Blackwell beyond auto-fallback to CPU |

## Problem

PyAPD already computes anisotropic power diagrams in 3D with prescribed grain volumes and curved boundaries, but its output is a label per voxel on a rectilinear grid inside a `[0, L]^D` box with **no periodicity** and **no atomistic export**. The user's actual need is the opposite end of the pipeline: a periodic, ready-to-relax LAMMPS data file of BCC Fe (≈250 000–500 000 atoms, user-chosen lattice parameter ≈ 2.856 Å) tessellated into curved grains.

Two things stand between the library and that artifact:

1. **Periodic grain boundaries.** The current distance `D_ij = (y−x) · A_i · (y−x) − w_i` is computed on raw displacements, so a grain seeded near the box edge cannot continue across the opposite face. For a polycrystal that will be used as a periodic LAMMPS cell, every interior atom must see a grain assignment that is consistent with the periodic image of its neighbours, otherwise the box-spanning GBs are artificially flat.
2. **Atoms, not labels.** PyAPD stops at grain assignments on a voxel grid. The atomistic builder — per-grain BCC tiling, rotation, periodic concatenation, GB-pair culling, LAMMPS write — does not exist in the library and is what the user actually consumes.

Both pieces are small, but only correct together: the atom-tagging step in (2) must call the *same* distance function as the APD optimization in (1), or atoms near the box edge get tagged to a grain they don't visually belong to.

## Approach

A single feature branch on a local fork of PyAPD with two deliverables:

- **`PyAPD/apds.py` patch**: thread a `periodic: bool = False` flag through `apd_system.__init__`. When set, every site that computes `y − x` replaces it with the KeOps minimum-image expression `dy − L * round(dy / L)`. There are four such sites (`assemble_apd`, `OT_dual_function`, `check_optimality`, `adjust_X_As`) — factor the displacement into a small helper `_displacement(y, x)` so the four sites stay in sync. Lloyd centroid update also wraps back into the box.
- **New module `PyAPD/polycrystal_atomistic.py`**: top-level function `generate_bcc_polycrystal(a, n_atoms_target, n_grains, ani_thres=0.0, lloyd_iters=2, seed=0, device="auto")` returning `(positions, box, grain_ids)`, plus `write_lammps_data(path, positions, box, atom_type=1, mass=55.845)`, plus a `__main__` CLI.

Four deliberate design decisions, each motivated below:

- **Minimum-image in KeOps, not seed-replication.** Replicating each seed to its 26 periodic images is a one-line wrapper that needs no PyAPD changes, but it (i) inflates `find_optimal_W`'s argument space 27× because the weights of image copies must equal the original, (ii) creates spurious symmetry tricks for the BFGS solver, and (iii) is wrong when `ani_thres > 0` and a seed's anisotropic reach exceeds the half-box, because the "right" image under the anisotropic metric is no longer geometrically adjacent. The KeOps MIC patch is ~6 lines per call-site, applies the wrap *to the displacement that the anisotropic metric then operates on*, and is mathematically the natural definition. We accept that for highly elongated grains (`ani_thres ≳ 0.5`) the anisotropic-MIC and Euclidean-MIC closest images can disagree near the box edge; we document this and default to `ani_thres=0.0`.

- **Atom tagging reuses the patched APD distance.** A naive implementation would build the APD on a voxel grid, store the label tensor, and then look up each atom's grain by `floor(position / pixel_size)` on that tensor. This couples atom assignments to voxel-grid resolution — atoms within one voxel of a curved GB get the wrong grain. Instead, the atom generator calls a small helper `apd.grain_of(points)` that re-runs the same `argmin_i ((y−x_i)·A_i·(y−x_i) − w_i)` on the actual atom coordinates with periodicity. This gives sub-voxel-precise GBs and guarantees that the GB you see in the data file matches the GB the optimizer computed.

- **Box size derived from `(a, n_atoms_target)`, snapped to integer cells.** BCC has 2 atoms per conventional cubic cell, so `L = m·a` with `m = ceil((n_atoms_target/2)**(1/3))`. The actual atom count is then `2·m³` before GB culling, e.g. `m = 60 ⇒ 432 000 atoms` for `a = 2.856 Å`. We snap to integer multiples of `a` rather than honor an exact `n_atoms_target` so the unrotated BCC lattice tiles the periodic box without seam mismatch — the *reference* lattice (used for the per-grain "atoms whose seed beats other seeds" assignment) wraps cleanly. The actual delivered atom count is reported back to the caller.

- **Pair-cull via scipy `cKDTree(boxsize=L)`, cutoff = 0.85·a_NN.** When two grain lattices rotated differently overlap near the GB, atoms from the two grains can sit on top of each other. The standard fix (Atomsk, neper) is to drop one of any cross-grain pair within a fraction of the nearest-neighbor distance; BCC's NN distance is `a·√3/2 ≈ 2.474 Å` for `a = 2.856 Å`, and `0.85·a_NN ≈ 2.10 Å` is the conservative value used in the Atomsk docs. `cKDTree` with `boxsize` handles the periodic cell-list correctly. We never cull *within* a grain (which would corrupt the lattice) — only across grains. Expected density loss at the GBs is ~1–3 %; this is the structure that LAMMPS will relax.

### Pipeline

```
inputs: a, n_atoms_target, n_grains, ani_thres, seed, lloyd_iters, device
  │
  ▼
1. Box size:  m = ceil((n_atoms_target/2)**(1/3));  L = m·a;  domain = [0, L]^3
  │
  ▼
2. Periodic APD:
     apd = apd_system(N=n_grains, D=3, domain=[[0,L],[0,L],[0,L]],
                      ani_thres=ani_thres, periodic=True, seed=seed, device=device)
     apd.find_optimal_W()
     if lloyd_iters > 0: apd.Lloyds_algorithm(K=lloyd_iters)
  │
  ▼
3. Per-grain rotations:
     rng = np.random.default_rng(seed)
     Rs = [shoemake_uniform_so3(rng) for _ in range(n_grains)]      # 3×3 rotation matrices
  │
  ▼
4. Per-grain atom generation:
     base_bcc = bulk_bcc_positions(a, m)              # 2·m³ atoms in [0,L)³, both sublattices
     for g in range(n_grains):
         shifted = base_bcc - X_g                      # center on this grain's seed
         rotated = shifted @ Rs[g].T + X_g             # rotate about seed
         rotated %= L                                  # back into periodic box
         grain_id = apd.grain_of(rotated)              # periodic-aware argmin
         keep = rotated[grain_id == g]
         atoms_per_grain.append((keep, g))
  │
  ▼
5. Concatenate and PBC pair-cull:
     positions = np.concatenate([p for p, _ in atoms_per_grain])
     gids = np.concatenate([np.full(len(p), g) for p, g in atoms_per_grain])
     tree = cKDTree(positions, boxsize=L)
     pairs = tree.query_pairs(r=0.85 * a * sqrt(3)/2, output_type='ndarray')
     cross = gids[pairs[:,0]] != gids[pairs[:,1]]
     drop = np.unique(pairs[cross, 1])                 # arbitrary: drop the higher index
     positions = np.delete(positions, drop, axis=0)
     gids      = np.delete(gids,      drop, axis=0)
  │
  ▼
6. Write LAMMPS 'atomic' data file:
     N atoms / 1 atom types / box bounds / Masses (1  55.845) / Atoms (id type x y z)
```

### Module layout

```
PyAPD/
  apds.py                       # patched: + periodic flag, + _displacement helper, + grain_of
  polycrystal_atomistic.py      # NEW
    bulk_bcc_positions(a, m)            -> (2·m³, 3) ndarray
    shoemake_uniform_so3(rng)           -> (3, 3) ndarray
    generate_bcc_polycrystal(...)       -> dict(positions, box, grain_ids, apd, rotations)
    write_lammps_data(path, ...)        -> None
    _main()                              # CLI entry point
notebooks/
  tutorials/periodic_polycrystal_bcc_fe.ipynb   # NEW: end-to-end demo at 5k atoms, 4 grains
docs/specs/
  2026-05-16-periodic-apd-bcc-fe-design.md    # this file
```

### CLI

```
python -m PyAPD.polycrystal_atomistic \
    --a 2.856 \
    --n-atoms 350000 \
    --n-grains 20 \
    --ani-thres 0.0 \
    --lloyd 2 \
    --seed 0 \
    --device auto \
    --output bcc_fe_polycrystal.data
```

All flags have sensible defaults; only `--output` is effectively required for the CLI. The Python API takes the same arguments as keyword args.

## Environment

- `uv venv /home/liger/pyapd_work/.venv --python 3.12 --seed`
- `uv pip install` from a small `requirements.txt`:
  - `torch` (CUDA 12.8 wheel; Blackwell sm_120 supported from 2.7+)
  - `pykeops` (JIT-compiles against the installed CUDA toolkit; if compile fails, code auto-falls back to CPU)
  - `pytorch-minimize`
  - `numpy`, `scipy`, `matplotlib`, `ase`
- `uv pip install -e /home/liger/pyapd_work/PyAPD`

Runtime check at the top of `generate_bcc_polycrystal`: if `device="auto"` and `torch.cuda.is_available()` but a no-op `torch.zeros(1).cuda()` fails, log a warning and fall through to `device="cpu"`. KeOps JIT errors on sm_120 surface here.

## Validation

1. **Periodicity smoke test** (5 000 atoms, 4 grains, `ani_thres=0.0`, CPU): build the APD, slice the voxel-label array at three orthogonal planes, render each. Visually verify that a grain touching `x=0` continues at `x=L` (and same for y, z). Compare side-by-side with the same call at `periodic=False` to confirm the non-periodic path is unchanged.

2. **LAMMPS round-trip**: load the emitted data file with `ase.io.read(path, format='lammps-data', style='atomic')`. Assert:
   - `len(atoms) >= 0.95 * 2 * m³` (no more than 5 % culled)
   - `np.allclose(atoms.cell.lengths(), [L, L, L])`
   - `min(atoms.get_all_distances(mic=True))` ≥ pair-cull cutoff
   - `np.all((atoms.positions >= 0) & (atoms.positions < L))`

3. **LAMMPS relaxation sanity**: drive a `minimize cg` for 200 steps with an EAM Fe potential (e.g. `Fe_2.eam.fs` from the NIST repository). Confirm:
   - Initial forces finite (no `nan`, no `>1e3` eV/Å)
   - Energy monotonically decreases
   - Final per-atom energy within 0.5 eV of bulk BCC Fe cohesive (≈ −4.28 eV for Mendelev-class potentials)

4. **Determinism**: two calls with the same `--seed` produce byte-identical data files (sort atoms by id before comparing). Two calls with different seeds produce different APDs and rotations.

5. **Unit tests** (no LAMMPS dependency, gated on `torch` only):
   - `bulk_bcc_positions(a=2.856, m=3)` returns 54 atoms in `[0, 3a)³`, both sublattices present.
   - `shoemake_uniform_so3(rng)` returns a matrix with `det≈+1` and `RᵀR≈I` to float32 tolerance.
   - APD with `periodic=True` and a single seed at the box centre vs at the box corner produce *identical* label arrays up to translation (because periodicity makes both equivalent).

## Known limitations

- **Anisotropic minimum-image corner case**: for `ani_thres ≳ 0.5` and seeds within one grain-diameter of the box face, the anisotropic-closest periodic image of a query point can differ from the Euclidean-closest one. The KeOps MIC computes the Euclidean MIC of the displacement and then applies the anisotropic metric, which is the standard definition but is *not* a fully-anisotropic closest-image search. Documented in the `apd_system` docstring; default `ani_thres=0` sidesteps it entirely.
- **GB density**: pair-cull removes ~1–3 % of atoms localized at GBs. The unrelaxed file is not a thermodynamic ground state — it's an input to a LAMMPS relaxation. The validation step (3) verifies this is recoverable.
- **No texture control**: orientations are uniform Haar on SO(3). Users wanting prescribed misorientation distributions, fibre textures, or specific bicrystal Σ-pairs must use a downstream tool — this is v1.
- **Cubic boxes only**: the APD `domain` argument supports rectilinear boxes, but the BCC tiling logic and the pair-cull cutoff assume a cubic cell. Generalising is straightforward but deferred.
- **`pyiron_workflow_atomistics` integration**: a downstream `PolycrystalEngine` adapter could be added later; out of scope here.
