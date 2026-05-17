# Periodic APD + BCC-Fe polycrystal implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add periodic minimum-image support to `apd_system` and ship a new `polycrystal_atomistic` module that emits a LAMMPS-ready BCC-Fe polycrystal data file (≈250 000–500 000 atoms, ~20 grains, curved boundaries) for a user-given lattice parameter.

**Architecture:** Patch the KeOps distance in `PyAPD/apds.py` to wrap displacements by the box edge (`dy − L·round(dy/L)`) behind a `periodic=True` flag, and expose a `grain_of(points)` method that re-uses the same periodic anisotropic argmin. A new `polycrystal_atomistic.py` module builds the polycrystal by tiling a BCC lattice per grain, rotating about each grain's seed by a uniform-random SO(3) rotation, classifying each candidate atom via the periodic APD, and PBC-pair-culling cross-grain overlaps before writing a LAMMPS `atomic` data file.

**Tech stack:** Python 3.12, PyTorch (CUDA 12.8 wheel for Blackwell sm_120), pykeops, pytorch-minimize, numpy, scipy (`cKDTree` for PBC pair-cull), ase (LAMMPS data round-trip), pytest, uv (env mgmt).

**Spec:** [`docs/specs/2026-05-16-periodic-apd-bcc-fe-design.md`](../specs/2026-05-16-periodic-apd-bcc-fe-design.md)

---

## File map

| Path | Action | Responsibility |
|---|---|---|
| `requirements.txt` | Create | Pinned-floor versions of torch / pykeops / pytorch-minimize / numpy / scipy / matplotlib / ase / pytest |
| `PyAPD/apds.py` | Modify | Add `periodic` flag, `_displacement` helper, `grain_of` method; wrap centroid in `adjust_X_As` |
| `PyAPD/polycrystal_atomistic.py` | Create | `bulk_bcc_positions`, `shoemake_uniform_so3`, `generate_bcc_polycrystal`, `pbc_pair_cull`, `write_lammps_data`, `_main` |
| `PyAPD/__init__.py` | Modify | Re-export `generate_bcc_polycrystal`, `write_lammps_data` |
| `tests/__init__.py` | Create | Empty marker |
| `tests/conftest.py` | Create | Force CPU device for tests; skip-if-no-torch fixture |
| `tests/test_apds_periodic.py` | Create | Unit tests for periodic flag, MIC behaviour, `grain_of`, Lloyd wrap |
| `tests/test_polycrystal_atomistic.py` | Create | Unit tests for BCC tiling, SO(3) sampling, end-to-end tiny polycrystal |
| `notebooks/tutorials/periodic_polycrystal_bcc_fe.ipynb` | Create | End-to-end demo at production size + LAMMPS sanity-check instructions |

---

## Task 0: Set up isolated environment

**Files:**
- Create: `/home/liger/pyapd_work/.venv/` (uv-managed)
- Create: `/home/liger/pyapd_work/PyAPD/requirements.txt`

- [ ] **Step 0.1: Create the venv**

Run:
```bash
cd /home/liger/pyapd_work
uv venv .venv --python 3.12 --seed
```

Expected: directory `.venv/` with `bin/python`, `bin/pip`.

- [ ] **Step 0.2: Write `requirements.txt`**

Path: `/home/liger/pyapd_work/PyAPD/requirements.txt`

```text
# Floor versions chosen for Blackwell sm_120 support and KeOps JIT compat.
torch>=2.7
pykeops>=2.2
pytorch-minimize>=0.0.2
numpy>=1.24
scipy>=1.11
matplotlib>=3.7
ase>=3.23
pytest>=8.0
```

- [ ] **Step 0.3: Install deps**

Run from `/home/liger/pyapd_work/PyAPD/`:
```bash
source ../.venv/bin/activate
uv pip install --index-strategy unsafe-best-match \
    --index https://download.pytorch.org/whl/cu128 \
    --index https://pypi.org/simple \
    -r requirements.txt
uv pip install -e .
```

Expected: `Successfully installed ...` line that includes `torch-2.7` or later with `+cu128`, plus `PyAPD-0.1.5` editable.

- [ ] **Step 0.4: Verify imports + device**

Run:
```bash
python -c "
import torch, pykeops, PyAPD
from PyAPD.apds import apd_system
print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())
print('pykeops', pykeops.__version__)
apd = apd_system(N=4, D=2)
print('apd_system OK on', apd.device)
"
```

Expected: prints versions, `cuda? True`, `apd_system OK on cuda` (or `cpu` if CUDA failed — that's still fine, the rest of the plan works on CPU).

- [ ] **Step 0.5: Commit**

```bash
git add requirements.txt
git commit -m "build: add requirements.txt for periodic-APD work"
```

---

## Task 1: Failing test for periodic APD on a single seed

**Files:**
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`
- Create: `tests/test_apds_periodic.py`

- [ ] **Step 1.1: Create test scaffolding**

Path: `tests/__init__.py` — empty file.

Path: `tests/conftest.py`

```python
import os
import pytest
import torch


@pytest.fixture(autouse=True)
def force_cpu(monkeypatch):
    """All unit tests run on CPU regardless of the host GPU.

    Periodic-APD correctness must be device-independent, and CPU tests
    are fast enough at the small N used here (≤ 6 grains, ≤ 64³ voxels).
    """
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        # Already imported torch — disable for this process.
        torch.cuda.is_available = lambda: False  # type: ignore[assignment]
    yield
```

- [ ] **Step 1.2: Write the first failing test**

Path: `tests/test_apds_periodic.py`

```python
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
```

- [ ] **Step 1.3: Run tests — confirm they fail for the right reason**

Run:
```bash
pytest tests/test_apds_periodic.py -v
```

Expected: 3 FAILS, all with `TypeError: __init__() got an unexpected keyword argument 'periodic'` (or `AttributeError: 'apd_system' object has no attribute 'periodic'`).

- [ ] **Step 1.4: Commit the failing tests**

```bash
git add tests/__init__.py tests/conftest.py tests/test_apds_periodic.py
git commit -m "test: periodic-APD failing tests (single seed, two seeds wrapping)"
```

---

## Task 2: Implement the periodic flag and `_displacement` helper in `apds.py`

**Files:**
- Modify: `PyAPD/apds.py`

- [ ] **Step 2.1: Add `periodic` kwarg + edge-length to `__init__`**

Path: `PyAPD/apds.py` — modify `apd_system.__init__` signature and body.

Insert `periodic = False,` into the keyword list right after `seed = -1,`. In the body, after `self.set_domain(domain)`, store the flag and pre-compute the edge-length tensor (used by the KeOps min-image expression):

```python
        self.periodic = bool(periodic)
        # Edge-length per dimension, broadcast-ready as a LazyTensor over (1, 1, D).
        # Kept on the same device/dtype as the domain so KeOps arithmetic stays homogeneous.
        from pykeops.torch import LazyTensor as _LazyTensor
        edge = (self.domain[:, 1] - self.domain[:, 0]).to(device=self.device, dtype=self.dt)
        self._L_tensor = edge                              # shape (D,), plain torch
        self._L = _LazyTensor(edge.view(1, 1, self.D))     # broadcast over (N, M, D)
```

(Place this block immediately after `self.set_domain(domain)` and before `self.set_X(X)`. The local `_LazyTensor` re-import keeps the surrounding diff small; you can also reuse the top-level import — both work.)

- [ ] **Step 2.2: Add `_displacement` helper method**

Inside `class apd_system:`, add a small method directly under `set_pixel_params`:

```python
    def _displacement(self, y, x):
        """Return y - x as a KeOps LazyTensor, wrapped to the minimum image
        across the periodic box when self.periodic is True.

        Uses the KeOps-compatible expression  dy - L * floor(dy/L + 0.5)
        which rounds (dy/L) to the nearest integer per component.
        """
        dy = y - x
        if self.periodic:
            # floor(dy/L + 0.5) = round-to-nearest of (dy/L). KeOps supports Floor.
            shift = (dy / self._L + 0.5).floor()
            dy = dy - self._L * shift
        return dy
```

- [ ] **Step 2.3: Route the four distance call-sites through `_displacement`**

In `assemble_apd`, `OT_dual_function`, `check_optimality`, and `adjust_X_As`, replace each occurrence of:

```python
        D_ij = ((self.y - self.x) | self.a.matvecmult(self.y - self.x)) - self.w
```

with:

```python
        dy = self._displacement(self.y, self.x)
        D_ij = (dy | self.a.matvecmult(dy)) - self.w
```

Do this in all four methods. Where `adjust_X_As` builds `YY_XX_new = self.Y - self.X[grain_indices]` (NB: dense torch, not LazyTensor), wrap that with explicit MIC too if `self.periodic`:

```python
            YY_XX_new = self.Y - self.X[grain_indices]
            if self.periodic:
                YY_XX_new = YY_XX_new - self._L_tensor * torch.round(YY_XX_new / self._L_tensor)
```

(Apply after the line that builds `YY_XX_new` inside the `if adjust_As:` block.)

- [ ] **Step 2.4: Wrap centroid back into box in `adjust_X_As`**

In `adjust_X_As`, after computing `self.X = torch.stack([...], dim=1)`, add (still inside the `else:` branch, before the optional `if adjust_As:`):

```python
            if self.periodic:
                # Centroids may sit outside [domain[:,0], domain[:,1]) when grains
                # straddle the periodic seam — wrap them back in.
                origin = self.domain[:, 0]
                self.X = origin + torch.remainder(self.X - origin, self._L_tensor)
```

- [ ] **Step 2.5: Re-run tests**

Run:
```bash
pytest tests/test_apds_periodic.py -v
```

Expected: all 3 PASS.

If `test_periodic_single_seed_uniform_labels` fails, the most likely cause is that `.floor()` on a KeOps `LazyTensor` is not available on your KeOps version — replace it with `.round()` (KeOps ≥ 2.0 supports `Round` too); if neither works, fall back to:

```python
            shift = ((dy + self._L / 2) % self._L) - self._L / 2
            dy = dy - shift  # equivalently: replace dy with (dy + L/2)%L − L/2
```

Re-run the tests until green.

- [ ] **Step 2.6: Confirm non-periodic path is unchanged**

Run:
```bash
pytest tests/test_apds_periodic.py -v -k "not periodic"  # nothing matches, baseline check
python -c "
import torch
from PyAPD.apds import apd_system
apd = apd_system(N=6, D=2, seed=0)        # default periodic=False
apd.find_optimal_W(verbose=False)
print('non-periodic still optimal:', apd.optimality)
"
```

Expected: prints `non-periodic still optimal: True` (after `check_optimality` is called via the existing flow — if it doesn't print True, call `apd.check_optimality()` once explicitly and confirm error < tolerance).

- [ ] **Step 2.7: Commit**

```bash
git add PyAPD/apds.py
git commit -m "feat(apds): add periodic flag with minimum-image distance"
```

---

## Task 3: Failing test for `grain_of(points)`

**Files:**
- Modify: `tests/test_apds_periodic.py`

- [ ] **Step 3.1: Append the test**

Append to `tests/test_apds_periodic.py`:

```python
def test_grain_of_matches_assemble_apd_on_voxel_centres():
    """Calling apd.grain_of() on the pixel centres must reproduce
    assemble_apd()'s output exactly — same metric, same data, same result."""
    L = 1.0
    apd = apd_system(
        N=5,
        D=3,
        domain=torch.tensor([[0.0, L], [0.0, L], [0.0, L]]),
        periodic=True,
        pixel_params=(16, 16, 16),
        seed=42,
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
        N=4, D=3,
        domain=torch.tensor([[0.0, L], [0.0, L], [0.0, L]]),
        periodic=True, seed=7,
    )
    apd.find_optimal_W(verbose=False)
    pts = torch.tensor([
        [0.5, 0.5, 0.5],
        [0.0, 0.0, 0.0],
        [0.99, 0.01, 0.5],
        [0.1, 0.9, 0.7],
    ])
    labels = apd.grain_of(pts)
    assert labels.shape == (4,)
    assert int(labels.min()) >= 0 and int(labels.max()) < 4
```

- [ ] **Step 3.2: Run — confirm failure**

Run:
```bash
pytest tests/test_apds_periodic.py -v -k grain_of
```

Expected: 2 FAILS with `AttributeError: 'apd_system' object has no attribute 'grain_of'`.

- [ ] **Step 3.3: Commit the failing tests**

```bash
git add tests/test_apds_periodic.py
git commit -m "test: grain_of() method for arbitrary points"
```

---

## Task 4: Implement `grain_of(points)`

**Files:**
- Modify: `PyAPD/apds.py`

- [ ] **Step 4.1: Add the method**

Path: `PyAPD/apds.py` — insert immediately after the `assemble_apd` method (i.e. between `assemble_apd` and `plot_apd`):

```python
    def grain_of(self, points, backend="auto"):
        """Return the grain index that owns each point in `points`.

        Parameters
        ----------
        points : torch.Tensor of shape (M, D)
            Query points, in the same coordinate frame as ``self.domain``.
            When ``self.periodic`` is True, query points are wrapped to the
            domain via the minimum-image distance to each seed.
        backend : str
            KeOps reduction backend (forwarded to argmin).

        Returns
        -------
        torch.Tensor of shape (M,), dtype int64
            For each row of ``points``, the grain index ``i`` minimising
            ``(y - x_i) · A_i · (y - x_i) - w_i`` under the active metric.
        """
        from pykeops.torch import LazyTensor as _LazyTensor

        pts = points.to(device=self.device, dtype=self.dt)
        if pts.ndim != 2 or pts.shape[1] != self.D:
            raise ValueError(
                f"grain_of: expected (M, {self.D}), got {tuple(pts.shape)}"
            )
        y = _LazyTensor(pts.view(1, pts.shape[0], self.D))
        dy = self._displacement(y, self.x)
        D_ij = (dy | self.a.matvecmult(dy)) - self.w
        return D_ij.argmin(dim=0, backend=backend).view(-1)
```

- [ ] **Step 4.2: Run tests — confirm pass**

Run:
```bash
pytest tests/test_apds_periodic.py -v
```

Expected: all 5 tests PASS.

- [ ] **Step 4.3: Commit**

```bash
git add PyAPD/apds.py
git commit -m "feat(apds): add grain_of(points) for atom-resolution tagging"
```

---

## Task 5: Failing tests for `bulk_bcc_positions` and `shoemake_uniform_so3`

**Files:**
- Create: `tests/test_polycrystal_atomistic.py`

- [ ] **Step 5.1: Write the failing tests**

Path: `tests/test_polycrystal_atomistic.py`

```python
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
```

- [ ] **Step 5.2: Run — confirm failure**

Run:
```bash
pytest tests/test_polycrystal_atomistic.py -v
```

Expected: 4 FAILS with `ModuleNotFoundError: No module named 'PyAPD.polycrystal_atomistic'`.

- [ ] **Step 5.3: Commit failing tests**

```bash
git add tests/test_polycrystal_atomistic.py
git commit -m "test: bulk_bcc_positions + shoemake_uniform_so3 (failing)"
```

---

## Task 6: Implement `bulk_bcc_positions` and `shoemake_uniform_so3`

**Files:**
- Create: `PyAPD/polycrystal_atomistic.py`

- [ ] **Step 6.1: Create the module with the two pure helpers**

Path: `PyAPD/polycrystal_atomistic.py`

```python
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
    """Reference BCC lattice tiled m×m×m in [0, m*a)^3.

    Two atoms per conventional cell: corner at (0,0,0) and body-centre
    at (a/2, a/2, a/2). Returns 2·m³ rows of shape (3,), dtype float64.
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
```

- [ ] **Step 6.2: Run tests — confirm pass**

Run:
```bash
pytest tests/test_polycrystal_atomistic.py -v
```

Expected: 4 PASS.

- [ ] **Step 6.3: Commit**

```bash
git add PyAPD/polycrystal_atomistic.py
git commit -m "feat(polycrystal): bulk_bcc_positions + shoemake_uniform_so3"
```

---

## Task 7: Failing test for `pbc_pair_cull`

**Files:**
- Modify: `tests/test_polycrystal_atomistic.py`

- [ ] **Step 7.1: Append the test**

Append to `tests/test_polycrystal_atomistic.py`:

```python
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
```

- [ ] **Step 7.2: Run — confirm failure**

Run:
```bash
pytest tests/test_polycrystal_atomistic.py -v -k pair_cull
```

Expected: FAIL with `ImportError: cannot import name 'pbc_pair_cull'`.

- [ ] **Step 7.3: Commit failing test**

```bash
git add tests/test_polycrystal_atomistic.py
git commit -m "test: pbc_pair_cull cross-grain overlap removal (failing)"
```

---

## Task 8: Implement `pbc_pair_cull`

**Files:**
- Modify: `PyAPD/polycrystal_atomistic.py`

- [ ] **Step 8.1: Append the function**

Append to `PyAPD/polycrystal_atomistic.py`:

```python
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
```

- [ ] **Step 8.2: Run — confirm pass**

Run:
```bash
pytest tests/test_polycrystal_atomistic.py -v
```

Expected: 5 PASS.

- [ ] **Step 8.3: Commit**

```bash
git add PyAPD/polycrystal_atomistic.py
git commit -m "feat(polycrystal): PBC pair-cull for cross-grain overlaps"
```

---

## Task 9: Failing test for `generate_bcc_polycrystal` (tiny end-to-end)

**Files:**
- Modify: `tests/test_polycrystal_atomistic.py`

- [ ] **Step 9.1: Append the test**

Append to `tests/test_polycrystal_atomistic.py`:

```python
def test_generate_bcc_polycrystal_tiny():
    """End-to-end: 4 grains, m=4 → 128 reference atoms.
    Verifies the returned bundle's structure, bounds, density bounds,
    grain coverage, and that no two atoms are closer than cull cutoff/2."""
    from PyAPD.polycrystal_atomistic import generate_bcc_polycrystal

    a = 2.856
    result = generate_bcc_polycrystal(
        a=a,
        n_atoms_target=120,   # → m=4, ~128 reference atoms
        n_grains=4,
        ani_thres=0.0,
        lloyd_iters=0,        # keep test fast
        seed=0,
        device="cpu",
    )
    pos = result["positions"]
    gids = result["grain_ids"]
    L = result["box"]
    assert L == 4 * a
    # Reference count is 2·m³ = 128; cull removes at most ~5 %.
    assert 0.95 * 128 <= len(pos) <= 128
    assert len(pos) == len(gids)
    # all atoms in box
    assert np.all(pos >= 0) and np.all(pos < L)
    # every grain claims at least one atom
    assert set(np.unique(gids)) == {0, 1, 2, 3}
    # no overlap below cutoff/2
    from scipy.spatial import cKDTree
    tree = cKDTree(pos, boxsize=L)
    nn_dist, _ = tree.query(pos, k=2)
    cutoff = 0.85 * a * np.sqrt(3) / 2
    assert nn_dist[:, 1].min() >= cutoff / 2.0 - 1e-6


def test_generate_bcc_polycrystal_deterministic():
    """Same seed → identical positions and grain_ids."""
    from PyAPD.polycrystal_atomistic import generate_bcc_polycrystal

    kwargs = dict(
        a=2.856, n_atoms_target=120, n_grains=3,
        ani_thres=0.0, lloyd_iters=0, seed=7, device="cpu",
    )
    a_run = generate_bcc_polycrystal(**kwargs)
    b_run = generate_bcc_polycrystal(**kwargs)
    np.testing.assert_array_equal(a_run["positions"], b_run["positions"])
    np.testing.assert_array_equal(a_run["grain_ids"], b_run["grain_ids"])
```

- [ ] **Step 9.2: Run — confirm failure**

Run:
```bash
pytest tests/test_polycrystal_atomistic.py -v -k generate
```

Expected: 2 FAILS with `ImportError: cannot import name 'generate_bcc_polycrystal'`.

- [ ] **Step 9.3: Commit failing tests**

```bash
git add tests/test_polycrystal_atomistic.py
git commit -m "test: generate_bcc_polycrystal tiny + deterministic (failing)"
```

---

## Task 10: Implement `generate_bcc_polycrystal`

**Files:**
- Modify: `PyAPD/polycrystal_atomistic.py`

- [ ] **Step 10.1: Append the driver**

Append to `PyAPD/polycrystal_atomistic.py`:

```python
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
        except Exception as exc:    # noqa: BLE001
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
        N=n_grains, D=3,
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

    # 3. Per-grain atom generation -------------------------------------------
    base = bulk_bcc_positions(a, m)          # (2·m³, 3) reference lattice in [0, L)
    chunks_pos = []
    chunks_gid = []
    for g in range(n_grains):
        X_g = seeds[g]
        R_g = rotations[g]
        # Rotate the reference lattice about this grain's seed, then wrap.
        rot = ((base - X_g) @ R_g.T + X_g) % L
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
        positions, grain_ids, cutoff=cull_factor * nn_bcc, box=L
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
```

- [ ] **Step 10.2: Run tests — confirm pass**

Run:
```bash
pytest tests/test_polycrystal_atomistic.py -v
```

Expected: 7 PASS.

If `test_generate_bcc_polycrystal_tiny` complains that some grain claims zero atoms, the cause is m=4 being too small for 4 grains — adjust the test to use `n_atoms_target=250` (→ m=5, 250 atoms) and re-run.

- [ ] **Step 10.3: Commit**

```bash
git add PyAPD/polycrystal_atomistic.py
git commit -m "feat(polycrystal): generate_bcc_polycrystal end-to-end driver"
```

---

## Task 11: Failing test for `write_lammps_data` round-trip

**Files:**
- Modify: `tests/test_polycrystal_atomistic.py`

- [ ] **Step 11.1: Append the test**

Append to `tests/test_polycrystal_atomistic.py`:

```python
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
```

- [ ] **Step 11.2: Run — confirm failure**

Run:
```bash
pytest tests/test_polycrystal_atomistic.py -v -k roundtrip
```

Expected: FAIL with `ImportError: cannot import name 'write_lammps_data'`.

- [ ] **Step 11.3: Commit**

```bash
git add tests/test_polycrystal_atomistic.py
git commit -m "test: LAMMPS data file round-trip via ASE (failing)"
```

---

## Task 12: Implement `write_lammps_data`

**Files:**
- Modify: `PyAPD/polycrystal_atomistic.py`

- [ ] **Step 12.1: Append the writer**

Append to `PyAPD/polycrystal_atomistic.py`:

```python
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
```

- [ ] **Step 12.2: Run — confirm pass**

Run:
```bash
pytest tests/test_polycrystal_atomistic.py -v
```

Expected: all 8 PASS.

- [ ] **Step 12.3: Commit**

```bash
git add PyAPD/polycrystal_atomistic.py
git commit -m "feat(polycrystal): LAMMPS atomic data file writer"
```

---

## Task 13: CLI entry point (`python -m PyAPD.polycrystal_atomistic`)

**Files:**
- Modify: `PyAPD/polycrystal_atomistic.py`

- [ ] **Step 13.1: Append the CLI**

Append to `PyAPD/polycrystal_atomistic.py`:

```python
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
```

- [ ] **Step 13.2: Smoke-test the CLI**

Run:
```bash
python -m PyAPD.polycrystal_atomistic \
    --a 2.856 --n-atoms 1000 --n-grains 4 --lloyd 0 --seed 0 \
    --device cpu --output /tmp/tiny_polycrystal.data
```

Expected: prints `wrote /tmp/tiny_polycrystal.data` + summary; file exists and parses with ASE (`ase.io.read("/tmp/tiny_polycrystal.data", format="lammps-data", style="atomic")`).

- [ ] **Step 13.3: Commit**

```bash
git add PyAPD/polycrystal_atomistic.py
git commit -m "feat(polycrystal): CLI entry point"
```

---

## Task 14: Re-export from the top-level package

**Files:**
- Modify: `PyAPD/__init__.py`

- [ ] **Step 14.1: Inspect the existing init**

Run:
```bash
cat PyAPD/__init__.py
```

- [ ] **Step 14.2: Append re-exports**

Append to `PyAPD/__init__.py`:

```python
from .polycrystal_atomistic import (
    generate_bcc_polycrystal,
    write_lammps_data,
    bulk_bcc_positions,
    shoemake_uniform_so3,
    pbc_pair_cull,
)
```

- [ ] **Step 14.3: Verify**

Run:
```bash
python -c "from PyAPD import generate_bcc_polycrystal, write_lammps_data; print('OK')"
```

Expected: `OK`.

- [ ] **Step 14.4: Commit**

```bash
git add PyAPD/__init__.py
git commit -m "chore(api): re-export polycrystal helpers at package root"
```

---

## Task 15: Tutorial notebook (production-size demo)

**Files:**
- Create: `notebooks/tutorials/periodic_polycrystal_bcc_fe.ipynb`

- [ ] **Step 15.1: Build the notebook as a `.py` script first (jupytext-style), then convert**

Path: `notebooks/tutorials/periodic_polycrystal_bcc_fe.py`

```python
# %% [markdown]
# # Periodic BCC-Fe polycrystal via PyAPD
#
# End-to-end demo: build a ~350 000-atom BCC-Fe polycrystal with 20
# curved, periodic grains and write it to a LAMMPS-readable data file.

# %%
import time
import numpy as np
from PyAPD.polycrystal_atomistic import generate_bcc_polycrystal, write_lammps_data

a       = 2.856      # BCC Fe lattice parameter [Å]
N_TARGET = 350_000
N_GRAINS = 20

t0 = time.time()
result = generate_bcc_polycrystal(
    a=a,
    n_atoms_target=N_TARGET,
    n_grains=N_GRAINS,
    ani_thres=0.0,
    lloyd_iters=2,
    seed=0,
    device="auto",
)
print(f"built {len(result['positions'])} atoms in {time.time()-t0:.1f}s "
      f"(box L = {result['box']:.2f} Å)")

# %%
write_lammps_data(
    path="bcc_fe_polycrystal.data",
    positions=result["positions"],
    box=result["box"],
    atom_type=1,
    mass=55.845,
    title="BCC Fe polycrystal | a=2.856 | 20 grains | curved GBs",
)
print("wrote bcc_fe_polycrystal.data")

# %% [markdown]
# ## Visual check: orthogonal grain-id slice
#
# A thin slab at z = L/2 to visualize the grain labels in 2D.

# %%
import matplotlib.pyplot as plt
mask = np.abs(result["positions"][:, 2] - result["box"] / 2) < 5.0
plt.figure(figsize=(8, 8))
plt.scatter(
    result["positions"][mask, 0],
    result["positions"][mask, 1],
    c=result["grain_ids"][mask],
    s=1.5, cmap="tab20",
)
plt.xlim(0, result["box"]); plt.ylim(0, result["box"])
plt.gca().set_aspect("equal")
plt.title("Atoms in z=L/2 slab, coloured by grain")
plt.savefig("polycrystal_slice.png", dpi=120)

# %% [markdown]
# ## LAMMPS relaxation (optional)
#
# Save as `in.relax` and run with an EAM Fe potential
# (e.g. NIST `Fe_2.eam.fs`):
#
# ```text
# units           metal
# atom_style      atomic
# boundary        p p p
# read_data       bcc_fe_polycrystal.data
# pair_style      eam/fs
# pair_coeff      * * Fe_2.eam.fs Fe
# thermo          10
# minimize        1e-6 1e-8 200 1000
# write_data      bcc_fe_polycrystal.min.data
# ```
#
# Forces start finite, energy decreases monotonically, ≈0.05–0.1 eV/atom
# above bulk BCC-Fe cohesive after relaxation (the grain-boundary excess
# energy).
```

- [ ] **Step 15.2: Convert .py to .ipynb**

Run:
```bash
uv pip install jupytext
jupytext --to ipynb notebooks/tutorials/periodic_polycrystal_bcc_fe.py
rm notebooks/tutorials/periodic_polycrystal_bcc_fe.py
ls notebooks/tutorials/
```

Expected: `example_usage.ipynb`, `periodic_polycrystal_bcc_fe.ipynb`.

- [ ] **Step 15.3: Smoke-execute the notebook (optional but recommended)**

Run:
```bash
uv pip install nbclient
jupyter execute notebooks/tutorials/periodic_polycrystal_bcc_fe.ipynb || true
```

Inspect timing: ~1–10 minutes on CPU at 350k / 20 grains; under a minute on GPU. Expect a `polycrystal_slice.png` artefact in cwd.

- [ ] **Step 15.4: Commit**

```bash
git add notebooks/tutorials/periodic_polycrystal_bcc_fe.ipynb
git commit -m "docs: tutorial notebook for periodic BCC-Fe polycrystal"
```

---

## Task 16: Full test-suite green check & summary

**Files:** none new

- [ ] **Step 16.1: Run the whole test suite**

Run:
```bash
pytest tests/ -v
```

Expected: all tests PASS. Take note of the count.

- [ ] **Step 16.2: Run the production CLI once more end-to-end**

Run:
```bash
python -m PyAPD.polycrystal_atomistic \
    --a 2.856 --n-atoms 350000 --n-grains 20 \
    --ani-thres 0.0 --lloyd 2 --seed 0 \
    --device auto --output /tmp/bcc_fe_350k.data
```

Expected: `wrote /tmp/bcc_fe_350k.data` plus a summary line with `N atoms ≈ 432 000` (target 350 000 snaps up to m=60 ⇒ 2·60³ = 432 000 before culling).

- [ ] **Step 16.3: ASE round-trip on the production file**

Run:
```bash
python -c "
import numpy as np
from ase.io import read
a = read('/tmp/bcc_fe_350k.data', format='lammps-data', style='atomic')
print('N    =', len(a))
print('box  =', a.cell.lengths())
print('min d=', a.get_all_distances(mic=True)[np.eye(len(a),dtype=bool)==0].min() if len(a)<2000 else 'skipped (too big)')
"
```

Expected: `N` ≈ 4.2e5, `box` ≈ `[171.36, 171.36, 171.36]` Å.

- [ ] **Step 16.4: Push the branch (no PR yet)**

Run:
```bash
git push -u origin feat/periodic-apd-bcc-fe-polycrystal
```

(Skip if the user has not authenticated to GitHub for `mbuze/PyAPD` — the branch is local and that's fine.)

---

## Self-review notes (kept for the implementer)

- **Determinism**: every random source threads through the single `seed` argument — `apd_system` uses `seed` and `100+seed` internally, and `np.random.default_rng(seed)` drives both rotation sampling. Same `seed` ⇒ byte-identical output.
- **Float dtype**: PyAPD defaults to `torch.float32`. Boundary positions can drift up to ~1e-6 · L; the `< L` bound checks use the right tolerance.
- **`grain_of` vs voxel-grid lookup**: deliberately re-uses the optimizer's exact metric (Task 4 docstring). Don't substitute a voxel-index lookup.
- **KeOps `.floor()`**: if it errors on your KeOps version (rare in 2.2+), swap for the `% L` form noted at Step 2.5.
- **Sm_120 fallback**: `_resolve_device` catches CUDA initialisation failure and falls back to CPU with a warning. CPU performance at 20 grains / m=60 voxels is on the order of 1–5 minutes for `find_optimal_W`; document this in the notebook if surprising.
