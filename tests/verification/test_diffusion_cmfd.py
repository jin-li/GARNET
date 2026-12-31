"""Coarse-mesh CMFD on the fine-mesh Cartesian diffusion eigen solver
(garnet._diffusion_cmfd, DiffusionEigenSolver.solve(cmfd=...)).

The coarse CMFD only accelerates the outer iteration: its fixed point is
the fine diffusion eigenpair. Reference: the same solver without CMFD
(Anderson power iteration), converged tightly -- a different outer path,
the same discrete equations.

Negative controls (results/ccmfd/negative_control_diffusion.py,
2026-12-02), each failing the fixed-point tests by far more than the
tolerances: the boundary (Robin) currents left out of the coarse balance;
the faces toward the excised cells treated as zero-current; the -x family
current with the wrong sign.
"""

import warnings

import numpy as np
import pytest

from garnet import Grid, Material
from garnet.backend import asnumpy
from garnet.solver import DiffusionEigenSolver

TIGHT = dict(tol_k=1e-10, tol_source=1e-9)


def _materials():
    fuel = Material(diffusion=[1.4, 0.4], sigma_a=[0.010, 0.080],
                    nu_sigma_f=[0.007, 0.135], sigma_s=[[0.0, 0.020], [0.0, 0.0]],
                    chi=[1.0, 0.0], name="fuel")
    refl = Material(diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                    nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]],
                    chi=[1.0, 0.0], name="reflector")
    rod = Material(diffusion=[1.2, 0.35], sigma_a=[0.02, 0.25],
                   nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.015], [0.0, 0.0]],
                   chi=[1.0, 0.0], name="rod")
    return [fuel, refl, rod]


def _solver(excised=True, device="cpu"):
    nx, ny, nz = 9, 8, 5                      # blocks 2 and 3 leave partial blocks
    mm = np.ones((nx, ny, nz), int)
    mm[1:6, 1:6, 1:4] = 0
    mm[3, 3, 2:4] = 2                         # a partly inserted rod
    active = None
    if excised:
        active = np.ones((nx, ny, nz), bool)
        active[-2:, -2:, :] = False           # an excised corner column
    bc = (("reflective", "vacuum"), ("reflective", "zero-flux"), ("vacuum", "vacuum"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return DiffusionEigenSolver(Grid((nx, ny, nz), (nx * 3.0, ny * 3.0, nz * 4.0)),
                                    _materials(), mm, bc=bc, device=device, active=active,
                                    mask_bc="vacuum")


@pytest.fixture(scope="module")
def reference():
    return {e: _solver(e).solve(**TIGHT) for e in (True, False)}


def _check(ref, r):
    assert ref.converged and r.converged
    assert r.k_eff == pytest.approx(ref.k_eff, abs=1e-8)
    a, b = asnumpy(r.flux), asnumpy(ref.flux)
    np.testing.assert_allclose(a / a.max(), b / b.max(), atol=1e-6)


@pytest.mark.parametrize("excised", [True, False])
@pytest.mark.parametrize("blocks", [(2, 2, 1), (3, 2, 2), (9, 8, 5)])
def test_coarse_cmfd_converges_to_the_fine_diffusion_eigenpair(reference, excised, blocks):
    """Blocks with partial edges, and one coarse cell for the whole core
    (a pure rebalance: still the same fixed point)."""
    s = _solver(excised)
    r = s.solve(cmfd=dict(blocks=blocks), **TIGHT)
    _check(reference[excised], r)
    assert r.cmfd_iterations > 0


def test_coarse_cmfd_with_fine_wielandt_shift(reference):
    """In tandem with the fine Wielandt-shifted solve: the same eigenpair."""
    s = _solver(True)
    r = s.solve(cmfd=dict(blocks=(3, 2, 2)), wielandt_shift=0.1, **TIGHT)
    _check(reference[True], r)
    assert r.multigroup_iterations > 0 and r.cmfd_iterations > 0


def test_coarse_cmfd_cuts_the_outer_count_of_plain_power_iteration():
    """A sanity bound, not a performance claim: on this small, far
    subcritical core (k = 0.41) plain power iteration already converges fast
    (20 outers against 14 with the CMFD, CPU, 2026-12-02)."""
    tol = dict(tol_k=1e-8, tol_source=1e-7)
    plain = _solver(True).solve(anderson_depth=1, **tol)
    cm = _solver(True).solve(cmfd=dict(blocks=(3, 2, 2)), **tol)
    assert plain.converged and cm.converged
    assert cm.outer_iterations < plain.outer_iterations


def test_coarse_cmfd_rejects_the_adjoint():
    with pytest.raises(ValueError):
        _solver(True).solve(cmfd=dict(blocks=(2, 2, 1)), adjoint=True)


def test_coarse_cmfd_on_the_device_matches_the_host_reference(reference):
    """GPU: restriction, cross-section weighting and prolongation stay on the
    device (CoarseMeshCMFD._dev); same eigenpair as the CPU reference."""
    try:
        import cupy as cp
    except ImportError:
        pytest.skip("CuPy or its GPU runtime is unavailable")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no GPU")
    except Exception:
        pytest.skip("no GPU")
    s = _solver(True, device="gpu")
    r = s.solve(cmfd=dict(blocks=(3, 2, 2)), **TIGHT)
    assert s._dcmfd[1].c._on_device
    _check(reference[True], r)
