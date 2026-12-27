"""AMG hierarchies are built under a fixed seed (garnet.linalg.seeded_sa_solver).

pyamg draws from NumPy's global generator while it builds a smoothed-
aggregation hierarchy (the random start vector of the spectral-radius
estimate that weights the prolongation smoother), so without a seed the
levels and every solve through them change with whatever the caller drew
before. Each check builds the hierarchy under two different global RNG
states and requires the operators and the solve to be bit-identical, and
the caller's RNG state to be the same after the build as before it.

Broken on purpose (the seed dropped from seeded_sa_solver), every
bit-identity check fails; the RNG-restore checks still pass.
"""

import types

import numpy as np
import pytest
import scipy.sparse as sp

pytest.importorskip("pyamg")

from garnet import Grid, Material  # noqa: E402
from garnet.linalg import seeded_sa_solver  # noqa: E402


def _poisson(n):
    """Fresh 2-D 5-point Laplacian (pyamg caches spectral radii on the
    matrix object, so every build gets a new one)."""
    t = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])
    return (sp.kron(t, sp.identity(n)) + sp.kron(sp.identity(n), t)).tocsr()


def _same_state(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]


def _under(seed, build):
    """``build()`` with the global RNG at ``seed``; checks that the build
    leaves that state as it found it."""
    np.random.seed(seed)
    before = np.random.get_state()
    out = build()
    assert _same_state(np.random.get_state(), before), "global RNG state changed"
    return out


def _same_csr(a, b):
    a, b = sp.csr_matrix(a), sp.csr_matrix(b)
    return (np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)
            and np.array_equal(a.data, b.data))


def test_seeded_sa_solver_levels_and_solve_are_bit_identical():
    b = np.linspace(1.0, 2.0, 40 * 40)
    runs = [_under(s, lambda: seeded_sa_solver(_poisson(40), max_coarse=50)) for s in (1, 2)]
    assert len(runs[0].levels) > 2                     # smoothed levels exist
    assert len(runs[0].levels) == len(runs[1].levels)
    for L1, L2 in zip(runs[0].levels[:-1], runs[1].levels[:-1]):
        assert _same_csr(L1.A, L2.A) and _same_csr(L1.P, L2.P) and _same_csr(L1.R, L2.R)
    x1, x2 = (ml.solve(b, tol=1e-10, maxiter=50) for ml in runs)
    assert np.array_equal(x1, x2)


def test_seeded_sa_solver_restores_the_rng_when_the_build_raises():
    np.random.seed(5)
    before = np.random.get_state()
    with pytest.raises(Exception):
        seeded_sa_solver(sp.csr_matrix(np.ones((3, 4))))   # not square
    assert _same_state(np.random.get_state(), before)


def test_tri_sn_mg_cmfd_solver_is_bit_identical():
    """TriSNTransportSolver._make_cmfd_solver(cmfd_solver='mg'), also the
    Cartesian 2D/1D planes' CMFD solver."""
    from garnet.tri_sn import TriSNTransportSolver

    owner = types.SimpleNamespace(cmfd_solver="mg", xp=np)
    b = np.linspace(1.0, 2.0, 30 * 30)
    x = [_under(s, lambda: TriSNTransportSolver._make_cmfd_solver(owner, _poisson(30)))(b)
         for s in (3, 4)]
    assert np.array_equal(x[0], x[1])


def test_stacked_cmfd_amg_hierarchy_is_bit_identical():
    """garnet._cmfd_2d1d.StackedCMFD._amg_hierarchy (2D/1D, cmfd_precond='amg')
    on a 12x12x4 Cartesian core: 576 stacked cells, above max_coarse 500."""
    from garnet.cart_2d1d import CartSN2D1DSolver

    m = Material(diffusion=1 / (3 * np.array([0.22, 1.0])), sigma_a=[0.008, 0.12],
                 nu_sigma_f=[0.009, 0.29], sigma_s=[[0.19, 0.022], [0.0, 0.88]],
                 total=[0.22, 1.0], chi=[1.0, 0.0])
    s = CartSN2D1DSolver(Grid((12, 12, 4), (60.0, 60.0, 40.0)), [m], n_polar=2, n_azi=8,
                         cmfd_precond="amg")
    cm = s._device_cmfd()

    def build():
        cm._amg[0] = None
        return cm._amg_hierarchy(0)

    (lv1, c1), (lv2, c2) = (_under(seed, build) for seed in (6, 7))
    assert len(lv1) == len(lv2) >= 1
    for a, b in zip(lv1, lv2):
        assert _same_csr(a[0], b[0]) and np.array_equal(a[1], b[1])
        assert _same_csr(a[2], b[2]) and _same_csr(a[3], b[3])
    assert np.array_equal(c1, c2)
