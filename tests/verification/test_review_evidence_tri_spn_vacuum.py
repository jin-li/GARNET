"""Triangular SP_N/SDP_N of order >= 2 with vacuum boundaries against
independent references (review 2026-12-15, section 7: sp5, sp7, sdp2, sdp3
were tested with periodic boundaries only, against their own code path;
wave 3 group D, 2026-12-16).

A slab both grids represent: a triangular lattice wrapped in its columns
(``bc=("vacuum", "periodic", "reflective")``) is infinite and uniform along
its rows' horizontal edges, so with one homogeneous material it is a 1-D
slab of thickness nr * h * sqrt(3)/2, bounded by the down triangles' bottom
edges of row 0 and the up triangles' top edges of row nr - 1, both vacuum
(the coupled Marshak term of garnet.tri.tri_marshak_faces). One group,
sigma_t 1, c = 0.9, nu sigma_f 0.25, 2 cm (2 mean free paths: the orders
differ by hundreds of pcm).

* SP5, SP7: against the slab P_N eigenvalue of
  garnet.benchmarks.sp3_semianalytic.pn_slab_eigenvalue (in one dimension
  SP_N is P_N, equations and Marshak conditions; that module solves the
  first-order P_N system by modes, no U-form, no mesh). The triangular k
  converges at second order (error ratios 4.00) and its Richardson limit
  (nr = 32, 64) is P_N's to 0.0012 (SP5) and 0.0041 pcm (SP7).
* SDP2, SDP3 (no P_N analogue): against the Cartesian SDP_N of the same
  order on the same slab (another stencil and another Marshak face
  routine, garnet.spn._marshak_faces), both mesh-extrapolated: 0.0043 and
  0.015 pcm apart.
* the trend with order: the triangular k approaches the slab transport k
  (P_31; P_15 is 19 pcm from it) as the order grows, |error| 993, 236, 101
  pcm for SP3, SP5, SP7 and 493, 177, 23 pcm for SDP1, SDP2, SDP3
  (diffusion: 7540 pcm).

Broken on purpose (2026-12-16), each fails here: the triangular Marshak
term with the diagonal of g only (the per-moment vacuum; Cartesian intact):
1644 pcm (SP5) and 1438 pcm (SDP3) after extrapolation; the triangular
centre-to-edge coupling halved (a = sqrt(3) D / h): first-order convergence
(ratios 2.0) and 324 / 332 pcm. The diagonal-g case is kept below as a
negative control.
"""

import functools

import numpy as np
import pytest

from garnet import Grid, Material, Model, TriReactor
from garnet.benchmarks import sp3_semianalytic as sa
from garnet.tri import TriGrid, TriGroupOperator, tri_marshak_faces

SIGMA_T, SIGMA_S, NU_SIGMA_F, WIDTH = 1.0, 0.9, 0.25, 2.0
MAT = Material(name="m", diffusion=[1.0 / (3.0 * SIGMA_T)], sigma_a=[SIGMA_T - SIGMA_S],
               nu_sigma_f=[NU_SIGMA_F], sigma_s=[[SIGMA_S]], total=[SIGMA_T])
TIGHT = dict(tol_k=1e-12, tol_source=1e-11)
ROWS = (16, 32, 64)
CELLS = (32, 64, 128)


@functools.lru_cache(maxsize=None)
def _pn(order):
    # 400 scan points find the fundamental root (the default 4000 took 18 s
    # at P_31 and gives the same k to 1.1e-15; 200 miss it, which the P_15
    # check of the trend test would catch)
    return sa.pn_slab_eigenvalue(sa.SP3Medium(SIGMA_T, (SIGMA_S,), NU_SIGMA_F), WIDTH, order,
                                 n_scan=400)


def _tri_k(method, rows):
    side = WIDTH / (rows * np.sqrt(3.0) / 2.0)
    grid = TriGrid((rows, 2, 2), side, 1.0)
    reactor = TriReactor(grid, [MAT], np.zeros(grid.shape, np.int64),
                         bc=("vacuum", "periodic", "reflective"), mask_bc="vacuum")
    return reactor.steady(method, device="cpu", **TIGHT).k_eff


def _cartesian_k(method, cells):
    grid = Grid((cells, 1, 1), (WIDTH, 1.0, 1.0))
    model = Model.from_grid(grid, [MAT], np.zeros(grid.shape, int),
                            bc=(("vacuum", "vacuum"), "reflective", "reflective"))
    # Fork: the default fixed-source gate of 1e-11 sets the GMRES rtol below
    # the rounding floor of SDP3 on 128 cells (true residual 1.3e-11 against
    # 5.0e-12), which raises. Reachable gates are stated; they move k by at
    # most 1.1e-10 where the default is reached (bound here: 5e-7).
    result = model.steady(method, device="cpu", tol_fixed_source=1e-9, tol_balance=1e-8, **TIGHT)
    assert result.converged, result
    return result.k_eff


@functools.lru_cache(maxsize=None)
def _tri(method):
    return tuple(_tri_k(method, n) for n in ROWS)


@functools.lru_cache(maxsize=None)
def _cartesian(method):
    return tuple(_cartesian_k(method, n) for n in CELLS)


def _richardson(k):
    return k[2] + (k[2] - k[1]) / 3.0


@pytest.mark.parametrize("method,order", [("sp5", 5), ("sp7", 7)])
def test_tri_spn_slab_converges_to_the_pn_slab(method, order):
    """Second order (error ratios 4.00, 4.00) and the extrapolated k to
    0.0012 / 0.0041 pcm of P_N; bound 0.05 pcm."""
    k = _tri(method)
    err = [(x - _pn(order)) * 1e5 for x in k]
    assert err[0] / err[1] > 3.8 and err[1] / err[2] > 3.8, err
    assert abs((_richardson(k) - _pn(order)) * 1e5) < 0.05, err


@pytest.mark.parametrize("method", ["sdp2", "sdp3"])
def test_tri_sdpn_slab_is_the_cartesian_sdpn(method):
    """Both meshes extrapolated: 0.0043 (SDP2) and 0.015 pcm (SDP3) apart;
    bound 0.05 pcm. Each mesh converges at second order (ratios > 3.8)."""
    tri, cart = _tri(method), _cartesian(method)
    for k in (tri, cart):
        assert (k[0] - k[1]) / (k[1] - k[2]) > 3.8, k
    assert abs((_richardson(tri) - _richardson(cart)) * 1e5) < 0.05, (tri, cart)


def test_tri_k_approaches_the_transport_k_as_the_order_grows():
    """|k - k(P_31)| decreasing with the order in each family, every order
    below diffusion's 7540 pcm (measured SP 993, 236, 101; SDP 493, 177, 23
    pcm)."""
    transport = _pn(31)
    assert abs(_pn(31) - _pn(15)) * 1e5 < 25            # the reference itself
    for family in (("sp3", "sp5", "sp7"), ("sdp1", "sdp2", "sdp3")):
        errors = [abs(_richardson(_tri(m)) - transport) * 1e5 for m in family]
        assert errors[0] > errors[1] > errors[2], (family, errors)
        assert errors[0] < 0.2 * abs(_richardson(_tri("diffusion")) - transport) * 1e5


def test_the_marshak_coupling_matters_on_triangles(monkeypatch):
    """Negative control: the triangular Marshak term with the diagonal of g
    only (Cartesian untouched) misses P_5 by about 1640 pcm."""
    def diagonal_only(xp, grid, bc, D_list, g, **kw):
        return tri_marshak_faces(xp, grid, bc, D_list, np.diag(np.diag(np.asarray(g))), **kw)
    monkeypatch.setattr(TriGroupOperator, "marshak_faces", staticmethod(diagonal_only))
    k = [_tri_k("sp5", n) for n in ROWS[1:]]
    assert abs(k[1] - _pn(5)) * 1e5 > 1000
