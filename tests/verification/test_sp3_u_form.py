"""SP3 in the unified U-form is the models' "sp3", and the triangular lattice
carries the coupled Marshak vacuum (added 2026-12-15).

The order-1 member of the SP_N family (SP3UEigenSolver, TriSP3UEigenSolver,
TransientSPNSolver(order=1)) carries the coupled Marshak vacuum on Cartesian
and r-z grids and on the triangular lattice (garnet.tri.tri_marshak_faces,
the default of every triangular SP_N/SDP_N solve). The dedicated two-moment
block it replaced was removed on 2026-12-16 (Wave 4 of the 2026-12-15
review), with the tests that compared the two. Checked here:

* the face term: SP1 with it is triangular diffusion (one moment, g = 1/2,
  is the diffusion Robin term) on every kind of triangular face; an extruded
  prism column with periodic sides is the Cartesian 1-D column (the axial
  faces are the Cartesian ones); a band of the lattice periodic along one
  direction is a slab, and its k converges at second order to the
  Cartesian slab's -- with Marshak to the Marshak slab, 136 pcm from the
  per-moment one;
* the coupled term moves k: 173 pcm on a small hex core, 198 pcm on an r-z
  cylinder, against the per-moment term;
* the routes: steady("sp3") and transient(method="sp3") are the U-form on
  triangular, Cartesian and r-z models, and "sdp1" is the U-form SDP1.

Broken on purpose (2026-12-15), each failing here: the in-plane area per
volume of the face term (4/(sqrt3 h) -> 2/(sqrt3 h)); the in-plane a_i
taken as the axial one (2 D/h); the axial face term dropped.
"""

import math

import numpy as np
import pytest

from garnet import (CylindricalModel, Grid, HexLattice, Kinetics, Material, Model,
                    SP3UEigenSolver)
from garnet.tri import (TriDiffusionEigenSolver, TriGrid, TriSDP1UEigenSolver,
                        TriSP1EigenSolver, TriSP3UEigenSolver)

FUEL = Material(name="fuel", diffusion=[1.4, 0.4], sigma_a=[0.010, 0.080],
                nu_sigma_f=[0.007, 0.135], sigma_s=[[0.0, 0.02], [0.0, 0.0]],
                total=[0.24, 0.83])
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]], total=[0.26, 1.11])
HOT = FUEL.replace(name="fuel", sigma_a=[0.010, 0.0795])
KIN = Kinetics(velocities=[1.0e7, 3.0e5], beta=[0.0065], decay=[0.08])
TIGHT = dict(tol_k=1e-12, tol_source=1e-11)


def _lattices():
    """Triangular problems with every kind of vacuum face: the outer rows /
    columns without a mask, mask faces in-plane and axial, the z ends, the
    wrap of a periodic axis, one layer (both z ends on one cell)."""
    rng = np.random.default_rng(1)
    sh = (6, 6, 2, 4)
    act = np.ones(sh, bool)
    act[0, :, 0] = False
    act[5, 4:, 1] = False
    act[2, 2, :, 3] = False
    return {
        "rows-columns": ((6, 6, 2), ("vacuum", ("reflective", "vacuum"), "reflective"), None),
        "prisms": (sh, "vacuum", None),
        "mask-z-lo": (sh, (("vacuum", "reflective"), "reflective", ("vacuum", "reflective")), act),
        "periodic-rows": (sh, ("periodic", "vacuum", "vacuum"), act),
        "periodic-z": (sh, ("vacuum", "vacuum", "periodic"), act),
        "one-layer": ((5, 5, 2, 1), "vacuum", None),
    }, rng


LATTICES, _RNG = _lattices()
MAPS = {name: _RNG.integers(0, 2, size=shape) for name, (shape, _, _) in LATTICES.items()}


def _setup(name):
    shape, bc, act = LATTICES[name]
    grid = TriGrid(shape, side=3.0, height=12.0 if len(shape) == 4 else 1.0)
    kw = dict(bc=bc, device="cpu")
    if act is not None:
        kw.update(active=act, mask_bc="vacuum")
    return grid, MAPS[name], kw


@pytest.fixture(scope="module")
def core():
    return (HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL).set_ring(2, REFL)
            .set_kinetics(KIN).build())


@pytest.mark.parametrize("name", list(LATTICES))
def test_sp1_with_the_coupled_boundary_is_triangular_diffusion(name):
    grid, mm, kw = _setup(name)
    diffusion = TriDiffusionEigenSolver(grid, [FUEL, REFL], mm, **kw)
    d = diffusion.solve(**TIGHT)
    sp1 = TriSP1EigenSolver(grid, [FUEL, REFL], mm, marshak_vacuum=True, **kw)
    assert sp1.marshak_vacuum
    s = sp1.solve(**TIGHT)
    # measured <= 9e-16
    assert s.k_eff == pytest.approx(d.k_eff, rel=1e-12)
    np.testing.assert_allclose(np.asarray(s.flux), np.asarray(d.flux), rtol=1e-8, atol=1e-12)


def test_the_hex_core_sp1_is_triangular_diffusion(core):
    kw = dict(bc=core.bc, active=core.active, mask_bc=core.mask_bc, device="cpu")
    d = TriDiffusionEigenSolver(core.grid, core.materials, core.material_map, **kw).solve(**TIGHT)
    s = TriSP1EigenSolver(core.grid, core.materials, core.material_map, marshak_vacuum=True,
                          **kw).solve(**TIGHT)
    assert s.k_eff == pytest.approx(d.k_eff, rel=1e-12)          # measured 2.6e-13


def test_the_axial_faces_are_the_cartesian_column():
    """A column of prisms with periodic sides is the 1-D Cartesian column:
    the z faces of the triangular lattice are the Cartesian ones (measured
    5e-11 with Marshak, 7e-11 per moment)."""
    nz, height = 24, 30.0
    layers = (np.arange(nz) % 3 == 0).astype(int)
    tri = TriGrid((2, 2, 2, nz), 2.0, height)
    cart = Grid((1, 1, nz), (1.0, 1.0, height))
    for marshak in (None, False):
        kt = TriSP3UEigenSolver(tri, [FUEL, REFL], np.broadcast_to(layers, tri.shape).copy(),
                                bc=("periodic", "periodic", "vacuum"), device="cpu",
                                marshak_vacuum=marshak).solve(**TIGHT).k_eff
        kc = SP3UEigenSolver(cart, [FUEL, REFL], layers.reshape(1, 1, nz),
                             bc=("reflective", "reflective", "vacuum"), device="cpu",
                             marshak_vacuum=marshak).solve(**TIGHT).k_eff
        assert kt == pytest.approx(kc, rel=1e-9)


def test_a_periodic_band_converges_to_the_cartesian_slab():
    """Rows of triangles periodic along the columns are a slab of thickness
    rows * h sqrt3/2 whose faces are lattice edges: its k converges at
    second order to the Cartesian slab's, with the coupled boundary to the
    coupled slab (136 pcm from the per-moment one here). Measured errors 55.4
    and 14.1 pcm at 16 and 32 rows (ratio 3.92); 45.2 and 11.3 per moment."""
    thickness = 12.0
    # Fork: the settled-source eigen iteration asks the fixed-source residual
    # for 1e-11 by default. The 0.005 cm cells of the slab leave a floor of
    # 2.4e-9 to 2.6e-9 there, so the first outer ended "fixed-source group
    # budget exhausted" and both k stayed at 1. Reachable gates are stated;
    # the errors are upstream's (55.4 and 14.1 pcm; 45.2 and 11.3).
    gates = dict(TIGHT, tol_fixed_source=1e-8, tol_balance=1e-7)
    fine = {m: SP3UEigenSolver(Grid((2400, 1, 1), (thickness, 1.0, 1.0)), FUEL,
                               bc=("vacuum", "reflective", "reflective"), device="cpu",
                               marshak_vacuum=m).solve(**gates) for m in (True, False)}
    assert all(r.converged for r in fine.values()), fine
    slab = {m: r.k_eff for m, r in fine.items()}
    assert 1e5 * abs(slab[True] - slab[False]) > 100.0
    for marshak in (True, False):
        err = []
        for rows in (16, 32):
            h = thickness / (rows * math.sqrt(3.0) / 2.0)
            band = TriSP3UEigenSolver(TriGrid((rows, 2, 2), h, 1.0), FUEL,
                                      bc=("vacuum", "periodic", "reflective"), device="cpu",
                                      marshak_vacuum=marshak)
            assert band.marshak_vacuum == marshak
            err.append(abs(band.solve(**TIGHT).k_eff - slab[marshak]))
        assert 1e5 * err[1] < 15.0
        assert 3.7 < err[0] / err[1] < 4.3


def test_the_coupled_boundary_raises_the_hex_core_sp3(core):
    """The 2-D hex core (vacuum mask faces): the per-moment term is 173-175
    pcm below the coupled Marshak one (the default)."""
    kw = dict(bc=core.bc, active=core.active, mask_bc=core.mask_bc, device="cpu")
    args = (core.grid, core.materials, core.material_map)
    k_u = TriSP3UEigenSolver(*args, **kw).solve(**TIGHT).k_eff
    k_robin = TriSP3UEigenSolver(*args, marshak_vacuum=False, **kw).solve(**TIGHT).k_eff
    assert 150.0 < 1e5 * (k_u - k_robin) < 200.0


def _cartesian():
    grid = Grid((6, 6, 1), (18.0, 18.0, 1.0))
    mm = np.zeros(grid.shape, int)
    mm[3:, :, :] = 1
    act = np.ones(grid.shape, bool)
    act[5, 5, 0] = False
    return grid, mm, dict(bc=(("reflective", "vacuum"), ("reflective", "vacuum"), "reflective"),
                          active=act, mask_bc="vacuum", device="cpu")


def test_a_tri_reactor_sp3_is_the_u_form(core):
    steady = core.steady("sp3", device="cpu", keep_solver=True, **TIGHT)
    assert type(steady.solver) is TriSP3UEigenSolver and steady.solver.marshak_vacuum
    transient = core.transient(0.02, 0.01, method="sp3", materials_at=lambda t: (
        {"fuel": HOT} if t > 0 else {}), device="cpu", tol_step=1e-10, steady_kwargs=TIGHT)
    assert transient.k0 == pytest.approx(steady.k_eff, rel=1e-12)


def test_a_cartesian_model_sp3_is_the_u_form():
    grid, mm, kw = _cartesian()
    model = Model.from_grid(grid, [FUEL, REFL], mm, bc=kw["bc"])
    s = model.steady("sp3", device="cpu", keep_solver=True, **TIGHT)
    assert type(s.solver) is SP3UEigenSolver and s.solver.marshak_vacuum


def _rz():
    grid = Grid((8, 1, 10), (30.0, 2.0 * math.pi, 40.0), geometry="cylindrical")
    mm = np.zeros(grid.shape, int)
    mm[6:] = 1
    mm[:, :, 8:] = 1
    return grid, mm, (("reflective", "vacuum"), "reflective", "vacuum")


def test_r_z_takes_the_coupled_boundary_and_the_u_form():
    """r-z SP_N/SDP_N apply the coupled Marshak vacuum by default since
    2026-12-15 (outer radius and z ends), 197.9 pcm above the per-moment
    term; a CylindricalModel's "sp3" is the U-form."""
    grid, mm, bc = _rz()
    u = SP3UEigenSolver(grid, [FUEL, REFL], mm, bc=bc, device="cpu")
    assert u.marshak_vacuum
    k_u = u.solve(**TIGHT).k_eff
    k_robin = SP3UEigenSolver(grid, [FUEL, REFL], mm, bc=bc, device="cpu",
                              marshak_vacuum=False).solve(**TIGHT).k_eff
    assert 170.0 < 1e5 * (k_u - k_robin) < 230.0
    rz = CylindricalModel(radius=30.0, height=20.0, cells=(6, 4)).fill(FUEL)
    s = rz.steady("sp3", device="cpu", keep_solver=True)
    assert type(s.solver) is SP3UEigenSolver and s.solver.marshak_vacuum


def test_a_tri_reactor_sdp1_is_the_u_form_with_the_coupled_boundary(core):
    s = core.steady("sdp1", device="cpu", keep_solver=True, **TIGHT)
    assert type(s.solver) is TriSDP1UEigenSolver and s.solver.marshak_vacuum
    t = core.transient(0.02, 0.01, method="sdp1", materials_at=lambda t: (
        {"fuel": HOT} if t > 0 else {}), device="cpu", tol_step=1e-10, steady_kwargs=TIGHT)
    assert t.k0 == pytest.approx(s.k_eff, rel=1e-12)
