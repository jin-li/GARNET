"""Reflective radial faces of a 3-D Cartesian Model through the model API,
``steady("sn-2d1d")`` and ``transient(method="sn-2d1d")``.

``Model.set_boundary(x=..., y=..., z=...)`` maps one to one onto the
Cartesian 2D/1D solver: the x and y faces become ``CartSN2D1DSolver``'s
``radial_bc`` ((x_lo, x_hi), (y_lo, y_hi)), the z faces its ``axial_bc``
(garnet._model_transport._cartesian_2d1d_radial). The planes reflect exactly
(staged sweep, garnet.cart_2d1d.CartesianPlanes), so a symmetry half or
quarter of a mirror-symmetric model is the same discrete problem as the full
model: k and the flux on the part's cells to round-off, steady and
transient. The transient's sweeps (time source per ordinate, angular flux)
are the planes' staged sweeps as well.

Models: a 60 x 40 x 40 cm box (6 x 4 x 4 cells of 10 cm) with a centred fuel
block (x 10-50, y 10-30, z 10-30) in reflector, vacuum outside; its parts
keep one half of an axis with the reflective face on the cut ("lo": the
upper half, reflective x_lo; "hi": the lower half, reflective x_hi), so the
low and the high face of each axis are both exercised. x and y differ in
size, so an x/y swap does not pass either.

Measured 2026-12-27 (CPU; results/code-review-2026-12-15/model-radial-bc/
measure.log): |dk| <= 9e-12 and flux shape <= 4e-10 relative for the four
parts (FD diffusion axial), 1.3e-13 / 8e-11 for the nodal SP3 quarter; a
vacuum x cut moves k from 0.671 to 0.517.

Negative controls (break_plugin.py and breaks.sh there: one monkeypatch per
pytest run, nothing edited; logs in breaks/), each failing the tests named:
- the model's reflective face mapped to the opposite face of its axis
  ("swapside"), or the mapping dropped (the model solved with vacuum radial
  faces, "dropmap"): 8 of 26 CPU tests each -- the four part equivalences,
  the nodal quarter, both direct-solver tests and the transient equivalence;
- the stepper's reflective sweep replaced by its vacuum loop ("tvacuum"): 7
  -- the six batched transient sweep tests and the transient equivalence;
- the fused stages each given the whole per-ordinate source ("qaslice"): 3
  -- the fused transient sweep tests with a per-ordinate source (a cell
  field has no ordinate stride; the CPU transient sweeps batched);
- the model-level refusal removed ("norefuse"): the 4 refusal tests (the
  solver's own ValueError is not the model's Unsupported).
"""

import os
import warnings

import numpy as np
import pytest

from garnet import Kinetics, Material, Model, SN2D1D, Unsupported
from garnet.backend import asnumpy
from garnet.cart_2d1d import CartesianPlanes, CartSN2D1DSolver
from garnet.sn2d1d_stepper import _cartesian_sweep, _cartesian_sweep_fused

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
TIGHT = dict(tol_k=1e-11, tol_source=1e-10)
QUAD = dict(n_polar=1, n_azi=8)

FUEL = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.08],
                nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0])
FUEL_HOT = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.0805],
                    nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.0, 0.0]],
                    chi=[1.0, 0.0])
REFL = Material(name="refl", diffusion=[1.2, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.025], [0.0, 0.0]])
KIN = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08], chi_delayed=[1.0, 0.0])

# per axis: full length, cells, fuel interval
AXES = ((60.0, 6, (10.0, 50.0)), (40.0, 4, (10.0, 30.0)), (40.0, 4, (10.0, 30.0)))


def _model(sides=(None, None, None)):
    """The full model (``sides`` all None) or a part: per axis None (whole
    axis, vacuum faces), "lo" (the upper half, reflective low face) or "hi"
    (the lower half, reflective high face)."""
    size, cells, fuel, bc = [], [], [], []
    for (length, n, (a, b)), side in zip(AXES, sides):
        if side is None:
            size.append(length), cells.append(n), fuel.append((a, b))
            bc.append(("vacuum", "vacuum"))
        elif side == "lo":
            size.append(length / 2), cells.append(n // 2), fuel.append((0.0, b - length / 2))
            bc.append(("reflective", "vacuum"))
        else:
            size.append(length / 2), cells.append(n // 2), fuel.append((a, length / 2))
            bc.append(("vacuum", "reflective"))
    m = (Model(size=tuple(size), cells=tuple(cells)).fill(REFL)
         .add_box(FUEL, x=fuel[0], y=fuel[1], z=fuel[2]))
    return m.set_boundary(x=bc[0], y=bc[1], z=bc[2]).set_kinetics(KIN)


def _own(sides):
    """The part's cells inside the full model's (nx, ny, nz) arrays."""
    out = []
    for (_length, n, _fuel), side in zip(AXES, sides):
        out.append(slice(None) if side is None else
                   slice(n // 2, None) if side == "lo" else slice(0, n // 2))
    return tuple(out)


def _shape(f):
    f = np.asarray(asnumpy(f), float)
    return f / f.sum()


_FULL = {}


def _full_steady(transport):
    key = repr(transport)
    if key not in _FULL:
        _FULL[key] = _model().steady("sn-2d1d", device=DEVICE, transport=transport, **TIGHT)
    return _FULL[key]


PARTS = [("lo", "lo", "lo"), ("hi", "lo", None), (None, "hi", "hi"), ("lo", None, None)]
PART_IDS = ["quarter-z0", "x1-y0", "y1-z1", "half-x0"]


@pytest.mark.parametrize("sides", PARTS, ids=PART_IDS)
def test_model_part_with_reflective_faces_is_the_full_model(sides):
    """steady("sn-2d1d") on a symmetry part (reflective cut faces) gives the
    full model's k and, on the part's cells, its flux shape, to round-off."""
    warnings.filterwarnings("ignore")
    transport = SN2D1D(**QUAD)
    full = _full_steady(transport)
    part = _model(sides).steady("sn-2d1d", device=DEVICE, transport=transport, **TIGHT)
    assert part.converged and full.converged
    assert part.k_eff == pytest.approx(full.k_eff, abs=1e-9)
    mine = np.asarray(full.flux)[(slice(None),) + _own(sides)]
    np.testing.assert_allclose(_shape(part.flux), _shape(mine), rtol=1e-8,
                               atol=1e-11 * _shape(mine).max())


def test_nodal_sp3_quarter_is_the_full_model():
    """The same with the nodal SP3 axial closure (a reflective lower z end:
    the mirrored-ghost transverse-leakage fit)."""
    warnings.filterwarnings("ignore")
    transport = SN2D1D(axial="sp3", axial_discretization="nodal", **QUAD)
    full = _full_steady(transport)
    sides = ("lo", "lo", "lo")
    part = _model(sides).steady("sn-2d1d", device=DEVICE, transport=transport, **TIGHT)
    assert part.k_eff == pytest.approx(full.k_eff, abs=1e-9)
    mine = np.asarray(full.flux)[(slice(None),) + _own(sides)]
    np.testing.assert_allclose(_shape(part.flux), _shape(mine), rtol=1e-8,
                               atol=1e-11 * _shape(mine).max())


def test_a_vacuum_cut_is_not_the_full_model():
    """Sensitivity: the quarter with its x cut vacuum loses the other half's
    neutrons; k moves by far more than the 1e-9 of the equivalence tests."""
    warnings.filterwarnings("ignore")
    transport = SN2D1D(**QUAD)
    full = _full_steady(transport)
    leaky = _model(("lo", "lo", "lo")).set_boundary(x="vacuum")
    k = leaky.steady("sn-2d1d", device=DEVICE, transport=transport, **TIGHT).k_eff
    assert abs(k - full.k_eff) > 1e-2


@pytest.mark.parametrize("sides", [("lo", "lo", "lo"), ("hi", "lo", None)],
                         ids=["quarter-z0", "x1-y0"])
def test_model_route_is_the_direct_solver(sides):
    """The model's call is CartSN2D1DSolver(radial_bc=..., axial_bc=...) with
    the model's faces, bit for bit on the CPU."""
    warnings.filterwarnings("ignore")
    model = _model(sides)
    result = model.steady("sn-2d1d", device=DEVICE, transport=SN2D1D(**QUAD), **TIGHT)
    faces = model.boundary_conditions
    raw = CartSN2D1DSolver(model.grid, model.materials, model._map,
                           radial_bc=(tuple(faces[0]), tuple(faces[1])),
                           axial_bc=tuple(faces[2]), device=DEVICE, **QUAD).solve(**TIGHT)
    flux = np.asarray(asnumpy(raw.flux)).reshape(np.shape(result.flux))
    if DEVICE == "cpu":
        assert result.k_eff == raw.k_eff
        np.testing.assert_array_equal(np.asarray(result.flux), flux)
    else:
        assert result.k_eff == pytest.approx(raw.k_eff, abs=1e-12)
        np.testing.assert_allclose(np.asarray(result.flux), flux, rtol=1e-10)


@pytest.mark.parametrize("bc, axis", [
    (dict(x=("reflective", "reflective")), "x"), (dict(y="reflective"), "y")],
    ids=["facing-x", "facing-y"])
def test_facing_mirrors_run_steady_and_are_refused_in_the_transient(bc, axis):
    """Fork: two facing reflective faces on one axis are the steady solver's
    radial_bc, as every other pair; upstream refuses them. The transient's
    sweeps do not carry the entering flux at the second mirror and refuse
    (Unsupported, an option combination outside the registry: cell None)."""
    model = _model().set_boundary(**bc)
    result = model.steady("sn-2d1d", device="cpu", transport=SN2D1D(**QUAD), keep_solver=True)
    assert result.converged and result.solver.planar.n_boundary > 0
    faces = {"x": ("vacuum", "vacuum"), "y": ("vacuum", "vacuum"), axis: ("reflective",) * 2}
    raw = CartSN2D1DSolver(model.grid, list(model._materials), model._map, axial_bc="vacuum",
                           radial_bc=(faces["x"], faces["y"]), device="cpu", **QUAD).solve()
    assert raw.converged and result.k_eff == pytest.approx(raw.k_eff, abs=1e-6)
    with pytest.raises(Unsupported, match=f"{axis} faces are both reflective") as err:
        model.transient(0.01, 0.005, method="sn-2d1d", device="cpu", transport=SN2D1D(**QUAD))
    assert err.value.cell is None and "at most one reflective face per axis" in str(err.value)


@pytest.mark.parametrize("bc, match", [
    (dict(x=("zero-flux", "vacuum")), "not 'zero-flux'"),
    (dict(y=("vacuum", 0.5)), "not 0.5"),
], ids=["zero-flux", "albedo"])
def test_radial_faces_the_solver_cannot_take_are_refused(bc, match):
    """Zero-flux or albedo radial faces: the model API's Unsupported (an
    option combination outside the registry: cell None), steady and transient
    alike."""
    model = _model().set_boundary(**bc)
    with pytest.raises(Unsupported, match=match) as err:
        model.steady("sn-2d1d", device="cpu", transport=SN2D1D(**QUAD))
    assert err.value.cell is None
    with pytest.raises(Unsupported, match=match):
        model.transient(0.01, 0.005, method="sn-2d1d", device="cpu",
                        transport=SN2D1D(**QUAD))


def test_radial_bc_is_the_models_setting():
    """radial_bc comes from set_boundary; solver_kwargs cannot override it."""
    with pytest.raises(ValueError, match="cannot override model settings: radial_bc"):
        _model().steady("sn-2d1d", device="cpu", transport=SN2D1D(**QUAD),
                        solver_kwargs={"radial_bc": (("reflective", "vacuum"),
                                                     ("vacuum", "vacuum"))})


# ---- the transient -----------------------------------------------------------------
def _ordinate(p, mu, eta):
    hit = np.flatnonzero((np.abs(p.mu - mu) < 1e-12) & (np.abs(p.eta - eta) < 1e-12))
    assert hit.size == 1
    return int(hit[0])


def _blocks(sides):
    """Per radial axis: the unfolded domain's blocks, (direction sign, cell
    order) each: the mirror block reverses the cells and the direction."""
    out = []
    for lo, hi in sides:
        if lo == "reflective":
            out.append([(-1, slice(None, None, -1)), (1, slice(None))])
        elif hi == "reflective":
            out.append([(1, slice(None)), (-1, slice(None, None, -1))])
        else:
            out.append([(1, slice(None))])
    return out


def _unfold(field, sides):
    """A cell field (..., nx, ny) of the part, unfolded about its
    reflective sides."""
    bx, by = _blocks(sides)
    return np.concatenate([np.concatenate([field[..., cx, :][..., cy] for _, cy in by],
                                          axis=-1) for _, cx in bx], axis=-2)


def _unfold_ang(qa, part, full, sides):
    """A per-ordinate field (M, nz, nx, ny) of the part, unfolded: full
    ordinate (mu, eta) in a mirror block takes the part's mirrored ordinate
    at the mirrored cell."""
    bx, by = _blocks(sides)
    out = np.empty((full.M,) + qa.shape[1:-2] + (full.nx, full.ny))
    for mf in range(full.M):
        rows = []
        for sx, cx in bx:
            cols = []
            for sy, cy in by:
                m = _ordinate(part, sx * full.mu[mf], sy * full.eta[mf])
                cols.append(qa[m][..., cx, :][..., cy])
            rows.append(np.concatenate(cols, axis=-1))
        out[mf] = np.concatenate(rows, axis=-2)
    return out


def _swept_to_physical(p, psi_sw):
    """(4, M/4, nz, nx ny) swept layout -> (M, nz, nx ny) physical."""
    psi_sw = np.asarray(asnumpy(psi_sw))
    out = np.full((p.M, p.nz, p.nx * p.ny), np.nan)
    for _isw, _jsw, swf, fph in p._diags:
        swf, fph = np.asarray(asnumpy(swf)), np.asarray(asnumpy(fph))
        for qd in range(4):
            for d, m in enumerate(p._qsel[qd]):
                out[m][:, fph[qd]] = psi_sw[qd, d][:, swf]
    assert not np.isnan(out).any()
    return out


def _physical_to_swept(p, qa):
    """(M, nz, nx ny) physical -> (4, M/4, nz, nx ny) swept layout."""
    out = np.full((4, p.M // 4, p.nz, p.nx * p.ny), np.nan)
    for _isw, _jsw, swf, fph in p._diags:
        swf, fph = np.asarray(asnumpy(swf)), np.asarray(asnumpy(fph))
        for qd in range(4):
            for d, m in enumerate(p._qsel[qd]):
                out[qd, d][:, swf] = qa[m][:, fph[qd]]
    assert not np.isnan(out).any()
    return out


def _tplanes(st, sides, device="cpu"):
    z = 0 * st
    return CartesianPlanes((st.shape[2], st.shape[3], st.shape[1]), 1.1, 0.7, st, z, z, z,
                           [[None, None], [None, None]], n_polar=2, n_azi=8,
                           radial_bc=sides, device=device)


def _tsweep(p, engine, q, qa, kind):
    """The stepper's sweep with ``engine``; psi in the physical layout."""
    xp = p.xp
    p.WAVEFRONT_ENGINE = engine
    n2 = p.nx * p.ny
    if engine == "fused":
        qa_in = qa[0].reshape(p.nz, n2) if kind == "cell" else qa.reshape(p.M, p.nz, n2)
        phi, psi = _cartesian_sweep_fused(p, 1, xp.asarray(q), xp.asarray(qa_in), True)
        return np.asarray(asnumpy(phi)), np.asarray(asnumpy(psi))
    swept = _physical_to_swept(p, qa.reshape(p.M, p.nz, n2))
    if kind == "cell":                  # the engine's t_cell_to_psi layout (4, 1, ...)
        swept = swept[:, :1]
    phi, psi = _cartesian_sweep(p, 1, xp.asarray(q), xp.asarray(swept), True)
    return np.asarray(asnumpy(phi)), _swept_to_physical(p, psi)


TSIDES = [(("reflective", "vacuum"), ("reflective", "vacuum")),
          (("vacuum", "reflective"), ("reflective", "vacuum")),
          (("vacuum", "vacuum"), ("vacuum", "reflective"))]


@pytest.mark.parametrize("kind", ["full", "cell"])
@pytest.mark.parametrize("engine", ["batched", "fused"])
@pytest.mark.parametrize("sides", TSIDES, ids=["x0y0", "x1y0", "y1"])
def test_reflective_transient_sweep_equals_the_mirrored_full_sweep(sides, engine, kind):
    """The 2D/1D transient's sweep (an isotropic source plus a per-ordinate
    source: theta psi_old, or one cell field at an event's re-seed; the
    angular flux out) with reflective sides equals the vacuum sweep of the
    unfolded domain on the part's cells, scalar and angular flux. "fused"
    on NumPy is the kernel's transcription (one launch per stage)."""
    rng = np.random.default_rng(11)
    nx, ny, nz = 3, 4, 2
    st = rng.uniform(0.05, 2.0, (2, nz, nx, ny))
    part = _tplanes(st, sides)
    full = _tplanes(_unfold(st, sides), "vacuum")
    q = rng.uniform(0.0, 3.0, (nz, nx, ny))
    if kind == "cell":
        qa = np.broadcast_to(rng.uniform(0.0, 1.0, (nz, nx, ny)), (part.M, nz, nx, ny))
    else:
        qa = rng.uniform(0.0, 1.0, (part.M, nz, nx, ny))
    qa_full = _unfold_ang(qa, part, full, sides)
    phi_p, psi_p = _tsweep(part, engine, q.reshape(-1), qa, kind)
    phi_f, psi_f = _tsweep(full, engine, _unfold(q, sides).reshape(-1), qa_full, kind)
    sx, sy = [slice(n, None) if lo == "reflective" else slice(0, n)
              for (lo, _hi), n in zip(sides, (nx, ny))]
    own = phi_f.reshape(nz, full.nx, full.ny)[:, sx, sy]
    np.testing.assert_allclose(phi_p.reshape(nz, nx, ny), own, rtol=1e-12, atol=0)
    psi_f = psi_f.reshape(full.M, nz, full.nx, full.ny)
    for m in range(part.M):
        mf = _ordinate(full, part.mu[m], part.eta[m])
        np.testing.assert_allclose(psi_p[m].reshape(nz, nx, ny), psi_f[mf][:, sx, sy],
                                   rtol=1e-12, atol=0)


def _hot(t):
    return {"fuel": FUEL_HOT} if t > 0.005 else {}


def test_transient_on_a_quarter_is_the_full_transient():
    """transient(method="sn-2d1d") on the quarter (reflective x_lo, y_lo,
    z_lo) marches the full model's transient: a thermal-absorption step at
    5 ms, backward Euler, four 5 ms steps. The same k0, power trace and,
    on the quarter's cells, final flux shape. Measured 2026-12-27: |dk0|
    9e-12, power 1.2e-9 relative; the difference is the iterations' (it does
    not shrink with tol_step 1e-9 ... 1e-13 and moves between 1.5e-10 and
    4e-9 with the steady tol_source 1e-8 ... 1e-10, whose floor is ~1e-10
    here; the full model's own power moves by ~1e-8 over that range:
    results/code-review-2026-12-15/model-radial-bc/transient_tol.log)."""
    warnings.filterwarnings("ignore")
    sides = ("lo", "lo", "lo")
    kw = dict(method="sn-2d1d", device=DEVICE, transport=SN2D1D(**QUAD), materials_at=_hot,
              event_times=[0.005], tol_step=1e-11, steady_kwargs=TIGHT)
    full = _model().transient(0.02, 0.005, **kw)
    part = _model(sides).transient(0.02, 0.005, **kw)
    assert part.k0 == pytest.approx(full.k0, abs=1e-9)
    p_full, p_part = np.asarray(full.power), np.asarray(part.power)
    assert p_full[-1] < 1.0 - 1e-4                     # the step does move the power
    np.testing.assert_allclose(p_part, p_full, rtol=1e-8, atol=0)
    mine = np.asarray(full.flux)[(slice(None),) + _own(sides)]
    np.testing.assert_allclose(_shape(part.flux), _shape(mine), rtol=1e-8,
                               atol=1e-11 * _shape(mine).max())


def test_gpu_fused_reflective_transient_sweep_matches_the_batched_sweep():
    """GPU: the staged fused kernel with a per-ordinate source (sliced per
    stage) equals the staged batched CuPy sweep."""
    try:
        import cupy as cp
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("CuPy or a CUDA device is unavailable")
    rng = np.random.default_rng(7)
    nx, ny, nz = 17, 40, 3
    st = rng.uniform(0.05, 2.0, (2, nz, nx, ny))
    q = rng.uniform(0.0, 3.0, nx * ny * nz)
    sides = TSIDES[0]
    fused = _tplanes(st, sides, device="gpu")
    batched = _tplanes(st, sides, device="gpu")
    qa = rng.uniform(0.0, 1.0, (fused.M, nz, nx, ny))
    pf, sf = _tsweep(fused, "fused", q, qa, "full")
    pb, sb = _tsweep(batched, "batched", q, qa, "full")
    np.testing.assert_allclose(pf, pb, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(sf, sb, rtol=1e-12, atol=1e-14)
