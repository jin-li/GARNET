"""Review follow-ups of 2026-12-16 (wave 3 follow-up A): model API.

Each test fails without its fix; the deliberate break and its failure are in
each docstring (breaks run on 2026-12-16 in one scratch process that applied
the break by monkeypatching and ran the test function, expecting a failure).

* ReactorResult.homogenize(transport_correction=) forwards to the analysis.
* SPH-corrected models (sph()'s out.model): an SPH-DF model carries its
  boundary factors into every diffusion solve, so ``out.model.steady()``
  reproduces k alone (48.29 pcm off before, measured 2026-12-16 on the 2-ring
  hex lattice below); a non-diffusion solve of an SPH-corrected model raises.
* Quasi-static results carry the per-step record of the full transients
  (time_scheme, time_orders, step_iterations, step_widths) for every method.
* Explicit and graded step schedules end on t_end exactly.
* TransientSNSolver._cmfd_step takes a None group factor as "no CMFD".

CPU only, small problems.
"""

import numpy as np
import pytest

import garnet._model_analysis as analysis
from garnet import PWR_TWO_GROUP, HexLattice, Kinetics, Material, Model, TimeControl
from garnet.options import QuasiStatic
from garnet.thermal import ThermalMaterial
from garnet.timescheme import make_time_scheme
from garnet.time_march import fixed_schedule
from garnet.transient import TransientSNSolver

TOL = dict(tol_k=1e-10, tol_source=1e-9)
FUEL = PWR_TWO_GROUP.replace(kappa_fission=[0.0025, 0.052], name="fuel")
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
KIN = Kinetics(velocities=[1.5e7, 2.5e5], beta=[0.0065], decay=[0.08])


def _pcm(k1, k2):
    return abs(1.0 / k1 - 1.0 / k2) * 1e5


def _lattice(refine):
    return HexLattice(pitch=10.0, refine=refine).set_disk(1, FUEL).set_ring(2, REFL)


@pytest.fixture(scope="module")
def hexes():
    """Wave 3 B's case: a refine-4 reference and a refine-2 coarse build of a
    2-ring lattice with a vacuum edge; the default sph() there is SPH-DF."""
    fine = _lattice(4).build()
    reference = fine.steady(device="cpu", **TOL)
    out = _lattice(2).build().sph(reference, fine.material_map, device="cpu")
    out.model.set_kinetics(KIN)
    return dict(fine=fine, reference=reference, out=out,
                k=out.model.steady(device="cpu", **TOL).k_eff)


def _slab(n=20):
    """1-D slab, fuel 0-30 cm in a 50 cm reflector, reflective at x = 0 and
    vacuum at x = 50 cm: materials [refl, fuel]."""
    return (Model(size=(50.0,), cells=(n,)).fill(REFL).add_box(FUEL, x=(0.0, 30.0))
            .set_boundary(x=("reflective", "vacuum")).set_kinetics(KIN))


HOT = FUEL.replace(sigma_a=[0.01207, 0.1205], name="fuel")       # ~ +0.3 $ at t > 0


def _hot_after_zero(t):
    return {"fuel": HOT} if t > 0 else {}


# ------------------------------------------------------------- homogenize
def _with_p1(material, ratio):
    s0 = np.array(material.sigma_s, float)
    s0[np.diag_indices(2)] = [0.20, 0.50]
    total = material.sigma_a + s0.sum(axis=1)
    return material.replace(sigma_s=s0, total=total,
                            sigma_s_moments=np.stack([s0, ratio * s0]),
                            name=f"{material.name}-p1")


def test_result_homogenize_forwards_transport_correction():
    """The public method gives the analysis function's constants, with and
    without the correction. Break checked on 2026-12-16: the method calling
    homogenize(self, regions) without the correction (the 2026-12-15
    signature, by monkeypatching ReactorResult.homogenize to drop it) keeps
    the moments: the "moments None" assertion fails."""
    fuel, refl = _with_p1(FUEL, 0.3), _with_p1(REFL, 0.5)
    fine = (Model(size=(50.0,), cells=(40,)).fill(refl).add_box(fuel, x=(0.0, 30.0))
            .set_boundary(x=("reflective", "vacuum")))
    result = fine.steady(device="cpu", **TOL)
    for correction in ("outscatter", "diagonal"):
        got = result.homogenize(fine.material_map, transport_correction=correction)
        want = analysis.homogenize(result, fine.material_map, correction)
        for a, b in zip(got.materials, want.materials):
            assert a.sigma_s_moments is None
            np.testing.assert_array_equal(a.sigma_t, b.sigma_t)
            np.testing.assert_array_equal(a.diffusion, b.diffusion)
    kept = result.homogenize(fine.material_map)
    assert all(m.sigma_s_moments is not None for m in kept.materials)
    with pytest.raises(ValueError, match="transport_correction must be"):
        result.homogenize(fine.material_map, transport_correction="p1")


# ------------------------------------------------------ SPH-corrected models
def test_sphdf_model_reproduces_k_alone(hexes):
    """out.model.steady() == out.model.steady(solver_kwargs=out.solver_kwargs)
    bit for bit and within 0.1 pcm of the reference (2.0e-5 pcm, 2026-12-16);
    the solve without the factors is 48.29 pcm off; the result records the
    factors it used. Break checked on 2026-12-16: _CoupledModel._sph_options
    monkeypatched to return solver_kwargs unchanged (the factors dropped, as
    before the fix): k alone is 48.29 pcm off and the equality fails."""
    out, model = hexes["out"], hexes["out"].model
    assert out.bcf is not None and set(out.solver_kwargs) == {"bcf"}
    alone = model.steady(device="cpu", **TOL)
    given = model.steady(device="cpu", solver_kwargs=out.solver_kwargs, **TOL)
    assert alone.k_eff == given.k_eff
    np.testing.assert_array_equal(alone.flux, given.flux)
    assert _pcm(alone.k_eff, hexes["reference"].k_eff) < 0.1
    assert alone.solver_kwargs["bcf"] is not None
    # the caller's own bcf wins: None means no factors
    bare = model.steady(device="cpu", solver_kwargs={"bcf": None}, **TOL)
    assert _pcm(bare.k_eff, hexes["reference"].k_eff) > 40.0
    # with_materials keeps the factors (a partial replacement)
    assert model.with_materials({}).steady(device="cpu", **TOL).k_eff == alone.k_eff


def test_sph_corrected_models_refuse_other_methods(hexes):
    """SPH-DF (hex) and plain SPH (Cartesian slab) corrected models refuse a
    non-diffusion steady, transient and stepper; sph() of a corrected model and
    noise() of an SPH-DF one raise. Break checked on 2026-12-16:
    _CoupledModel._sph_method monkeypatched to a no-op: steady("sp3") of the
    SPH-DF model no longer raises the refusal but a TypeError (the merged bcf
    reaches the SP3 solver, which has no such option), and the test fails;
    the plain-SPH slab's sp3 solves would run."""
    model = hexes["out"].model
    calls = [lambda: model.steady("sp3", device="cpu"),
             lambda: model.transient(0.02, 0.01, method="sp3", device="cpu"),
             lambda: model.stepper(0.02, 0.01, method="sdp1", device="cpu"),
             lambda: model.with_materials({}).steady("sp3", device="cpu")]
    for call in calls:
        with pytest.raises(ValueError, match="SPH-corrected"):
            call()
    with pytest.raises(ValueError, match="already SPH-corrected"):
        model.sph(hexes["reference"], hexes["fine"].material_map, device="cpu")
    with pytest.raises(NotImplementedError, match="boundary factors"):
        model.noise(1.0, {})
    fine = _slab(200)
    plain = _slab(10).sph(fine.steady(device="cpu", **TOL), fine.material_map,
                          device="cpu", tol=1e-9)
    assert not plain.solver_kwargs and plain.model._sph_bcf is None
    with pytest.raises(ValueError, match="SPH-corrected"):
        plain.model.steady("sp3", device="cpu")
    with pytest.raises(ValueError, match="SPH-corrected"):
        plain.model.transient(0.02, 0.01, method="sp3", device="cpu")
    plain.model.steady(device="cpu", **TOL)                          # diffusion runs


def test_sphdf_factors_reach_every_transient(hexes):
    """Null transients of the SPH-DF model -- full, with a two-array at(t),
    stepper, quasi-static -- start at the corrected k (k0 equal to the steady
    k bit for bit) and stay at P = 1 (measured 0.0, 0.0, 0.0, 4.6e-14;
    2026-12-16). Before the fix k0 was 48.29 pcm off. Break checked on
    2026-12-16: _CoupledModel._with_sph_bcf monkeypatched to the identity
    (problem_at without the factors; the t = 0 eigen solve still has them
    through the eigen solver class) makes the steps solve another operator:
    the full transient drifts, max|P - 1| = 6.8e-2 at 50 ms."""
    model, k = hexes["out"].model, hexes["k"]
    full = model.transient(0.05, 0.01, device="cpu", steady_kwargs=TOL)
    two = model.transient(0.05, 0.01, device="cpu", steady_kwargs=TOL,
                          at=lambda t: (model.materials, model.material_map))
    for result in (full, two):
        assert result.k0 == k
        assert np.max(np.abs(result.power - 1.0)) < 1e-9
    stepper = model.stepper(0.03, 0.01, device="cpu", steady_kwargs=TOL)
    for _ in range(3):
        stepper.advance(0.01)
    stepped = stepper.result()
    assert stepped.k0 == k and np.max(np.abs(np.asarray(stepped.power) - 1.0)) < 1e-9
    qs = model.transient(0.04, 0.01, device="cpu",
                         time=TimeControl(quasistatic=QuasiStatic(shape_dt=0.02)))
    assert _pcm(qs.k0, k) < 1e-4 and np.max(np.abs(qs.power - 1.0)) < 1e-9


def test_sphdf_factors_reach_coupled_solves(hexes):
    """Without feedback the coupled steady state of the SPH-DF model has the
    corrected k, and its coupled transient and coupled quasi-static
    transient stay at P = 1. Break checked on 2026-12-16:
    TriReactor._coupling_geometry monkeypatched to drop the solver_cls
    carrying the factors: the coupled steady k is 48.3 pcm off (assertion
    fails)."""
    model = hexes["out"].model.with_materials({})
    names = [m.name for m in model.materials]
    model.configure_thermal(
        {names[1]: ThermalMaterial(0.05, sink_coeff=0.01, sink_temperature=700.0,
                                   heat_capacity=3.5, name="fuel"),
         names[2]: ThermalMaterial(0.3, heat_capacity=3.0, name="refl")},
        total_power=1000.0, eigen_kwargs=TOL)
    steady = model.coupled_steady(device="cpu")
    assert _pcm(steady.k_eff, hexes["k"]) < 1e-3
    coupled = model.coupled_transient(0.02, 0.01, device="cpu")
    assert np.max(np.abs(np.asarray(coupled.power) - 1.0)) < 1e-7
    qs = model.coupled_transient(0.04, 0.01, device="cpu",
                                 time=TimeControl(quasistatic=QuasiStatic(shape_dt=0.02)))
    assert np.max(np.abs(np.asarray(qs.power) - 1.0)) < 1e-7


# ------------------------------------------------------- quasi-static record
@pytest.mark.parametrize("method,shape,scheme", [
    ("diffusion", "iqs", "bdf2"), ("diffusion", "iqs", None),
    ("diffusion", "adiabatic", None), ("sp3", "iqs", None)])
def test_quasistatic_results_carry_the_step_record(method, shape, scheme):
    """One entry per accepted fine step in time_orders, step_iterations and
    step_widths, and the amplitude march's scheme, for every method (review
    1.10). BDF2: order 1 after each IQS interval start, then 2; an IQS step
    takes at least two amplitude solves (march and re-march). Measured
    2026-12-16 (shape_dt 4 dt): bdf2 orders [1, 2, 2, 2, 1, ...], IQS
    step_iterations [4, 4, 4, 4, 2, ...], adiabatic all 1. Break checked on
    2026-12-16: the record arguments dropped from the QuasiStaticResult
    constructor: every case fails on the empty lists."""
    time = dict(quasistatic=QuasiStatic(shape_dt=0.02, method=shape))
    if scheme is not None:
        time["scheme"] = scheme
    r = _slab().transient(0.1, 0.005, device="cpu", method=method,
                          time=TimeControl(**time), materials_at=_hot_after_zero)
    raw, n = r.raw, r.times.size - 1
    assert raw.time_scheme == make_time_scheme(scheme or "backward-euler").name
    for name in ("time_orders", "step_iterations", "step_widths"):
        assert len(getattr(raw, name)) == n
    np.testing.assert_allclose(raw.step_widths, 0.005, rtol=0, atol=0)
    orders = np.asarray(raw.time_orders)
    if scheme == "bdf2":
        assert orders[0] == 1 and orders.max() == 2
        assert np.all(orders[::4] == 1)                   # each interval restarts
    else:
        assert np.all(orders == 1)
    its = np.asarray(raw.step_iterations)
    assert np.all(its >= (2 if shape == "iqs" else 1))
    if shape == "adiabatic":
        assert np.all(its == 1)


def test_quasistatic_record_survives_rejected_intervals():
    """IQS intervals rejected by a tight predictor tolerance (9 rejections,
    2026-12-16) are rolled back with the record: still one entry per accepted
    step, each IQS step solved at least twice (march and re-march). Breaks
    checked on 2026-12-16: the accepted interval's record not rewritten (the
    `step_orders[start - 1:] = ...` and `step_solves[...]` assignments
    removed): step_iterations all 1 and the minimum assertion fails. The
    rewind's truncation of the record alone is not caught (measured: removing
    it leaves 20 entries for 20 steps, because the accepted interval rewrites
    everything from its first step); it is kept, as for the other histories."""
    r = _slab().transient(0.1, 0.005, device="cpu", materials_at=_hot_after_zero,
                          iqs_predictor_tol=1e-7,
                          time=TimeControl(quasistatic=QuasiStatic(shape_dt=0.02),
                                           scheme="bdf2"))
    raw, n = r.raw, r.times.size - 1
    assert raw.counters["iqs_interval_rejections"] > 0
    for name in ("time_orders", "step_iterations", "step_widths"):
        assert len(getattr(raw, name)) == n
    assert set(raw.time_orders) <= {1, 2}
    assert min(raw.step_iterations) >= 2


# ---------------------------------------------------------- schedule ends
def test_explicit_and_graded_schedules_end_on_t_end():
    """[0.1] * 3 used to end at 0.30000000000000004 for every method; now on
    0.3 exactly, the powers bit-identical to the scalar-dt march of the same
    widths; the graded BDF3 schedule's last target is t_end. Break checked on
    2026-12-16: the snap in garnet.transient._step_schedule removed: the
    diffusion times[-1] is 0.30000000000000004 and the first assertion
    fails."""
    slab = _slab()
    listed = slab.transient(0.3, [0.1] * 3, device="cpu")
    assert listed.times[-1] == 0.3
    scalar = slab.transient(0.3, 0.1, device="cpu")
    np.testing.assert_array_equal(listed.power, scalar.power)
    assert slab.transient(0.3, [0.1] * 3, device="cpu", method="sp3").times[-1] == 0.3
    widths, _, targets = fixed_schedule(0.3, 0.01, scheme=make_time_scheme("bdf3"),
                                        startup="graded", with_targets=True)
    assert targets[-1] == 0.3 and widths.size > 30
    _, _, targets = fixed_schedule(1.0, [0.1] * 10, with_targets=True)
    assert targets[-1] == 1.0 and np.cumsum([0.1] * 10)[-1] != 1.0


# ---------------------------------------------------------------- S_N CMFD
class _NoFactorEngine:
    """An engine with no coarse operator of this iterate."""

    def t_cmfd_factor(self, g, src, psi_old, state):
        return None


def test_cmfd_step_falls_back_on_a_none_factor():
    """A None group factor means no CMFD for this iterate: _cmfd_step returns
    None (the step goes on with Anderson) and records an "undefined" event.
    Break checked on 2026-12-16: the None check removed: the coarse fixed
    point calls the None factor (TypeError)."""
    solver = TransientSNSolver.__new__(TransientSNSolver)
    solver.xp, solver._cmfd_events = np, []
    phi = [np.ones(4), np.ones(4)]
    ctx = dict(G=2, w_fis=[1.0, 0.0], dsrc=[np.zeros(4)] * 2,
               scatter=[[None, 0.1 * np.ones(4)], [None, None]], ss=[np.zeros(4)] * 2,
               psi_old=[None, None], state=[None, None], nsf_h=[np.ones(4)] * 2,
               w_fis_h=[1.0, 0.0], dsrc_h=[np.zeros(4)] * 2, theta=[1.0, 1.0],
               phi_old_h=[np.ones(4)] * 2, scatter_h=[[None, None], [None, None]],
               k0=1.0, tol=1e-8)
    assert solver._cmfd_step(_NoFactorEngine(), np.ones(4), phi, ctx) is None
    assert solver._cmfd_events == [("undefined", 0)]
