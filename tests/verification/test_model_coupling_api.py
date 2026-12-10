"""Model API P5 (2026-12-08): branch alignment.

* ``stepper()`` returns the checkpointable stepper of ``transient()``
  (diffusion, SP_N/SDP_N, S_N); stepping it equals ``transient()`` bit for
  bit (a stepper that drops ``time=`` misses by 2e-2), and a restore (in memory, or from bytes into a fresh stepper) gives
  the bit-identical state of never having taken the discarded step.
* ``precice_participant`` / ``moose_app`` wrap that stepper in the coupling
  adapters on the model's cells: an implicit coupling that repeats every
  window ends on the plain march; a MOOSE backup/restore repeats a solve
  exactly. Broken on purpose: an adapter that ignores the read-checkpoint
  marches past its windows.
* ``CouplingContext.warm_state`` / ``restore_warm_state`` replace the private
  fields the preCICE example used.
* ``steady(method="sn-2d1d", transport=SN2D1D(...))`` on an extruded
  TriReactor and a 3-D Model equals the hand-built 2D/1D solvers; laws they
  cannot represent raise.

The S_N and 2D/1D cases run on GARNET_TEST_DEVICE (a GH200 job sets "gpu").
On a GPU the model and the hand-built call are the same solver on the same
arrays, but atomic additions make two GPU runs differ at round-off, and the
outer iteration carries that difference up to its stopping tolerance: the
2D/1D fluxes differed by up to 4.4e-9 relative (GH200 job 688058, k
identical to 1e-9). On a GPU the comparison is therefore to the solver's
source tolerance (1e-7) instead of bit for bit; the broken variants miss by
more than 1000 pcm.
"""

import os

import numpy as np
import pytest

from garnet import (SN, SN2D1D, AdaptiveBDF, CartSN2D1DSolver, HexLattice, Kinetics,
                    Material, Model,
                    PWR_TWO_GROUP, ThermalMaterial, TimeControl, TriSN2D1DSolver)
from garnet.backend import asnumpy
from garnet.coupling_backends import CellFieldMap, fission_rate_density

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
FUEL = PWR_TWO_GROUP
HOT = FUEL.replace(sigma_a=FUEL.sigma_a * [1.0, 0.998])
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
KIN = Kinetics(velocities=[1.0e7, 3.0e5], beta=[0.0065], decay=[0.08])
STEP = dict(tol_step=1e-10)
DT = 0.01
TOL = dict(tol_k=1e-8, tol_source=1e-7)


def _same(a, b):
    a, b = np.asarray(asnumpy(a)), np.asarray(asnumpy(b))
    if DEVICE == "cpu":
        np.testing.assert_array_equal(a, b)
    else:
        np.testing.assert_allclose(a, b, rtol=TOL["tol_source"],
                                   atol=1e-12 * np.abs(b).max())


def _hot(t):
    return {FUEL.name: HOT} if t > 0 else {}


def _model():
    return (Model(size=(40.0, 40.0), cells=(8, 8)).fill(REFL)
            .add_box(FUEL, x=(0, 25), y=(0, 25)).set_boundary("vacuum").set_kinetics(KIN))


def _lattice_core():
    return (HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL).set_ring(2, REFL)
            .set_kinetics(KIN).build())


CASES = {
    "diffusion-be": (_model, dict(method="diffusion"), "cpu"),
    "diffusion-bdf2": (_model, dict(method="diffusion", time=TimeControl(scheme="bdf2")), "cpu"),
    "sp3": (_model, dict(method="sp3"), "cpu"),
    "sdp3": (_model, dict(method="sdp3"), "cpu"),
    "sn-tri": (_lattice_core, dict(method="sn", transport=SN(n_polar=2, n_azi=4)), DEVICE),
}


# ------------------------------------------------------------------ steppers
@pytest.mark.parametrize("case", list(CASES))
def test_stepping_the_stepper_is_the_transient(case):
    make, kw, device = CASES[case]
    model = make()
    whole = model.transient(3 * DT, DT, materials_at=_hot, device=device, **kw, **STEP)
    stepper = model.stepper(3 * DT, DT, materials_at=_hot, device=device, **kw, **STEP)
    assert stepper.time == 0.0
    for _ in range(3):
        stepper.advance(DT)
    result = stepper.result()
    _same(result.times, whole.times)
    _same(result.power, whole.power)
    assert whole.power[-1] > 1.01                        # the step does something


@pytest.mark.parametrize("case", ["diffusion-bdf2", "sdp3", "sn-tri"])
def test_rollback_and_restart_from_bytes_are_exact(case):
    make, kw, device = CASES[case]
    model = make()

    def fresh():
        return model.stepper(4 * DT, DT, materials_at=_hot, device=device, **kw, **STEP)

    stepper = fresh()
    stepper.advance(DT)
    stepper.advance(DT)
    snapshot, data = stepper.save_state(), stepper.state_to_bytes()
    stepper.advance(DT)
    taken = np.array(stepper.result().power)
    stepper.restore_state(snapshot)
    assert stepper.time == pytest.approx(2 * DT)
    stepper.advance(DT)
    np.testing.assert_array_equal(stepper.result().power, taken)
    restarted = fresh()
    restarted.restore_state(restarted.state_from_bytes(data))
    restarted.advance(DT)
    np.testing.assert_array_equal(restarted.result().power, taken)
    # Broken on purpose: advancing again without the restore is another state.
    stepper.advance(DT)
    assert len(stepper.result().power) == len(taken) + 1


def test_stepper_inputs_reach_the_materials():
    model = _model()

    def materials(t, inputs):
        hot = t > 0 and float(np.mean(inputs.get("temperature", [0.0]))) > 500.0
        return {FUEL.name: HOT} if hot else {}

    stepper = model.stepper(3 * DT, DT, materials_at=materials, with_inputs=True,
                            device="cpu", **STEP)
    stepper.set_input("temperature", np.full(model.grid.shape, 600.0))
    for _ in range(3):
        stepper.advance(DT)
    whole = model.transient(3 * DT, DT, materials_at=_hot, device="cpu", **STEP)
    np.testing.assert_array_equal(stepper.result().power, whole.power)
    with pytest.raises(ValueError, match="materials_at"):
        model.stepper(DT, DT, at=lambda t: None, with_inputs=True)


@pytest.mark.parametrize("kw,error,match", [
    (dict(method="sdp1"), NotImplementedError, "no stepper"),
    (dict(method="sp3", time=TimeControl(adaptive=AdaptiveBDF())), NotImplementedError,
     "adaptive steps"),
    (dict(method="sp3", time=TimeControl(scheme="bdf3", startup="graded")), ValueError,
     "stepper.restart"),
    (dict(initial_steady=object()), NotImplementedError, "own t = 0"),
    (dict(time_scheme="bdf2"), TypeError, "TimeControl"),
])
def test_stepper_refusals(kw, error, match):
    with pytest.raises(error, match=match):
        _model().stepper(DT, DT, materials_at=_hot, device="cpu", **kw)


# --------------------------------------------------------- coupling adapters
class TwoPassParticipant:
    """A serial-implicit preCICE stand-in that repeats every window once: the
    first pass ends with a read-checkpoint, the second is accepted. It
    hands out a uniform temperature and keeps what it is written."""

    def __init__(self, window, n_windows, dims, temperature=600.0):
        self.window, self.n_windows, self.dims = window, n_windows, dims
        self.temperature, self.written = temperature, []

    def get_mesh_dimensions(self, mesh):
        return self.dims

    def set_mesh_vertices(self, mesh, coords):
        self.n = len(coords)
        return np.arange(self.n)

    def requires_initial_data(self):
        return False

    def initialize(self):
        self.w, self.passes = 0, 0
        self._write, self._read, self._complete = True, False, False

    def is_coupling_ongoing(self):
        return self.w < self.n_windows

    def requires_writing_checkpoint(self):
        out, self._write = self._write, False
        return out

    def requires_reading_checkpoint(self):
        return self._read

    def is_time_window_complete(self):
        return self._complete

    def get_max_time_step_size(self):
        return self.window

    def read_data(self, mesh, name, ids, dt):
        return np.full(self.n, self.temperature)

    def write_data(self, mesh, name, ids, values):
        self.written.append(np.array(values, dtype=float))

    def advance(self, dt):
        self.passes += 1
        if self.passes == 1:
            self._read, self._complete = True, False
        else:
            self.passes, self._read, self._complete = 0, False, True
            self._write, self.w = True, self.w + 1

    def finalize(self):
        pass


def _materials(t, inputs):
    hot = t > 0 and float(np.mean(inputs.get("temperature", [0.0]))) > 500.0
    return {FUEL.name: HOT} if hot else {}


def _precice(broken=False):
    model = _model()
    stepper = model.stepper(3 * DT, DT, materials_at=_materials, with_inputs=True,
                            device="cpu", **STEP)
    fake = TwoPassParticipant(DT, 3, model.field_map().dim)
    adapter = model.precice_participant(fake, stepper, mesh="Neutronics-Mesh",
                                        reads={"Temperature": "temperature"})
    if broken:                               # the read-checkpoint ignored
        adapter.controller.restore = lambda label="window": None
    windows = adapter.run()
    return model, stepper, fake, windows


def test_precice_participant_repeats_windows_and_ends_on_the_plain_march():
    model, stepper, fake, windows = _precice()
    assert [w.iterations for w in windows] == [2, 2, 2]
    assert stepper.time == pytest.approx(3 * DT)
    whole = model.transient(3 * DT, DT, materials_at=_hot, device="cpu", **STEP)
    np.testing.assert_array_equal(stepper.result().power, whole.power)
    # what it wrote last is the fission rate density on the model's cells
    np.testing.assert_array_equal(fake.written[-1],
                                  model.field_map().gather(fission_rate_density(stepper)))
    assert isinstance(model.field_map(), CellFieldMap) and fake.n == 64


def test_broken_adapter_without_restore_marches_past_its_windows():
    _, stepper, _, _ = _precice(broken=True)
    assert stepper.time == pytest.approx(6 * DT)


def test_moose_app_backup_and_restore_repeat_a_solve():
    model = _model()
    stepper = model.stepper(2 * DT, DT, materials_at=_materials, with_inputs=True,
                            device="cpu", **STEP)
    app = model.moose_app(stepper, fields_in={"temperature": "temperature"},
                          fields_out={"power": fission_rate_density})
    app.initial_setup()
    hot = np.full(app.field_map.n, 600.0)
    backup = app.backup()
    app.sync_to_app("temperature", hot)
    app.external_solve(DT)
    first = app.sync_from_app("power")
    app.restore(backup)
    assert app.time == 0.0
    app.sync_to_app("temperature", hot)
    app.external_solve(DT)
    np.testing.assert_array_equal(app.sync_from_app("power"), first)
    with pytest.raises(TypeError, match="stepper"):
        model.moose_app(object())
    other = Model(size=(40.0, 40.0), cells=(4, 4)).fill(FUEL).set_kinetics(KIN)
    with pytest.raises(ValueError, match="grid"):
        other.moose_app(stepper)


def test_warm_state_is_public():
    from garnet.coupling import CoupledSolver
    reactor = (HexLattice(pitch=10.0, refine=1).set_disk(1, FUEL).set_ring(2, REFL).build())
    reactor.configure_thermal(
        {FUEL.name: ThermalMaterial(conductivity=0.25, sink_coeff=0.02, sink_temperature=600.0,
                                    heat_capacity=2.5),
         REFL.name: ThermalMaterial(conductivity=0.35, heat_capacity=2.0)},
        total_power=1.0e4, ambient_temperature=600.0)
    ctx = reactor.coupling_context(device="cpu")
    assert ctx.warm_state() == (None, 1.0)
    CoupledSolver(ctx).solve()
    snapshot = ctx.warm_state()
    assert snapshot[0] is not None and snapshot[1] != 1.0
    ctx.reset_state()
    assert ctx.warm_state() == (None, 1.0)
    ctx.restore_warm_state(snapshot)
    assert ctx.warm_state()[0] is snapshot[0] and ctx.warm_state()[1] == snapshot[1]
    example = os.path.join(os.path.dirname(__file__), "..", "..", "examples", "precice",
                           "neutronics.py")
    text = open(example).read()
    assert "ctx._state" not in text and "ctx.warm_state()" in text


# ---------------------------------------------------------------------- 2D/1D
QUAD = SN2D1D(n_polar=2, n_azi=4)


def _extruded(boundary="vacuum"):
    return (HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL).set_ring(2, REFL)
            .extrude(40.0, 4, boundary=boundary).build())


def _cartesian3d():
    return (Model(size=(40.0, 40.0, 40.0), cells=(8, 8, 4)).fill(REFL)
            .add_box(FUEL, x=(10, 30), y=(10, 30), z=(10, 30)).set_boundary("vacuum"))


def test_tri_2d1d_is_the_hand_built_solver():
    reactor = _extruded()
    result = reactor.steady("sn-2d1d", device=DEVICE, transport=QUAD, **TOL)
    raw = TriSN2D1DSolver(reactor.grid, reactor.materials, reactor.material_map,
                          active=reactor.active, axial_bc="vacuum", n_polar=2, n_azi=4,
                          device=DEVICE).solve(**TOL)
    assert result.method == "sn-2d1d" and result.sweeps == raw.n_sweeps > 0
    _same(result.k_eff, raw.k_eff)
    _same(result.flux, np.asarray(asnumpy(raw.flux)).reshape(result.flux.shape))
    # Broken on purpose: reflective axial faces instead of the model's vacuum.
    reflected = _extruded("reflective").steady("sn-2d1d", device=DEVICE, transport=QUAD, **TOL)
    assert abs(1 / reflected.k_eff - 1 / raw.k_eff) * 1e5 > 1000
    # the axial closure passes through
    sp3 = reactor.steady("sn-2d1d", device=DEVICE, transport=SN2D1D(n_polar=2, n_azi=4,
                                                                     axial="sp3"), **TOL)
    raw_sp3 = TriSN2D1DSolver(reactor.grid, reactor.materials, reactor.material_map,
                              active=reactor.active, axial_bc="vacuum", n_polar=2, n_azi=4,
                              axial_solver="sp3", device=DEVICE).solve(**TOL)
    _same(sp3.k_eff, raw_sp3.k_eff)
    assert sp3.k_eff != result.k_eff


def test_cartesian_2d1d_is_the_hand_built_solver():
    model = _cartesian3d()
    result = model.steady("sn-2d1d", device=DEVICE, transport=QUAD, **TOL)
    raw = CartSN2D1DSolver(model.grid, model.materials, model._map,
                           axial_bc=("vacuum", "vacuum"), n_polar=2, n_azi=4,
                           device=DEVICE).solve(**TOL)
    _same(result.k_eff, raw.k_eff)
    _same(result.flux, np.asarray(asnumpy(raw.flux)).reshape(result.flux.shape))
    reflected = _cartesian3d().set_boundary(x="vacuum", y="vacuum", z="reflective")
    k_reflected = reflected.steady("sn-2d1d", device=DEVICE, transport=QUAD, **TOL).k_eff
    assert abs(1 / k_reflected - 1 / raw.k_eff) * 1e5 > 1000


@pytest.mark.parametrize("make,kw,error,match", [
    (lambda: _cartesian3d(), dict(transport=SN(n_polar=2, n_azi=4)), TypeError, "SN2D1D"),
    (lambda: _cartesian3d(), dict(adjoint=True), NotImplementedError, "adjoint"),
    (lambda: _cartesian3d().set_boundary(x="reflective", y="vacuum", z="vacuum"), {},
     ValueError, "vacuum radial"),
    (lambda: _cartesian3d(), dict(transport=SN2D1D(scattering_order=1)), NotImplementedError,
     "isotropic"),
    (lambda: _cartesian3d(), dict(transport=SN2D1D(scheme="scb")), ValueError, "diamond"),
    (lambda: _cartesian3d(), dict(transport_region=FUEL.name), TypeError, "transport_region"),
    (lambda: _cartesian3d(), dict(solver_kwargs={"n_polar": 4}), ValueError, "SN"),
    (lambda: Model(size=(40.0, 40.0), cells=(4, 4)).fill(FUEL), {}, ValueError, "3-D"),
    (lambda: HexLattice(pitch=10.0, refine=1).set_disk(1, FUEL).build(), {}, ValueError,
     "extruded"),
])
def test_2d1d_refusals(make, kw, error, match):
    kw = dict(kw)
    transport = kw.pop("transport", QUAD)
    with pytest.raises(error, match=match):
        make().steady("sn-2d1d", device="cpu", transport=transport, **kw)


def test_sn2d1d_options_are_validated():
    with pytest.raises(ValueError, match="axial"):
        SN2D1D(axial="nodal")
    with pytest.raises(ValueError, match="n_polar"):
        SN2D1D(n_polar=0)
    assert SN2D1D(axial="sdp1", axial_discretization="nodal").solver_options() == dict(
        n_polar=3, n_azi=12, axial_solver="sdp1", axial_discretization="nodal")


@pytest.mark.parametrize("make", [_extruded, _cartesian3d], ids=["tri", "cartesian"])
def test_2d1d_stepper_is_the_transient_in_the_grid_layout(make):
    """stepper(method="sn-2d1d") is the 2D/1D transient's own stepper
    (2026-12-10; it used to be built as an SP_N stepper). Stepping equals
    transient(), and its flux, fission rate density and result are in the
    grid layout the coupling map indexes: the density has the grid's shape,
    sums to the power and is gathered by field_map(). Broken on purpose: the
    march's own stacked-plane source is not that field (triangles: another
    size, the gap rows; Cartesian: another cell order)."""
    model = make().set_kinetics(KIN)
    kw = dict(method="sn-2d1d", transport=QUAD, tol_step=1e-8)
    whole = model.transient(3 * DT, DT, materials_at=_hot, device=DEVICE, **kw)
    stepper = model.stepper(3 * DT, DT, materials_at=_hot, device=DEVICE, **kw)
    for _ in range(3):
        stepper.advance(DT)
    result = stepper.result()
    _same(result.times, whole.times)
    _same(result.power, whole.power)
    _same(result.flux, whole.raw.flux)
    assert whole.power[-1] > 1.01                        # the step does something
    shape = tuple(model.grid.shape)
    density = np.asarray(asnumpy(stepper.fission_rate_density()))
    assert density.shape == shape and stepper.flux[0].shape == shape
    assert density.sum() == pytest.approx(stepper.power, rel=1e-12)
    values = model.field_map().gather(density)
    assert values.size == model.field_map().n and values.max() > 0
    stacked = np.asarray(asnumpy(stepper._S)).reshape(-1)
    assert stacked.size != density.size or not np.array_equal(stacked, density.reshape(-1))
