"""``transient(method=...)``: SP_N/SDP_N and S_N kinetics through the model (P4).

Each method must equal its low-level transient solver run by hand on the
same problem (power history bit for bit), and start from the same steady
state as ``steady(method)``: k0 equals the model's steady eigenvalue of that
method. That pins the method-name mapping; the broken mapping (the SP3
transient run for "sdp3") misses by a recorded amount. Settings a method's
solver lacks raise instead of being dropped.
"""

import os

import numpy as np
import pytest

from garnet import SN, HexLattice, Kinetics, Material, Model
from garnet.sn import SNTransportSolver
from garnet.transient import (TransientSDP1Solver, TransientSDPNSolver, TransientSNSolver,
                              TransientSPNSolver)
from garnet.tri_sn import TriSNTransportSolver

FUEL = Material(name="fuel", diffusion=[1.4, 0.4], sigma_a=[0.010, 0.080],
                nu_sigma_f=[0.007, 0.135], sigma_s=[[0.0, 0.02], [0.0, 0.0]],
                total=[0.24, 0.83])
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]], total=[0.26, 1.11])
HOT = FUEL.replace(name="fuel", sigma_a=[0.010, 0.0795])
KIN = Kinetics(velocities=[1.0e7, 3.0e5], beta=[0.0065], decay=[0.08])
STEP = dict(t_end=0.03, dt=0.01, tol_step=1e-10)
#: the S_N cases run on GARNET_TEST_DEVICE ("gpu" in a GH200 job)
DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
def _close(a, b):
    """Bit for bit on the CPU; to 1e-9 on a GPU (atomic-add round-off)."""
    a, b = np.asarray(a), np.asarray(b)
    if DEVICE == "cpu":
        np.testing.assert_array_equal(a, b)
    else:
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12 * np.abs(b).max())



def _model():
    return (Model(size=(60.0, 60.0), cells=(6, 6)).fill(REFL).add_box(FUEL, x=(0, 40), y=(0, 40))
            .set_boundary(x=("reflective", "vacuum"), y=("reflective", "vacuum"))
            .set_kinetics(KIN))


def _hot(t):
    return {"fuel": HOT} if t > 0 else {}


SPN = {"sp3": (TransientSPNSolver, dict(order=1)), "sdp1": (TransientSDP1Solver, {}),
       "sdp3": (TransientSDPNSolver, dict(order=3))}


@pytest.mark.parametrize("method", list(SPN))
def test_spn_transient_is_the_hand_built_solver(method):
    model = _model()
    result = model.transient(**STEP, method=method, materials_at=_hot, device="cpu",
                             steady_kwargs=dict(tol_k=1e-12, tol_source=1e-11))
    cls, kw = SPN[method]
    hot = model.with_materials({"fuel": HOT})

    def problem(t):
        return ((hot if t > 0 else model).materials, model._map)

    raw = cls(model.grid, problem, KIN, bc=model.boundary_conditions, device="cpu",
              **kw).solve(**STEP, steady_kwargs=dict(tol_k=1e-12, tol_source=1e-11))
    np.testing.assert_array_equal(result.power, raw.power)
    assert result.method == method and result.steady.method == method
    assert result.power[-1] > 1.0                       # less absorption: power rises
    k = model.steady(method, device="cpu", tol_k=1e-12, tol_source=1e-11).k_eff
    assert result.k0 == pytest.approx(k, abs=1e-9)      # same steady state as steady()


def test_the_method_mapping_matters():
    # Broken on purpose: the SP3 transient run where SDP3 was asked for.
    model = _model()
    sdp3 = model.transient(**STEP, method="sdp3", materials_at=_hot, device="cpu")
    sp3 = model.transient(**STEP, method="sp3", materials_at=_hot, device="cpu")
    # 0.42 pcm on this mild two-group core: small, but 4e3 x the 1e-9 the
    # equivalence tests hold k0 to.
    assert abs(1.0 / sdp3.k0 - 1.0 / sp3.k0) * 1e5 > 0.1


@pytest.fixture(scope="module")
def lattice_core():
    lat = (HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL).set_ring(2, REFL)
           .set_kinetics(KIN))
    return lat.build()


def test_tri_sn_transient_is_the_hand_built_solver(lattice_core):
    core = lattice_core
    quad = SN(n_polar=2, n_azi=4)
    result = core.transient(**STEP, method="sn", transport=quad, materials_at=_hot,
                            device=DEVICE)
    hot = core.with_materials({"fuel": HOT})

    def problem(t):
        return ((hot if t > 0 else core).materials, core.material_map)

    raw = TransientSNSolver(core.grid, problem, KIN, engine_cls=TriSNTransportSolver,
                            bc="vacuum", active=core.active, n_polar=2, n_azi=4,
                            device=DEVICE).solve(**STEP)
    _close(result.power, raw.power)
    assert result.steady.method == "sn" and result.steady.sweeps > 0
    k = core.steady("sn", device=DEVICE, transport=quad, tol_k=1e-10, tol_source=1e-9).k_eff
    assert result.k0 == pytest.approx(k, abs=1e-6)


def test_cartesian_sn_transient_is_the_hand_built_solver():
    # all-vacuum faces: reflective S_N faces iterate on the incoming face
    # fluxes and made this case 230 s on a workstation CPU
    model = _model().set_boundary("vacuum")
    result = model.transient(**STEP, method="sn", transport=SN(n_polar=2, n_azi=4),
                             materials_at=_hot, device=DEVICE)
    hot = model.with_materials({"fuel": HOT})

    def problem(t):
        return ((hot if t > 0 else model).materials, model._map)

    raw = TransientSNSolver(model.grid, problem, KIN, engine_cls=SNTransportSolver,
                            bc=model.boundary_conditions, n_polar=2, n_azi=4,
                            device=DEVICE).solve(**STEP)
    _close(result.power, raw.power)


@pytest.mark.parametrize("make,kw,error,match", [
    (lambda: _model(), dict(method="sp3", precond_degree=1), ValueError, "diffusion settings"),
    (lambda: _model(), dict(method="sdp1", event_times=[0.015]), ValueError, "sdp1"),
    (lambda: _model(), dict(method="sp3", on_step=lambda *a: None), ValueError, "on_step"),
    (lambda: _model(), dict(method="sdp1", dt=[0.01, 0.01]), ValueError, "sdp1"),
    (lambda: _model(), dict(method="sp3", transport=SN()), TypeError, "transport"),
    (lambda: _model(), dict(transport=SN()), TypeError, "transport"),
    (lambda: _model(), dict(method="sn", initial_steady=object()), NotImplementedError,
     "initial_steady"),
    (lambda: _model(), dict(method="sp3", tol_stpe=1e-6), TypeError, "tol_stpe"),
    (lambda: _model(), dict(method="sp4"), ValueError, "transient method"),
    (lambda: _model().set_boundary("zero-flux"), dict(method="sn"), ValueError, "zero-flux"),
])
def test_unsupported_transient_requests_raise(make, kw, error, match):
    kw = dict(dict(t_end=0.02, dt=0.01, device="cpu", materials_at=_hot), **kw)
    with pytest.raises(error, match=match):
        make().transient(**kw)


def test_methods_without_a_triangular_operator_raise(lattice_core):
    with pytest.raises(NotImplementedError, match="triangular SP_N transient"):
        lattice_core.transient(0.02, 0.01, method="sp3", device="cpu")
    edged = lattice_core.with_materials({}).set_boundary("reflective")
    with pytest.raises(ValueError, match="vacuum core edge"):
        edged.transient(0.02, 0.01, method="sn", device="cpu")
