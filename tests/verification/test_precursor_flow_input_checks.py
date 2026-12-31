"""Input checks of the precursor drift fields (added 2026-12-27; code-review
loose ends, results/code-review-2026-12-15/loose-ends/drift/).

* ``coupled_flow(location="cell")`` takes each velocity input in exactly the
  grid's cell shape (what ``CellFieldMap.scatter`` gives) or as the flat
  C-ordered cell vector, as the face path takes exactly the flat face vector.
  Until now it reshaped any array of the grid's size, so a transposed field
  (ny, nx, nz) ran as a scrambled velocity.
* Symmetry planes. A domain face of a PrecursorFlow is an inlet or outlet
  whatever the neutron boundary condition (the reflective slabs of
  test_precursor_drift.py, solver classes called with bc=, rely on it). A
  Cartesian Model's reflective x/y faces are symmetry planes for every
  method (Model._drift_symmetry_faces, precursor_drift.symmetry_checked),
  and so are the Cartesian 2D/1D solver's reflective radial sides (its
  ``drift_symmetry_faces``, checked by DriftCoupling): a flow through one is
  refused. Reflective z faces stay open. ``PrecursorFlow(symmetry=...)``
  declares mirror faces: a cell velocity is mirrored there (zero normal
  flow, the full model's face mean), a face input must carry none. A
  symmetry part with flow parallel to its planes, or with the mirrored
  field, marches the full model's transient (2D/1D; diffusion for the
  mirrored field).

Models (2D/1D): the 60 x 40 x 40 cm box of test_model_cart2d1d_radial_bc.py
(6 x 4 x 4 cells, vacuum outside) with a fuel slab y 10-30 through the box
along x and z (the 2D/1D drift keeps precursors in fissile cells).

Broken on purpose (loose-ends/drift/breaks.log), each failing the tests named
there: the cell shape check removed (old reshape), the model's symmetry faces
dropped, the 2D/1D solver's dropped or ignored by DriftCoupling, the cell
velocity's mirror on a symmetry face removed, the face-input symmetry check
removed.
"""

import os
import warnings

import numpy as np
import pytest

from garnet import Kinetics, Material, Model, SN2D1D, Unsupported
from garnet.grid import Grid
from garnet.precursor_drift import (DriftCoupling, ExternalLoop, PrecursorFlow,
                                    coupled_flow)
from garnet.sn2d1d_stepper import TransientSN2D1DSolver

DEVICE = os.environ.get("GARNET_TEST_DEVICE", "cpu")
# cell-centred fields are not divergence-free: the loop's imbalance warning
pytestmark = pytest.mark.filterwarnings("ignore:precursor flow")


# ------------------------------------------------------------- cell input shapes
GRID = Grid((4, 3, 2), (4.0, 3.0, 2.0))


def _cell_velocity(grid, seed=3):
    return np.random.default_rng(seed).normal(size=(3,) + tuple(grid.shape))


def _faces_equal(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a.face_flows, b.face_flows))


def test_cell_inputs_in_the_grid_shape_or_flat_c_order_are_taken():
    v = _cell_velocity(GRID)
    ref = PrecursorFlow(GRID, v)
    shaped = coupled_flow(GRID)(0.0, {"velocity_x": v[0], "velocity_y": v[1],
                                      "velocity_z": v[2]})
    flat = coupled_flow(GRID)(0.0, {"velocity_x": v[0].ravel(), "velocity_y": v[1].ravel(),
                                    "velocity_z": v[2].ravel()})
    assert _faces_equal(shaped, ref) and _faces_equal(flat, ref)


@pytest.mark.parametrize("bad", ["transposed", "split", "short"])
def test_cell_inputs_of_another_shape_are_refused(bad):
    """A same-size array of another shape was reshaped silently before."""
    v = _cell_velocity(GRID)
    x = {"transposed": v[0].transpose(1, 0, 2),          # (3, 4, 2): same size
         "split": v[0].reshape(12, 2),
         "short": v[0][:, :, 0]}[bad]
    flow_at = coupled_flow(GRID, ("u", "v", None))
    with pytest.raises(ValueError, match=r"velocity input 'u' of shape .*expected the "
                                         r"grid's cell shape \(4, 3, 2\).*flat \(24,\)"):
        flow_at(0.0, {"u": x, "v": v[1]})


def test_flat_vector_is_the_c_order_of_the_grid():
    """The flat vector is read in C order (a known field: u_x = x index)."""
    ix = np.broadcast_to(np.arange(4.0)[:, None, None], GRID.shape)
    flow = coupled_flow(GRID, ("u", None, None))(0.0, {"u": np.ascontiguousarray(ix).ravel()})
    assert _faces_equal(flow, PrecursorFlow(GRID, np.stack([ix, 0 * ix, 0 * ix])))


# ------------------------------------------------------------- symmetry faces
def _odd_x(grid, u=20.0):
    """u_x = -u left of the x mid-plane, +u right of it (a mirror field)."""
    nx = grid.shape[0]
    v = np.zeros((3,) + tuple(grid.shape))
    v[0] = np.where(np.arange(nx)[:, None, None] < nx // 2, -u, u)
    return v


def test_mirrored_cell_velocity_is_the_full_fields_half():
    """symmetry=("x_lo",): the half's x_lo face carries the full field's
    mid-plane flow (zero), every face the full field's, bit for bit."""
    full_grid = Grid((6, 3, 2), (6.0, 3.0, 2.0))
    half_grid = Grid((3, 3, 2), (3.0, 3.0, 2.0))
    v = _odd_x(full_grid)
    v[1] = 5.0                                            # flow along the plane too
    full = PrecursorFlow(full_grid, v)
    half = PrecursorFlow(half_grid, v[:, 3:], symmetry="x_lo")
    assert half.symmetry == ("x_lo",)
    assert np.array_equal(half.face_flows[0], full.face_flows[0][3:])
    assert np.array_equal(half.face_flows[1], full.face_flows[1][3:])
    assert np.array_equal(half.diag, full.diag.reshape(full.shape)[3:].ravel())
    plain = PrecursorFlow(half_grid, v[:, 3:])            # the boundary cell's own value
    assert plain.face_flows[0][0].min() > 0.0                  # an inlet at x_lo
    assert np.all(half.face_flows[0][0] == 0.0) and half.q_in < plain.q_in


def test_face_input_through_a_symmetry_face_is_refused():
    g = Grid((3, 2, 1), (3.0, 2.0, 1.0))
    ux = np.zeros((4, 2, 1))
    ux[1:] = 2.0
    faces = (ux, np.zeros((3, 3, 1)), np.zeros((3, 2, 2)))
    assert PrecursorFlow(g, face_velocity=faces, symmetry="x_lo").q_in == 0.0
    noisy = (ux.copy(),) + faces[1:]
    noisy[0][0] = 2.0e-12                                 # round-off on the plane: taken
    PrecursorFlow(g, face_flow=noisy, symmetry=["x_lo"])
    crossing = (ux + 1.0,) + faces[1:]
    with pytest.raises(ValueError, match="face_flow crosses the symmetry face x_lo"):
        PrecursorFlow(g, face_flow=crossing, symmetry=("x_lo", "y_hi"))
    PrecursorFlow(g, face_flow=crossing, symmetry="y_lo")    # flow along that plane
    with pytest.raises(ValueError, match="name domain faces"):
        PrecursorFlow(g, face_flow=crossing, symmetry="x_low")


def test_coupled_flow_passes_symmetry_on():
    g = Grid((3, 2, 1), (3.0, 2.0, 1.0))
    u = np.full(g.shape, 7.0)
    cell = coupled_flow(g, ("u", None, None), symmetry="x_lo")(0.0, {"u": u})
    assert cell.symmetry == ("x_lo",) and np.all(cell.face_flows[0][0] == 0.0)
    face = np.zeros(4 * 2 + 3 * 3 + 3 * 2 * 2)
    face[:8] = 1.0                                        # x faces, x_lo included
    with pytest.raises(ValueError, match="symmetry face x_lo"):
        coupled_flow(g, "q", location="face", quantity="flux",
                     symmetry="x_lo")(0.0, {"q": face})


def test_triangular_flow_takes_no_symmetry_faces():
    from garnet.tri import TriGrid
    g = TriGrid((2, 2, 2), 1.0)
    PrecursorFlow(g, np.zeros((3,) + tuple(g.shape)))
    with pytest.raises(Unsupported):
        PrecursorFlow(g, np.zeros((3,) + tuple(g.shape)), symmetry="x_lo")


KIN1 = Kinetics(velocities=[1e7, 2e5], beta=[0.0065], decay=[0.08], chi_delayed=[1.0, 0.0])


def test_drift_coupling_refuses_flow_through_its_symmetry_faces():
    g = Grid((3, 2, 1), (3.0, 2.0, 1.0))
    v = np.zeros((3,) + tuple(g.shape))
    v[0] = 4.0
    flow = PrecursorFlow(g, v)
    with pytest.raises(ValueError, match=r"crosses the reflective x_lo face.*"
                                         r"symmetry=\('x_lo',\)"):
        DriftCoupling(flow, g, None, KIN1, np, np.float64, symmetry=("x_lo",)).flow_at(0.0)
    # along the plane, or mirrored: taken; no symmetry faces: taken (an outlet)
    DriftCoupling(flow, g, None, KIN1, np, np.float64, symmetry=("y_lo",)).flow_at(0.0)
    mirrored = PrecursorFlow(g, v, symmetry="x_lo")
    DriftCoupling(mirrored, g, None, KIN1, np, np.float64, symmetry=("x_lo",)).flow_at(0.0)
    DriftCoupling(flow, g, None, KIN1, np, np.float64).flow_at(0.0)


# ------------------------------------------------------------- 2D/1D parts
TIGHT = dict(tol_k=1e-11, tol_source=1e-10)
FUEL = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.08],
                nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.0, 0.0]], chi=[1.0, 0.0])
FUEL_HOT = Material(name="fuel", diffusion=[1.3, 0.4], sigma_a=[0.01, 0.0805],
                    nu_sigma_f=[0.006, 0.13], sigma_s=[[0.0, 0.02], [0.0, 0.0]],
                    chi=[1.0, 0.0])
REFL = Material(name="refl", diffusion=[1.2, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.025], [0.0, 0.0]])
# fuel slab through the box along x and z (the 2D/1D drift keeps precursors
# in fissile cells): every fuel cell touches a vacuum x or z face
AXES = ((60.0, 6, (0.0, 60.0)), (40.0, 4, (10.0, 30.0)), (40.0, 4, (0.0, 40.0)))
FUEL_CELLS = (slice(None), slice(1, 3), slice(None))


def _model(sides):
    """The full model (sides all None) or its part keeping the upper half of
    an axis with "lo" (reflective low face), as test_model_cart2d1d_radial_bc."""
    size, cells, fuel, bc = [], [], [], []
    for (length, n, (a, b)), side in zip(AXES, sides):
        if side is None:
            size.append(length), cells.append(n), fuel.append((a, b))
            bc.append(("vacuum", "vacuum"))
        else:
            size.append(length / 2), cells.append(n // 2), fuel.append((0.0, b - length / 2))
            bc.append(("reflective", "vacuum"))
    m = (Model(size=tuple(size), cells=tuple(cells)).fill(REFL)
         .add_box(FUEL, x=fuel[0], y=fuel[1], z=fuel[2]))
    return m.set_boundary(x=bc[0], y=bc[1], z=bc[2]).set_kinetics(KIN1)


def _own(sides):
    return tuple(slice(None) if s is None else slice(n // 2, None)
                 for (_l, n, _f), s in zip(AXES, sides))


def _fuel():
    """Full-model fluid: the fuel cells."""
    fluid = np.zeros(tuple(n for _l, n, _f in AXES), bool)
    fluid[FUEL_CELLS] = True
    return fluid


def _hot(t):
    return {"fuel": FUEL_HOT} if t > 0.005 else {}


def _transient(model, flow, method="sn-2d1d"):
    warnings.filterwarnings("ignore")
    transport = SN2D1D(n_polar=1, n_azi=8) if method == "sn-2d1d" else None
    return model.transient(0.01, 0.005, method=method, device=DEVICE, transport=transport,
                           materials_at=_hot, event_times=[0.005], tol_step=1e-11,
                           steady_kwargs=TIGHT, solver_kwargs=dict(precursor_flow=flow))


def _part_flow(sides, velocity, fluid, **kw):
    part = _model(sides)
    own = _own(sides)
    return part, PrecursorFlow(part.grid, velocity[(slice(None),) + own], fluid=fluid[own],
                               **kw)


def _equivalent(full, part):
    assert part.k0 == pytest.approx(full.k0, abs=1e-9)
    np.testing.assert_allclose(np.asarray(part.power), np.asarray(full.power), rtol=1e-8,
                               atol=0)
    assert np.asarray(full.power)[-1] < 1.0 - 1e-4


def test_quarter_with_axial_flow_is_the_full_transient():
    """Axial flow in the fuel (parallel to both radial symmetry planes),
    through a loop: the quarter (reflective x_lo, y_lo) marches the full
    model's transient."""
    full_model = _model((None, None, None))
    fluid = _fuel()
    v = np.zeros((3,) + fluid.shape)
    v[2][fluid] = 40.0
    full_flow = PrecursorFlow(full_model.grid, v, fluid=fluid,
                              loop=ExternalLoop(transit_time=2.0))
    sides = ("lo", "lo", None)
    part, part_flow = _part_flow(sides, v, fluid, loop=ExternalLoop(transit_time=2.0))
    full, quarter = _transient(full_model, full_flow), _transient(part, part_flow)
    still = _transient(full_model, PrecursorFlow(full_model.grid, 0 * v))
    assert 1e5 * (still.k0 - full.k0) > 10.0               # the drift does cost k
    _equivalent(full, quarter)


def _inward_up(grid, fluid):
    """Fuel entering through both x faces (u_x odd about the x mid-plane)
    and leaving upward: a mirror field with a loop."""
    v = -_odd_x(grid, 30.0)
    v[2] = 20.0
    return v * fluid


@pytest.mark.parametrize("method", ["sn-2d1d", "diffusion"])
def test_half_with_a_mirrored_in_plane_field_is_the_full_transient(method):
    """The half (reflective x_lo) of a mirror field with symmetry="x_lo"
    marches the full transient. Built without it the half's x_lo face is an
    outlet the full core does not have (the boundary cell's own u_x), and the
    model refuses it (and the 2D/1D solver, test below)."""
    full_model = _model((None, None, None))
    fluid = _fuel()
    v = _inward_up(full_model.grid, fluid)
    full_flow = PrecursorFlow(full_model.grid, v, fluid=fluid,
                              loop=ExternalLoop(transit_time=2.0))
    sides = ("lo", None, None)
    part, mirrored = _part_flow(sides, v, fluid, symmetry="x_lo",
                                loop=ExternalLoop(transit_time=2.0))
    full = _transient(full_model, full_flow, method)
    half = _transient(part, mirrored, method)
    _equivalent(full, half)
    _, plain = _part_flow(sides, v, fluid, loop=ExternalLoop(transit_time=2.0))
    with pytest.raises(ValueError, match="crosses the reflective x_lo face"):
        _transient(part, plain, method)


def _uniform_through(axis):
    fluid = _fuel()
    v = np.zeros((3,) + fluid.shape)
    v[axis][fluid] = 25.0
    return _part_flow(("lo", "lo", None), v, fluid)


@pytest.mark.parametrize("axis,face", [(0, "x_lo"), (1, "y_lo")])
def test_2d1d_solver_refuses_flow_through_a_reflective_radial_face(axis, face):
    """TransientSN2D1DSolver(radial_bc=...) directly, without the model:
    uniform flow in the fuel through the quarter's reflective face."""
    part, flow = _uniform_through(axis)
    mmap = np.asarray(part._map).reshape(part.grid.shape)
    solver = TransientSN2D1DSolver(
        part.grid, lambda t: (part.materials, mmap), KIN1, precursor_flow=flow,
        radial_bc=(("reflective", "vacuum"), ("reflective", "vacuum")), axial_bc="vacuum",
        n_polar=1, n_azi=8, device=DEVICE)
    with pytest.raises(ValueError, match=f"crosses the reflective {face} face, a symmetry "
                                         "plane of this solver"):
        solver.solve(t_end=0.005, dt=0.005, steady_kwargs=TIGHT)


@pytest.mark.parametrize("method", ["diffusion", "sp3", "sn-2d1d"])
@pytest.mark.parametrize("axis,face", [(0, "x_lo"), (1, "y_lo")])
def test_model_refuses_flow_through_its_reflective_faces(method, axis, face):
    """A Cartesian model's reflective x/y faces are symmetry planes for every
    method: a fixed flow or a callable's flow through one is refused."""
    part, flow = _uniform_through(axis)
    match = f"crosses the reflective {face} face, a symmetry plane of the Model"
    with pytest.raises(ValueError, match=match):
        _transient(part, flow, method)
    with pytest.raises(ValueError, match=match):
        _transient(part, lambda t: flow, method)


def test_model_stepper_refuses_a_coupled_field_through_its_reflective_face():
    """The MOOSE route: a symmetric host cell field on the half, through
    coupled_flow. At rest it runs; the field arriving through set_input is
    refused (its boundary cells' u_x), and with symmetry="x_lo" it runs."""
    full_grid = _model((None, None, None)).grid
    fluid = _fuel()
    v = _inward_up(full_grid, fluid)[:, 3:]
    part = _model(("lo", None, None))

    def stepper(**kw):
        flow_at = coupled_flow(part.grid, ("u", None, "w"), fluid=fluid[3:],
                               loop=ExternalLoop(transit_time=2.0), **kw)
        s = part.stepper(0.01, 0.005, device=DEVICE, with_inputs=True,
                         precursor_flow=flow_at, tol_step=1e-10)
        s.set_input("u", v[0])
        s.set_input("w", v[2])
        s.advance(0.005)
        return s
    warnings.filterwarnings("ignore")
    with pytest.raises(ValueError, match="crosses the reflective x_lo face"):
        stepper()
    assert stepper(symmetry="x_lo").result().power[-1] > 0.0


def test_z_faces_and_solver_level_faces_stay_open():
    """Reflective z ends carry axial flow (an inlet or outlet), and a
    CylindricalModel declares no symmetry planes."""
    from garnet import CylindricalModel
    part = _model((None, None, "lo"))                        # reflective z_lo
    assert part._drift_symmetry_faces() == ()
    v = np.zeros((3,) + tuple(part.grid.shape))
    v[2][_fuel()[:, :, 2:]] = 40.0
    flow = PrecursorFlow(part.grid, v, fluid=_fuel()[:, :, 2:],
                         loop=ExternalLoop(transit_time=2.0))
    assert flow.q_in > 0.0
    assert _transient(part, flow, "diffusion").k0 > 0.0
    assert _model(("lo", "lo", None))._drift_symmetry_faces() == ("x_lo", "y_lo")
    rz = CylindricalModel(40.0, 40.0, (4, 4)).set_boundary(r="reflective", z="reflective")
    assert rz._drift_symmetry_faces() == ()
