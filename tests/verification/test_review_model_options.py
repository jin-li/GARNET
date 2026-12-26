"""Review fixes of 2026-12-15 in the model API: solver options and MeshModel.

Each test fails without its fix (the break and the failure are in each
docstring; breaks run on 2026-12-16 by monkeypatching the fix away, or by
swapping an altered copy of the function in memory):

* results keep the ``solver_kwargs`` they were solved with, and
  reactivity_worth, effective_kinetics and the SPH-DF reference currents
  rebuild the operator with exactly those (review 2.2: a null perturbation
  read thousands of pcm under ``bcf``/ADF); a forward/adjoint pair solved
  with different options is refused, and noise refuses the options its
  solver cannot carry;
* MeshModel's documented ``nonorthogonal_correction`` option reaches the
  adjoint and the transient (it raised TypeError in both, review section 3);
* MeshModel(path, scale=) reads a mesh in other units, and assign(tag=)
  takes a $PhysicalNames name and every physical group of a cell (follow-ups
  of the Wave 1 Gmsh fixes);
* the drum sweeps, reactivity_worth(exact=True) and the SPH reference refuse
  unconverged solves, and drum_worth([]) says what is wrong.

CPU only, small problems (a 2-ring hex lattice at refine 2, a 10 x 10
Cartesian core, a 128-triangle jittered mesh, 4 x 4 quad Gmsh files).
"""

import numpy as np
import pytest

from garnet import (ONE_GROUP_DEMO, PWR_TWO_GROUP, HexLattice, Kinetics, Material, MeshModel,
                    Model)
from garnet import _model_analysis as analysis
from garnet.mesh import assemble_mesh, read_gmsh
from garnet.noise import NoiseSource
from garnet.tri import tri_boundary_leakage

TOL = dict(tol_k=1e-10, tol_source=1e-9)
FUEL = PWR_TWO_GROUP
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
ABS = Material(name="b4c", diffusion=[1.0, 0.3], sigma_a=[0.05, 0.5],
               nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.01], [0.0, 0.0]])
KIN = Kinetics(velocities=[2.0e7, 2.2e5], beta=[0.0065], decay=[0.08])
CORNERS = [(2, 0), (0, 2), (-2, 2), (-2, 0), (0, -2), (2, -2)]


def _lattice(drums=False):
    lat = HexLattice(pitch=10.0, refine=2).set_disk(1, FUEL).set_ring(2, REFL)
    if drums:
        for rc in CORNERS:
            lat.set_drum(rc, REFL, ABS, 3.5, 4.5, 90.0, 10.0)
    return lat


@pytest.fixture(scope="module")
def bcf_pair():
    """A 2-ring hex lattice (vacuum edge) solved forward and adjoint with a
    boundary coefficient field bcf = 0.6, as the SPH-DF workflow solves."""
    tri = _lattice().build().set_kinetics(KIN)
    options = {"bcf": np.full((tri.n_groups,) + tri.grid.shape, 0.6)}
    forward = tri.steady(device="cpu", solver_kwargs=options, keep_solver=True, **TOL)
    adjoint = tri.steady(device="cpu", adjoint=True, solver_kwargs=options, **TOL)
    return dict(model=tri, options=options, forward=forward, adjoint=adjoint)


def _adf_core():
    """A 10 x 10 Cartesian fuel/reflector core with assembly discontinuity
    factors 1.1/0.9 on every x and y face (a nonsymmetric operator)."""
    m = Model(size=(40, 40), cells=(10, 10)).fill(REFL).add_box(FUEL, x=(0, 25), y=(0, 25))
    adf = ((np.full((2, 9, 10, 1), 1.1), np.full((2, 9, 10, 1), 0.9)),
           (np.full((2, 10, 9, 1), 1.1), np.full((2, 10, 9, 1), 0.9)),
           (np.ones((2, 10, 10, 0)), np.ones((2, 10, 10, 0))))
    return m.set_kinetics(KIN), {"adf": adf, "linear_solver": "gmres"}


# ---------------------------------------------- review 2.2: solver options
def test_null_worth_and_rho_vanish_under_bcf(bcf_pair):
    """A null perturbation (the same materials) has no worth, and the
    eigenstate no reactivity, when the solves used bcf. Break checked on
    2026-12-16 (_solve_options returning {}, i.e. the operators rebuilt
    without the solve's options as before the fix): first order -1479.6 pcm,
    effective-kinetics rho -0.012825."""
    model, forward, adjoint = bcf_pair["model"], bcf_pair["forward"], bcf_pair["adjoint"]
    worth = model.reactivity_worth(model.with_materials({}), forward=forward, adjoint=adjoint,
                                   exact=True)
    assert abs(worth.first_order_pcm) < 1e-3
    assert abs(worth.exact_pcm) < 1e-3          # the exact solve with bcf too
    assert abs(forward.effective_kinetics(adjoint).rho) < 1e-8
    # an omitted adjoint is solved with the forward's options
    assert abs(model.reactivity_worth(model.with_materials({}), forward=forward)
               .first_order_pcm) < 1e-3


def test_an_omitted_adjoint_is_solved_on_the_forwards_device(bcf_pair, monkeypatch):
    """GH200 full run of 2026-12-26: with a CPU forward and the default
    device="auto", the omitted adjoint was solved on the GPU and
    first_order_reactivity raised CuPy's "Implicit conversion to a NumPy
    array is not allowed". The adjoint now follows the forward's device
    (checked here by the device the adjoint solve is asked for). Broken (the
    adjoint solved with device=device, as before): ['auto'] != ['cpu']."""
    model, forward = bcf_pair["model"], bcf_pair["forward"]
    devices = []
    real = type(model).steady

    def spy(self, *args, **kwargs):
        devices.append(kwargs.get("device"))
        return real(self, *args, **kwargs)
    monkeypatch.setattr(type(model), "steady", spy)
    worth = model.reactivity_worth(model.with_materials({}), forward=forward)
    assert devices == ["cpu"]
    assert abs(worth.first_order_pcm) < 1e-3


class _DeviceArray:
    """Stands in for a CuPy array on the CPU: ``get()`` copies to the host,
    an implicit NumPy conversion raises as CuPy's does."""

    def __init__(self, values):
        self._values = np.array(values)

    def get(self):
        return self._values.copy()

    def __array__(self, *args, **kwargs):
        raise TypeError("Implicit conversion to a NumPy array is not allowed")


def test_first_order_reactivity_takes_device_results_on_a_cpu_solver(bcf_pair):
    """A forward/adjoint pair held on another device than the NumPy solvers
    (a GPU result with CPU operators) reaches them through an explicit host
    copy: the same rho as from the host arrays. Broken (xp.asarray on the
    result's arrays, as before): TypeError "Implicit conversion"."""
    from types import SimpleNamespace

    from garnet.perturbation import first_order_reactivity
    model, options = bcf_pair["model"], bcf_pair["options"]
    forward, adjoint = bcf_pair["forward"].raw, bcf_pair["adjoint"].raw
    hot = FUEL.replace(sigma_a=np.asarray(FUEL.sigma_a) * 1.01)
    perturbed = model.with_materials({FUEL.name: hot})
    reference = model._eigen_solver("diffusion", "cpu", options)
    changed = perturbed._eigen_solver("diffusion", "cpu", options)
    rho = first_order_reactivity(reference, forward, adjoint, changed)
    on_device = [SimpleNamespace(flux=[_DeviceArray(f) for f in r.flux], k_eff=r.k_eff)
                 for r in (forward, adjoint)]
    assert first_order_reactivity(reference, *on_device, changed) == rho
    assert rho < -1e-4                                      # a real perturbation


def test_null_worth_vanishes_under_cartesian_adf():
    """The same on a Cartesian core solved with ADFs (GMRES). Break checked on
    2026-12-16 (_solve_options returning {}): the operators are then built
    without the ADFs; the null worth reads +9103.3 pcm and rho 0.06755."""
    model, options = _adf_core()
    forward = model.steady(device="cpu", solver_kwargs=options, **TOL)
    adjoint = model.steady(device="cpu", adjoint=True, solver_kwargs=options, **TOL)
    worth = model.reactivity_worth(model.with_materials({}), forward=forward, adjoint=adjoint,
                                   exact=True)
    assert abs(worth.first_order_pcm) < 1e-3 and abs(worth.exact_pcm) < 1e-3
    assert abs(forward.effective_kinetics(adjoint).rho) < 1e-8


def test_a_pair_solved_with_different_options_is_refused(bcf_pair):
    """A forward with bcf against an adjoint without it weighs one operator
    by the importance of another. Break checked on 2026-12-16 (_same_value
    always True): DID NOT RAISE, and the worth then reads a nonzero null."""
    model = bcf_pair["model"]
    plain = model.steady(device="cpu", adjoint=True, **TOL)
    with pytest.raises(ValueError, match="different solver_kwargs"):
        model.reactivity_worth(model.with_materials({}), forward=bcf_pair["forward"],
                               adjoint=plain)
    with pytest.raises(ValueError, match="different solver_kwargs"):
        bcf_pair["forward"].effective_kinetics(plain)


def test_results_keep_a_copy_of_their_options(bcf_pair):
    """result.solver_kwargs is what the solve used, even after the caller
    edits its array in place. Break checked on 2026-12-16 (garnet.model.
    _copied_options as a plain dict copy): the stored bcf follows the edit
    (0.6 becomes 2.0)."""
    import garnet.model as model_module
    model = bcf_pair["model"]
    options = {"bcf": np.full((model.n_groups,) + model.grid.shape, 0.6)}
    result = model.steady(device="cpu", solver_kwargs=options, **TOL)
    options["bcf"][...] = 2.0
    assert np.all(result.solver_kwargs["bcf"] == 0.6)
    assert result.solver_kwargs["bcf"] is not result.solver_kwargs["bcf"]  # a copy each read
    assert model.steady(device="cpu", **TOL).solver_kwargs == {}
    assert model_module._copied_options({}) == {}


def test_option_copy_keeps_classes():
    """A class among the options (``dtype=np.float32``) is kept, not copied:
    NumPy scalar classes carry ``__array__`` and ``copy`` as unbound methods,
    and copying one raised TypeError for every float32 solve with
    keep_solver or a kept result (found 2026-12-16 by
    test_review_solver_quick's float32 SDP1 test). Break checked: without
    the ``isinstance(value, type)`` guard this test raises that TypeError."""
    import garnet.model as model_module
    copied = model_module._copied_options({"dtype": np.float32, "nested": {"d": np.float64},
                                           "a": np.ones(2)})
    assert copied["dtype"] is np.float32 and copied["nested"]["d"] is np.float64
    assert np.array_equal(copied["a"], np.ones(2))


def test_sph_df_reference_currents_use_the_reference_options(bcf_pair):
    """The SPH-DF boundary currents of a diffusion reference are those of its
    own operator, bcf included: the leakage of the kept solver's operators.
    Break checked on 2026-12-16 (_solve_options returning {}): the currents
    are those of the plain vacuum law, 1.28-1.50x too large (1239 against 823
    in group 1, 509 against 398 in group 2)."""
    model, reference = bcf_pair["model"], bcf_pair["forward"]
    regions = np.asarray(model.material_map)
    boundary = [2]                                     # the reflector ring (void 0, fuel 1)
    current = analysis._reference_boundary_current(reference, regions, boundary)
    count = int(regions.max()) + 1
    own = np.array([tri_boundary_leakage(reference.solver.ops[g], reference.flux[g], regions,
                                         count, reference._active)[boundary]
                    for g in range(reference.n_groups)]).T
    assert np.all(own > 0)
    np.testing.assert_allclose(current, own, rtol=1e-12)


def test_noise_refuses_options_its_solver_cannot_carry(bcf_pair):
    """noise(solver_kwargs=) passes the static settings the noise solver
    takes and refuses the others. Break checked on 2026-12-16 ("bcf" added to
    _NOISE_OPTIONS): NoiseSolver raises TypeError instead of the refusal."""
    model = bcf_pair["model"]
    source = {"refl": NoiseSource(d_sigma_a=[0.0, 1e-4])}
    with pytest.raises(NotImplementedError, match=r"solver_kwargs \['bcf'\]"):
        model.noise(10.0, source, device="cpu", solver_kwargs=bcf_pair["options"])
    plain = model.noise(10.0, source, device="cpu")
    typed = model.noise(10.0, source, device="cpu", solver_kwargs={"dtype": np.float64})
    for a, b in zip(plain.d_flux, typed.d_flux):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# ------------------------------------------ MeshModel non-orthogonal option
def _jittered_core(n=8, length=20.0, seed=0):
    """An n x n grid of squares cut along one diagonal, interior nodes
    jittered by up to 25 % of the spacing: fuel in the centre square
    [5, 15]^2 (by centroid), reflector around, vacuum edge."""
    xs = np.linspace(0.0, length, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    rng = np.random.default_rng(seed)
    inner = (X > 0) & (X < length) & (Y > 0) & (Y < length)
    h = length / n
    X = X + np.where(inner, rng.uniform(-0.25, 0.25, X.shape) * h, 0.0)
    Y = Y + np.where(inner, rng.uniform(-0.25, 0.25, Y.shape) * h, 0.0)
    idx = lambda i, j: i * (n + 1) + j
    cells = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            cells += [(a, b, c), (a, c, d)]
    mesh = assemble_mesh(np.c_[X.ravel(), Y.ravel()], cells, [0] * len(cells))
    return (MeshModel(mesh).fill(REFL).add_box(FUEL, x=(5, 15), y=(5, 15))
            .set_boundary("vacuum").set_kinetics(KIN))


@pytest.mark.parametrize("correction", [True, False])
def test_mesh_nonorthogonal_option_reaches_adjoint_and_transient(correction):
    """With either setting, the adjoint eigenvalue and the transient's k0
    equal the forward k of the same setting, and the two settings differ (the
    option really applies). Before the fix both raised TypeError
    (unexpected keyword 'nonorthogonal_correction'). Break checked on
    2026-12-16 (MeshModel._mesh_grid dropping the setting, correction always
    on): the False case's adjoint k is 0.43652 against the forward 0.41989."""
    mm = _jittered_core()
    options = {"nonorthogonal_correction": correction}
    k = mm.steady(device="cpu", solver_kwargs=options, **TOL).k_eff
    other = mm.steady(device="cpu", solver_kwargs={"nonorthogonal_correction": not correction},
                      **TOL).k_eff
    assert abs(k - other) > 1e-4
    adjoint = mm.steady(device="cpu", adjoint=True, solver_kwargs=options, **TOL)
    assert adjoint.adjoint and adjoint.k_eff == pytest.approx(k, abs=1e-8)
    assert adjoint.solver_kwargs == options
    run = mm.transient(0.02, 0.01, device="cpu", solver_kwargs=options, steady_kwargs=TOL)
    assert run.k0 == pytest.approx(k, abs=1e-8)
    assert run.power[-1] == pytest.approx(1.0, abs=1e-6)     # a null transient stays put


def test_mesh_adjoint_takes_the_forward_cg_choice():
    """linear_solver="cg" suits the forward solve (lagged correction); the
    adjoint's implicit correction is nonsymmetric and solves it by GMRES.
    Break checked on 2026-12-16 (the cg -> gmres switch removed): ValueError
    "CG cannot solve a nonsymmetric mesh diffusion operator"."""
    mm = _jittered_core()
    options = {"linear_solver": "cg"}
    k = mm.steady(device="cpu", solver_kwargs=options, **TOL).k_eff
    adjoint = mm.steady(device="cpu", adjoint=True, solver_kwargs=options, **TOL)
    assert adjoint.k_eff == pytest.approx(k, abs=1e-8)


# --------------------------------------------- MeshModel scale and names
def _write_msh(path, length, *, rim=True):
    """A 4 x 4 quad grid on [0, length]^2 in MSH 2.2: left half physical 1
    "fuel", right half 2 "refl"; the left column is written again under 4
    "rim" (an element in two groups, as Gmsh writes it) and the bottom edge
    is a line group 3 "edge" (dimension 1)."""
    n = 4
    nid = lambda i, j: j * (n + 1) + i + 1
    nodes = [f"{nid(i, j)} {i * length / n!r} {j * length / n!r} 0.0"
             for j in range(n + 1) for i in range(n + 1)]
    elems = []
    for j in range(n):
        for i in range(n):
            quad = f"{nid(i, j)} {nid(i + 1, j)} {nid(i + 1, j + 1)} {nid(i, j + 1)}"
            phys = 1 if i < n // 2 else 2
            elems.append(f"3 2 {phys} {phys} {quad}")
            if rim and i == 0:
                elems.append(f"3 2 4 4 {quad}")
    for i in range(n):
        elems.append(f"1 2 3 3 {nid(i, 0)} {nid(i + 1, 0)}")
    elems = [f"{k + 1} {e}" for k, e in enumerate(elems)]
    text = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat",
            "$PhysicalNames", "4", '1 3 "edge"', '2 1 "fuel"', '2 2 "refl"', '2 4 "rim"',
            "$EndPhysicalNames",
            "$Nodes", str(len(nodes)), *nodes, "$EndNodes",
            "$Elements", str(len(elems)), *elems, "$EndElements"]
    path.write_text("\n".join(text) + "\n")
    return path


def test_mesh_model_reads_a_scaled_file(tmp_path):
    """A mesh drawn in mm with scale=0.1 is the cm mesh (the same k); without
    it the core is 10x too large. An assembled Mesh refuses a scale. Break
    checked on 2026-12-16 (garnet.model.read_gmsh called without scale): the
    mm k is the unscaled one, 1.1609 against 0.8337."""
    cm = _write_msh(tmp_path / "cm.msh", 40.0)
    mm_file = _write_msh(tmp_path / "mm.msh", 400.0)
    fuel = ONE_GROUP_DEMO.replace(name="fuel")

    def k(model):
        return model.fill(fuel).set_boundary("vacuum").steady(device="cpu", **TOL).k_eff

    k_cm, k_scaled = k(MeshModel(cm)), k(MeshModel(mm_file, scale=0.1))
    assert k_scaled == pytest.approx(k_cm, abs=1e-9)
    assert abs(k(MeshModel(mm_file)) - k_cm) > 1e-2
    mesh = read_gmsh(str(cm))
    MeshModel(mesh, scale=1.0)
    with pytest.raises(ValueError, match="assembled Mesh keeps its coordinates"):
        MeshModel(mesh, scale=0.1)
    with pytest.raises(ValueError, match="scale must be finite and positive"):
        MeshModel(cm, scale=-1.0)


def test_mesh_model_assigns_by_physical_name_and_group(tmp_path):
    """assign(tag="refl") is assign(tag=2); "rim" selects the left column
    although cell_tag keeps its first group (1); a name of another dimension
    or no name at all raises. Break checked on 2026-12-16 (assign matching
    cell_tag == tag, the old code): "refl" selects no cell (ValueError
    "assignment selects no cells")."""
    by_number = MeshModel(_write_msh(tmp_path / "named.msh", 40.0)).fill(FUEL).assign(
        REFL, tag=2).material_map
    named = MeshModel(_write_msh(tmp_path / "named2.msh", 40.0)).fill(FUEL).assign(REFL, tag="refl")
    np.testing.assert_array_equal(named.material_map, by_number)
    assert by_number.sum() == 8
    rim = MeshModel(_write_msh(tmp_path / "rim.msh", 40.0)).fill(FUEL).assign(ABS, tag="rim")
    left_column = np.isclose(rim.mesh.centroid[:, 0], 5.0)
    np.testing.assert_array_equal(rim.material_map == 1, left_column)
    np.testing.assert_array_equal(
        MeshModel(rim.mesh).fill(FUEL).assign(ABS, tag=4).material_map, rim.material_map)
    with pytest.raises(ValueError, match="has dimension 1"):
        rim.assign(ABS, tag="edge")
    with pytest.raises(ValueError, match="no physical group named 'core'"):
        rim.assign(ABS, tag="core")


# ------------------------------------------- unconverged solves refused
def test_drum_sweeps_refuse_unconverged_solves():
    """drum_worth and critical_angle read k from every solve, and drum_worth
    needs an angle. Breaks checked on 2026-12-16: _require_converged a no-op,
    drum_worth returns k from 2-outer solves (DID NOT RAISE); the empty-angle
    check removed, drum_worth([]) raises IndexError (the old behaviour)."""
    lat = _lattice(drums=True)
    with pytest.raises(RuntimeError, match="did not converge at 0.0000 deg"):
        lat.drum_worth([0.0, 180.0], device="cpu", max_outer=2, **TOL)
    with pytest.raises(RuntimeError, match="did not converge"):
        lat.critical_angle((0.0, 180.0), device="cpu", max_outer=2, **TOL)
    with pytest.raises(ValueError, match="at least one angle"):
        lat.drum_worth([], device="cpu")


def test_exact_worth_refuses_an_unconverged_perturbed_solve(bcf_pair, monkeypatch):
    """reactivity_worth(exact=True) reads k' from its second solve. Break
    checked on 2026-12-16 (_require_converged a no-op): the exact worth of the
    null perturbation comes back from a 2-outer k' (DID NOT RAISE)."""
    model = bcf_pair["model"]
    perturbed = model.with_materials({})
    solve = perturbed.steady
    monkeypatch.setattr(perturbed, "steady", lambda *a, **k: solve(*a, max_outer=2, **k))
    with pytest.raises(RuntimeError, match="perturbed model"):
        model.reactivity_worth(perturbed, forward=bcf_pair["forward"],
                               adjoint=bcf_pair["adjoint"], exact=True)


def test_sph_refuses_an_unconverged_reference():
    """An unconverged reference has no region rates to match. Break checked
    on 2026-12-16 (_require_converged_reference a no-op): sph runs on to
    factors from the 2-outer flux, DID NOT RAISE."""
    fine = HexLattice(pitch=10.0, refine=4).set_disk(1, FUEL).set_ring(2, REFL).build()
    reference = fine.steady(device="cpu", max_outer=2, **TOL)
    assert not reference.converged
    coarse = _lattice().build()
    with pytest.raises(ValueError, match="SPH reference did not converge"):
        coarse.sph(reference, fine.material_map, device="cpu")
