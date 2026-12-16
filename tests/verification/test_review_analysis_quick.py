"""Review fixes of 2026-12-15 in the model-API analysis (garnet/_model_analysis.py).

Each test fails without its fix (the break and the failure are in each docstring):

* drum_worth reads its angles twice: a generator of angles must still give
  one angle per k;
* the flux edits (homogenize, region_flux, pin_powers, power_at and the SPH
  reference) refuse an adjoint result, as power_density does;
* reactivity_worth on a periodic TriReactor (its boundary key read the lattice
  law with the non-triangular normalizer, which refuses "periodic");
* reactivity_worth and effective_kinetics refuse an unconverged forward or
  adjoint solve;
* sph on the natural coarse model, a HexLattice build, whose void material
  fills no active cell; it refuses a coarse model that blends materials into
  its cells and a non-diffusion coarse method, and warns when the factors do
  not converge.

CPU only, small problems (a 2-ring hex lattice, refine 2 against refine 4).
"""

import warnings

import numpy as np
import pytest

from garnet import PWR_TWO_GROUP, HexLattice, Kinetics, Material, Model, TriReactor
from garnet.perturbation import first_order_reactivity
from garnet.sph import sph_correct
from garnet.tri import TriDiffusionEigenSolver, TriGrid

TOL = dict(tol_k=1e-10, tol_source=1e-9)
FUEL = PWR_TWO_GROUP
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
ABS = Material(name="b4c", diffusion=[1.0, 0.3], sigma_a=[0.05, 0.5],
               nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.01], [0.0, 0.0]])
KIN = Kinetics(velocities=[2.0e7, 2.2e5], beta=[0.0065], decay=[0.08])
POISON = FUEL.replace(name="poisoned")
CORNERS = [(2, 0), (0, 2), (-2, 2), (-2, 0), (0, -2), (2, -2)]


def _pcm(k1, k2):
    return abs(1.0 / k1 - 1.0 / k2) * 1e5


def _lattice(refine, drums=False):
    lat = HexLattice(pitch=10.0, refine=refine).set_disk(1, FUEL).set_ring(2, REFL)
    if drums:
        for rc in CORNERS:
            lat.set_drum(rc, REFL, ABS, 3.5, 4.5, 90.0, 10.0)
    return lat


@pytest.fixture(scope="module")
def hexes():
    """A refine-4 reference and a refine-2 coarse build of the same 2-ring
    lattice (vacuum edge); both hold the materials [void, fuel, refl]."""
    fine = _lattice(4).build()
    coarse = _lattice(2).build()
    return dict(fine=fine, reference=fine.steady(device="cpu", **TOL), coarse=coarse,
                forward=coarse.steady(device="cpu", **TOL),
                adjoint=coarse.steady(device="cpu", adjoint=True, **TOL))


# ------------------------------------------------------------- drum_worth
def test_drum_worth_takes_a_generator_of_angles():
    """Breaks checked on 2026-12-15: with the angles read twice (the old code),
    the generator gives angles [] next to k [0.833174, 0.85249, 0.858014]."""
    lat = _lattice(2, drums=True)
    angles = (0.0, 90.0, 180.0)
    listed = lat.drum_worth(list(angles), device="cpu", **TOL)
    generated = lat.drum_worth((a for a in angles), device="cpu", **TOL)
    np.testing.assert_array_equal(generated.angles, angles)
    np.testing.assert_array_equal(generated.k_eff, listed.k_eff)
    np.testing.assert_array_equal(generated.worth_pcm, listed.worth_pcm)
    assert generated.worth_pcm[-1] > 100            # the drums turned out: a real worth


# ------------------------------------------------------ adjoint flux edits
SITES = np.array([[0.0, 0.0], [10.0, 0.0]])
PINS = np.array([[0.0, 0.0], [2.5, 0.0]])
FORM = np.array([1.2, 0.8])


def _regions(model):
    """fuel 0, refl 1 on active cells (the void material fills none)."""
    return np.where(model.active, model.material_map - 1, 0)


EDITS = {
    "homogenize": lambda result, model: result.homogenize(_regions(model)),
    "region_flux": lambda result, model: result.region_flux(_regions(model)),
    "pin_powers": lambda result, model: result.pin_powers(SITES, PINS, FORM),
    "power_at": lambda result, model: result.power_at(SITES),
    "sph": lambda result, model: model.sph(result, model.material_map, device="cpu"),
}


@pytest.mark.parametrize("edit", list(EDITS))
def test_flux_edits_refuse_an_adjoint_result(hexes, edit):
    """Breaks checked on 2026-12-15: without the refusal each edit reads the
    importance as a flux and returns numbers (before the fix: pin_powers
    [[3.918, 2.612], [2.478, 0.573]] and power_at [3.265, 2.065] on a refine-2
    fuel disk, SPH factors from 0.14 to 10.3 on a Cartesian core); each case
    below then fails with DID NOT RAISE."""
    model, adjoint = hexes["coarse"], hexes["adjoint"]
    with pytest.raises(ValueError, match="requires a forward flux, not an adjoint importance"):
        EDITS[edit](adjoint, model)
    if edit in ("homogenize", "region_flux"):
        EDITS[edit](hexes["forward"], model)                # the forward flux still goes


# ---------------------------------------------- periodic reactivity worth
MEDIUM = Material(name="medium", diffusion=[1.0, 0.4], sigma_a=[0.01, 0.08],
                  nu_sigma_f=[0.005, 0.12], sigma_s=[[0.0, 0.02], [0.0, 0.0]])
ABSORBER = Material(name="absorber", diffusion=[0.8, 0.3], sigma_a=[0.03, 0.4],
                    nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.015], [0.0, 0.0]])


def _torus(bc="periodic", absorber=ABSORBER):
    grid = TriGrid(shape=(6, 6, 2), side=3.0)
    cells = np.zeros(grid.shape, dtype=np.int64)
    cells[1:3, 1:3, :] = 1
    return TriReactor(grid, [MEDIUM, absorber], cells, bc=bc)


def test_reactivity_worth_on_a_periodic_lattice():
    """First-order worth of a heavier absorber on a heterogeneous torus: the
    raw first_order_reactivity on hand-built periodic solvers, bit for bit,
    and second-order close to 1/k - 1/k' (delta 10 % then 1 %: errors 21.8
    and 0.23 pcm, ratio 94). The same torus with a vacuum lattice edge is
    still refused. Breaks checked on 2026-12-15: the boundary key through
    normalize_bc (the old code) raises "unknown bc 'periodic'" although both
    solves run (k = 0.930559); a key without the lattice law lets the vacuum
    lattice through (DID NOT RAISE)."""
    model = _torus()
    fwd = model.steady(device="cpu", **TOL)
    adj = model.steady(device="cpu", adjoint=True, **TOL)

    def solver(materials):
        return TriDiffusionEigenSolver(model.grid, materials, model.material_map,
                                       bc="periodic", device="cpu")

    errors = []
    for delta in (0.1, 0.01):
        heavier = ABSORBER.replace(sigma_a=[0.03, 0.4 * (1.0 + delta)])
        changed = model.with_materials({"absorber": heavier})
        worth = model.reactivity_worth(changed, forward=fwd, adjoint=adj, exact=True,
                                       device="cpu", tol_k=1e-11, tol_source=1e-10)
        raw = first_order_reactivity(solver(model.materials), fwd.raw, adj.raw,
                                     solver(changed.materials)) * 1e5
        assert worth.first_order_pcm == raw and raw < 0 and worth.exact_pcm < 0
        errors.append(abs(worth.first_order_pcm - worth.exact_pcm))
    assert errors[0] / errors[1] > 30                   # O(delta^2): measured 94
    with pytest.raises(ValueError, match="boundary"):
        model.reactivity_worth(_torus(bc="vacuum"), forward=fwd, adjoint=adj)


# ------------------------------------------------------ unconverged solves
def _core():
    return (Model(size=(60.0, 60.0), cells=(20, 20)).fill(REFL)
            .add_box(FUEL, x=(0, 40), y=(0, 40))
            .add_box(POISON, x=(15, 27), y=(15, 27))
            .set_boundary(x=("reflective", "vacuum"), y=("reflective", "vacuum"))
            .set_kinetics(KIN))


def test_worth_and_kinetics_refuse_unconverged_solves():
    """Two outer iterations do not converge either solve. Breaks checked on
    2026-12-15: without the check the unconverged adjoint gives a worth of
    -752.9 pcm (converged pair: -622.1 pcm) and a generation time of 38.9 us
    (33.5 us), the unconverged forward +1717.9 pcm (the wrong sign); every
    case below then fails with DID NOT RAISE."""
    model = _core()
    fwd = model.steady(device="cpu", **TOL)
    adj = model.steady(device="cpu", adjoint=True, **TOL)
    bad_fwd = model.steady(device="cpu", max_outer=2, **TOL)
    bad_adj = model.steady(device="cpu", adjoint=True, max_outer=2, **TOL)
    assert fwd.converged and adj.converged
    assert not bad_fwd.converged and not bad_adj.converged
    sa = np.asarray(POISON.sigma_a) * np.array([1.0, 1.1])
    changed = model.with_materials({"poisoned": POISON.replace(sigma_a=list(sa))})
    for forward, adjoint, which in ((fwd, bad_adj, "adjoint"), (bad_fwd, adj, "forward")):
        with pytest.raises(ValueError, match=f"the {which} solve did not converge"):
            model.reactivity_worth(changed, forward=forward, adjoint=adjoint)
        with pytest.raises(ValueError, match=f"the {which} solve did not converge"):
            forward.effective_kinetics(adjoint)
    assert model.reactivity_worth(changed, forward=fwd, adjoint=adj).first_order_pcm < 0


# ----------------------------------------------------- SPH on a HexLattice
def test_sph_on_a_hexlattice_build(hexes):
    """The coarse build holds [void, fuel, refl]; the void fills no active cell
    and is no region. Against the raw sph_correct on regions renumbered by
    hand (fuel 0, refl 1: the only way before the fix, as in
    test_model_analysis_extras), with a hand-written coarse solve: equal fuel
    and reflector factors, the void at factor 1, and the corrected model
    reproduces out.k_eff. A converged run does not warn. Breaks checked on
    2026-12-15: the old regions (the void counted as region 0) raise "regions
    [0] have no active cell".

    Changed 2026-12-16: the default SPH on this lattice (a 2-D TriReactor with
    a vacuum edge) is now SPH-DF, so the call passes normalization=
    "flux-volume", the raw sph_correct's own default it is compared with
    (without it the factors are SPH-DF's and differ). Breaks re-checked on
    2026-12-16: the void counted as a region again raises (ValueError from
    the region check); normalization= dropped (the SPH-DF default) fails the
    factor comparison."""
    fine, reference, coarse = hexes["fine"], hexes["reference"], hexes["coarse"]
    assert [m.name for m in coarse.materials] == ["void", FUEL.name, REFL.name]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = coarse.sph(reference, fine.material_map, device="cpu", tol=1e-9,
                         normalization="flux-volume")
    assert not [w for w in caught if "did not converge" in str(w.message)]
    assert out.converged and out.factors.shape == (3, 2)
    np.testing.assert_array_equal(out.factors[0], 1.0)
    hom = reference.homogenize(_regions(fine))
    regions = _regions(coarse)
    active, flat = coarse.active.reshape(-1), regions.reshape(-1)

    def solve(materials):
        r = TriDiffusionEigenSolver(coarse.grid, materials, regions, active=coarse.active,
                                    mask_bc=coarse.mask_bc, bc=coarse.bc,
                                    device="cpu").solve(tol_k=1e-9, tol_source=1e-8)
        flux = np.asarray(r.flux_numpy).reshape(2, -1)
        return np.array([[flux[g][active & (flat == i)].mean() for g in range(2)]
                         for i in range(2)]), r.k_eff

    raw = sph_correct(hom.materials, None, hom.region_flux, solve,
                      region_volume=hom.region_volume, tol=1e-9)
    assert raw.converged
    np.testing.assert_allclose(out.factors[1:], raw.factors, rtol=1e-8)
    assert out.k_eff == pytest.approx(raw.k_eff, abs=1e-10)
    assert out.model.steady(device="cpu", **TOL).k_eff == pytest.approx(out.k_eff, abs=1e-8)


def test_sphdf_on_a_hexlattice_build(hexes):
    """SPH-DF with the reflector ring (material 2, the whole vacuum edge) as the
    boundary region reproduces the reference k with its boundary factors (the
    gauge argument of Laboure et al. 2019): 2e-5 pcm, where the corrected
    model without them misses by 48 pcm and plain SPH by 237 pcm. The void
    is no boundary region. Breaks checked on 2026-12-15: the old regions
    raise "regions [0] have no active cell"."""
    fine, reference, coarse = hexes["fine"], hexes["reference"], hexes["coarse"]
    out = coarse.sph(reference, fine.material_map, boundary_regions=[2], device="cpu",
                     tol=1e-8, max_iter=400)
    assert out.converged and out.bcf.shape == (1, 2)
    np.testing.assert_array_equal(out.factors[0], 1.0)
    corrected = out.model.steady(device="cpu", solver_kwargs={"bcf": out.bcf_field}, **TOL)
    assert _pcm(corrected.k_eff, reference.k_eff) < 0.1
    with pytest.raises(ValueError, match="distinct region indices"):
        coarse.sph(reference, fine.material_map, boundary_regions=[0], device="cpu")


def test_sph_refuses_a_coarse_model_that_blends_materials():
    """The drum lattice blends the absorber arc into its drum cells, and the
    homogenized reflector region holds that blend already: the coarse solve
    would count it twice. Breaks checked on 2026-12-15: without the refusal
    the SPH runs (DID NOT RAISE)."""
    fine = _lattice(4, drums=True).build()
    reference = fine.steady(device="cpu", **TOL)
    with pytest.raises(ValueError, match="blends a second material"):
        _lattice(2, drums=True).build().sph(reference, fine.material_map, device="cpu")


def test_sph_refuses_a_non_diffusion_coarse_method(hexes):
    """The corrected materials carry Sigma_t * mu, the diffusion form (audit
    finding F6), as SPH-DF already enforced. Breaks checked on 2026-12-15:
    without the refusal SPH runs SP3 coarse solves and returns their factors
    (DID NOT RAISE; before the fix, sph(method="sp3") converged to factors
    1.085 / 0.988 on a Cartesian core where diffusion gives 1.0)."""
    with pytest.raises(ValueError, match="SPH corrects a diffusion coarse model, not 'sp3'"):
        hexes["coarse"].sph(hexes["reference"], hexes["fine"].material_map, method="sp3",
                            device="cpu", max_iter=2)


@pytest.mark.parametrize("choice, what", [(dict(normalization="flux-volume"), "SPH"),
                                          (dict(boundary_regions=[2]), "SPH-DF")])
def test_sph_warns_when_the_factors_do_not_converge(hexes, choice, what):
    """One coarse solve is not enough (residuals 0.016 and 0.031). Breaks
    checked on 2026-12-15: without the warning out.converged is False and
    out.model is returned silently (DID NOT WARN).

    Changed 2026-12-16: (1) the plain-SPH case passed boundary_regions=None,
    which on this vacuum-edged TriReactor now selects SPH-DF (the new
    default); it asks for plain flux-volume SPH explicitly, the path it
    always tested. (2) Unconverged factors now make out.model raise
    (RuntimeError) and hand the factors out as out.best_model: the test
    checks both instead of out.model is not None."""
    with pytest.warns(RuntimeWarning, match=f"{what} did not converge"):
        out = hexes["coarse"].sph(hexes["reference"], hexes["fine"].material_map,
                                  device="cpu", max_iter=1, **choice)
    assert not out.converged and out.best_model is not None
    with pytest.raises(RuntimeError, match="did not converge"):
        out.model
