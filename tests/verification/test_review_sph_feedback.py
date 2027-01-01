"""Review fixes of 2026-12-16 (wave 3 B): SPH defaults, homogenization, feedback.

Each test fails without its fix; the deliberate break and its failure are in
each docstring (breaks run on 2026-12-16 by monkeypatching the fix away, or by
swapping in the HEAD version of a function in a scratch process).

* sph() defaults (maintainer decision 2026-12-16): SPH-DF on a 2-D TriReactor
  whose edge leaks, the boundary regions being those owning an exposed face;
  plain SPH with normalization="none" and k_ref = the reference k elsewhere.
* sph(method="sp3") refuses, naming what is diffusion-only.
* Unconverged SPH factors: out.model raises, out.best_model hands it out.
* homogenize keeps the scattering moments and can return transport-corrected
  zone constants.
* TabulatedFeedback extrapolates past its table (sqrt(T) for the Doppler
  fields, 1/D in sqrt(T), linear in T for the group transfer) and warns once.

CPU only, small problems.
"""

import warnings

import numpy as np
import pytest

import garnet._model_analysis as analysis
from garnet import PWR_TWO_GROUP, Grid, HexLattice, Material, Model, TriReactor
from garnet.feedback import TabulatedFeedback
from garnet.materials import transport_corrected
from garnet.solver import Fields

TOL = dict(tol_k=1e-10, tol_source=1e-9)
FUEL = PWR_TWO_GROUP
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])


def _pcm(k1, k2):
    return abs(1.0 / k1 - 1.0 / k2) * 1e5


def _lattice(refine):
    return HexLattice(pitch=10.0, refine=refine).set_disk(1, FUEL).set_ring(2, REFL)


@pytest.fixture(scope="module")
def hexes():
    """Group E's case: a refine-4 reference and a refine-2 coarse build of a
    2-ring lattice with a vacuum edge, materials [void, fuel, refl]."""
    fine = _lattice(4).build()
    return dict(fine=fine, reference=fine.steady(device="cpu", **TOL),
                coarse=_lattice(2).build())


def _slab(n):
    """1-D slab, fuel 0-30 cm in a 50 cm reflector, reflective at x = 0 and
    vacuum at x = 50 cm: materials [refl, fuel]."""
    return (Model(size=(50.0,), cells=(n,)).fill(REFL).add_box(FUEL, x=(0.0, 30.0))
            .set_boundary(x=("reflective", "vacuum")))


@pytest.fixture(scope="module")
def slab():
    fine = _slab(500)
    return dict(fine=fine, reference=fine.steady(device="cpu", **TOL), coarse=_slab(10))


# ------------------------------------------------------------ SPH defaults
def test_exposed_regions_are_those_with_a_leaking_face(hexes):
    """The reflector ring (material 2) owns the whole vacuum edge; a reflective
    edge leaks nowhere, an albedo edge does. Breaks checked on 2026-12-16:
    tri_boundary_leakage patched to a unit leakage everywhere makes the
    reflective lattice report [0, 1, 2] (assert [] fails)."""
    coarse = hexes["coarse"]
    assert analysis._exposed_regions(coarse) == [2]

    def rebuilt(mask_bc):
        return TriReactor(coarse.grid, coarse.materials, coarse.material_map,
                          active=coarse.active, mask_bc=mask_bc)

    assert analysis._exposed_regions(rebuilt("reflective")) == []
    assert analysis._exposed_regions(rebuilt(0.3)) == [2]
    assert analysis._exposed_regions(_slab(4)) is None           # not a TriReactor


def test_default_sph_on_a_leaky_lattice_is_sphdf(hexes):
    """Default sph() on the vacuum-bounded lattice is SPH-DF on region 2 and
    the corrected model with its boundary factors reproduces k (measured
    2026-12-16: 0.0000 pcm; flux-volume SPH, the former default, +237 pcm).
    Break checked on 2026-12-16: _default_boundary_regions patched to return
    None (no SPH-DF default) gives plain SPH: out.bcf is None, the first
    assertion fails."""
    out = hexes["coarse"].sph(hexes["reference"], hexes["fine"].material_map, device="cpu")
    assert out.bcf is not None and out.boundary_regions == [2]
    assert out.converged
    assert set(out.solver_kwargs) == {"bcf"}
    k = out.model.steady(device="cpu", solver_kwargs=out.solver_kwargs, **TOL).k_eff
    assert _pcm(k, hexes["reference"].k_eff) < 0.1
    # flux-volume SPH stays available explicitly, and misses k on this edge
    plain = hexes["coarse"].sph(hexes["reference"], hexes["fine"].material_map,
                                device="cpu", normalization="flux-volume", tol=1e-9)
    assert plain.bcf is None and plain.normalization == "flux-volume"
    k_plain = plain.model.steady(device="cpu", **TOL).k_eff
    assert _pcm(k_plain, hexes["reference"].k_eff) > 100.0
    with pytest.raises(ValueError, match="normalization= and k_ref= choose plain SPH"):
        hexes["coarse"].sph(hexes["reference"], hexes["fine"].material_map, device="cpu",
                            boundary_regions=[2], normalization="none")


def test_default_sph_elsewhere_fixes_k_at_the_reference(slab):
    """A Cartesian slab with a vacuum face: default plain SPH with
    normalization="none" and k_ref = the reference k, so the corrected model
    reproduces k; flux-volume misses it. Break checked on 2026-12-16:
    _DEFAULT_NORMALIZATION patched to "flux-volume" (the former default)
    fails the normalization assertion and the k check."""
    reference = slab["reference"]
    out = slab["coarse"].sph(reference, slab["fine"].material_map, device="cpu", tol=1e-9)
    assert out.normalization == "none" and out.converged and out.bcf is None
    assert out.solver_kwargs == {}
    k = out.model.steady(device="cpu", **TOL).k_eff
    assert _pcm(k, reference.k_eff) < 1e-3
    plain = slab["coarse"].sph(reference, slab["fine"].material_map, device="cpu",
                               normalization="flux-volume", tol=1e-9)
    assert _pcm(plain.model.steady(device="cpu", **TOL).k_eff, reference.k_eff) > 1.0


# --------------------------------------------- diffusion-only corrections
@pytest.mark.parametrize("boundary", [None, [2]])
def test_sph_refuses_a_non_diffusion_coarse_method_and_says_why(hexes, boundary):
    """SP3 would need Sigma_t / mu in its odd-parity equation; the refusal
    names the diffusion-only parts (the capability registry's reason since
    Wave 4, 2026-12-16). Break checked on 2026-12-16: the reason
    (_DIFFUSION_ONLY) patched to "" fails the match for both paths."""
    with pytest.raises(ValueError, match=r"diffusion coarse model.*Sigma_t / mu.*Marshak"):
        hexes["coarse"].sph(hexes["reference"], hexes["fine"].material_map, method="sp3",
                            boundary_regions=boundary, device="cpu", max_iter=1)


# --------------------------------------------------------- unconverged SPH
@pytest.mark.parametrize("options, what", [
    (dict(), "SPH-DF"), (dict(normalization="flux-volume"), "SPH")])
def test_unconverged_sph_has_no_model(hexes, options, what):
    """One coarse solve is not enough: a RuntimeWarning, out.model raises and
    out.best_model hands the best factors out. Break checked on 2026-12-16:
    SphResult.model patched back to a plain attribute (the 2026-12-15 code)
    returns the model, "DID NOT RAISE"."""
    with pytest.warns(RuntimeWarning, match=f"{what} did not converge"):
        out = hexes["coarse"].sph(hexes["reference"], hexes["fine"].material_map,
                                  device="cpu", max_iter=1, **options)
    assert not out.converged
    with pytest.raises(RuntimeError, match="did not converge"):
        out.model
    best = out.best_model
    assert [m.name for m in best.materials] == [m.name for m in out.corrected_materials]


# ------------------------------------------------------- homogenization
def _with_p1(material, ratio):
    """``material`` as true-total data with a P1 moment ``ratio`` times the
    P0 matrix (including a within-group term)."""
    s0 = np.array(material.sigma_s, float)
    s0[np.diag_indices(2)] = [0.20, 0.50]
    total = material.sigma_a + s0.sum(axis=1)
    return material.replace(sigma_s=s0, total=total,
                            sigma_s_moments=np.stack([s0, ratio * s0]),
                            name=f"{material.name}-p1")


def test_homogenize_keeps_moments_and_transport_corrects():
    """Two regions, each one material: the kept moments are the material's
    own, and transport_correction gives exactly transport_corrected() of it.
    A region mixing two materials collapses P1 like P0 (source-group flux
    weight). Without moments a correction is refused. Breaks checked on
    2026-12-16: garnet.sph.Material patched to drop sigma_s_moments (the old
    homogenization) fails the first assertion (moments None, TypeError in
    assert_allclose); garnet.sph.transport_corrected patched to the identity
    fails the corrected check (the moments are still there)."""
    fuel, refl = _with_p1(FUEL, 0.3), _with_p1(REFL, 0.5)
    fine = (Model(size=(50.0,), cells=(100,)).fill(refl).add_box(fuel, x=(0.0, 30.0))
            .set_boundary(x=("reflective", "vacuum")))
    result = fine.steady(device="cpu", **TOL)
    per_material = result.homogenize(fine.material_map)
    for hom, mat in zip(per_material.materials, (refl, fuel)):
        np.testing.assert_allclose(hom.sigma_s_moments, mat.sigma_s_moments, rtol=1e-12)
        np.testing.assert_allclose(hom.sigma_t, mat.sigma_t, rtol=1e-12)
    # ReactorResult.homogenize (garnet/model.py) forwards transport_correction
    # once its signature carries it; the analysis function is the same call.
    corrected = analysis.homogenize(result, fine.material_map,
                                    transport_correction="outscatter")
    for hom, mat in zip(corrected.materials, (refl, fuel)):
        want = transport_corrected(mat, "outscatter")
        assert hom.sigma_s_moments is None
        np.testing.assert_allclose(hom.sigma_t, want.sigma_t, rtol=1e-12)
        np.testing.assert_allclose(hom.diffusion, 1.0 / (3.0 * want.sigma_t), rtol=1e-12)
        np.testing.assert_allclose(hom.sigma_s, want.sigma_s, rtol=1e-12)
    # one region over both materials: P1 weighted by the source-group flux
    whole = result.homogenize(np.zeros(100, dtype=int))
    flux = result.flux.reshape(2, -1)
    mats = np.asarray(fine.material_map).reshape(-1)
    for g in range(2):
        w = flux[g] / flux[g].sum()
        p1 = sum(w[mats == i].sum() * m.sigma_s_moments[1][g] for i, m in
                 enumerate((refl, fuel)))
        np.testing.assert_allclose(whole.materials[0].sigma_s_moments[1][g], p1, rtol=1e-12)
    plain = Model(size=(10.0,), cells=(10,)).fill(FUEL).steady(device="cpu", **TOL)
    with pytest.raises(ValueError, match="no material carries a P1 scattering moment"):
        analysis.homogenize(plain, np.zeros(10, dtype=int), transport_correction="outscatter")
    with pytest.raises(ValueError, match="transport_correction must be"):
        analysis.homogenize(result, fine.material_map, transport_correction="p1")


# -------------------------------------------- TabulatedFeedback extrapolation
LINE = Grid(shape=(2, 1, 1), size=(2.0, 1.0, 1.0))
LINE_MAP = np.array([1, 0]).reshape(LINE.shape)    # cell 0 fuel (material 1)
NODES = np.array([600.0, 800.0, 1000.0])
SA = (0.98, 1.0, 1.03)                              # sigma_a scales
D = (1.01, 1.0, 0.98)                               # diffusion scales
SS = (1.2, 1.0, 0.1)                                # fast -> thermal transfer scales


def _table():
    base = FUEL
    return TabulatedFeedback(
        material=1, temperatures=NODES, reference=1, tables={
            "sigma_a": np.array([base.sigma_a * s for s in SA]),
            "diffusion": np.array([base.diffusion * s for s in D]),
            "sigma_s": np.array([base.sigma_s * s for s in SS])})


def _fuel(feedback, t):
    temperature = np.array([t, 800.0]).reshape(LINE.shape)
    f = Fields(np, LINE, [REFL, FUEL], LINE_MAP, np.float64,
               xs_update=feedback.hook(temperature))

    def first(x):
        return float(np.ravel(x)[0])
    return (first(f.sigma_a[0]) / FUEL.sigma_a[0], first(f.diffusion[0]) / FUEL.diffusion[0],
            first(f.sigma_s[0][1]) / FUEL.sigma_s[0][1])


def _sqrt_line(t, t0, t1, v0, v1):
    return v0 + (v1 - v0) * (np.sqrt(t) - np.sqrt(t0)) / (np.sqrt(t1) - np.sqrt(t0))


def test_tabulated_feedback_extrapolates_with_the_field_law():
    """Past 1000 K and below 600 K: sigma_a linear in sqrt(T), 1/D linear in
    sqrt(T), the transfer linear in T and floored at zero; inside the table
    unchanged; one warning per object; a production that would change sign
    raises.
    Breaks checked on 2026-12-16: the HEAD TabulatedFeedback._apply (clamp)
    fails the warning match ("clamped to the end node"; its 1300 K ratio is
    1.03 against 1.0698); EXTRAPOLATION patched to linear in T for every
    field fails the 1300 K sigma_a ratio (1.075 against 1.0698)."""
    tab = _table()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _fuel(tab, 900.0) == pytest.approx((1.015, 0.99, 0.55), rel=1e-13)
    with pytest.warns(RuntimeWarning, match=r"600-1000 K \(up to 1300 K\).*extrapolated"):
        sa, d, ss = _fuel(tab, 1300.0)
    assert sa == pytest.approx(_sqrt_line(1300.0, 800.0, 1000.0, 1.0, 1.03), rel=1e-12)
    assert 1.0 / d == pytest.approx(_sqrt_line(1300.0, 800.0, 1000.0, 1.0, 1 / 0.98),
                                    rel=1e-12)
    assert ss == 0.0                         # 1.0 -> 0.1 over 200 K crosses zero
    with warnings.catch_warnings():
        warnings.simplefilter("error")       # once per feedback object
        sa, d, ss = _fuel(tab, 450.0)
    assert sa == pytest.approx(_sqrt_line(450.0, 600.0, 800.0, 0.98, 1.0), rel=1e-12)
    assert 1.0 / d == pytest.approx(_sqrt_line(450.0, 600.0, 800.0, 1 / 1.01, 1.0),
                                    rel=1e-12)
    assert ss == pytest.approx(1.2 + (1.2 - 1.0) * 150.0 / 200.0, rel=1e-12)
    # a production halving over the table changes sign at 1222 K in sqrt(T)
    steep = TabulatedFeedback(material=1, temperatures=NODES, reference=1, tables={
        "nu_sigma_f": np.array([FUEL.nu_sigma_f * s for s in (1.5, 1.0, 0.5)])})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        _fuel(steep, 1200.0)
        with pytest.raises(ValueError, match=r"nu_sigma_f\[0\] of material 1 .*change sign"):
            _fuel(steep, 1300.0)
