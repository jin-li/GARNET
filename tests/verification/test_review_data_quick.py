"""Quick checks for the data-handling fixes of the 2026-12-15 code review.

- ``feedback.scale_to`` / ``calibrate`` rebuilt the law field by field and
  dropped ``sph_factors``, so a calibrated SPH-corrected law lost the 1/mu^2
  transform of its Doppler D update.
- ``TabulatedFeedback`` clamped temperatures outside its nodes silently
  (since 2026-12-16 it extrapolates them, with a warning), and never
  checked its ``reference`` index against the number of nodes (a two-node
  table failed at hook time with an IndexError).
- ``femffusion.read_material_xml`` gave a fissile mix without ``<Chi>`` the
  default spectrum, so every fission neutron was born in group 1.

The other findings of that review in these files (TabulatedFeedback's
docstring on chi, the HP-MR data docstrings) change no behaviour, so they
have no test here. Everything is CPU-only and runs in about a second.
"""

import warnings

import numpy as np
import pytest

from garnet import DiffusionEigenSolver, Grid, Material
from garnet.femffusion import read_material_xml
from garnet.feedback import TabulatedFeedback, ThermalFeedback, calibrate, scale_to
from garnet.solver import Fields
from garnet.sph import _scale_material

REFL = Material(name="refl", diffusion=[1.15, 0.90], sigma_a=[2e-4, 5e-3],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.045], [0.0, 0.0]])
FUEL = Material(name="fuel", diffusion=[1.26, 0.354], sigma_a=[0.0121, 0.121],
                nu_sigma_f=[0.0085, 0.185], sigma_s=[[0.0, 0.0262], [0.0, 0.0]],
                chi=[1.0, 0.0])
MATS = [REFL, FUEL]
#: SPH factors (material, group); 0.76 is the thermal fuel factor the
#: feedback.py docstring quotes for the -42 % error of the plain update.
MU = np.array([[1.1, 0.9], [0.95, 0.76]])


def _core(n=8):
    grid = Grid(shape=(n, n, 1), size=(50.0, 50.0, 1.0))
    mmap = np.zeros(grid.shape, dtype=int)
    mmap[2:-2, 2:-2] = 1
    return grid, mmap


def _law(sph_factors=None, **kw):
    """Fuel-only Doppler (and density) law about 800 K."""
    return ThermalFeedback(t_ref=[800.0, 800.0], doppler=[0.0, 1e-3],
                           sph_factors=sph_factors, **kw)


# -- scale_to / calibrate keep every field --------------------------------------

def test_scale_to_keeps_the_sph_factors_and_their_transform():
    """The scaled SPH law must still be the exact transform of the scaled plain
    law: corrected fields after feedback = mu x plain fields after feedback,
    cell by cell (1/D~ += 3 dSigma~_a / mu^2). Measured 2.2e-16.

    Breaks checked on 2026-12-15: with the former scale_to (sph_factors
    dropped) the corrected D misses mu x D by 1.2e-3 relative in the thermal
    group and 1.0e-4 in the fast group (tolerance 1e-13)."""
    grid, mmap = _core()
    plain = scale_to(_law(expansion=[0.0, 2e-5]), 2.5)
    sph = scale_to(_law(sph_factors=MU, expansion=[0.0, 2e-5]), 2.5)

    corrected = [_scale_material(m, MU[i]) for i, m in enumerate(MATS)]
    temperature = np.full(grid.shape, 1400.0)
    hot = Fields(np, grid, MATS, mmap, np.float64, xs_update=plain.hook(temperature))
    hot_sph = Fields(np, grid, corrected, mmap, np.float64,
                     xs_update=sph.hook(temperature))
    for g in range(2):
        cell_mu = MU[:, g][mmap]
        for name in ("sigma_a", "removal", "sigma_t", "nu_sigma_f", "diffusion"):
            np.testing.assert_allclose(getattr(hot_sph, name)[g],
                                       cell_mu * getattr(hot, name)[g],
                                       rtol=1e-13, err_msg=f"{name}, group {g + 1}")

    np.testing.assert_array_equal(sph.sph_factors, MU)
    np.testing.assert_array_equal(sph.doppler, 2.5 * _law().doppler)
    np.testing.assert_array_equal(sph.expansion, [0.0, 5e-5])
    np.testing.assert_array_equal(sph.t_ref, [800.0, 800.0])
    assert scale_to(_law(doppler_updates_diffusion=False), 2.0).doppler_updates_diffusion is False


def test_calibrate_returns_the_sph_factors_it_was_given():
    """calibrate rescales through scale_to, so its law used to come back
    without sph_factors -- and then missed its own target, because the plain
    D update is not the transform of the corrected one. With the factors kept
    the measured coefficient lands 1.9e-8 (relative) from the target.

    Breaks checked on 2026-12-15: with the former scale_to the calibrated law
    measures -1.99777 pcm/K for a -2 pcm/K target, a 1.1e-3 relative miss
    (tolerance 1e-5), and has sph_factors = None."""
    grid, mmap = _core()
    corrected = [_scale_material(m, MU[i]) for i, m in enumerate(MATS)]

    def factory(xs_update):
        return DiffusionEigenSolver(grid, corrected, mmap,
                                    bc=("vacuum", "vacuum", "reflective"),
                                    device="cpu", xs_update=xs_update)

    cal, measured = calibrate(factory, grid.shape, _law(sph_factors=MU),
                              target_pcm_per_K=-2.0, t_cal=800.0, dT=50.0,
                              tol_k=1e-10, tol_source=1e-9)
    assert measured == pytest.approx(-2.0, rel=1e-5)
    assert cal.sph_factors is not None
    np.testing.assert_array_equal(cal.sph_factors, MU)


# -- TabulatedFeedback: extrapolation is reported; reference is checked -------

LINE = Grid(shape=(2, 1, 1), size=(2.0, 1.0, 1.0))
#: cell 0 fuel (material 1), cell 1 reflector (material 0)
LINE_MAP = np.array([1, 0]).reshape(LINE.shape)
NODES = [600.0, 800.0, 1000.0]
SCALES = (0.98, 1.0, 1.03)


def _table(**kw):
    tables = {"sigma_a": np.array([FUEL.sigma_a * s for s in SCALES])}
    return TabulatedFeedback(material=1, temperatures=NODES, tables=tables,
                             **{"reference": 1, **kw})


def _fuel_ratio(feedback, fuel_t, reflector_t=800.0):
    temperature = np.array([fuel_t, reflector_t]).reshape(LINE.shape)
    f = Fields(np, LINE, MATS, LINE_MAP, np.float64,
               xs_update=feedback.hook(temperature))
    return float(np.ravel(f.sigma_a[0])[0]) / FUEL.sigma_a[0]


def _sqrt_line(t, t0, t1, r0, r1):
    """The ratio on the line through (sqrt(t0), r0), (sqrt(t1), r1) at t: the
    sigma_a extrapolation law (garnet.feedback.EXTRAPOLATION), written out
    here independently of the code under test."""
    return r0 + (r1 - r0) * (np.sqrt(t) - np.sqrt(t0)) / (np.sqrt(t1) - np.sqrt(t0))


def test_tabulated_feedback_extrapolates_and_warns_once_per_object():
    """A table at {600, 800, 1000} K: inside, linear in T between the nodes;
    outside (since 2026-12-16), sigma_a continues the end interval's line in
    sqrt(T) -- 1.0939 at 1500 K, 1.1951 at 2500 K, 0.9421 at 300 K -- and is
    no longer silent: one RuntimeWarning per feedback object, naming the
    range and the extreme temperature. A reflector cell out of range never
    reads the table and must stay silent.

    Changed 2026-12-16: this test was
    test_tabulated_feedback_still_clamps_but_warns_once_per_object and
    expected the end-node ratio (1.03, 0.98) outside the table; Wave 3 B
    replaced the clamp by the extrapolation, so the expected values are now
    the extrapolated ones. The warning checks are unchanged.

    Breaks checked on 2026-12-15 (warning): no warning (the former code)
    fails the first pytest.warns, "DID NOT WARN"; warning on every call
    fails the once-per-object block with the 2500 K warning raised as an
    error; testing every cell instead of the table's material fails the
    reflector check (reflector at 300 K raised). Break checked on 2026-12-16
    (extrapolation): the old clamp gives 1.03 at 1500 K and fails it."""
    tab = _table()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _fuel_ratio(tab, 1000.0) == pytest.approx(1.03, rel=1e-13)
        assert _fuel_ratio(tab, 600.0) == pytest.approx(0.98, rel=1e-13)
        assert _fuel_ratio(tab, 900.0) == pytest.approx(1.015, rel=1e-13)
        _fuel_ratio(tab, 900.0, reflector_t=300.0)     # not the table's cells

    hot = lambda t: _sqrt_line(t, 800.0, 1000.0, 1.0, 1.03)     # noqa: E731
    cold = lambda t: _sqrt_line(t, 600.0, 800.0, 0.98, 1.0)     # noqa: E731
    assert hot(1500.0) == pytest.approx(1.0939, abs=1e-4)       # the docstring's numbers
    assert hot(2500.0) == pytest.approx(1.1951, abs=1e-4)
    assert cold(300.0) == pytest.approx(0.9421, abs=1e-4)
    with pytest.warns(RuntimeWarning,
                      match=r"outside the tabulated 600-1000 K \(up to 1500 K\)"):
        assert _fuel_ratio(tab, 1500.0) == pytest.approx(hot(1500.0), rel=1e-13)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _fuel_ratio(tab, 2500.0) == pytest.approx(hot(2500.0), rel=1e-13)
        assert _fuel_ratio(tab, 300.0) == pytest.approx(cold(300.0), rel=1e-13)

    with pytest.warns(RuntimeWarning, match=r"\(down to 300 K\)"):
        assert _fuel_ratio(_table(), 300.0) == pytest.approx(cold(300.0), rel=1e-13)


def test_tabulated_reference_must_be_a_node_index():
    """``reference`` defaults to 2, the HP-MR's 800 K node. A two-node table
    built with it used to fail only at hook time (IndexError: index 2 is out
    of bounds for axis 0 with size 2); it is now refused at construction.

    Breaks checked on 2026-12-15: without the check the two-node table builds
    and the first pytest.raises fails, "DID NOT RAISE"."""
    from garnet.benchmarks.hpmr_thermal import hpmr_tabulated_feedback

    two = dict(material=1, temperatures=[600.0, 1000.0],
               tables={"sigma_a": np.array([FUEL.sigma_a, 1.03 * FUEL.sigma_a])})
    with pytest.raises(ValueError, match=r"reference=2 is not a node index of this "
                                         r"2-node table"):
        TabulatedFeedback(**two)
    for bad in (2, -1, 0.5, None):
        with pytest.raises(ValueError, match="not a node index"):
            TabulatedFeedback(**two, reference=bad)
    assert TabulatedFeedback(**two, reference=1).t_ref[0] == 1000.0
    assert _table(reference=2).t_ref[0] == 1000.0
    # the HP-MR's five-node table keeps its default
    assert hpmr_tabulated_feedback().t_ref[0] == 800.0


# -- FEMFFUSION XML: a fissile mix must give its spectrum ----------------------

_XML = """<?xml version="1.0" encoding="utf-8"?>
<materials ngroups="2">
  <mix id="0">
    <name>m</name>
    <SigmaT> 0.25 0.9; </SigmaT>
    <SigmaA> 0.01 0.1; </SigmaA>
    <SigmaS> 0.22 0.0; 0.02 0.8; </SigmaS>
    <NuSigF> {nsf}; </NuSigF>{chi}
  </mix>
</materials>
"""


def test_femffusion_fissile_mix_without_chi_is_refused(tmp_path):
    """Material defaults a missing spectrum to group 1, so a fissile mix
    without ``<Chi>`` (or with a zero one) used to read silently with every
    fission neutron born in the fastest group. The Griffin and Serpent
    readers refuse that; so does this one now.

    Breaks checked on 2026-12-15: without the check the mix reads with
    chi = [1, 0] and the first pytest.raises fails, "DID NOT RAISE"."""
    def read(nsf, chi=""):
        path = tmp_path / "input.mat.xml"
        path.write_text(_XML.format(nsf=nsf, chi=chi))
        return read_material_xml(path)[0]

    for chi in ("", "\n    <Chi> 0 0; </Chi>"):
        with pytest.raises(ValueError, match=r"mix 0 is fissile .* no <Chi>"):
            read("0.006 0.15", chi)
    # a given spectrum is normalized, not replaced by the group-1 default
    np.testing.assert_allclose(read("0.006 0.15", "\n    <Chi> 3 1; </Chi>").chi,
                               [0.75, 0.25], rtol=1e-15)
    # a non-fissile mix may still omit it
    assert not read("0 0").is_fissile
