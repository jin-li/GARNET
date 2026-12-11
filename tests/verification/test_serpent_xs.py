"""Literal-only Serpent result parsing and reflective multigroup verification.

Real Serpent files are optional local inputs; no generated result is vendored.
"""

import hashlib
from pathlib import Path
import re

import numpy as np
import pytest

from garnet import DiffusionEigenSolver, Grid
from garnet.serpent_xs import read_serpent_results, read_serpent_xs


_COUNTER = """if (exist('idx', 'var'));
  idx = idx + 1;
else;
  idx = 1;
end;
"""
_FIELDS = {
    "VERSION": "'Serpent 2.2.0'",
    "GC_UNIVERSE_NAME": "'fuel'",
    "MACRO_NG": "2",
    "MACRO_E": "[ 20 6.25D-7 0 ]",
    "INF_RABSXS": "[ 0.01 0.1 0.10 0.02 ]",
    "INF_ABS": "[ 0.01 0.1 0.10 0.02 ]",
    "INF_SP0": "[ 0.44 0.01 0.05 0.02 0.001 0.03 0.899 0.04 ]",
    "INF_S0": "[ 0.44 0.01 0.05 0.02 0.001 0.03 0.899 0.04 ]",
    "INF_NSF": "[ 0.005 0.02 0.15 0.03 ]",
    "INF_CHIT": "[ 0.95 0.01 0.05 0.02 ]",
    "INF_TOT": "[ 0.50 0.01 1.00 0.02 ]",
    "CMM_DIFFCOEF": "[ 1.25 0.01 0.25 0.02 ]",
    "INF_DIFFCOEF": "[ 1.5 0.01 0.3 0.02 ]",
    "INF_FLX": "[ 3.0 0.01 1.0 0.02 ]",
    "IMP_KEFF": "[ 1.0 0.001 ]",
}


def _block(overrides=None):
    fields = _FIELDS | (overrides or {})
    lines = []
    for name, value in fields.items():
        if value is None:
            continue
        if value.startswith("'"):
            count = len(value[1:-1].replace("''", "'"))
        else:
            literal = re.sub(r"%[^\n]*", "", value).strip("[] ")
            count = len(literal.split())
        lines.append(f"{name} (idx, [1: {count}]) = {value};")
    return _COUNTER + "\n".join(lines) + "\n"


def _write(tmp_path, text=None, overrides=None):
    path = tmp_path / "synthetic_res.m"
    path.write_text(_block(overrides) if text is None else text)
    return path


def _dense(material):
    scatter = material.sigma_s.copy()
    np.fill_diagonal(scatter, 0.0)
    loss = np.diag(material.removal) - scatter.T
    production = np.outer(material.chi, material.nu_sigma_f)
    values, vectors = np.linalg.eig(np.linalg.solve(loss, production))
    idx = np.argmax(values.real)
    spectrum = vectors[:, idx].real
    spectrum /= spectrum.sum()
    return values[idx].real, spectrum


def _reflective(material, size=1.0):
    grid = Grid(shape=(1, 1, 1), size=(size,) * 3)
    result = DiffusionEigenSolver(
        grid, material, device="cpu", bc="reflective"
    ).solve(max_outer=2000, tol_k=1e-11, tol_source=1e-10)
    assert result.converged
    spectrum = result.flux_numpy[:, 0, 0, 0]
    return result.k_eff, spectrum / spectrum.sum()


def test_metadata_statistics_and_material_mapping(tmp_path):
    path = _write(tmp_path)
    record = read_serpent_xs(path)
    assert record.n_groups == 2
    assert record.version == "Serpent 2.2.0"
    assert record.universe == "fuel"
    assert record.source_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    np.testing.assert_allclose(record.energy_bounds_mev, [20, 6.25e-7, 0])
    estimate = record.estimate("INF_RABSXS")
    np.testing.assert_allclose(estimate.mean, [0.01, 0.10])
    np.testing.assert_allclose(estimate.relative_error, [0.1, 0.02])
    np.testing.assert_allclose(estimate.absolute_error, [0.001, 0.002])
    material = record.to_diffusion_material()
    np.testing.assert_allclose(material.diffusion, [1.25, 0.25])
    np.testing.assert_allclose(material.sigma_a, estimate.mean)
    np.testing.assert_allclose(material.sigma_t, [0.5, 1.0])
    np.testing.assert_allclose(material.nu_sigma_f, [0.005, 0.15])
    np.testing.assert_allclose(material.chi, [0.95, 0.05])
    # Source-major order preserves the small but nonzero upscatter entry.
    np.testing.assert_allclose(material.sigma_s, [[0.44, 0.05], [0.001, 0.899]])
    np.testing.assert_allclose(record.to_diffusion_material(diffusion="inf").diffusion,
                               [1.5, 0.3])
    assert isinstance(record.balance_diagnostics(), dict)


def test_numeric_multiline_comments_and_escaped_strings(tmp_path):
    path = _write(tmp_path, overrides={
        "GC_UNIVERSE_NAME": "'fuel''s % universe'",
        "INF_NSF": "[ +5D-3 2d-2 % comment\n .15 3E-2 ]",
    })
    record = read_serpent_xs(path)
    assert record.universe == "fuel's % universe"
    np.testing.assert_allclose(record.estimate("INF_NSF").mean, [0.005, 0.15])


def test_declared_numeric_length_must_match_data(tmp_path):
    text = _block().replace("MACRO_E (idx, [1: 3])", "MACRO_E (idx, [1: 4])")
    with pytest.raises(ValueError, match="MACRO_E"):
        read_serpent_xs(_write(tmp_path, text=text))


def test_production_multiplication_and_informational_balance(tmp_path):
    record = read_serpent_xs(_write(tmp_path, overrides={
        "INF_ABS": "[ 0.02 0.1 0.10 0.02 ]",
        "INF_S0": "[ 0.43 0.01 0.05 0.02 0.001 0.03 0.899 0.04 ]",
    }))
    material = record.to_diffusion_material()
    assert material.sigma_a[0] == pytest.approx(0.01)
    assert material.sigma_s[0, 0] == pytest.approx(0.44)
    assert record.estimate("INF_ABS").mean[0] == pytest.approx(0.02)
    assert record.estimate("INF_S0").mean[0] == pytest.approx(0.43)
    for diagnostic in record.balance_diagnostics().values():
        assert diagnostic["max_abs_cm_inv"] < 1e-14
    # A finite balance discrepancy is reported rather than silently fitted.
    discrepant = read_serpent_xs(_write(tmp_path, overrides={
        "INF_TOT": "[ 0.6 0.01 1.0 0.02 ]",
    }))
    diagnostic = discrepant.balance_diagnostics()[
        "production_total_minus_reduced_absorption_production_out"]
    assert diagnostic["max_abs_cm_inv"] == pytest.approx(0.1)
    assert discrepant.to_diffusion_material().sigma_t[0] == pytest.approx(0.6)


def test_repeated_counter_blocks_require_explicit_selection(tmp_path):
    path = _write(tmp_path, text=_block() + _block({"GC_UNIVERSE_NAME": "'other'"}))
    records = read_serpent_results(path)
    assert len(records) == 2
    with pytest.raises(ValueError):
        read_serpent_xs(path)
    assert read_serpent_xs(path, universe="other").universe == "other"
    assert read_serpent_xs(path, record_index=records[1].record_index).universe == "other"
    repeated = _write(tmp_path, text=_block() + _block())
    with pytest.raises(ValueError):
        read_serpent_xs(repeated, universe="fuel")
    with pytest.raises(ValueError):
        read_serpent_xs(repeated, universe="absent")


@pytest.mark.parametrize("field,value", [
    ("MACRO_NG", None), ("MACRO_NG", "0"), ("MACRO_NG", "2.5"),
    ("MACRO_E", "[ 0 1 20 ]"), ("MACRO_E", "[ 20 0 ]"),
    ("INF_RABSXS", None), ("INF_SP0", "[ 0.4 0.01 ]"),
    ("INF_NSF", "[ 0.1 0.01 0.2 ]"),
    # a negative reduced absorption is accepted while the removal stays
    # positive (-0.01 here converts); -0.06 makes group 1's removal negative
    ("INF_RABSXS", "[ -0.06 0.1 0.10 0.02 ]"),
    ("INF_SP0", "[ 0.44 0.01 -0.05 0.02 0.001 0.03 0.899 0.04 ]"),
    ("INF_NSF", "[ NaN 0.1 0.15 0.02 ]"),
    ("INF_TOT", "[ Inf 0.1 1.0 0.02 ]"),
    ("CMM_DIFFCOEF", "[ 0 0.01 0.25 0.02 ]"),
    ("CMM_DIFFCOEF", "[ -1 0.01 0.25 0.02 ]"),
    ("CMM_DIFFCOEF", "[ 1e999 0.01 0.25 0.02 ]"),
    ("INF_RABSXS", "[ 0.01 -0.1 0.10 0.02 ]"),
    ("INF_RABSXS", "[ 0.01 NaN 0.10 0.02 ]"),
])
def test_malformed_required_data_rejected(tmp_path, field, value):
    with pytest.raises(ValueError):
        read_serpent_xs(_write(tmp_path, overrides={field: value})).to_diffusion_material()


def test_no_silent_diffusion_fallback(tmp_path):
    record = read_serpent_xs(_write(tmp_path, overrides={"CMM_DIFFCOEF": None}))
    with pytest.raises(ValueError):
        record.to_diffusion_material()
    np.testing.assert_allclose(record.to_diffusion_material(diffusion="inf").diffusion,
                               [1.5, 0.3])
    with pytest.raises(ValueError):
        record.to_diffusion_material(diffusion="unknown")


def test_chi_roundoff_normalized_without_mutating_estimates(tmp_path):
    record = read_serpent_xs(_write(tmp_path, overrides={
        "INF_CHIT": "[ 0.95 0.01 0.050005 0.02 ]",
    }))
    original = record.estimate("INF_CHIT").mean.copy()
    material = record.to_diffusion_material()
    assert material.chi.sum() == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_allclose(material.chi, original / original.sum())
    np.testing.assert_array_equal(record.estimate("INF_CHIT").mean, original)


@pytest.mark.parametrize("chi", ["[ .95 0 .051 0 ]", "[ 0 0 0 0 ]",
                                  "[ 1.01 0 -.01 0 ]"])
def test_invalid_chi_rejected(tmp_path, chi):
    with pytest.raises(ValueError):
        read_serpent_xs(_write(tmp_path, overrides={"INF_CHIT": chi})).to_diffusion_material()


@pytest.mark.parametrize("chi", [None, "[ 0 0 0 0 ]", "[ .95 .01 .05 .02 ]"])
def test_nonfissile_chi_and_zero_power(tmp_path, chi):
    record = read_serpent_xs(_write(tmp_path, overrides={
        "INF_NSF": "[ 0 0 0 0 ]", "INF_CHIT": chi,
        "INF_FISS": "[ 0 0 0 0 ]", "INF_KAPPA": "[ 0 0 0 0 ]",
    }))
    raw = {key: value.copy() for key, value in record.fields.items()
           if isinstance(value, np.ndarray)}
    material = record.to_diffusion_material()
    assert not material.is_fissile
    np.testing.assert_array_equal(material.chi, [0.95, 0.05] if chi and ".95" in chi
                                  else [1., 0.])
    np.testing.assert_array_equal(np.outer(material.chi, material.nu_sigma_f),
                                  np.zeros((2, 2)))
    np.testing.assert_array_equal(material.kappa_fission, [0., 0.])
    for key, value in raw.items():
        np.testing.assert_array_equal(record.fields[key], value)


def test_missing_fissile_chi_and_invalid_nonfissile_chi_rejected(tmp_path):
    with pytest.raises(ValueError, match="INF_CHIT"):
        read_serpent_xs(_write(tmp_path, overrides={"INF_CHIT": None})).to_diffusion_material()
    with pytest.raises(ValueError, match="INF_CHIT"):
        read_serpent_xs(_write(tmp_path, overrides={
            "INF_NSF": "[ 0 0 0 0 ]", "INF_CHIT": "[ .5 0 0 0 ]",
        })).to_diffusion_material()


def test_power_mapping_preserves_paired_statistics(tmp_path):
    record = read_serpent_xs(_write(tmp_path, overrides={
        "INF_FISS": "[ .002 .03 .06 .04 ]",
        "INF_KAPPA": "[ 205 .005 200 .006 ]",
    }))
    raw_fiss = record.fields["INF_FISS"].copy()
    raw_kappa = record.fields["INF_KAPPA"].copy()
    material = record.to_diffusion_material()
    np.testing.assert_allclose(material.kappa_fission, [.41, 12.])
    np.testing.assert_allclose(record.estimate("INF_FISS").relative_error, [.03, .04])
    np.testing.assert_allclose(record.estimate("INF_KAPPA").relative_error, [.005, .006])
    np.testing.assert_array_equal(record.fields["INF_FISS"], raw_fiss)
    np.testing.assert_array_equal(record.fields["INF_KAPPA"], raw_kappa)
    assert read_serpent_xs(_write(tmp_path)).to_diffusion_material().kappa_fission is None


@pytest.mark.parametrize("field,value", [
    ("INF_FISS", None), ("INF_KAPPA", None),
    ("INF_FISS", "[ .002 .03 ]"), ("INF_KAPPA", "[ 205 .005 200 ]"),
    ("INF_FISS", "[ -.002 .03 .06 .04 ]"),
    ("INF_KAPPA", "[ 205 -.005 200 .006 ]"),
    ("INF_FISS", "[ NaN .03 .06 .04 ]"),
    ("INF_KAPPA", "[ 205 .005 Inf .006 ]"),
    ("INF_FISS", "ones(1, 4)"), ("INF_KAPPA", "ones(1, 4)"),
])
def test_incomplete_or_malformed_power_fields_rejected(tmp_path, field, value):
    with pytest.raises(ValueError, match="INF_FISS|INF_KAPPA"):
        read_serpent_xs(_write(tmp_path, overrides={
            "INF_FISS": "[ .002 .03 .06 .04 ]",
            "INF_KAPPA": "[ 205 .005 200 .006 ]", field: value,
        })).to_diffusion_material()


def test_local_assembly_nonfissile_regions():
    path = (Path(__file__).resolve().parents[2] / "examples" / "serpent-xs"
            / "fa-2d" / "i2_cro_e71_2d_4g_res.m")
    if not path.exists():
        pytest.skip(f"optional local Serpent result absent: {path.name}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    records = read_serpent_results(path)
    assert len(records) == 289
    nonfissile = []
    for record in records:
        material = record.to_diffusion_material()
        assert record.n_groups == 4
        np.testing.assert_allclose(material.kappa_fission,
                                   record.estimate("INF_FISS").mean
                                   * record.estimate("INF_KAPPA").mean)
        if not material.is_fissile:
            nonfissile.append(record)
            np.testing.assert_array_equal(record.estimate("INF_CHIT").mean, np.zeros(4))
            np.testing.assert_array_equal(material.kappa_fission, np.zeros(4))
            assert material.chi.sum() == 1.
    assert nonfissile
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_required_expressions_fail_and_payloads_never_execute(tmp_path):
    sentinel = tmp_path / "executed"
    payload = f"__import__('pathlib').Path('{sentinel}').touch()"
    path = _write(tmp_path, overrides={"INF_NSF": payload})
    with pytest.raises(ValueError):
        read_serpent_xs(path).to_diffusion_material()
    assert not sentinel.exists()
    path = _write(tmp_path, text=_block() + f"UNKNOWN (idx, 1) = {payload};\n")
    try:
        read_serpent_results(path)
    except ValueError:
        pass  # Rejecting unsupported unknown syntax is also safe.
    assert not sentinel.exists()


def test_dense_production_and_reflective_diffusion_invariance(tmp_path):
    material = read_serpent_xs(_write(tmp_path)).to_diffusion_material()
    expected_k, expected_flux = _dense(material)
    # This checks the fission outer product as well as scatter orientation.
    scatter = material.sigma_s.copy()
    np.fill_diagonal(scatter, 0)
    loss = np.diag(material.removal) - scatter.T
    np.testing.assert_allclose(loss @ expected_flux,
                               material.chi * np.dot(material.nu_sigma_f, expected_flux)
                               / expected_k, atol=1e-14)
    for size, scale in [(1.0, 1.0), (0.01, 10.0), (100.0, 0.1)]:
        material.diffusion *= scale
        k, flux = _reflective(material, size)
        assert k == pytest.approx(expected_k, abs=1e-8)
        np.testing.assert_allclose(flux, expected_flux, atol=1e-8, rtol=0)


@pytest.mark.parametrize("groups", [2, 4, 7, 14, 23])
def test_local_point_reactor_results(groups):
    path = (Path(__file__).resolve().parents[2] / "examples" / "serpent-xs"
            / "point-reactor" / f"i2_cro_e71_{groups}g_res.m")
    if not path.exists():
        pytest.skip(f"optional local Serpent result absent: {path.name}")
    record = read_serpent_xs(path)
    assert record.n_groups == groups
    material = record.to_diffusion_material()
    dense_k, dense_flux = _dense(material)
    k, flux = _reflective(material)
    assert k == pytest.approx(dense_k, abs=1e-8)
    np.testing.assert_allclose(flux, dense_flux, atol=1e-8, rtol=0)
    serpent_k = record.estimate("IMP_KEFF")
    reference_k = float(np.ravel(serpent_k.mean)[0])
    stderr = float(np.ravel(serpent_k.absolute_error)[0])
    assert abs(k - reference_k) <= max(1e-5, 3 * stderr)
    reference_flux = record.estimate("INF_FLX").mean
    reference_flux = reference_flux / reference_flux.sum()
    assert np.max(np.abs(flux - reference_flux)) <= 1e-4
    assert np.linalg.norm(flux - reference_flux) / np.linalg.norm(reference_flux) <= 5e-4


# ---- review fixes on the staging branch integrate/prs-2026-12 (2026-12-11) ----
def _two_universes(tmp_path, bad):
    """A file whose second universe has bad values (a reflector-like record)."""
    good = _block()
    other = _block(dict(bad, GC_UNIVERSE_NAME="'reflector'"))
    path = tmp_path / "two_res.m"
    path.write_text(good + other)
    return path


@pytest.mark.parametrize("bad", [
    {"CMM_DIFFCOEF": "[ -0.3 0.01 0.25 0.02 ]"},
    {"INF_TOT": "[ 0 0.01 1.00 0.02 ]"},
    {"INF_NSF": "[ NaN 0.02 0.15 0.03 ]"},
])
def test_one_bad_universe_does_not_block_the_others(tmp_path, bad):
    """Values are checked when a record is used, not when the file is read:
    a universe with, e.g., a negative CMM_DIFFCOEF (reflectors often have
    one) leaves the file and its other universes usable, and is refused,
    named, when it is converted. Before, reading any universe of such a file
    failed on the bad one."""
    path = _two_universes(tmp_path, bad)
    fuel = read_serpent_xs(path, universe="fuel").to_diffusion_material()
    assert fuel.n_groups == 2
    reflector = read_serpent_xs(path, universe="reflector")
    with pytest.raises(ValueError, match="record 1, " + next(iter(bad))):
        reflector.to_diffusion_material()


def test_an_unselected_diffusion_coefficient_is_not_checked(tmp_path):
    """Only the selected diffusion coefficient is used, so only it is checked:
    a negative CMM_DIFFCOEF does not refuse diffusion='inf'."""
    record = read_serpent_xs(_write(tmp_path, overrides={
        "CMM_DIFFCOEF": "[ -0.3 0.01 0.25 0.02 ]"}))
    np.testing.assert_allclose(record.to_diffusion_material(diffusion="inf").diffusion, [1.5, 0.3])
    with pytest.raises(ValueError, match="CMM_DIFFCOEF"):
        record.to_diffusion_material()


def test_scattering_orientation_is_checked_against_the_out_scatter_sums(tmp_path):
    """INF_S0/INF_SP0 are read as [from, to]. Serpent's INF_SCATT0/INF_SCATTP0
    are the per-group out-scattering sums, i.e. the row sums: a record
    consistent with them converts; one whose sums are the column sums (a
    transposed layout) is refused instead of silently transposed."""
    # fixture matrices: [[.44, .05], [.001, .899]] -> rows [.49, .9], columns [.441, .949]
    rows = {"INF_SCATT0": "[ 0.49 0.01 0.9 0.02 ]", "INF_SCATTP0": "[ 0.49 0.01 0.9 0.02 ]"}
    material = read_serpent_xs(_write(tmp_path, overrides=rows)).to_diffusion_material()
    np.testing.assert_allclose(material.sigma_s, [[.44, .05], [.001, .899]])
    columns = {"INF_SCATT0": "[ 0.441 0.0001 0.949 0.0001 ]"}
    with pytest.raises(ValueError, match="INF_S0/INF_SCATT0"):
        read_serpent_xs(_write(tmp_path, overrides=columns)).to_diffusion_material()


def test_depletion_steps_are_selected_by_burn_step(tmp_path):
    """A depletion _res.m repeats each universe per step: the records carry
    BURN_STEP/BURNUP/BURN_DAYS, burn_step= selects one, and an ambiguous
    selection lists the steps."""
    steps = "".join(_block({"BURN_STEP": "[ %d ]" % n, "BURNUP": "[ %g 0 ]" % (5.0 * n),
                            "BURN_DAYS": "[ %g ]" % (100.0 * n)}) for n in range(3))
    path = tmp_path / "dep_res.m"
    path.write_text(steps)
    record = read_serpent_xs(path, universe="fuel", burn_step=2)
    assert (record.record_index, record.burn_step, record.burnup, record.burn_days) == (2, 2, 10.0, 200.0)
    with pytest.raises(ValueError, match=r"available \[\(0, 'fuel', 0\), \(1, 'fuel', 1\), \(2, 'fuel', 2\)\]"):
        read_serpent_xs(path, universe="fuel")
    assert read_serpent_xs(_write(tmp_path)).burn_step is None


def test_a_record_error_names_the_file_once(tmp_path):
    path = _write(tmp_path, overrides={"MACRO_NG": "0"})
    with pytest.raises(ValueError) as exc:
        read_serpent_xs(path)
    assert str(exc.value).count(path.name) == 1


# ---- follow-ups of the PR #3 review (maintainer decisions, 2026-12-11) ----
def test_the_material_is_flagged_diffusion_only(tmp_path):
    """It carries the true total with P0 scattering and no transport
    correction, so its name says it is for diffusion only."""
    material = read_serpent_xs(_write(tmp_path)).to_diffusion_material()
    assert "diffusion only" in material.name


def test_kappa_fission_energy_unit(tmp_path):
    """INF_KAPPA is printed in MeV: kappa_fission in MeV/cm by default, in
    J/cm with energy_unit="J" (as garnet.femffusion builds it)."""
    record = read_serpent_xs(_write(tmp_path, overrides={
        "INF_FISS": "[ .002 .03 .06 .04 ]", "INF_KAPPA": "[ 205 .005 200 .006 ]"}))
    mev = record.to_diffusion_material().kappa_fission
    np.testing.assert_allclose(mev, [.002 * 205, .06 * 200])
    joule = record.to_diffusion_material(energy_unit="J").kappa_fission
    np.testing.assert_allclose(joule, mev * 1.602176634e-13, rtol=1e-15)
    with pytest.raises(ValueError, match="energy_unit"):
        record.to_diffusion_material(energy_unit="eV")


@pytest.mark.parametrize("statement", [
    "EXTRA_FIELD (idx, [1: 2]) = [ 1 2 ];\nEXTRA_FIELD (idx, [1: 2]) = [ 3 4 ];\n",  # duplicate
    "EXTRA_FIELD (idx, [1: 3]) = [ 1 2 ];\n",                                         # length
])
def test_an_unrecognized_field_that_does_not_read_cleanly_is_ignored(tmp_path, statement):
    """A duplicate or a declared-length mismatch in a field the reader does
    not use is ignored (dropped), not an error; in a recognized field it
    still is one."""
    record = read_serpent_xs(_write(tmp_path, text=_block() + statement))
    assert "EXTRA_FIELD" not in record.fields
    assert record.to_diffusion_material().n_groups == 2
    known = statement.replace("EXTRA_FIELD", "INF_FLX")
    with pytest.raises(ValueError, match="INF_FLX"):
        read_serpent_xs(_write(tmp_path, text=_block() + known))


def test_adf_surface_name_and_symmetry_are_kept(tmp_path):
    record = read_serpent_xs(_write(tmp_path, overrides={"DF_SURFACE": "'s1'", "DF_SYM": "[ 1 ]"}))
    assert (record.adf_surface, record.adf_symmetry) == ("s1", 1)
    plain = read_serpent_xs(_write(tmp_path))
    assert (plain.adf_surface, plain.adf_symmetry) == (None, None)


def test_the_reader_is_exported():
    import garnet
    assert garnet.read_serpent_xs is read_serpent_xs
    assert garnet.read_serpent_results is read_serpent_results
