"""CNRS MSFR cavity benchmark, steady state (Tiberga et al., Ann. Nucl. Energy
142 (2020) 107428): static fuel (step 0.2) and circulating fuel (step 1.1),
the precursors carried by a stream-function copy of the lid-driven flow
(garnet.benchmarks.msfr_cavity; report:
vv/verification/code-to-code/msfr-cavity-drift).

* The data are the paper's Appendix A. Moltres' SP0 file has Sigma_s(4->4) =
  2.17472e-2 instead of Table A.17's 2.17472e-1; Moltres reads the removal
  from its own file, so it is harmless there, but absorption built as total
  minus scattering then goes negative (k = 0.34).
* The copy reproduces every published observable of the flow alone (step 0.1
  velocity and step 0.3 temperature centerlines) about as closely as the codes
  agree with each other; step 1.1 was not used to make it.
* Step 1.1's reactivity change is then a prediction: -64.95 pcm at 100 x 100
  (-63.3 at 200 x 200; the codes give -60.7 to -63.0). The adjoint-weighted
  beta_eff drops from 680 to 615 pcm, and the first-order identity with the
  static adjoint holds exactly.
* A copy fitted to the velocity centerlines alone matches them to 0.02 % and
  still misses the drift by 20 %: the flow under the lid, off the centerline,
  sets it.

Broken on purpose (the report): Moltres' Sigma_s(4->4) (k drops to 0.34), the
centerline-only copy (drho -52 pcm), the flow reversed.
"""

import numpy as np
import pytest

from garnet.benchmarks import msfr_cavity as mc

CELLS = 100


@pytest.fixture(scope="module")
def static():
    return mc.solve("diffusion", CELLS)


@pytest.fixture(scope="module")
def circulating():
    return mc.solve("diffusion", CELLS, mc.CavityFlow.calibrated())


def test_appendix_a_data():
    salt = mc.material()
    assert np.all(np.asarray(salt.sigma_a) > 0.0)
    # removal = total - self-scatter (Moltres' REMXS) in every group
    removal = mc.SIGMA_T - np.diag(mc.SIGMA_S0)
    np.testing.assert_allclose(removal, [5.7036e-2, 3.3587e-2, 1.9716e-2, 2.4621e-2,
                                         2.3178e-2, 3.4333e-2], rtol=2e-5)
    assert 1e5 * mc.BETA.sum() == pytest.approx(688.25, abs=0.01)
    assert mc.CHI_PROMPT.sum() == pytest.approx(1.0, abs=1e-6)
    assert mc.ENERGY_PER_FISSION / 1.602176634e-13 == pytest.approx(202.27, abs=0.01)


def test_the_flow_copy_reproduces_the_published_flow(static):
    flow = mc.CavityFlow.calibrated()
    g = mc.grid(CELLS)
    pf = flow.precursor_flow(g)
    assert np.abs(pf.divergence).max() < 1e-12 and pf.q_in == 0.0 and pf.q_out == 0.0
    # step 0.1: the velocity centerlines (the codes: 0.25-0.80 % on average)
    for line, (s, ux, uy) in mc.reference_velocity().items():
        x, y = (s, np.full_like(s, 100.0)) if line == "AA" else (np.full_like(s, 100.0), s)
        u, v = flow.velocity(x, y)
        assert mc.discrepancy(u, ux) < 0.012 and mc.discrepancy(v, uy) < 0.012
    # step 0.3: the temperature centerlines (the codes: 0.16-0.44 %)
    _, phi, _ = static
    T = mc.temperature(flow, CELLS, phi)
    ref = mc.reference_profiles()
    for line in ("AA", "BB"):
        _, table = ref[f"T_{line}"]
        assert mc.discrepancy(mc.centerline(T, line) - 900.0, table.mean(axis=1) - 900.0) < 0.012


def test_static_reactivity(static):
    k, phi, _ = static
    # Marshak vacuum, like Moltres (465.6); the paper's diffusion codes give 411-421
    assert mc.reactivity(k) == pytest.approx(466.69, abs=0.05)
    fission, _ = mc.physical_rates(phi, np.zeros((8,) + phi.shape[1:]))
    _, table = mc.reference_profiles()["fiss_dens_AA"]
    assert mc.discrepancy(mc.centerline(fission, "AA"), table.mean(axis=1)) < 0.006


def test_circulating_fuel_reactivity_and_delayed_source(static, circulating):
    (k_s, _, _), (k_c, phi, prec) = static, circulating
    drho = mc.reactivity(k_c) - mc.reactivity(k_s)
    assert drho == pytest.approx(-64.95, abs=0.1)                  # this mesh
    assert abs(drho - np.mean([r for _, r in mc.REFERENCE_REACTIVITY.values()])) < 4.0
    _, delayed = mc.physical_rates(phi, prec)
    ref = mc.reference_profiles()
    for line in ("AA", "BB"):
        _, table = ref[f"DNP_{line}"]
        assert mc.discrepancy(mc.centerline(delayed, line), table.mean(axis=1)) < 0.015


def test_effective_delayed_fraction_with_circulation(static, circulating):
    (k_s, phi_s, c_s), (k_c, phi_c, c_c) = static, circulating
    adjoint = mc.adjoint("diffusion", CELLS)
    b_static = mc.beta_effective(adjoint, phi_s, c_s, k_s)
    b_circ = mc.beta_effective(adjoint, phi_c, c_c, k_c)
    assert 1e5 * b_static == pytest.approx(680.0, abs=0.1)
    assert 1e5 * b_circ == pytest.approx(614.8, abs=0.2)
    # with the static adjoint, rho_c - rho_s = (beta_c - beta_s[phi_c]) / k_c
    # exactly (beta_s[phi_c]: static-type precursors on the circulating flux)
    F = np.tensordot(mc.NU * mc.SIGMA_F, phi_c, axes=1) / k_c
    c_local = np.array([b / l * F for b, l in zip(mc.BETA, mc.DECAY)])
    b_local = mc.beta_effective(adjoint, phi_c, c_local, k_c)
    identity = 1e5 * (b_circ - b_local) / k_c
    assert identity == pytest.approx(mc.reactivity(k_c) - mc.reactivity(k_s), abs=0.02)
    # unweighted: every precursor still decays in the closed cavity
    assert float(np.sum(np.tensordot(mc.DECAY, c_c, axes=1))) == pytest.approx(
        mc.BETA.sum() * float(F.sum()), rel=1e-6)


def test_a_centerline_only_copy_misses_the_drift(static):
    """Matching the velocity centerlines is not enough (report, Sec. 3)."""
    k_s, _, _ = static
    k_c, _, _ = mc.solve("diffusion", CELLS, mc.CavityFlow.fitted_to_centerlines())
    assert mc.reactivity(k_c) - mc.reactivity(k_s) > -55.0           # measured -52.2


@pytest.mark.slow
@pytest.mark.parametrize("method", ["sp3", "sn"])
def test_transport_drift(method):
    flow = mc.CavityFlow.calibrated()
    k_s, _, _ = mc.solve(method, CELLS)
    k_c, _, _ = mc.solve(method, CELLS, flow)
    drho = mc.reactivity(k_c) - mc.reactivity(k_s)
    assert abs(drho - np.mean([r for _, r in mc.REFERENCE_REACTIVITY.values()])) < 4.5
