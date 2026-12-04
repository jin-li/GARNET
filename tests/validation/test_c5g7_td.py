"""OECD/NEA C5G7-TD (2D time-dependent C5G7) with diffusion kinetics.

Checks the case construction (bank splitting, perturbation laws, consistency
with the steady C5G7 builder at t = 0), the transient physics of the rod
exercises (prompt drop consistent with the rodded static eigenvalue,
spec-mandated worth ordering of the TD1 cases), and the TD3 moderator-density
cases. Runtime is kept down with cells_per_pin=1 and short horizons.

There is no reference power trace in the repo: no FEMFFUSION (or other code)
C5G7-TD trace is stored, in the examples or elsewhere, so nothing here is
compared against another code's transient. The quantitative checks tie each
trace to independent quantities of this model instead: the reactivity read
off the trace by inverse point kinetics against the static eigenvalue worth
of the perturbed state (two eigen-solves, no time stepping), and the return
to zero reactivity once a perturbation is removed.
"""

import numpy as np
import pytest

from garnet import DiffusionEigenSolver, TransientSolver
from garnet.benchmarks import build_c5g7_2d, build_c5g7_td
from garnet.benchmarks.c5g7_td import CASES, _rod_fraction, _water_factor


def _fission_weighted_beta(prob, flux):
    """Per-family beta of the core, weighted by the steady fission source
    (the delayed data are per fuel material)."""
    mats, mmap = prob.problem_at(0.0)
    beta = np.asarray(prob.kinetics.beta)                     # (M, families)
    nu_sigma_f = np.array([np.asarray(m.nu_sigma_f) for m in mats])
    production = np.einsum("mg,g...->m...", nu_sigma_f, np.asarray(flux))
    production = np.take_along_axis(production, mmap[None], axis=0)[0]
    return np.array([np.sum(beta[mmap, i] * production)
                     for i in range(beta.shape[1])]) / production.sum()


def _dynamic_reactivity_dollar(times, power, beta_i, decay):
    """Prompt-jump inverse point kinetics: rho(t) [$] = 1 - sum_i c_i / P with
    dc_i/dt = lambda_i (beta_i/beta P - c_i), c_i(0) = beta_i/beta P(0),
    integrated exactly for P piecewise linear between the time steps."""
    a = beta_i / beta_i.sum()
    lam = np.asarray(decay, float)
    t, p = np.asarray(times, float), np.asarray(power, float)
    c = a * p[0]
    rho = [1.0 - c.sum() / p[0]]
    for j in range(1, len(t)):
        h = t[j] - t[j - 1]
        slope = (p[j] - p[j - 1]) / h
        e = np.exp(-lam * h)
        c = c * e + a * (p[j] - slope / lam - (p[j - 1] - slope / lam) * e)
        rho.append(1.0 - c.sum() / p[j])
    return np.array(rho)


def _static_worth_dollar(prob, t, k0, beta):
    mats, mmap = prob.problem_at(t)
    k = DiffusionEigenSolver(prob.grid, mats, mmap, bc=prob.bc, device="cpu"
                             ).solve(tol_k=1e-8, tol_source=1e-7).k_eff
    return (k - k0) / (k * k0) / beta


def test_case_table_and_perturbation_laws():
    assert len(CASES) == 17                       # 5 + 5 + 3 + 4
    # TD0: 10% step, half out at 1 s, out after 2 s.
    assert _rod_fraction(0, 0.0) == 0.0
    assert _rod_fraction(0, 0.5) == 0.10
    assert _rod_fraction(0, 1.5) == 0.05
    assert _rod_fraction(0, 2.5) == 0.0
    # TD1/TD2 ramps peak at 1%/10% at t = 1 s and vanish at 2 s.
    assert _rod_fraction(1, 1.0) == pytest.approx(0.01)
    assert _rod_fraction(2, 1.0) == pytest.approx(0.10)
    assert _rod_fraction(1, 1.5) == pytest.approx(0.005)
    assert _rod_fraction(2, 3.0) == 0.0
    # TD3 density dip hits omega at 1 s and recovers by 2 s.
    assert _water_factor(0.8, 1.0) == pytest.approx(0.8)
    assert _water_factor(0.8, 0.5) == pytest.approx(0.9)
    assert _water_factor(0.8, 2.0) == 1.0


def test_geometry_bank_split():
    prob = build_c5g7_td("TD0-5", cells_per_pin=1)
    counts = np.bincount(prob.pin_map.ravel(), minlength=11)
    assert all(counts[3 + b] == 24 for b in range(1, 5))   # 24 GTs per bank
    assert counts[8] == 4                                  # fission chambers
    assert counts[:4].sum() == 4 * 264                     # fuel pins
    assert counts[9] == 0                                  # core water: hom map
    assert counts[10] == 51 * 51 - 4 * 289                 # reflector
    # rodding bank 1 must change exactly the bank-1 guide-tube material
    m0, _ = prob.problem_at(0.0)
    prob1 = build_c5g7_td("TD0-1", cells_per_pin=1)
    m1, _ = prob1.problem_at(0.5)
    changed = [k for k in range(11)
               if not np.allclose(m0[k].sigma_a, m1[k].sigma_a)]
    assert changed == [4]


def test_t0_matches_steady_c5g7_builder():
    """At t=0 the TD problem is exactly the steady C5G7 problem (same XS,
    finer material split), so the eigenvalues must coincide."""
    kw = dict(tol_k=1e-8, tol_source=1e-7)
    td = build_c5g7_td("TD1-1", cells_per_pin=1)
    mats, mmap = td.problem_at(0.0)
    k_td = DiffusionEigenSolver(td.grid, mats, mmap, bc=td.bc,
                                device="cpu").solve(**kw).k_eff
    st = build_c5g7_2d(cells_per_pin=1)
    k_st = DiffusionEigenSolver(st.grid, st.materials, st.material_map,
                                bc=st.bc, device="cpu").solve(**kw).k_eff
    assert k_td == pytest.approx(k_st, abs=1e-9), (k_td, k_st)


def test_td0_1_prompt_drop_matches_static_worth():
    """The 10% step insertion of bank 1. Once the prompt drop has settled
    (t >= 0.04 s, two steps), the reactivity read off the trace by inverse
    point kinetics must match the rodded static worth, both in units of the
    fission-weighted beta_eff (0.00544).

    Measured at these settings (2026-12-04): static -2958 pcm = -5.440 $;
    dynamic -5.865 / -5.877 / -5.873 $ at 0.04 / 0.1 / 0.2 s, ratio
    1.078-1.080 and flat in time, P(0.2) = 0.1361. The 8% is attributed to
    reading a point-kinetics amplitude off total power with fission- (not
    adjoint-) weighted beta under the flux tilt away from bank 1 (TD3-4
    shows 1.099); it is not predicted here and its dt dependence was not
    measured, so it is pinned at the measured 1.08 +- 0.03.
    The former bracket allowed P(0.2) in [0.059, 0.43], i.e. about -1.3 $ to
    -16 $. Broken on purpose (transient kinetics only, static worth intact):
    beta x1.05 gives ratio 1.027-1.029, beta x0.95 1.135-1.138. (Decay
    constants x1.1 barely move this 0.2 s case, 1.080 -> 1.087; TD3-4's
    recovery check catches that.)"""
    prob = build_c5g7_td("TD0-1", cells_per_pin=1)
    res = TransientSolver(prob.grid, prob.problem_at, prob.kinetics,
                          bc=prob.bc, device="cpu").solve(t_end=0.2, dt=0.02)
    beta_i = _fission_weighted_beta(prob, res.steady.flux)
    worth = _static_worth_dollar(prob, 0.5, res.k0, beta_i.sum())
    assert worth < -5.0                       # a strong (multi-$) insertion
    rho = _dynamic_reactivity_dollar(res.times, res.power, beta_i,
                                     prob.kinetics.decay)
    settled = res.times >= 0.04 - 1e-9
    np.testing.assert_allclose(rho[settled] / worth, 1.08, rtol=0, atol=0.03)
    assert np.all(np.diff(res.power) <= 1e-12)   # monotone decay, no bounce


def test_td1_worth_ordering_at_peak_insertion():
    """Spec Sec 2.2.2: increasing maximum inserted reactivity orders the TD1
    cases TD1-3 < TD1-2 < TD1-1 < TD1-4 < TD1-5, so the power at the 1 s peak
    orders the opposite way."""
    p_at_1s = {}
    for case in ("TD1-1", "TD1-2", "TD1-3", "TD1-4", "TD1-5"):
        prob = build_c5g7_td(case, cells_per_pin=1)
        res = TransientSolver(prob.grid, prob.problem_at, prob.kinetics,
                              bc=prob.bc, device="cpu").solve(t_end=1.0, dt=0.1)
        p_at_1s[case] = res.power[-1]
    p = p_at_1s
    assert p["TD1-3"] > p["TD1-2"] > p["TD1-1"] > p["TD1-4"] > p["TD1-5"], p


def test_td3_density_dip_and_recovery():
    """TD3-4 (omega = 0.80): power dips while the moderator thins (less
    moderation -> less thermal fission), then recovers toward but below 1
    after the density is restored (delayed-precursor deficit).

    Measured at these settings (2026-12-04): P(1) = 0.0875 (the minimum),
    P(3) = 0.772. Inverse point kinetics on the trace gives -8.104 $ at 1 s
    against the static worth of the omega = 0.8 state, -4011 pcm = -7.377 $:
    ratio 1.099, pinned at +-0.03 (cf. 1.08 in TD0-1).
    After the density is restored (t >= 2 s) the core is the critical t = 0
    core again, so the trace's reactivity must return to zero whatever the
    weighting: measured +0.0081 $ one step after restoration, decaying to
    +0.0019 $ at 3 s; tolerance 0.012 $. Broken on purpose (transient
    kinetics only): decay constants x1.1 leave -0.019 $ at 2 s and a
    persistent -0.009 $ (fails, but only by 1.6x: at dt = 0.1 s this check
    resolves ~0.01 $, not finer); beta x1.05 moves the 1 s ratio to 1.046
    (fails the +-0.03 pin by 0.023) and decay x1.1 to 1.119 (passes)."""
    prob = build_c5g7_td("TD3-4", cells_per_pin=1)
    res = TransientSolver(prob.grid, prob.problem_at, prob.kinetics,
                          bc=prob.bc, device="cpu").solve(t_end=3.0, dt=0.1)
    p_at = lambda t: res.power[np.searchsorted(res.times, t)]
    assert p_at(1.0) < 0.2                    # deep dip at peak (measured 0.0875)
    assert p_at(1.0) == res.power.min() or p_at(1.1) == res.power.min()
    assert p_at(3.0) > p_at(1.0) + 0.5        # recovery after 2 s (to 0.772)
    assert p_at(3.0) < 1.0

    beta_i = _fission_weighted_beta(prob, res.steady.flux)
    rho = _dynamic_reactivity_dollar(res.times, res.power, beta_i,
                                     prob.kinetics.decay)
    worth = _static_worth_dollar(prob, 1.0, res.k0, beta_i.sum())
    i1 = int(np.argmin(np.abs(res.times - 1.0)))
    assert rho[i1] / worth == pytest.approx(1.099, abs=0.03)
    restored = res.times >= 2.0 - 1e-9
    assert np.max(np.abs(rho[restored])) < 0.012, rho[restored]
