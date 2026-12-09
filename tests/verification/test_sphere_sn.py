"""One-dimensional spherical S_N (garnet.sphere_sn) against the LA-13511
analytic sphere criticality problems (Sood et al. 1999).

Every problem is exactly critical (k = 1) at its tabulated radius r_c:

| Problem | Case | r_c (cm) |
|---|---|---|
| 14 | one group, isotropic | 7.428998 (plus tabulated scalar fluxes) |
| 24 | one group, isotropic | 22.017156 |
| 41 | one group, P1 | 18.30563081 |
| 43 | one group, P1 with a negative kernel | 18.30563081 |
| 55 | two groups, isotropic | 16.049836 |

Measured k - 1 with 400 shells, Gauss-Legendre S32 / S64 / S128, and the
angular extrapolation (the error falls as N^-2):

| Problem | S32 | S64 | S128 | Extrapolated |
|---|---|---|---|---|
| 14 | +17.0 | +4.3 | +1.1 | +0.02 pcm |
| 24 | +0.5 | +0.1 | 0.0 | 0.00 pcm |
| 41 | +1.3 | +0.4 | +0.1 | +0.04 pcm |
| 43 | -0.4 | -0.7 | -0.8 | -0.8 pcm |
| 55 | +2.2 | +0.7 | +0.4 | +0.24 pcm |

The mesh is converged to 0.3 pcm at 50 shells (second order). The scalar
fluxes of problem 14 match the tabulated ratios to 2e-4.

Problem 43 is the exception to "the error falls to zero": its k - 1 *grows*
in magnitude with angular refinement (-0.35, -0.71, -0.80 pcm). It falls
monotonically from above, at second order in N: at 100 shells S32 / S64 /
S128 / S256 give -0.442 / -0.799 / -0.894 / -0.918 pcm, differences -0.357,
-0.095, -0.024 (ratios 3.8, 4.0), Richardson limit -0.926 pcm; less the
-0.097 pcm mesh error of 100 shells, about -0.83 pcm, not 0. The offset is not mesh error: a shell
ladder (2026-12-04; S32 at 50 / 100 / 200 / 400 / 800 shells: -0.736,
-0.442, -0.369, -0.351, -0.346 pcm) converges at second order to -0.345
pcm and leaves 0.006 pcm at 400 shells, and the S64 and S128 shell errors
are the same size. Nor is it the negative-flux fix-up: the sweeps make none
(0 fix-ups at S16 and S256), and fixup=False gives the same k (S16).

Cause (2026-12-04): the precision of the published data, not the solver.
LA-13511 Table 28 (checked against the OSTI scan, report p. 24) gives U-D2O
(c) as nu = 1.6964, Sigma_s1 = -0.27850447 and c = 1.01964, and Table 29
r_c = 10 mfp = 18.30563081 cm (Sahni, Dahl and Sjostrand 1995, the report's
ref. 16); the repo's data are transcribed exactly. The primary quantity is
the critical c at a radius of exactly 10 mfp: nu = (c Sigma_t - Sigma_s0) /
Sigma_f and Sigma_s1 = -c Sigma_t / 2 follow from it (both reproduce the
table to its last digit with c = 1.01964). That c is printed to 6 digits,
where sets (a) and (b) have 8 (1.0308381, 1.0341086). Measured
sensitivities (S64, 200 shells): dk/dc = 5.93 (nu and Sigma_s1 moved
together; 1e-5 in c = 5.9 pcm), dk/dnu = 0.59, dk/dSigma_s1 = -0.13,
dk/dr_c = 0.0120 /cm. The c rounding (+-5e-6) alone allows k - 1 =
+-3.0 pcm, so problem 43 defines criticality only to about 3 pcm; the
-0.83 pcm offset is c = 1.0196414 instead of 1.01964, 28 % of the last
printed digit's half-interval. The other data cannot explain it: r_c is
exact (10 / Sigma_t), and moving it would take +0.0007 cm (its 4th
decimal of 8); nu alone would have to be 1.696414 and Sigma_s1 alone
-0.2785704, each inconsistent with its printed digits. Problem 41
(c to 8 digits, +-0.03 pcm) extrapolates to +0.04 pcm with the same
solver. The 1.5e-5 tolerance of problem 43 is kept (S64: -0.73 pcm at the
test's 200 shells); it is tighter than the data's own +-3 pcm, so a
solver change that moves problem 43 by more than about 0.8 pcm fails it.

Broken on purpose:

* the angular redistribution term dropped (alpha = 0): problem 14 misses by
  thousands of pcm;
* the P1 moment of problem 43 dropped: misses by thousands of pcm;
* S8 instead of S64: misses by far more than the tolerance (k too high), so
  the tolerance is not loose.
"""

import numpy as np
import pytest

from garnet.benchmarks.sood import PROBLEMS, sood_material
from garnet.sphere_sn import SphereSNSolver


def _k(number, n_mu=64, shells=200, order=None, alpha_zero=False):
    p = PROBLEMS[number]
    m = sood_material(p.material, p.order if order is None else order)
    s = SphereSNSolver(np.linspace(0.0, p.rc, shells + 1)[1:], m, n_mu=n_mu)
    if alpha_zero:
        s.alpha[:] = 0.0
    r = s.solve()
    assert r.converged
    return r.k_eff, s, r


@pytest.mark.parametrize("number,tol", [(14, 6e-5), (24, 1e-5), (41, 1e-5), (43, 1.5e-5),
                                        (55, 1.5e-5)])
def test_sood_spheres_are_critical(number, tol):
    k, _, _ = _k(number)
    assert abs(k - 1.0) < tol                     # S64: 4.3 / 0.1 / 0.4 / 0.7 / 0.7 pcm


def test_angular_extrapolation_reaches_the_analytic_k():
    ks = [_k(14, n_mu=n, shells=100)[0] for n in (32, 64, 128)]
    ext = ks[2] + (ks[2] - ks[1]) / 3.0           # error ~ N^-2
    assert abs(ext - 1.0) < 3e-6                  # 0.1 pcm at 100 shells (mesh error)
    assert ks[0] > ks[1] > ks[2] > 1.0            # monotone from above


def test_sphere_fluxes_match_the_tabulated_ratios():
    p = PROBLEMS[14]
    _, s, r = _k(14, n_mu=128, shells=800)
    rc = np.concatenate(([0.0], s.radii))
    mid = 0.5 * (rc[:-1] + rc[1:])
    f = r.flux[0]
    # quadratic fits to the shell averages near the centre and the surface
    centre = np.polyval(np.polyfit(mid[:6], f[:6], 2), 0.0)
    surface = np.polyval(np.polyfit(mid[-6:], f[-6:], 2), p.rc)
    got = [np.interp(x * p.rc, mid, f) if x < 1.0 else surface for x in p.flux_positions]
    np.testing.assert_allclose(np.array(got) / centre, p.flux[0], rtol=0, atol=3e-4)


def test_broken_without_angular_redistribution():
    k, _, _ = _k(14, alpha_zero=True)
    assert abs(k - 1.0) > 1e-2


def test_broken_without_the_p1_moment():
    k, _, _ = _k(43, order=0)
    assert abs(k - 1.0) > 1e-2


def test_broken_coarse_quadrature_exceeds_the_tolerance():
    k, _, _ = _k(14, n_mu=8)
    assert k - 1.0 > 6e-5 * 5
