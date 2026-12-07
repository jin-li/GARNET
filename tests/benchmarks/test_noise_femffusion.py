"""Cross-check garnet's frequency-domain noise solver against FEMFFUSION.

Replicates FEMFFUSION's own noise regression case (test/1D_noise_SPN: a 1D
two-group slab, 1 Hz absorption fluctuation in one cell) and compares the
complex flux noise field by field against FEMFFUSION's output, for both angular
approximations:

  - diffusion vs FEMFFUSION's diffusion noise;
  - SP3 (with the moment-coupled Marshak vacuum) vs FEMFFUSION's Full_SPN N=3.

The two codes share the noise formulation (critical adjustment, omega = 2*pi*f,
the identical chi_eff(w), and -- for SP3 -- the coupled Marshak vacuum boundary),
so they differ only in spatial discretization (garnet cell-centred finite volume
vs FEMFFUSION continuous-Galerkin finite elements). At the reference 60-cell mesh
they agree to a fraction of a percent: relative L2 of delta-phi 4.1e-3 / 5.5e-3
(diffusion, groups 1 / 2) and 3.3e-3 / 5.7e-3 (SP3).

Joint convergence (diffusion), against FEMFFUSION refined on 120/240/480
elements (garnet.benchmarks.femffusion_noise.refined_diffusion_reference,
merlin7 2026-12-04). FEMFFUSION's printed refined diffusion noise is 2^-r times
the mean over the last sub-element of each 5 cm cell (an output bug, see the
module docstring), so the comparison is made on those windows with the 2^r
factor applied. Group-1 relative L2, measured 2026-12-04:

    garnet cells           60       120      240      480      (960)
    vs FEMFFUSION, same   4.09e-3  1.01e-3  2.49e-4  6.84e-5   (mesh-matched)
    vs FEMFFUSION 480     3.61e-3  8.14e-4  1.89e-4  6.84e-5  4.25e-5
    vs FEMFFUSION 60      4.09e-3  2.01e-3  1.51e-3  1.38e-3  1.35e-3

(group 2: 5.51e-3/1.41e-3/3.61e-4/9.62e-5 mesh-matched). The mesh-matched
difference falls 4.05x/4.06x/3.64x per halving: both codes converge to the same
field at second order. Against the 60-element reference it stalls at ~1.4e-3,
that reference's own error (an earlier version of this note measured 2.0e-3
with linear interpolation to the cell centres instead of cell averages).
k_eff, mesh-matched: +0.76/+0.20/+0.05/+0.01 pcm.

Joint convergence (SP3), against FEMFFUSION's Full_SPN N=3 input refined on
60/120/240/480 elements (refined_sp3_reference, merlin7 2026-12-07). Its
refined static-flux printout is defective (2^-r times a one-sided sub-element
value), so GARNET is put in FEMFFUSION's normalization through the printed
power block (fission_power_scale), which is a true 5 cm value. Measured
2026-12-07, relative L2 g1 / g2:

    garnet cells           60       120      240      480      (960)
    mesh-matched, g1      3.30e-3  8.41e-4  2.29e-4  9.66e-5
    mesh-matched, g2      5.68e-3  1.42e-3  3.73e-4  1.22e-4
    vs FEMFFUSION 480, g1 3.25e-3  8.24e-4  2.26e-4  9.66e-5  8.10e-5

Second order down to 240 cells (ratios 3.93/3.67 g1, 3.99/3.81 g2), then a
floor of ~8e-5: a uniform phase offset of 7.9e-5 rad in both groups (best
complex factor 1.000007 + 7.9e-5 i; 1.5e-5 / 2.4e-5 left after it at 960
cells), not diagnosed (module docstring). k_eff, mesh-matched: +0.80/+0.27/
+0.07/+0.02 pcm. Normalizing through the refined static printout instead
gives 0.50/0.75/0.875, i.e. 1 - 2^-r.
"""

import numpy as np
import pytest

from garnet import NoiseSolver, NoiseSource
from garnet.backend import asnumpy
from garnet.benchmarks import build_femffusion_1d_noise
from garnet.benchmarks.femffusion_noise import (DPHI1_REF, DPHI2_REF, K_EFF_DIFFUSION_LADDER,
                                                PHI1_REF, fission_power_scale,
                                                refined_diffusion_reference,
                                                refined_sp3_reference, window_average)


@pytest.mark.parametrize("angular", ["diffusion", "sp3"])
def test_femffusion_1d_2group_noise(angular):
    bench = build_femffusion_1d_noise(cells=60, angular=angular)
    ns = NoiseSolver(bench.grid, bench.materials, bench.material_map,
                     kinetics=bench.kinetics, bc=bench.bc, angular=bench.angular,
                     marshak_vacuum=bench.marshak_vacuum)

    # Static eigenvalue matches FEMFFUSION to ~1 pcm.
    assert abs(ns.k_eff - bench.k_eff_ref) < 5e-5

    res = ns.solve(NoiseSource(d_sigma_a=bench.d_sigma_a),
                   2.0 * np.pi * bench.frequency_hz, tol=1e-10)
    assert res.converged

    # delta-phi scales with the static-flux normalization, which each code sets
    # independently; match it once (least squares on the group-1 static flux)
    # so the absolute complex noise can be compared directly.
    phi1 = asnumpy(ns.flux0[0]).ravel()
    scale = np.dot(bench.static_flux_ref, phi1) / np.dot(phi1, phi1)
    d_flux = res.d_flux_numpy()
    for g in range(2):
        d = scale * d_flux[g].ravel()
        ref = bench.d_flux_ref[g]
        rel_l2 = np.linalg.norm(d - ref) / np.linalg.norm(ref)
        assert rel_l2 < 1e-2                        # FV vs FE, 60-cell mesh
        # Peak amplitude and phase at the perturbation cell -- the source
        # singularity, where the FV/FE difference is largest (measured at 60
        # cells: up to 2.3% amplitude, 0.04 deg; at 120 cells 0.3-1.2%, then
        # flat for the same reason as the L2); the L2 above is the tight metric.
        ip = int(np.argmax(np.abs(ref)))
        assert abs(abs(d[ip]) / abs(ref[ip]) - 1.0) < 0.03
        assert abs(np.degrees(np.angle(d[ip] / ref[ip]))) < 0.1


_CELL_LO = np.arange(60) * 5.0       # the 60 reference cells of 5 cm
_CELL_HI = _CELL_LO + 5.0


def _garnet_diffusion_noise(cells):
    """GARNET diffusion noise on ``cells`` cells: (k_eff, 5 cm averages of the
    static g1 flux, [g1, g2] cell-centred complex flux noise)."""
    b = build_femffusion_1d_noise(cells=cells, angular="diffusion")
    ns = NoiseSolver(b.grid, b.materials, b.material_map, kinetics=b.kinetics, bc=b.bc,
                     angular=b.angular, marshak_vacuum=b.marshak_vacuum)
    res = ns.solve(NoiseSource(d_sigma_a=b.d_sigma_a), 2.0 * np.pi * b.frequency_hz, tol=1e-10)
    assert res.converged
    phi1 = window_average(asnumpy(ns.flux0[0]).ravel(), _CELL_LO, _CELL_HI)
    return ns.k_eff, phi1, [d.ravel() for d in res.d_flux_numpy()]


def _ref(elements):
    """(k, static g1, [dphi g1, g2], window lo, window hi) of a FEMFFUSION reference."""
    if elements == 60:
        return (K_EFF_DIFFUSION_LADDER[60], PHI1_REF, [DPHI1_REF, DPHI2_REF], _CELL_LO, _CELL_HI)
    r = refined_diffusion_reference(elements)
    return r.k_eff, r.static_flux[0], r.d_flux, r.window_lo, r.window_hi


def _rel_l2(garnet, elements):
    """Group-wise relative L2 of GARNET's noise against a FEMFFUSION reference,
    on the reference's windows, after matching the static g1 normalization."""
    _, phi1, d_flux = garnet
    _, phi1_ref, d_ref, lo, hi = _ref(elements)
    scale = np.dot(phi1_ref, phi1) / np.dot(phi1, phi1)
    return np.array([np.linalg.norm(scale * window_average(d_flux[g], lo, hi) - d_ref[g])
                     / np.linalg.norm(d_ref[g]) for g in range(2)])


def test_femffusion_1d_2group_noise_joint_convergence():
    # Diffusion, both groups, GARNET at 60/120/240/480 cells (2 s in all).
    # Tolerances from the measurements in the module docstring: halving the
    # mesh of both codes must cut the difference >= 3x (measured 3.6-4.1x, the
    # second-order 4x), reaching < 1e-4 / 1.3e-4 at 480 (measured 6.8e-5 /
    # 9.6e-5); against the fixed 480-element reference the difference must fall
    # >= 3x per halving down to 240 cells (measured 4.3-4.4x) and >= 2x after
    # (measured 2.8x, nearing that reference's own error, ~4e-5).
    # Deliberate breaks (2026-12-04), group-1 L2 against the 480-element
    # reference at 480 cells, every one fails: the 60-element reference in
    # place of the refined ones -> 1.38e-3 and a 240->480 ratio of 1.09; the
    # printed refined values without the 2^r factor -> 7.0; the 2^r factor but
    # 5 cm cell averages instead of the last sub-element -> 2.6e-2; frequency
    # 1.1 Hz -> 2.0e-3; both neutron velocities +1% -> 2.9e-4 (ratio 1.17);
    # beta_eff +1% -> 9.7e-3; perturbation moved one cell (5 cm) right -> 4.9e-2.
    cells = (60, 120, 240, 480)
    runs = {n: _garnet_diffusion_noise(n) for n in cells}

    matched = np.array([_rel_l2(runs[n], n) for n in cells])         # (4, 2)
    assert np.all(matched[:-1] / matched[1:] >= 3.0), matched
    assert np.all(matched[-1] < [1.0e-4, 1.3e-4]), matched

    fixed = np.array([_rel_l2(runs[n], 480) for n in cells])
    ratios = fixed[:-1] / fixed[1:]
    assert np.all(ratios[:2] >= 3.0) and np.all(ratios[2] >= 2.0), fixed
    assert np.all(fixed[-1] < [1.0e-4, 1.3e-4]), fixed

    # k_eff, mesh-matched: +0.76/+0.20/+0.05/+0.01 pcm (FEMFFUSION prints 0.1 pcm).
    dk = np.array([runs[n][0] - _ref(n)[0] for n in cells])
    assert abs(dk[0]) < 1.0e-5 and abs(dk[-1]) < 1.0e-6, dk


def _garnet_sp3_noise(cells):
    """GARNET SP3 (coupled Marshak) noise on ``cells`` cells: (k_eff, 5 cm
    averages of the static [g1, g2] flux, [g1, g2] cell-centred complex flux noise)."""
    b = build_femffusion_1d_noise(cells=cells, angular="sp3")
    ns = NoiseSolver(b.grid, b.materials, b.material_map, kinetics=b.kinetics, bc=b.bc,
                     angular=b.angular, marshak_vacuum=b.marshak_vacuum)
    res = ns.solve(NoiseSource(d_sigma_a=b.d_sigma_a), 2.0 * np.pi * b.frequency_hz, tol=1e-10)
    assert res.converged
    phi = [window_average(asnumpy(ns.flux0[g]).ravel(), _CELL_LO, _CELL_HI) for g in range(2)]
    return ns.k_eff, phi, [d.ravel() for d in res.d_flux_numpy()]


def _rel_l2_sp3(garnet, elements):
    """Group-wise relative L2 of GARNET's SP3 noise against the Full_SPN reference
    on ``elements`` elements, normalized through FEMFFUSION's power block."""
    _, phi, d_flux = garnet
    ref = refined_sp3_reference(elements)
    scale = fission_power_scale(phi, ref)
    return np.array([np.linalg.norm(scale * window_average(d_flux[g], _CELL_LO, _CELL_HI)
                                    - ref.d_flux[g]) / np.linalg.norm(ref.d_flux[g])
                     for g in range(2)])


def test_femffusion_1d_2group_sp3_noise_joint_convergence():
    # SP3 vs FEMFFUSION Full_SPN, both groups, 60/120/240/480 cells (~5 s).
    # Bounds from the measurements in the module docstring: the first two
    # mesh-matched halvings cut the difference >= 3x (measured 3.67-3.99; the
    # third, 2.37/3.06, meets the ~8e-5 phase floor and is not asserted), and at
    # 480 cells it is < 1.5e-4 / 1.8e-4 (measured 9.7e-5 / 1.22e-4); against the
    # fixed 480-element reference the first two halvings also cut >= 3x
    # (measured 3.54-3.95).
    # Deliberate breaks (2026-12-07), each fails: both neutron velocities +1%
    # -> 2.3e-4 at 480 and a 120->240 ratio of 2.79 (the weakest, 1.55x the
    # 480 bound); frequency 1.1 Hz -> 2.0e-3 (21x); beta +1% -> 9.7e-3 (100x);
    # perturbation one cell right -> 5.0e-2 (514x); the 60-element reference
    # for every mesh -> 120->240 ratio 2.09 and 3.7e-4 / 1.1e-3 at 480;
    # normalizing through FEMFFUSION's refined static printout -> 0.875.
    cells = (60, 120, 240, 480)
    runs = {n: _garnet_sp3_noise(n) for n in cells}

    matched = np.array([_rel_l2_sp3(runs[n], n) for n in cells])     # (4, 2)
    assert np.all(matched[:2] / matched[1:3] >= 3.0), matched
    assert np.all(matched[-1] < [1.5e-4, 1.8e-4]), matched

    fixed = np.array([_rel_l2_sp3(runs[n], 480) for n in cells])
    assert np.all(fixed[:2] / fixed[1:3] >= 3.0), fixed

    # k_eff, mesh-matched: +0.80/+0.27/+0.07/+0.02 pcm (FEMFFUSION prints 0.01 pcm).
    dk = np.array([runs[n][0] - refined_sp3_reference(n).k_eff for n in cells])
    assert abs(dk[0]) < 1.5e-5 and abs(dk[-1]) < 1.0e-6, dk
