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

Refining garnet alone (benchmark-results/vv-neutron-noise, 2026-12-04; garnet
interpolated linearly to the 60 reference points) halves the group-1 L2 to
2.0e-3 (diffusion) / 9.3e-4 (SP3) at 120 cells, and it then stays flat at 240
and 480 cells (1.99e-3 / 9.0e-4). The plateau is the discretization error of
the reference itself, which is a single FEMFFUSION solve on 60 elements, so
joint convergence of the two codes is NOT demonstrated here; that needs refined
FEMFFUSION references (120, 240 elements).
"""

import numpy as np
import pytest

from garnet import NoiseSolver, NoiseSource
from garnet.backend import asnumpy
from garnet.benchmarks import build_femffusion_1d_noise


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
