"""Dall'Osso PHYSOR 2014 1D slab: paper comparison and same-grid reference-factor checks."""
import numpy as np
import pytest

from examples.dallosso_1d_reference import (PUBLISHED_K, PUBLISHED_NODE_POWER, analytical_k,
                                            reference_factor_comparison, run)

# The paper's k comes from a fine-difference solve with about 1.05 cm cells
# (20 per 21 cm assembly). Our mesh-converged k is +6.9 pcm above it. Measured
# on this problem, the FV k moves by -19.2 pcm (70 cells, 1.05 cm, gap smeared
# by cell centre) to +0.8 pcm (140 cells, 0.525 cm) from the converged value,
# so a 10 pcm tolerance covers the paper's discretisation error. The old
# zoning (low-Pu MOX inside) misses by -861.9 pcm (FV, dx = 0.13125 cm),
# one periphery swapped by +256 pcm, gap as baffle by +26.8 pcm, a reflective
# right edge by +21.6 pcm (shooting: Marshak vacuum right edge +11.5 pcm).
PAPER_K_TOL = 1e-4
# Paper powers are given to 3 decimals and use Sigma_f; we compare
# nu*Sigma_f production. Measured max difference 0.0006 at dx = 0.13125 cm;
# old zoning 0.18, one periphery swapped 0.076, gap as baffle 0.012.
PAPER_POWER_TOL = 2e-3


def test_heterogeneous_dallosso_converges_to_paper():
    exact = analytical_k()
    assert exact == pytest.approx(1.04131905142, abs=1e-10)
    assert abs(exact - PUBLISHED_K) < PAPER_K_TOL
    results = [run(n) for n in (1, 2, 4)]
    assert all(r['relative_eigen_residual'] < 1e-8 for r in results)
    differences = [results[i+1]['k'] - results[i]['k'] for i in (0, 1)]
    assert 3.6 < differences[0] / differences[1] < 4.3
    assert abs(results[-1]['k'] - exact) < abs(results[0]['k'] - exact) / 12
    assert results[-1]['k'] == pytest.approx(1.04131957, abs=3e-8)
    assert abs(results[-1]['k'] - PUBLISHED_K) < PAPER_K_TOL
    power = np.array(results[-1]['normalized_fission_production'])
    assert np.max(np.abs(power - PUBLISHED_NODE_POWER)) < PAPER_POWER_TOL


@pytest.mark.parametrize('n', [1, 2])
def test_two_group_reference_factor_equivalence(n):
    result = reference_factor_comparison(n)
    baseline, corrected = result['runs']
    # Without factors the homogenization error is +83 pcm and 3.3% node flux.
    assert abs(baseline['delta_k_pcm']) > 50
    assert baseline['max_region_flux_relative_error'] > .03
    assert abs(corrected['delta_k_pcm']) < 1e-4
    assert corrected['max_region_flux_relative_error'] < 1e-8
    assert corrected['max_interface_current_absolute_error'] < 1e-8
