"""2D VVER-440 hexagonal core (Chao & Shatilla) against the FEMFFUSION
diffusion reference, on both geometry treatments.

The body-fitted triangular mesh (6 r^2 cells/assembly) and the unstructured
Gmsh mesh (FEMFFUSION's own VVER440.msh, when a checkout is present) must
both land near K_REFERENCE; the bulk transient exercises the tri operator
inside TransientSolver.

K_REFERENCE = 1.003441 is FEMFFUSION's converged value (FE degree 3-5 and up
to 3 refinements agree to 0.1 pcm; ladder in garnet/benchmarks/vver440.py).
Until 2026-12-04 the reference was the unrefined FE3 solve 1.00349
(K_FE3_R0), 4.9 pcm higher; that shift is below what these mesh-limited
tolerances resolve (re-measured against both, see the test comments).
"""

import numpy as np
import pytest

from garnet.benchmarks import build_vver440
from garnet.benchmarks.vver440 import K_REFERENCE
from garnet.tri import TriDiffusionEigenSolver
from tests._femffusion import femffusion_path, requires_femffusion


def test_vver440_triangular_geometry_and_k():
    # build_vver440 returns the corrected hexagonal geometry on a body-fitted
    # triangular mesh. k converges to the converged FEMFFUSION reference
    # 1.003441: -105.9/-87.1/-32.0/-9.0 pcm at refine 1/2/4/8 (2026-12-04;
    # -110.8/-92.0/-36.9/-13.9 against the former 1.00349). (The old
    # hand-placed hex was a sheared parallelogram, ~1900 pcm off; a later
    # placement that shifted odd rows a full pitch sat at ~-420 pcm and did not
    # converge.) Tolerance 150 pcm = 1.4x the refine-1 discretization error
    # (was 250 pcm); it cannot see the 4.9 pcm reference change.
    p = build_vver440(refine=1)
    assert int(p.active.sum()) == 421 * 6            # 6 triangles per assembly
    res = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, active=p.active,
                                  mask_bc=p.mask_bc, device="cpu").solve(tol_k=1e-8, tol_source=1e-7)
    assert res.converged
    assert res.k_eff == pytest.approx(K_REFERENCE, abs=1.5e-3)


def test_vver440_triangular_k_converges_to_femffusion():
    # Refine 1 -> 2 -> 4: the error against the converged FEMFFUSION k must
    # shrink monotonically from below and reach |k - k_ref| < 40 pcm at refine 4
    # (measured -105.9 / -87.1 / -32.0 pcm; 6 s on one thread). Deliberate
    # breaks (2026-12-04): reference = FEMFFUSION's PARCS-deck k 1.009703 ->
    # -658 pcm at refine 4, fails; thermal nuSigma_f of fuel 1 +1% -> refine-4
    # error +149 pcm, fails here (the 150 pcm refine-1 test still passes);
    # fuel-2 thermal absorption +1% -> -278 pcm, both tests fail. The former
    # reference 1.00349 still passes (-36.9 pcm): a 5 pcm shift is below what
    # this mesh range resolves.
    errs = []
    for refine in (1, 2, 4):
        p = build_vver440(refine=refine)
        res = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, active=p.active,
                                      mask_bc=p.mask_bc, device="cpu").solve(tol_k=1e-8,
                                                                             tol_source=1e-7)
        assert res.converged
        errs.append(res.k_eff - K_REFERENCE)
    assert errs[0] < errs[1] < errs[2] < 0.0          # monotone, from below
    assert abs(errs[2]) < 4.0e-4                      # refine 4: within 40 pcm


def test_vver440_map_is_60_degree_symmetric():
    # The placed core must be a regular hexagon: invariant under a 60-degree
    # rotation about the central assembly, outline and materials alike. The
    # only intended asymmetry is material 8, a copy of control assembly 5 on
    # two of the six ring positions (perturbed by the ramp_hex transient).
    from garnet.benchmarks.vver440 import _hex_sites
    from garnet.hexraster import hex_site_xy
    sites = _hex_sites()
    assert len(sites) == 421
    xy = {rc: np.array(hex_site_xy(*rc, 1.0)) for rc in sites}
    centre = np.mean(list(xy.values()), axis=0)
    centre_site = [rc for rc, p in xy.items() if np.allclose(p, centre, atol=1e-9)]
    assert len(centre_site) == 1 and sites[centre_site[0]] == 5
    key = lambda p: (round(2 * p[0]), round(2 * p[1] / np.sqrt(3)))   # half-pitch lattice units
    rot60 = np.array([[0.5, -np.sqrt(3) / 2], [np.sqrt(3) / 2, 0.5]])
    mat = {rc: 5 if m == 8 else m for rc, m in sites.items()}
    placed = {key(p - centre): mat[rc] for rc, p in xy.items()}
    rotated = {key(rot60 @ (p - centre)): mat[rc] for rc, p in xy.items()}
    assert rotated == placed


def test_vver440_bulk_transient():
    # A distributed +0.1$ step (material 1) far below prompt-critical: a benign,
    # well-resolved transient with a prompt jump and slow delayed rise to ~1.1.
    from garnet import TransientSolver
    from garnet.tri import TriGroupOperator
    p = build_vver440(refine=1, perturbation="bulk")
    res = TransientSolver(p.grid, p.problem_at, p.kinetics, active=p.active,
                          mask_bc=p.mask_bc, device="cpu",
                          group_operator=TriGroupOperator,
                          eig_solver=TriDiffusionEigenSolver).solve(t_end=1.0, dt=0.02)
    P = np.asarray(res.power)
    assert P[-1] == pytest.approx(P.max(), rel=1e-6)  # monotone rise, no peak/relax
    assert 1.08 < P[-1] < 1.20                        # ~0.1$ delayed-supercritical rise


# --- the original Chao & Shatilla problem: published k and assembly powers -----
#
# build_vver440(xs="chao-shatilla"): the same map with the five original
# compositions (Fayez, UPV PhD thesis, riunet 10251/65353, section 2.3.6, Table
# 2.15), against the published reference of that thesis: k = 1.00970 (its
# reference [74], Chao & Shatilla 1995) and the 1/12-sector assembly powers of
# Fig. 2.15 (CHAO_SHATILLA_SECTOR_POWER: Fayez FEM p = 6 and the reference
# column). GARNET converges to the REFERENCE column at second order (max / RMS
# over the 35 fissile sector assemblies, measured 2026-12-07):
#
#   refine   k - 1.00970   vs reference          vs Fayez p = 6
#     4       -29.6 pcm    1.81 % / 0.87 %       1.71 % / 0.83 %
#     8        -8.0 pcm    0.456 % / 0.226 %     0.393 % / 0.196 %
#    16        -1.7 pcm    0.073 % / 0.041 %     0.212 % / 0.093 %
#
# while against Fayez's column it stalls at ~0.2 % (his own Table 2.16 gives
# 0.22 % max between the two columns). Weighting GARNET's power by nuSigma_f
# instead of Sigma_f moves it TOWARDS Fayez's column (0.137 % / 0.066 % at
# refine 16), so his p = 6 map may be nu-weighted: hypothesis, not checked.
# Hence the reference column, with Sigma_f weighting (kappa_fission).


def _chao_shatilla(refine):
    from garnet.benchmarks.vver440 import (CHAO_SHATILLA_SECTOR_POWER, K_CHAO_SHATILLA,  # noqa: F401
                                           chao_shatilla_sector_sites, vver440_assembly_powers)
    p = build_vver440(refine=refine, xs="chao-shatilla")
    res = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, active=p.active,
                                  mask_bc=p.mask_bc, device="cpu").solve(tol_k=1e-9, tol_source=1e-8)
    assert res.converged
    ap = vver440_assembly_powers(p, res.flux_numpy, refine)
    e = np.array([ap[rc] / ref - 1.0 for rc, (_, _, ref) in chao_shatilla_sector_sites() if ref > 0])
    assert e.size == 35
    return res.k_eff - K_CHAO_SHATILLA, float(np.abs(e).max()), float(np.sqrt((e ** 2).mean()))


def test_vver440_chao_shatilla_k_and_assembly_powers():
    # Refine 4 and 8 (~25 s). Bounds = refine-8 measurement + ~10 % (table
    # above): |dk| < 9 pcm, max < 0.50 %, RMS < 0.25 %; refine 4 -> 8 cuts the
    # max error >= 3x (measured 4.0x). Deliberate breaks at refine 8
    # (2026-12-07), each fails: fuel types 1 and 2 swapped (-200 pcm, 42 %
    # max); fuel-3 thermal nuSigma_f +1 % (+295 pcm, 10 %); the default
    # FEMFFUSION data (-636 pcm, 5.3 %); the control positions counted in the
    # power mean (2.5 %, 5x); the figure read one site outward (67 %).
    # Weighting the power by nuSigma_f instead of Sigma_f is NOT caught here
    # (0.62 % / 0.32 %, 1.2-1.3x the bounds): see the slow refine-16 test.
    dk4, mx4, _ = _chao_shatilla(4)
    dk8, mx8, rms8 = _chao_shatilla(8)
    assert abs(dk8) < 9.0e-5, dk8
    assert mx8 < 0.0050 and rms8 < 0.0025, (mx8, rms8)
    assert mx4 / mx8 >= 3.0, (mx4, mx8)
    assert abs(dk8) < abs(dk4), (dk4, dk8)


@pytest.mark.slow
def test_vver440_chao_shatilla_assembly_powers_refine16():
    # Refine 16 (~4 min on 3 CPU threads): |dk| < 2 pcm (measured -1.7), max <
    # 0.08 % and RMS < 0.045 % against the reference column (measured 0.073 % /
    # 0.041 %). Here nuSigma_f weighting fails by 3.3x on the max (0.263 %),
    # the control positions in the mean by 26x (2.12 %).
    dk, mx, rms = _chao_shatilla(16)
    assert abs(dk) < 2.0e-5, dk
    assert mx < 0.0008 and rms < 0.00045, (mx, rms)


_MSH_REL = "examples/2D_VVER440/VVER440.msh"
_MSH = femffusion_path(_MSH_REL)


@requires_femffusion(_MSH_REL)
def test_vver440_msh_matches_femffusion():
    from garnet.benchmarks.vver440 import build_vver440_msh
    from garnet.mesh import UnstructuredDiffusionSolver
    mesh, mats, cm, alpha = build_vver440_msh(_MSH)
    assert mesh.n_cells == 1263
    res = UnstructuredDiffusionSolver(mesh, mats, cm, alpha).solve(tol_k=1e-7)
    assert res.k_eff == pytest.approx(K_REFERENCE, abs=1e-3)   # FEMFFUSION, converged (not re-measured: no checkout here)


@requires_femffusion(_MSH_REL)
def test_vver440_msh_converges_on_keff_with_loose_source_tolerance():
    # Regression for the adaptive inner-CG tolerance: converging on k_eff alone
    # (a loose source-shape tolerance) must still tighten the inner solve with the
    # outer residual, so k reaches the right eigenvalue. An earlier version tied
    # the inner tol to tol_source, which pinned it loose here and let Anderson
    # drift to a wrong k (+26 pcm) without converging.
    from garnet.benchmarks.vver440 import build_vver440_msh
    from garnet.mesh import UnstructuredDiffusionSolver
    mesh, mats, cm, alpha = build_vver440_msh(_MSH)
    k_ref = UnstructuredDiffusionSolver(mesh, mats, cm, alpha).solve(
        tol_k=1e-9, tol_source=1e-8).k_eff                       # fully converged
    loose = UnstructuredDiffusionSolver(mesh, mats, cm, alpha).solve(
        tol_k=1e-6, tol_source=1e9, max_outer=400)               # converge on k only
    assert loose.converged                                       # not stalled at max_outer
    assert loose.k_eff == pytest.approx(k_ref, abs=5e-5)         # right eigenvalue, no drift
