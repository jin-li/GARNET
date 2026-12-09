"""2D HP-MR core model: geometry rasterization, symmetry, drum worth.

Cross sections are placeholders, so these tests pin behaviour (counts,
symmetry, orderings, mesh stability) and the converged all-drum worth of this
placeholder model, not a physical reactivity.
"""

import numpy as np
import pytest

from garnet.benchmarks.hpmr import (DRUM_ABSORBER, FUEL, MATERIAL_NAMES,
                                   _placeholder_materials, build_hpmr2d)
from garnet.tri import TriDiffusionEigenSolver

TOL = dict(tol_k=1e-8, tol_source=1e-7)

# All-drum worth (1/k(0 deg) - 1/k(180 deg)) * 1e5 of the 2-D placeholder core,
# mesh-converged with the exact-area polar absorber (V&V report
# vv/verification/code-to-code/hpmr, ladder2d.json, one CPU thread, tol_k=1e-8):
#   polar  refine  4 / 6 / 8 / 12 / 16 : 2648.9 / 2705.3 / 2720.7 / 2715.2 / 2713.7
#   raster refine  4 / 6 / 8 / 12 / 16 : 1953.2 / 2688.4 / 2661.8 / 2678.4 / 2692.2
# The polar values from refine 6 on lie within 9 pcm of the refine-16 value; the
# raster's centroid staircase (absorber area -3.3% at refine 4, +29% at 6, +34%
# at 8) puts it 761 pcm low at refine 4.
HPMR2D_DRUM_WORTH_PCM = 2714.0
# Tolerance: ~6x the measured refine-6 polar error (-8.7 pcm) and ~3x the
# refine-6..16 spread (15 pcm), so it absorbs mesh and solver-tolerance noise
# but rejects the refine-4 raster (-761 pcm) and even the refine-4 polar (-65).
# The worth of the near-black arc is only weakly sensitive to its area and
# cross section (measured at refine 6: area x0.90 -> -29 pcm, absorber XS x0.80
# -> -43 pcm), so this pins the worth level, not the arc data; the exact arc
# area is checked in tests/verification/test_drum_absorber.py.
WORTH_TOL_PCM = 50.0


def _k(refine, drum_angle_deg, materials=None):
    p = build_hpmr2d(refine=refine, drum_angle_deg=drum_angle_deg,
                     materials=materials)
    res = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map,
                                  active=p.active, mask_bc=p.mask_bc,
                                  device="cpu").solve(**TOL)
    assert res.converged
    return res.k_eff


def test_geometry_counts():
    r = 4
    p = build_hpmr2d(refine=r)
    # 30 assemblies, each exactly 6 r^2 body-fitted triangles
    assert int((p.material_map == FUEL).sum()) == 30 * 6 * r * r
    # some absorber is rasterized on every drum
    assert int((p.material_map == DRUM_ABSORBER).sum()) >= 12
    # the active mask keeps the required one-cell void border
    act = p.active
    assert not (act[0].any() or act[-1].any() or act[:, 0].any() or act[:, -1].any())


def test_refine_below_absorber_resolution_raises():
    with pytest.raises(ValueError, match="refine >= 4"):
        build_hpmr2d(refine=2)


def test_wrong_material_count_raises():
    with pytest.raises(ValueError, match="expected 6 materials"):
        build_hpmr2d(refine=4, materials=_placeholder_materials()[:3])


def test_drum_rotation_worth_is_monotone():
    # Convention: 0 = arcs at the core centre (inserted), 180 = outward
    # (withdrawn). Withdrawing the arcs removes negative reactivity, so k rises
    # monotonically: k(0) < k(90) < k(180). Exact-area polar arc at refine 6.
    k0, k90, k180 = (_k_polar(6, a) for a in (0.0, 90.0, 180.0))
    assert k0 < k90 < k180
    worth_pcm = (1 / k0 - 1 / k180) * 1e5    # magnitude of the insertion worth
    # measured 2705.3 pcm (-8.7 vs the converged reference; see WORTH_TOL_PCM)
    assert worth_pcm == pytest.approx(HPMR2D_DRUM_WORTH_PCM, abs=WORTH_TOL_PCM)


def test_worth_reference_rejects_raster_staircase():
    # Negative control for the reference check above: the centroid raster at
    # refine 4 (the absorber the worth tests used before) misses the converged
    # worth by ~761 pcm (measured 1953.2 pcm), 15x the tolerance.
    worth_pcm = (1 / _k(4, 0.0) - 1 / _k(4, 180.0)) * 1e5
    assert abs(worth_pcm - HPMR2D_DRUM_WORTH_PCM) > 10 * WORTH_TOL_PCM


# Spread allowed within a symmetry class of single-withdrawn-drum cores.
# Measured 4.4e-16 (both classes, raster refine 4, tol_k 1e-8): the symmetric
# images run the same iteration to round-off, so 1e-13 is 200x that floor.
SYMMETRY_TOL = 1e-13


def test_single_drum_symmetry_classes():
    """One drum withdrawn (180 deg), the other 11 inserted, for each drum.

    The core's 6-fold rotation (with its mirrors) maps the 12 drum sites onto
    two classes of 6: the ring-3 corners (drums 1-6) and the ring-4 mid-edges
    (drums 7-12). Within a class the 6 cores are images of each other, so k
    must agree to round-off; the two classes are different cores and must not.

    Measured (2026-12-04): spread 4.4e-16 in each class; corner drum worth
    207.5 pcm, mid-edge 174.2 pcm against all drums in, so the classes differ
    by 33.2 pcm. Broken on purpose: each drum's arc azimuth measured from
    atan2(x, y) instead of atan2(y, x) (a transposed frame that keeps the
    point symmetry) spreads the classes by 4.8e-3 and 1.7e-3, 1e10 times the
    tolerance, while the former check (drum 1 against its diametral opposite,
    drum 4) still passed it exactly (difference 0.0). Assigning the angles to
    the drums in reversed order swaps the classes and fails the ordering.
    """
    ks = []
    for d in range(12):
        a = np.zeros(12)
        a[d] = 180.0
        ks.append(_k(4, a))
    ks = np.array(ks)
    assert np.ptp(ks[:6]) < SYMMETRY_TOL
    assert np.ptp(ks[6:]) < SYMMETRY_TOL
    # not a no-op: the classes differ (33 pcm) and the corner drum is worth more
    assert 1e5 * (ks[:6].mean() - ks[6:].mean()) > 20.0
    # and withdrawing any one drum raises k (174-207 pcm)
    assert 1e5 * (ks.min() - _k(4, 0.0)) > 100.0


def test_scalar_angle_broadcasts():
    assert _k(4, 90.0) == pytest.approx(_k(4, np.full(12, 90.0)), abs=1e-12)


def test_k_stable_under_refinement():
    """Drums-out (180 deg) k moves less than 40 pcm from refine 4 to 6.

    Measured (2026-12-04, raster absorber): k = 1.0303722 / 1.0300579 /
    1.0303074 / 1.0304576 at refine 4 / 6 / 8 / 12, i.e. -31.4 pcm from 4 to
    6 and within 8.6 pcm of refine 4 at 8 and 12. The sequence is not
    monotone -- the centroid staircase of the arc (area -3.3 % at refine 4,
    +29 % at 6) dominates over the O(h^2) diffusion error -- so the refine-6
    value is the largest excursion and the bound is that excursion plus the
    8.6 pcm of the finer meshes. The former bound (100 pcm) let a 2.5 %
    cell-size error through. Broken on purpose: a triangle side 1 % too small
    at refine 6 moves k by -57.6 pcm (1.4x the bound); 0.5 % by -44.4 pcm.
    """
    assert abs(_k(4, 180.0) - _k(6, 180.0)) < 40e-5


def _k_polar(refine, drum_angle_deg, samples=10):
    p = build_hpmr2d(refine=refine, drum_angle_deg=drum_angle_deg,
                     absorber="polar", samples=samples)
    res = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map,
                                  active=p.active, mask_bc=p.mask_bc,
                                  mix_material=p.mix_material,
                                  mix_weight=p.mix_weight, device="cpu").solve(**TOL)
    assert res.converged
    return res.k_eff


def test_polar_builds_below_raster_floor():
    # The volume-mixing path represents the arc as an area fraction, so it works
    # below the raster's refine>=4 floor (where the annulus is sub-cell).
    p = build_hpmr2d(refine=2, drum_angle_deg=120.0, absorber="polar")
    assert p.mix_material is not None and p.mix_weight is not None
    assert p.mix_material.shape == p.material_map.shape
    w = p.mix_weight
    assert w.min() >= 0.0 and w.max() <= 1.0
    assert int((w > 0).sum()) >= 12            # absorber present on every drum
    # weight>0 exactly where a mix material is set
    assert np.array_equal((w > 0), (p.mix_material == DRUM_ABSORBER))


def test_polar_worth_ordering_and_symmetry():
    k0, k90, k180 = (_k_polar(4, a) for a in (0.0, 90.0, 180.0))
    assert k0 < k90 < k180                     # 0 = inserted (arcs at core) = min k
    # refine 4 is still 65 pcm under-resolved (measured 2648.9 pcm); the
    # reference worth is asserted at refine 6 in test_drum_rotation_worth_is_monotone.
    assert (1 / k0 - 1 / k180) * 1e5 > 500
    a, b = np.zeros(12), np.zeros(12)
    a[0], b[3] = 180.0, 180.0                  # a drum and its diametral opposite
    assert _k_polar(4, a) == pytest.approx(_k_polar(4, b), abs=1e-9)


def test_polar_worth_curve_smoother_than_raster():
    # Sweep the drum angle finely at a coarse mesh, where the raster staircases:
    # some adjacent angles flip no cells (dead steps) while others jump. The
    # polar area fraction changes every step, so its largest single-step
    # reactivity jump is smaller than the raster's.
    angles = np.arange(80.0, 141.0, 10.0)      # 60 deg sweep, steepest region
    def worth(fn):
        k = np.array([fn(4, a) for a in angles])
        return (1.0 / k - 1.0 / k[0]) * 1e5
    raster_steps = np.abs(np.diff(worth(_k)))
    polar_steps = np.abs(np.diff(worth(_k_polar)))
    assert polar_steps.max() < raster_steps.max()


def test_3d_polar_absorber_extrudes_from_2d():
    from garnet.benchmarks.hpmr import build_hpmr3d
    p2 = build_hpmr2d(refine=4, drum_angle_deg=120.0, absorber="polar")
    p3 = build_hpmr3d(refine=4, nz=10, drum_angle_deg=120.0, absorber="polar")
    assert p3.mix_material is not None
    assert p3.mix_material.shape == p3.material_map.shape
    mw = p3.mix_weight
    # drums run the full height, so the mix is z-invariant and every layer is
    # exactly the 2D mix.
    assert np.all(mw == mw[..., :1])
    assert np.array_equal(mw[..., 0], p2.mix_weight)
    assert np.array_equal(p3.mix_material[..., 0], p2.mix_material)


def _solve3d_polar(refine, nz, angle):
    from garnet.benchmarks.hpmr import build_hpmr3d
    p = build_hpmr3d(refine=refine, nz=nz, drum_angle_deg=angle, absorber="polar")
    r = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map,
                                active=p.active, mask_bc=p.mask_bc, bc=p.bc,
                                mix_material=p.mix_material,
                                mix_weight=p.mix_weight, device="cpu").solve(
        tol_k=1e-7, tol_source=1e-6)
    assert r.converged
    return p, r


@pytest.fixture(scope="module")
def hpmr3d_polar_r4():
    """3-D polar-arc core at refine 4, nz 10: (problem_out, result_out, result_in)."""
    p_out, r_out = _solve3d_polar(4, 10, 180.0)  # 180 = arcs out (withdrawn)
    _, r_in = _solve3d_polar(4, 10, 0.0)         # 0 = arcs at the core (inserted)
    return p_out, r_out, r_in


def test_3d_polar_worth_resolved_at_coarse_mesh(hpmr3d_polar_r4):
    # Cheap guard for the 3-D worth. Measured 2658.4 pcm at refine 4, nz 10:
    # -56 pcm from the converged 2-D worth, the same radial under-resolution as
    # the 2-D refine-4 polar (-65). Bound 100 pcm; the refine-4 raster (1954.7
    # pcm in 3-D) misses it by 7x. The 50 pcm reference check is the slow
    # refine-6 test below.
    _, r_out, r_in = hpmr3d_polar_r4
    assert r_out.k_eff > r_in.k_eff
    worth_pcm = (1 / r_in.k_eff - 1 / r_out.k_eff) * 1e5
    assert worth_pcm == pytest.approx(HPMR2D_DRUM_WORTH_PCM, abs=2 * WORTH_TOL_PCM)


@pytest.mark.slow
def test_3d_polar_worth_matches_2d_reference():
    # The drums and arcs run the full height and the axial reflector is
    # drum-free, so the all-drum worth stays close to the 2-D value. Measured at
    # refine 6: 2716.2 pcm (nz 10, +2.2) and 2712.3 pcm (nz 20, -1.7). ~30 s.
    _, r_out = _solve3d_polar(6, 10, 180.0)
    _, r_in = _solve3d_polar(6, 10, 0.0)
    worth_pcm = (1 / r_in.k_eff - 1 / r_out.k_eff) * 1e5
    assert worth_pcm == pytest.approx(HPMR2D_DRUM_WORTH_PCM, abs=WORTH_TOL_PCM)


def test_3d_geometry_counts():
    from garnet.benchmarks.hpmr import AXIAL_REFLECTOR, build_hpmr3d
    r, nz = 4, 10
    p2, p3 = build_hpmr2d(refine=r), build_hpmr3d(refine=r, nz=nz)
    assert p3.grid.shape == p2.grid.shape + (nz,)
    assert p3.grid.dz == pytest.approx(20.0)
    n_fuel_2d = int((p2.material_map == FUEL).sum())
    # fuel spans the central 160/200 of the height; axial Be replaces fuel and
    # the central cell in the outer layers
    assert int((p3.material_map == FUEL).sum()) == n_fuel_2d * (nz * 8 // 10)
    assert int((p3.material_map == AXIAL_REFLECTOR).sum()) == \
        (n_fuel_2d + int((p2.material_map == 2).sum())) * (nz * 2 // 10)
    # drums and their arcs run the full height
    assert int((p3.material_map == DRUM_ABSORBER).sum()) == \
        int((p2.material_map == DRUM_ABSORBER).sum()) * nz


def test_3d_nz_alignment_and_material_count_raise():
    from garnet.benchmarks.hpmr import build_hpmr3d, _placeholder_materials
    with pytest.raises(ValueError, match="multiple of 10"):
        build_hpmr3d(refine=4, nz=12)
    with pytest.raises(ValueError, match="expected 7 materials"):
        build_hpmr3d(refine=4, nz=10, materials=_placeholder_materials())


def test_3d_axial_leakage_worth_and_symmetry(hpmr3d_polar_r4):
    p_out, r_out, r_in = hpmr3d_polar_r4         # polar arcs, refine 4, nz 10
    # axial leakage: 3D k below the 2D radial slice, but well above shutdown
    assert r_out.k_eff < _k_polar(4, 180.0)
    assert r_out.k_eff > 1.0
    # drums still worth thousands of pcm in 3D
    assert (1 / r_in.k_eff - 1 / r_out.k_eff) * 1e5 > 500
    # thermal flux in the fuel: symmetric about the midplane, peaked there
    fuel = p_out.material_map == FUEL
    prof = (r_out.flux_numpy[1] * fuel).sum(axis=(0, 1, 2))
    prof = prof[prof > 0]
    np.testing.assert_allclose(prof, prof[::-1], rtol=1e-6)
    assert prof.argmax() in (len(prof) // 2 - 1, len(prof) // 2)


def test_custom_materials_swap_in():
    # The materials hook accepts a replacement set ordered as MATERIAL_NAMES
    # (this is how SPH-corrected FEMFFUSION constants will enter).
    mats = _placeholder_materials()
    assert len(mats) == len(MATERIAL_NAMES)
    k_ref = _k(4, 0.0)
    from garnet.materials import Material
    f = mats[FUEL]
    mats[FUEL] = Material(name="fuel+10%", diffusion=f.diffusion,
                          sigma_a=f.sigma_a, nu_sigma_f=1.1 * f.nu_sigma_f,
                          sigma_s=f.sigma_s, chi=f.chi)
    assert _k(4, 0.0, materials=mats) > k_ref


def test_smeared_drum_is_one_material_per_hex():
    # absorber="smeared" is the hex-homogenized core: no arc cells, every drum
    # hex is the DRUM_BE slot, and that slot holds the area-weighted mix.
    import math
    from garnet.benchmarks.hpmr import (DRUM_ABSORBER_INNER, DRUM_ARC_AREA_FRACTION,
                                        DRUM_BE, DRUM_RADIUS, PITCH)
    r = 2                                        # below the raster's floor
    p = build_hpmr2d(refine=r, absorber="smeared")
    assert not (p.material_map == DRUM_ABSORBER).any()
    assert p.mix_material is None and p.mix_weight is None
    # 12 complete drum hexes of 6 r^2 triangles
    assert int((p.material_map == DRUM_BE).sum()) == 12 * 6 * r * r
    # smeared absorber area over the 12 drums is exactly 12 arcs
    hex_area = math.sqrt(3.0) / 2.0 * PITCH ** 2
    arc_area = math.pi / 4.0 * (DRUM_RADIUS ** 2 - DRUM_ABSORBER_INNER ** 2)
    assert 12 * hex_area * DRUM_ARC_AREA_FRACTION == pytest.approx(12 * arc_area, rel=1e-14)
    base = _placeholder_materials()
    f = DRUM_ARC_AREA_FRACTION
    mix = p.materials[DRUM_BE]
    for key in ("sigma_a", "sigma_t", "sigma_s"):
        expect = (1 - f) * getattr(base[DRUM_BE], key) + f * getattr(base[DRUM_ABSORBER], key)
        np.testing.assert_allclose(getattr(mix, key), expect, rtol=1e-14)
    np.testing.assert_allclose(mix.diffusion, 1.0 / (3.0 * mix.sigma_t), rtol=1e-14)


def test_3d_smeared_drums_are_rotation_invariant():
    from garnet.benchmarks.hpmr import DRUM_BE, build_hpmr3d
    p0 = build_hpmr3d(refine=2, nz=10, drum_angle_deg=0.0, absorber="smeared")
    p1 = build_hpmr3d(refine=2, nz=10, drum_angle_deg=150.0, absorber="smeared")
    assert np.array_equal(p0.material_map, p1.material_map)
    assert p0.materials[DRUM_BE].name == "drum_smeared"
    res = TriDiffusionEigenSolver(p0.grid, p0.materials, p0.material_map,
                                  active=p0.active, mask_bc=p0.mask_bc, bc=p0.bc,
                                  device="cpu").solve(tol_k=1e-7, tol_source=1e-6)
    assert res.converged and 0.9 < res.k_eff < 1.1
