"""The vectorized rasterizer and drum-mix search equal the former scalar loops.

``rasterize_hex_sites``, ``_drum_absorber_mix`` (HexLattice) and the HP-MR
``absorber_fraction_map`` were per-cell Python loops; they now locate cells
and candidate drum cells with array operations (model-API overhead study,
2026-12-07: HexLattice.build 0.69 -> 0.27 s at refine 12, HP-MR polar
build 0.78 -> 0.30 s at refine 8). The former loops are kept here as the
reference and must be reproduced bit for bit, including the order in which
the ``paint`` callback sees the cells. A deliberately broken variant (the
two triangles' centroids swapped) must differ.
"""

import math

import numpy as np
import pytest

import garnet.hexraster as hr
from garnet import HexLattice, Material, PWR_TWO_GROUP
from garnet.benchmarks import hpmr
from garnet.hexraster import TriRaster, hex_round, rasterize_hex_sites
from garnet.model import _drum_absorber_mix, annular_sector_fraction

_SQRT3 = math.sqrt(3.0)
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
ABS = Material(name="b4c", diffusion=[1.0, 0.3], sigma_a=[0.05, 0.5],
               nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.01], [0.0, 0.0]])


def scalar_rasterize(site_material, pitch, refine, paint=None, swap=False):
    """The former rasterize_hex_sites loop (``swap`` breaks it on purpose)."""
    r = int(refine)
    h = pitch / (_SQRT3 * r)
    av = np.array([h * _SQRT3 / 2, h * 0.5])
    bv = np.array([0.0, h])
    RC = list(site_material)
    imin = min(R - C for R, C in RC); imax = max(R - C for R, C in RC)
    jmin = min(R + 2 * C for R, C in RC); jmax = max(R + 2 * C for R, C in RC)
    i0 = r * imin - 2 * r; j0 = r * jmin - 2 * r
    ni = r * imax + 2 * r - i0 + 1; nj = r * jmax + 2 * r - j0 + 1
    out = np.zeros((ni, nj, 2), dtype=np.int64)
    thirds = ((0, 2.0 / 3.0), (1, 1.0 / 3.0)) if swap else ((0, 1.0 / 3.0), (1, 2.0 / 3.0))
    for a in range(ni):
        for b in range(nj):
            O = (i0 + a) * bv + (j0 + b) * av
            for t, f in thirds:
                cx, cy = O + (av + bv) * f
                Rf = cy / (pitch * _SQRT3 / 2)
                C, R = hex_round(cx / pitch - Rf / 2, Rf)
                mid = site_material.get((R, C))
                if mid is None:
                    continue
                if paint is not None:
                    mid = paint(cx, cy, (R, C), mid)
                out[a, b, t] = mid
    return TriRaster(material_map=np.pad(out, ((1, 1), (1, 1), (0, 0))), side=h, origin=(i0, j0))


def scalar_drum_mix(raster, pitch, drums):
    """The former _drum_absorber_mix loop."""
    mmap = raster.material_map
    ni, nj, _ = mmap.shape
    weight = np.zeros((ni, nj, 2))
    mix = np.full((ni, nj, 2), -1, dtype=np.int64)
    centres = np.array([hr.hex_site_xy(d["rc"][0], d["rc"][1], pitch) for d in drums])
    outers = np.array([d["outer"] for d in drums])
    for a in range(ni):
        for b in range(nj):
            for t in (0, 1):
                if mmap[a, b, t] == 0:
                    continue
                V = raster.cell_vertices(a, b, t)
                cx, cy = V.mean(0)
                d2 = (centres[:, 0] - cx) ** 2 + (centres[:, 1] - cy) ** 2
                d = int(d2.argmin())
                reach = outers[d] + raster.side
                if d2[d] > reach * reach:
                    continue
                dm = drums[d]
                f = annular_sector_fraction(V, centres[d], dm["inner"], dm["outer"],
                                            dm["arc_az"], dm["arc_half"])
                if f > 0.0:
                    weight[a, b, t] = f
                    mix[a, b, t] = dm["absorber_id"]
    return mix, weight


def _sites(radius=3):
    return {(R, C): 1 + (abs(R) + abs(C)) % 3
            for R in range(-radius, radius + 1) for C in range(-radius, radius + 1)
            if abs(R + C) <= radius}


@pytest.mark.parametrize("refine", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("pitch", [10.0, 21.2])
def test_rasterizer_equals_the_scalar_loop(refine, pitch):
    sites = _sites()
    new = rasterize_hex_sites(sites, pitch, refine)
    old = scalar_rasterize(sites, pitch, refine)
    assert new.origin == old.origin and new.side == old.side
    np.testing.assert_array_equal(new.material_map, old.material_map)
    # Broken on purpose: the two triangles' centroids swapped.
    assert not np.array_equal(scalar_rasterize(sites, pitch, refine, swap=True).material_map,
                              old.material_map)


def test_paint_sees_the_same_cells_in_the_same_order():
    seen_new, seen_old = [], []

    def painter(seen):
        def paint(x, y, site, mid):
            seen.append((x, y, site, mid))
            return mid + 10 if x > 0 else mid
        return paint

    sites = _sites(2)
    new = rasterize_hex_sites(sites, 10.0, 3, paint=painter(seen_new))
    old = scalar_rasterize(sites, 10.0, 3, paint=painter(seen_old))
    np.testing.assert_array_equal(new.material_map, old.material_map)
    assert seen_new == seen_old and len(seen_new) > 0


@pytest.mark.parametrize("refine,angle", [(2, 0.0), (4, 97.5), (8, 180.0)])
def test_drum_mix_equals_the_scalar_loop(refine, angle):
    lat = HexLattice(pitch=10.0, refine=refine).set_disk(1, PWR_TWO_GROUP).set_ring(2, REFL)
    for rc in [(2, 0), (0, 2), (-2, 2), (-2, 0), (0, -2), (2, -2)]:
        lat.set_drum(rc, REFL, ABS, 3.5, 4.5, 90.0, angle)
    reactor = lat.build()
    specs = lat.drum_specs()
    drums = [dict(rc=rc, inner=s["inner"], outer=s["outer"], arc_half=s["arc_half"],
                  arc_az=s["arc_az"], absorber_id=s["absorber_id"])
             for rc, s in zip(lat._drums, specs)]
    raster = reactor.raster
    mix, weight = _drum_absorber_mix(raster, 10.0, drums)
    mix0, weight0 = scalar_drum_mix(raster, 10.0, drums)
    assert (weight > 0).any()
    np.testing.assert_array_equal(mix, mix0)
    np.testing.assert_array_equal(weight, weight0)


@pytest.mark.parametrize("refine", [2, 6])
def test_hpmr_absorber_fraction_equals_the_scalar_loop(refine):
    angles = [15.0 * i for i in range(12)]
    raster = hpmr.hpmr_raster(refine, angles, paint_absorber=False)
    new = hpmr.absorber_fraction_map(raster, angles)
    drum_xy, arc_az = hpmr._drum_geometry(angles)
    arc_half = math.radians(hpmr.DRUM_ARC_HALF_DEG)
    reach2 = (hpmr.DRUM_RADIUS + raster.side) ** 2
    old = np.zeros_like(new)
    mmap = raster.material_map
    for a, b, t in np.ndindex(mmap.shape):
        if mmap[a, b, t] == 0:
            continue
        V = raster.cell_vertices(a, b, t)
        cx, cy = V.mean(0)
        d2 = (np.asarray(drum_xy)[:, 0] - cx) ** 2 + (np.asarray(drum_xy)[:, 1] - cy) ** 2
        d = int(d2.argmin())
        if d2[d] <= reach2:
            old[a, b, t] = annular_sector_fraction(V, drum_xy[d], hpmr.DRUM_ABSORBER_INNER,
                                                   hpmr.DRUM_RADIUS, arc_az[d], arc_half)
    assert (new > 0).any()
    np.testing.assert_array_equal(new, old)
