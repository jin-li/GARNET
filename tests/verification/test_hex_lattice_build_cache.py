"""HexLattice.build(): drum-mix pre-filter and the raster/mix cache.

The pre-filter (garnet.model._may_meet_arc) skips cells that cannot overlap
a drum's absorber arc before the exact area is computed; the cache keeps the
last raster and drum mix of a lattice. Neither may change a single array:
both are compared bit for bit against the unfiltered loop and fresh lattices.
Broken on purpose (2026-12-08, 980 configurations): a filter with the wedge
mirrored changes 1066 of 2946 arrays; one that widens the inner circle by 2 %
changes 294. Cost at refine 32 (6 drums): mix 1.47 s -> 0.39 s.
"""

import numpy as np
import pytest

import garnet.model as gm
from garnet import HexLattice, Material, PWR_TWO_GROUP

REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
ABS = Material(name="b4c", diffusion=[1.0, 0.3], sigma_a=[0.05, 0.5],
               nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.01], [0.0, 0.0]])
CORNERS = [(2, 0), (0, 2), (-2, 2), (-2, 0), (0, -2), (2, -2)]


def lattice(refine=5, inner=3.5, outer=4.5, arc=90.0, angle=30.0):
    lat = HexLattice(pitch=10.0, refine=refine).set_disk(1, PWR_TWO_GROUP).set_ring(2, REFL)
    for k, rc in enumerate(CORNERS):
        lat.set_drum(rc, REFL, ABS, inner, outer, arc, angle + 17.0 * k)
    return lat


def arrays(reactor):
    return reactor.material_map, reactor.mix_material, reactor.mix_weight


def assert_same(first, second):
    for a, b in zip(arrays(first), arrays(second)):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(a, b)


CONFIGS = [(3, 3.5, 4.5, 90.0, 30.0), (5, 0.0, 4.5, 10.0, 133.3), (5, 4.0, 4.9, 180.0, 45.0),
           (8, 1.0, 2.0, 200.0, 270.0), (4, 3.5, 4.5, 360.0, 0.0), (6, 3.5, 4.5, 179.9, 90.0)]


@pytest.mark.parametrize("config", CONFIGS)
def test_prefilter_is_bit_identical_to_the_unfiltered_loop(config, monkeypatch):
    filtered = lattice(*config).build()
    monkeypatch.setattr(gm, "_may_meet_arc",
                        lambda raster, cells, centres, drums: np.ones(len(cells[0]), bool))
    assert_same(filtered, lattice(*config).build())


def test_broken_prefilter_is_caught(monkeypatch):
    """Negative control: a filter with the wedge mirrored drops real arc cells."""
    original = gm._may_meet_arc
    monkeypatch.setattr(gm, "_may_meet_arc", lambda raster, cells, centres, drums: original(
        raster, cells, centres, [dict(d, arc_az=d["arc_az"] + np.pi) for d in drums]))
    broken = lattice().build()
    monkeypatch.setattr(gm, "_may_meet_arc", original)
    reference = lattice().build()
    assert not np.array_equal(broken.mix_weight, reference.mix_weight)
    assert broken.mix_weight.sum() < 0.5 * reference.mix_weight.sum()


def test_drum_sweep_on_one_lattice_equals_fresh_builds_and_rasterizes_once(monkeypatch):
    calls = []
    original = gm.rasterize_hex_sites
    monkeypatch.setattr(gm, "rasterize_hex_sites",
                        lambda *a, **k: calls.append(1) or original(*a, **k))
    lat = lattice()
    for angle in (0.0, 45.0, 180.0, 45.0):
        for k, rc in enumerate(CORNERS):
            lat.set_drum_angle(rc, angle + 17.0 * k)
        assert_same(lat.build(), lattice(angle=angle).build())
    # one raster for the swept lattice (+1 per fresh lattice compared against)
    assert len(calls) == 1 + 4


def test_changed_sites_invalidate_the_cache():
    lat = lattice()
    before = lat.build()
    lat.set_site((1, 0), REFL)
    fresh = lattice().set_site((1, 0), REFL)
    assert_same(lat.build(), fresh.build())
    assert not np.array_equal(before.material_map, lat.build().material_map)


def test_built_reactors_do_not_share_arrays():
    lat = lattice()
    first = lat.build()
    for a in arrays(first):
        a[...] = 0
    first.raster.material_map[...] = 0
    assert_same(lat.build(), lattice().build())


def test_repeated_steady_is_unchanged():
    lat = lattice(refine=3)
    k = [lat.steady(device="cpu", tol_k=1e-9, tol_source=1e-8).k_eff for _ in range(2)]
    assert k[0] == k[1] == lattice(refine=3).build().steady(
        device="cpu", tol_k=1e-9, tol_source=1e-8).k_eff
