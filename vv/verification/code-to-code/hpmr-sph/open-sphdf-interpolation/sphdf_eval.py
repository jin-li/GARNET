"""Scratch: SPH-DF table interpolation on the local:4:1:polar node (CPU), the
setup of tools/assess_sph_df_tables.py (SPH_DRUM_SECTORS=8, SPH_OUTER_BE=1,
SPH_SECTOR_ALIGN=1, SPH_DRUM_OUTER default on, outer sectors off), without the
pin-resolved flux caches: the reference pin rates come from the S_N edits.

    python sphdf_eval.py [TABLES] [EDITS]
"""
import json
import os
import sys
import time

import numpy as np

REPO = "/data/user/poncet_m/GARNET"
sys.path.insert(0, os.path.join(REPO, "tools"))
from sph_hpmr_nodes import node_model, sector_zoning_hooks  # noqa: E402

from garnet import apply_sph_factors  # noqa: E402
from garnet.benchmarks.hpmr_core_pins import R_FUEL, hpmr_pin_layout  # noqa: E402
from garnet.materials import Material  # noqa: E402
from garnet.pin_power import footprint_flux, reconstruct_group_form_functions  # noqa: E402
from garnet.power import fission_energy_xs  # noqa: E402

TABLES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "results/hpmr-pin-ref/sphdf")
EDITS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(REPO, "results/hpmr-pin-ref/out")
PINS = hpmr_pin_layout()
KEYS = ("D", "sa", "nsf", "ss", "st", "chi", "kf", "mu", "gamma", "form")


def load(a):
    d = np.load(os.path.join(TABLES, f"sphdf_{a:g}.npz"))
    return {k: d[k] for k in d.files}


def mats_from(e):
    return [Material(name=f"zone-{i}", diffusion=e["D"][i], sigma_a=e["sa"][i],
                     nu_sigma_f=e["nsf"][i], sigma_s=e["ss"][i], chi=e["chi"][i],
                     total=e["st"][i], kappa_fission=e["kf"][i] if e["has_kf"][i] else None)
            for i in range(len(e["D"]))]


_nodes = {}


def node_at(a):
    if a not in _nodes:
        t = time.perf_counter()
        hook, _, state = sector_zoning_hooks(8, outer_sectors=False, aligned=True,
                                             drum_outer=True, outer_arc_to_sector=True)
        node = node_model("local:4:1:polar", a, "cpu", PINS.xy[PINS.fuel], R_FUEL,
                          per_hex=True, zones_hook=hook)
        z = node["zones"]
        zone_of_pin = int(np.flatnonzero(z.fuel)[0]) + PINS.assembly[PINS.fuel]
        _nodes[a] = (node, zone_of_pin)
        print(f"node {a:g}: {len(z.names)} zones, {node['n_cells']} cells, "
              f"{time.perf_counter() - t:.1f} s", flush=True)
    return _nodes[a]


def ref_at(a):
    d = np.load(os.path.join(EDITS, f"sn-p2416_r16_a{a:g}_net.npz"))
    return float(d["k"]), d["pin_rate_g"].sum(axis=1)


def score(a, e, mu, gamma, form, bregs, k_ref, rate):
    node, zp = node_at(a)
    mats = apply_sph_factors(mats_from(e), mu)
    t = time.perf_counter()
    flux, k, _ = node["solve_bcf_full"](mats, gamma, bregs)
    dt = time.perf_counter() - t
    table, _ = fission_energy_xs(mats)
    phi = footprint_flux(node["W"], flux)
    pin = ((table[zp] * phi).sum(axis=1) if form is None
           else reconstruct_group_form_functions(form, zp, table, phi))
    err = (pin / pin.mean()) / (rate / rate.mean()) - 1.0
    asm, asm_r = np.bincount(zp, weights=pin), np.bincount(zp, weights=rate)
    keep = asm_r > 0
    ae = (asm[keep] / asm[keep].mean()) / (asm_r[keep] / asm_r[keep].mean()) - 1.0
    return dict(dk_pcm=1e5 * (k - k_ref), asm_max=float(np.abs(ae).max()),
                pin_rms=float(np.sqrt((err ** 2).mean())), pin_max=float(np.abs(err).max()),
                solve_s=dt)


def interp(lo, hi, w):
    m = {k: (1 - w) * lo[k] + w * hi[k] for k in KEYS}
    m["has_kf"] = lo["has_kf"]
    return m


def fmt(r):
    return (f"dk {r['dk_pcm']:+8.2f} pcm  asm {100 * r['asm_max']:6.3f} %  "
            f"rms {100 * r['pin_rms']:6.3f} %  max {100 * r['pin_max']:6.3f} %  [{r['solve_s']:.1f} s]")


def main():
    T = {a: load(a) for a in (0.0, 22.5, 45.0, 180.0)}
    names = [tuple(str(n) for n in T[a]["names"]) for a in T]
    assert all(n == names[0] for n in names)
    bregs = [int(b) for b in T[0.0]["bregs"]]
    assert all(list(T[a]["bregs"]) == bregs for a in T)
    out = {}
    # identity at a table angle: its own table reproduces the reference
    for a in (22.5, 45.0):
        k_ref, rate = ref_at(a)
        e = T[a]
        node, _ = node_at(a)
        assert tuple(node["zones"].names) == names[0], "node zoning differs from the tables"
        r = score(a, e, e["mu"], e["gamma"], e["form"], bregs, k_ref, rate)
        out[f"own table {a:g}"] = r
        print(f"own table at {a:g}: {fmt(r)}", flush=True)
    cases = {22.5: (0.0, 45.0), 45.0: (0.0, 180.0)}
    for a, (lo, hi) in cases.items():
        k_ref, rate = ref_at(a)
        w = (a - lo) / (hi - lo)
        m = interp(T[lo], T[hi], w)
        ones_mu, ones_g = np.ones_like(m["mu"]), np.ones_like(m["gamma"])
        variants = {
            "SPH-DF + form": (m, m["mu"], m["gamma"], m["form"]),
            "SPH-DF, f=1": (m, m["mu"], m["gamma"], None),
            "no equivalence (interpolated constants)": (m, ones_mu, ones_g, None),
            "BROKEN table angle swapped (w -> 1-w)": None,
            "BROKEN factors not interpolated (mu, gamma of lo)": (m, T[lo]["mu"], T[lo]["gamma"], m["form"]),
            "BROKEN form functions dropped (constants+factors only)": (m, m["mu"], m["gamma"], None),
            "BROKEN form of the other table only": (m, m["mu"], m["gamma"], T[hi]["form"]),
            "BROKEN nearest table (lo) for everything": (T[lo], T[lo]["mu"], T[lo]["gamma"], T[lo]["form"]),
        }
        sw = interp(T[lo], T[hi], 1 - w)
        variants["BROKEN table angle swapped (w -> 1-w)"] = (sw, sw["mu"], sw["gamma"], sw["form"])
        for name, v in variants.items():
            r = score(a, v[0], v[1], v[2], v[3], bregs, k_ref, rate)
            out[f"{a:g} {name}"] = r
            print(f"{a:5.1f} from {lo:g}/{hi:g}  {name:55s} {fmt(r)}", flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "sphdf_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
