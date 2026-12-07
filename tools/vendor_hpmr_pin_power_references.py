"""Reduce pin-resolved HP-MR references into garnet/benchmarks/data.

    python tools/vendor_hpmr_pin_power_references.py net [OUT_DIR] [CACHE] [DEST]
    python tools/vendor_hpmr_pin_power_references.py diffusion SRC_DIR [DEST]

Both read the per-state edits of tools/hpmr_pin_power_reference.py and write
the files of :func:`garnet.benchmarks.hpmr_core_pins.hpmr_pin_power_reference`.

``net``: OUT_DIR (default results/hpmr-pin-ref/out) holds
``sn-p2416_r16_a{0,180}_net.npz`` and ``sn-p2416_r16_net.json`` (Slurm job
535030); CACHE (default OUT_DIR/cache-net) the scalar flux of the same solves.
DEST defaults to garnet/benchmarks/data/hpmr_pin_power_sn_r16_net.npz
(``absorption="net"``).

``diffusion``: SRC_DIR holds ``diffusion-tco_r16_a{0,180,asym1}_library.npz``
from

    tools/hpmr_pin_power_reference.py --out SRC_DIR --refine 16 --angles 0,180 \
        --state asym1=0,180,180,180,180,180,90,180,180,180,180,180 \
        --method diffusion-tco --device cpu --absorption library

DEST defaults to garnet/benchmarks/data/hpmr_pin_power_diffusion_r16.npz
(``method="diffusion"``): pin and assembly powers, k and the per-drum angles,
copied unchanged.

``net`` keeps, per drum state (0 and 180 deg):

* the pin and assembly powers and k, copied unchanged (as for the library
  file, ``hpmr_pin_power_sn_r16.npz``);
* the per-group pin rates kappa*Sigma_f*phi over each compact's exact
  footprint (float32, the Kumar et al. 2026 Eq. 4 numerator), and the total
  fission production;
* the reference's assembly-zone data (``hpmr_assembly_zones`` of the
  pin-resolved raster, 35 zones): the flux-weighted zone constants collapsed
  from the out-scatter transport-corrected pin data (``pin_reference`` in
  tools/sph_hpmr_nodes.py, the convention of tools/assess_sph_form_functions.py),
  the zone fluxes and volumes;
* the fixed-k fuel-zone SPH factors of the refine-4 node raster
  (``node_model("raster:4")``, ``sph_correct(normalization="none",
  sph_regions=fuel zones, tol=1e-7)``), i.e. the generation step of
  tools/assess_sph_form_functions.py. They are a product of the workflow under
  test, not reference data; they are stored so a test can apply them with one
  coarse solve, and tests/verification/test_hpmr_assembly_pin_power.py checks
  that they still make the node model reproduce the reference zone rates.

The per-pin group fluxes and the full flux are not kept (the flux is 15 MB per
state).
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

from sph_hpmr_nodes import node_model, pin_reference  # noqa: E402

from garnet import sph_correct  # noqa: E402
from garnet.benchmarks.hpmr_core_pins import R_FUEL  # noqa: E402
from garnet.equivalence import zone_material_arrays  # noqa: E402

METHOD, REFINE, ANGLES, NODE = "sn-p2:4:16", 16, (0.0, 180.0), "raster:4"


def diffusion(args):
    """The pin-resolved diffusion reference (0, 180 and the per-drum states)."""
    src = args[0]
    dest = args[1] if len(args) > 1 else os.path.join(
        REPO, "garnet", "benchmarks", "data", "hpmr_pin_power_diffusion_r16.npz")
    states = ("0", "180", "asym1")
    d = {s: dict(np.load(os.path.join(src, f"diffusion-tco_r16_a{s}_library.npz")))
         for s in states}
    for s in states:
        if not bool(d[s]["converged"]):
            raise SystemExit(f"state {s} did not converge")
        np.testing.assert_array_equal(d[s]["pin_xy"], d["0"]["pin_xy"])
    summary = json.load(open(os.path.join(src, "diffusion-tco_r16_library.json")))
    prov = summary["provenance"]
    provenance = (
        "Pin-resolved 2-D HP-MR DIFFUSION reference (not transport), library absorption. "
        "tools/hpmr_pin_power_reference.py --refine 16 --angles 0,180 --state "
        "asym1=0,180,180,180,180,180,90,180,180,180,180,180 --method diffusion-tco "
        "--device cpu --absorption library; geometry build_hpmr2d_pins(refine=16, "
        "mixing='exact', absorption='library', transport_correction='outscatter'), vendored "
        "11-group ENDF/B-8 data, volume-mixed (polar) B4C arc, vacuum boundary; "
        "TriDiffusionEigenSolver, tol_k 1e-8, tol_source 1e-7; host "
        f"{prov.get('host')}, {prov.get('date')}. "
        + "; ".join(f"k({s}) = {float(d[s]['k']):.7f}" for s in states)
        + ". Same pin and assembly edits as the S_N files; reduced by "
        "tools/vendor_hpmr_pin_power_references.py diffusion (copied unchanged).")
    np.savez_compressed(
        dest, states=np.array(states), angles=np.array([float(d[s]["angle"]) for s in states]),
        drum_angles=np.stack([d[s]["drum_angles"] for s in states]),
        method="diffusion-tco", refine=16, absorption="library",
        k=np.array([float(d[s]["k"]) for s in states]),
        pin_power=np.stack([d[s]["pin_power"] for s in states]),
        assembly_power=np.stack([d[s]["assembly_power"] for s in states]),
        pin_xy=d["0"]["pin_xy"], pin_assembly=d["0"]["pin_assembly"].astype(np.int16),
        provenance=provenance)
    print(f"wrote {dest} ({os.path.getsize(dest) / 1024:.0f} kB)")


def net(args):
    out_dir = args[0] if len(args) > 0 else os.path.join(REPO, "results", "hpmr-pin-ref", "out")
    cache = args[1] if len(args) > 1 else os.path.join(out_dir, "cache-net")
    dest = args[2] if len(args) > 2 else os.path.join(
        REPO, "garnet", "benchmarks", "data", "hpmr_pin_power_sn_r16_net.npz")
    summary = json.load(open(os.path.join(out_dir, "sn-p2416_r16_net.json")))
    rec = {}
    for angle in ANGLES:
        e = dict(np.load(os.path.join(out_dir, f"sn-p2416_r16_a{angle:g}_net.npz")))
        ref = pin_reference(REFINE, METHOD, angle, False, "cpu", cache=cache)
        if abs(ref["k"] - float(e["k"])) > 1e-12:
            raise SystemExit(f"cache and edit differ at {angle:g} deg: {ref['k']} vs {e['k']}")
        # the edit's per-group rates are the pin_reference rates (same footprints, same table)
        if not np.allclose(ref["rate"], e["pin_rate_g"], rtol=1e-12, atol=0.0):
            raise SystemExit("pin rates of the edit and of pin_reference differ")
        pins, z = ref["pins"], ref["zones"]
        node = node_model(NODE, angle, "cpu", pins.xy[pins.fuel], R_FUEL)
        t0 = time.perf_counter()
        sph = sph_correct(ref["hm"], z.region_map, ref["rflux"], node["solve"],
                          normalization="none", k_ref=ref["k"], sph_regions=z.fuel,
                          tol=1e-7)
        print(f"{angle:g} deg: k {ref['k']:.7f}, SPH converged {sph.converged} in "
              f"{sph.iterations} solves, {time.perf_counter() - t0:.0f} s", flush=True)
        if not sph.converged:
            raise SystemExit("SPH did not converge")
        rec[angle] = dict(e=e, ref=ref, mu=sph.factors, zones=z,
                          hm=zone_material_arrays(ref["hm"]))

    a0 = rec[ANGLES[0]]
    names = a0["zones"].names
    for r in rec.values():
        if r["zones"].names != names:
            raise SystemExit("zone sets differ between the states")
    keys = sorted(a0["hm"])
    stack = {f"zone_{k}": np.stack([np.asarray(rec[a]["hm"][k]) for a in ANGLES])
             for k in keys}
    job = summary["provenance"].get("job")
    staging = summary["provenance"].get("staging", "")
    commit = staging.split("HEAD: ")[1].split()[0] if "HEAD: " in staging else "unknown"
    provenance = (
        "Pin-resolved 2-D HP-MR S_N reference, NET absorption (Sigma_t - sum Sigma_s0). "
        f"tools/hpmr_pin_power_reference.py --refine {REFINE} --angles 0,180 --method {METHOD} "
        "--device gpu --absorption net; geometry build_hpmr2d_pins(refine=16, mixing='exact', "
        "absorption='net', transport_correction=None), vendored 11-group ENDF/B-8 data, "
        "volume-mixed (polar) B4C arc, vacuum boundary; anisotropic tri-S_N (SCB), P2 "
        "scattering, 4 polar x 16 azimuthal. Slurm job "
        f"{job} (companion of the library job 535031), gmerlin7 GH200, source commit {commit}; "
        "the solves are identical to the SPH-audit cache garnet-sph-ref-net (dk 0, pin RMS 0). "
        f"k(0) = {rec[0.0]['ref']['k']:.7f}, k(180) = {rec[180.0]['ref']['k']:.7f}, "
        f"worth {summary.get('worth_pcm', float('nan')):.0f} pcm. Reduced by "
        "tools/vendor_hpmr_pin_power_references.py net: pin/assembly powers and k copied unchanged; "
        "per-group pin rates as float32; zone constants collapsed from the out-scatter "
        "transport-corrected pin data (tools/sph_hpmr_nodes.pin_reference); fixed-k "
        f"fuel-zone SPH factors of the {NODE} node (sph_correct normalization='none', "
        "tol 1e-7), computed on CPU " + time.strftime("%Y-%m-%d") + ".")
    np.savez_compressed(
        dest, angles=np.array(ANGLES), method=METHOD, refine=REFINE, absorption="net",
        k=np.array([rec[a]["ref"]["k"] for a in ANGLES]),
        pin_power=np.stack([rec[a]["e"]["pin_power"] for a in ANGLES]),
        assembly_power=np.stack([rec[a]["e"]["assembly_power"] for a in ANGLES]),
        pin_xy=a0["e"]["pin_xy"], pin_assembly=a0["e"]["pin_assembly"].astype(np.int16),
        pin_rate_g=np.stack([rec[a]["e"]["pin_rate_g"] for a in ANGLES]).astype(np.float32),
        production=np.array([float(rec[a]["e"]["production"]) for a in ANGLES]),
        zone_names=np.array(names), zone_fuel=np.asarray(a0["zones"].fuel),
        zone_flux=np.stack([rec[a]["ref"]["rflux"] for a in ANGLES]),
        zone_volume=np.stack([rec[a]["ref"]["rvol"] for a in ANGLES]),
        sph_node=NODE, sph_factors=np.stack([rec[a]["mu"] for a in ANGLES]),
        worth_pcm=float(summary.get("worth_pcm", np.nan)), provenance=provenance, **stack)
    print(f"wrote {dest} ({os.path.getsize(dest) / 1024:.0f} kB)")


if __name__ == "__main__":
    modes = dict(net=net, diffusion=diffusion)
    if len(sys.argv) < 2 or sys.argv[1] not in modes:
        raise SystemExit(__doc__)
    modes[sys.argv[1]](sys.argv[2:])
