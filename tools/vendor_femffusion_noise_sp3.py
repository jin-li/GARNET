"""Add the refined FEMFFUSION Full_SPN (SP3) noise ladder to
garnet/benchmarks/data/femffusion_noise_refined.npz.

    python tools/vendor_femffusion_noise_sp3.py [OUT_DIR] [NPZ]

OUT_DIR (default results/femffusion-refs/out/noise) holds noise-fsp3-r{0..3}.out
from ``tools/femffusion_reference_ladders.py noise --variants fsp3``
(test/1D_noise_SPN/1D_noise_fsp3.prm, Full_SPN N = 3, N_Refinements 0-3 =
60/120/240/480 linear elements; merlin7 job 11927775, request 0053,
2026-12-07). Every existing key of NPZ is kept; added per element count N:

    k_sp3_N         eigenvalue as printed
    power_sp3_N     (60,) "Neutron Power" block (5 cm cell values, mean 1)
    dphi1_sp3_N, dphi2_sp3_N   (60,) complex flux noise, 5 cm cell averages
and once, from the 60-element run (whose static printout is valid):
    phi1_sp3_60, phi2_sp3_60   (60,) static flux

The refined static-flux printout of Full_SPN is NOT stored: on a refined mesh
it is 2^-r times a one-sided sub-element value (sum 2147 -> 1074 -> 537 -> 268,
end cells 1.78 vs 0.93 at 120 elements), the same accumulate-vs-assign defect
as the diffusion noise output. The power block and the Full_SPN noise are
true 5 cm values (power mean 1 and symmetric at every refinement; noise peak
7.8147e-2 -> 7.8136e-2). See garnet.benchmarks.femffusion_noise.
"""

from __future__ import annotations

import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def parse(path):
    txt = open(path).read()
    k = float(re.search(r"The Eigenvalues are:\s*\n\s*(\S+)", txt).group(1))

    def block(title, cplx):
        vals = re.search(re.escape(title) + r"\s*\n(.*)\n", txt).group(1).split()
        out = np.array([complex(v) if cplx else float(v) for v in vals])
        if out.size != 60:
            raise SystemExit(f"{path}: {title} has {out.size} values, expected 60")
        return out

    return dict(k=k, power=block("Neutron Power", False),
                phi1=block("Group 1 flux", False), phi2=block("Group 2 flux", False),
                dphi1=block("Flux Noise Group 1", True), dphi2=block("Flux Noise Group 2", True))


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        REPO, "results", "femffusion-refs", "out", "noise")
    dest = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        REPO, "garnet", "benchmarks", "data", "femffusion_noise_refined.npz")
    with np.load(dest, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files if "sp3" not in k}
    for r in range(4):
        n = 60 * 2 ** r
        d = parse(os.path.join(out_dir, f"noise-fsp3-r{r}.out"))
        data[f"k_sp3_{n}"] = np.float64(d["k"])
        data[f"power_sp3_{n}"] = d["power"]
        data[f"dphi1_sp3_{n}"] = d["dphi1"]
        data[f"dphi2_sp3_{n}"] = d["dphi2"]
        if n == 60:
            data["phi1_sp3_60"], data["phi2_sp3_60"] = d["phi1"], d["phi2"]
    data["cells_sp3"] = np.array([60, 120, 240, 480])
    data["provenance_sp3"] = np.array(
        "FEMFFUSION checkout /data/user/poncet_m/FEMFFUSION (1611f90 as of 2026-12-04; "
        "the 60-element run reproduces the stored 1D_noise_fsp3.out digit for digit), "
        "test/1D_noise_SPN/1D_noise_fsp3.prm (Full_SPN N=3) with N_Refinements 0/1/2/3 "
        "(EPS/KSP 1e-10), merlin7 job 11927775 2026-12-07 (V&V request 0053, "
        "tools/femffusion_reference_ladders.py noise --variants fsp3). Values as printed "
        "(7 significant digits); refined static-flux printout not stored (output defect, "
        "see tools/vendor_femffusion_noise_sp3.py).")
    np.savez_compressed(dest, **data)
    print(f"wrote {dest}: {len(data)} arrays")


if __name__ == "__main__":
    main()
