"""VVER-440 with the original Chao & Shatilla data against its published reference.

    OMP_NUM_THREADS=3 PYTHONPATH=../../../.. python run_chao_shatilla.py [REFINE ...]   # default 1 2 4 8 16, ~6 min

build_vver440(xs="chao-shatilla"): the map of run_cases.py with the five
original compositions (F. Fayez, PhD thesis, UPV, riunet 10251/65353, section
2.3.6: Table 2.15 data, Table 2.16 k, Fig. 2.15 assembly powers of a 1/12
sector with Fayez's FEM p = 6 and the Chao & Shatilla reference). k against
1.00970; the 35 fissile sector assemblies against both published columns.
Post-processing defects are evaluated on the same solve: power weighted by
nuSigma_f instead of Sigma_f, control positions counted in the normalization,
the figure read one site outward. Writes data/chao_shatilla.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

from garnet.benchmarks import build_vver440  # noqa: E402
from garnet.benchmarks.vver440 import (K_CHAO_SHATILLA, K_CHAO_SHATILLA_FAYEZ,  # noqa: E402
                                       MAP_TO_CHAO_SHATILLA, _hex_sites,
                                       chao_shatilla_sector_sites, vver440_assembly_powers)
from garnet.tri import TriDiffusionEigenSolver  # noqa: E402

R = vv.Report(__file__)
SITES = _hex_sites()
SECTOR = chao_shatilla_sector_sites()


def errors(ap, col, sector=SECTOR, renorm=1.0):
    e = np.array([ap[rc] * renorm / ent[col] - 1.0 for rc, ent in sector if ent[col] > 0])
    return dict(max=float(np.abs(e).max()), rms=float(np.sqrt((e ** 2).mean())), n=int(e.size))


rows = []
for refine in [int(a) for a in sys.argv[1:]] or [1, 2, 4, 8, 16]:
    p = build_vver440(refine=refine, xs="chao-shatilla")
    with vv.Timer() as t:
        res = TriDiffusionEigenSolver(p.grid, p.materials, p.material_map, active=p.active,
                                      mask_bc=p.mask_bc, device="cpu").solve(tol_k=1e-9, tol_source=1e-8)
    assert res.converged
    ap = vver440_assembly_powers(p, res.flux_numpy, refine)
    nu = vver440_assembly_powers(p, res.flux_numpy, refine, weight="nu_sigma_f")
    n_ctrl = sum(1 for m in SITES.values() if MAP_TO_CHAO_SHATILLA[m] == 4)
    with_ctrl = len(ap) / (len(ap) + n_ctrl)          # mean over fissile + control sites
    shift = [((rc[0], rc[1] + 1), ent) for rc, ent in SECTOR if (rc[0], rc[1] + 1) in ap]
    row = dict(refine=refine, cells=int(p.active.sum()), k=res.k_eff,
               dk_ref_pcm=(res.k_eff - K_CHAO_SHATILLA) * 1e5,
               dk_fayez_pcm=(res.k_eff - K_CHAO_SHATILLA_FAYEZ) * 1e5, seconds=t.s,
               vs_ref=errors(ap, 2), vs_fayez=errors(ap, 1),
               broken=dict(nu_weighting=errors(nu, 2), control_in_mean=errors(ap, 2, renorm=1 / with_ctrl),
                           read_one_site_outward=errors(ap, 2, sector=shift),
                           nu_weighting_vs_fayez=errors(nu, 1)),
               sector_power=[ap[rc] for rc, ent in SECTOR if ent[2] > 0])
    rows.append(row)
    print(f"refine {refine:2d}: k {res.k_eff:.6f} ({row['dk_ref_pcm']:+.1f} pcm) vs ref "
          f"{100 * row['vs_ref']['max']:.3f}/{100 * row['vs_ref']['rms']:.3f} %, vs Fayez "
          f"{100 * row['vs_fayez']['max']:.3f}/{100 * row['vs_fayez']['rms']:.3f} % [{t.s:.1f} s]", flush=True)
    R.save_json("chao_shatilla.json", dict(provenance=vv.provenance(), k_reference=K_CHAO_SHATILLA,
                                           k_fayez=K_CHAO_SHATILLA_FAYEZ, rows=rows,
                                           sector=[[list(rc), list(ent)] for rc, ent in SECTOR]))
