"""SP3 / SP_N with P0-P3 scattering anisotropy against semi-analytic solutions.

    OMP_NUM_THREADS=2 PYTHONPATH=../../../.. python run_cases.py      # ~2 min on CPU

Reference: Babcsany & Kis, Ann. Nucl. Energy 148 (2020) 107671
(garnet.benchmarks.sp3_semianalytic). Extends tests/verification/
test_sp3_semianalytic.py to full ladders. Writes data/published.json,
data/ladders.json, data/spn.json, data/breaks.json, data/profiles.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3]))
import vvtools as vv  # noqa: E402

from garnet.benchmarks import sp3_semianalytic as sa  # noqa: E402
from garnet.solver import Fields, SP1EigenSolver, SP5EigenSolver, SP7EigenSolver, \
    SPNEigenSolver  # noqa: E402
from tests.verification import test_sp3_semianalytic as t  # noqa: E402

R = vv.Report(__file__)
M, P, S = sa.medium(sa.TABLE1), sa.PUBLISHED, sa.TABLE1["sigma_s"]


class SP3U(SPNEigenSolver):
    _order = 1


# ------------------------------------------------- module vs paper
pub = []
for g in sa.GEOMETRIES:
    sol = sa.solve(M, g, P[g]["size"])
    Rr = sol.size / 2 if g == "slab" else sol.size
    p2max = max(abs(sol.phi2(np.array([0.0, Rr]))))
    A, B, C, D = P["appendix"][g]
    pub.append(dict(geometry=g, size=P[g]["size"], k=sol.k, k_paper=P[g]["k"],
                    critical=sa.critical_size(M, g), critical_paper=P[g]["critical_size"],
                    B1=sol.B[0].real, B2=sol.B[1].imag,
                    BA=sol.A_phi0[1].real, BA_paper=B / A,
                    C=sol.A_phi2[0].real / p2max, C_paper=C,
                    D=sol.A_phi2[1].real / p2max, D_paper=D,
                    phi2_over_phi0=sa.mode_ratio(M, sol.k)[0].real,
                    phi2_max_norm=float(1.0 / p2max)))
kc = sa.eigenvalue(sa.medium(sa.CAPILLA), "slab", 2.0)
pn = {N: sa.pn_slab_eigenvalue(M, 100.0, N) for N in (1, 3, 5, 7, 9)}
pnc = {N: sa.pn_slab_eigenvalue(sa.medium(sa.CAPILLA), 2.0, N) for N in (1, 3, 5, 7, 9)}
R.save_json("published.json", dict(provenance=vv.provenance(), rows=pub, capilla_k=kc,
                                   capilla_k_paper=P["capilla"]["k"],
                                   pn_table1_slab100=pn, pn_capilla=pnc))
print("module:", [(r["geometry"], f"{r['k']:.8f}", f"{r['critical']:.6f}") for r in pub], f"capilla {kc:.8f}")

# ------------------------------------------------- GARNET SP3 ladders
NS = (50, 100, 200, 400, 800)
CASES = [("crit_slab", "slab", P["slab"]["critical_size"], None),
         ("crit_cyl", "cylinder", P["cylinder"]["critical_size"], None),
         ("slab_1m", "slab", 100.0, None),
         ("cyl_paper", "cylinder", P["cylinder"]["size"], None),
         ("capilla", "slab", 2.0, sa.CAPILLA)]
lad = {}
for key, geo, size, data in CASES:
    m = sa.medium(data) if data else M
    ref = sa.solve(m, geo, size)
    rows = []
    for n in NS:
        with vv.Timer() as tm:
            k, s = t._solve(geo, size, n, material=t._material(data) if data else None)
        e0, e2 = t._moment_errors(geo, size, n, s, ref)
        rows.append(dict(n=n, h=size / n, k=k, dk_pcm=(k - ref.k) * 1e5, phi0_err=e0,
                         phi2_err=e2, seconds=tm.s))
    lad[key] = dict(geometry=geo, size=size, k_ref=ref.k, rows=rows)
    print(key, " ".join(f"{r['n']}:{r['dk_pcm']:+.4f}" for r in rows), flush=True)
R.save_json("ladders.json", dict(provenance=vv.provenance(), cases=lad))

# ------------------------------------------------- SP_N vs slab P_N
spn = {}
for key, size, data in (("crit_slab", P["slab"]["critical_size"], None), ("capilla", 2.0, sa.CAPILLA)):
    m = sa.medium(data) if data else M
    for N, cls in ((1, SP1EigenSolver), (3, SP3U), (5, SP5EigenSolver), (7, SP7EigenSolver)):
        kref = sa.pn_slab_eigenvalue(m, size, N)
        rows = []
        for n in (100, 200, 400, 800):
            k, _ = t._solve("slab", size, n, cls=cls, material=t._material(data) if data else None)
            rows.append(dict(n=n, k=k, dk_pcm=(k - kref) * 1e5))
        spn[f"{key}_SP{N}"] = dict(case=key, N=N, k_ref=kref, rows=rows)
        print(key, f"SP{N}", " ".join(f"{r['n']}:{r['dk_pcm']:+.4f}" for r in rows), flush=True)
R.save_json("spn.json", dict(provenance=vv.provenance(), cases=spn))

# ------------------------------------------------- deliberate breaks, 800 cells
brk = {}
orig = Fields.sigma_moment
for key, geo, size, _ in CASES[:2]:
    ref = sa.solve(M, geo, size)
    out = {}
    for name, kw in (("correct", {}),
                     ("P3 dropped", dict(material=t._material(moments=[S[0], S[1], S[2], 0.0]))),
                     ("P2 dropped", dict(material=t._material(moments=[S[0], S[1], 0.0, S[3]]))),
                     ("P2 and P3 dropped", dict(material=t._material(moments=S[:2]))),
                     ("Sigma3 from Sigma1", {}),
                     ("per-moment Robin vacuum", dict(marshak_vacuum=False))):
        if name == "Sigma3 from Sigma1":
            Fields.sigma_moment = lambda self, order: orig(self, 1 if order == 3 else order)
        try:
            k, s = t._solve(geo, size, 800, **kw)
        finally:
            Fields.sigma_moment = orig
        e0, e2 = t._moment_errors(geo, size, 800, s, ref)
        out[name] = dict(dk_pcm=(k - ref.k) * 1e5, phi0_err=e0, phi2_err=e2)
    brk[key] = out
R.save_json("breaks.json", dict(provenance=vv.provenance(), cases=brk,
                                bounds={k: dict(zip(("size", "k_pcm", "phi0", "phi2"), v))
                                        for k, v in t.CASES.items()}))

# ------------------------------------------------- moment profiles (figure)
prof = {}
for key, geo, size in (("crit_slab", "slab", P["slab"]["critical_size"]),
                       ("crit_cyl", "cylinder", P["cylinder"]["critical_size"])):
    ref = sa.solve(M, geo, size)
    n = 100
    k, s = t._solve(geo, size, n)
    u = np.asarray(s.state[0])
    phi0, phi2 = (u[0] - 2 * u[1]).ravel(), u[1].ravel()
    h = size / n
    lo = np.arange(n) * h - (0.5 * size if geo == "slab" else 0.0)
    r0 = ref.cell_average(ref.phi0, lo, lo + h)
    r2 = ref.cell_average(ref.phi2, lo, lo + h)
    c = np.dot(r0, phi0) / np.dot(phi0, phi0)
    x = np.linspace(lo[0], lo[-1] + h, 400)
    prof[key] = dict(x_cells=(lo + h / 2).tolist(), garnet_phi0=(c * phi0).tolist(),
                     garnet_phi2=(c * phi2).tolist(), x=x.tolist(),
                     ref_phi0=ref.phi0(x).tolist(), ref_phi2=ref.phi2(x).tolist())
R.save_json("profiles.json", dict(provenance=vv.provenance(), cases=prof))
print("done")
