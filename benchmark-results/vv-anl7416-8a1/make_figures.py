"""Figures, tables and number macros of the ANL-7416 8-A1 report, from data/.

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
ST = R.load_json("static.json")
TR = R.load_json("transient.json")
VX = R.load_json("vertex.json")
DV = R.load_json("divergence.json")
PREF = {float(t): v for t, v in TR["p_ref"].items()}
TS = sorted(PREF)


S8 = TR["stored_refine8"]
STORED8 = dict(refine=8, dt=0.02, scheme="backward-euler", at_ref=S8["at_ref"],
               times=sorted(float(t) for t in S8["at_ref"]),
               power=[S8["at_ref"][k] for k in sorted(S8["at_ref"], key=float)])


# Recomputed refine-8 trace (run_refine8.py, 2026-12-04), if present; else the stored docstring values
R8 = R.load_json("transient-refine8.json") if (R.data / "transient-refine8.json").exists() else None
if R8 is not None:
    RUN8 = dict(refine=8, dt=R8["dt"], scheme=R8["scheme"], at_ref=R8["at_ref"],
                times=R8["times"][::2], power=R8["power"][::2], computed=True)
    rows = [[t, f"{S8['at_ref'][t]:.3f}", f"{R8['at_ref'][t]:.4f}",
             vv.sf(100 * (R8["at_ref"][t] / S8["at_ref"][t] - 1), 2)] for t in sorted(S8["at_ref"], key=float)]
    R.table("refine8.tex", "|r|r|r|r|", ["$t$ (s)", "stored (docstring, Jul.)", "recomputed (Dec.)",
                                         "difference (\\%)"], rows)
    R.number("rEightDate", R8["provenance"]["date"][:10])
    R.number("rEightCommit", R8["provenance"]["commit"])
    R.number("rEightWall", f"{R8['seconds'] / 60:.0f}")
    R.number("rEightInner", f"{R8['inner_iterations']}")
    R.number("rEightMaxDiff", f"{R8['max_abs_diff_vs_stored']:.4f}")
    R.number("rEightKzero", f"{R8['k0']:.6f}")
else:
    RUN8 = STORED8


def run(refine, dt, scheme="backward-euler"):
    if refine == 8:
        return RUN8
    return next(r for r in TR["runs"] if r["refine"] == refine and r["dt"] == dt and r["scheme"] == scheme)


def P(r, t):
    return r["at_ref"][str(t)]


# ------------------------------------------------------------------ tables
rows = []
for r in ST["rows"]:
    rows.append([f"{r['refine']}", f"{30 * r['refine']} $\\times$ {28 * r['refine']}", f"{r['k0']:.6f}",
                 vv.f(r["err_pcm"], 1), vv.f(r["err_eig_pcm"], 1), f"{r['worth_dollar']:.4f}",
                 f"{r['seconds']:.1f}"])
rows.append(["vertex FD", "30 $\\times$ 28 points", f"{VX['k0']:.6f}", vv.f((VX["k0"] - ST["k_ref"]) * 1e5, 1),
             vv.f((VX["k0"] - ST["k_eigen_ref"]) * 1e5, 1), f"{VX['worth_dollar']:.4f}", f"{VX['seconds']:.1f}"])
R.table("static.tex", "|l|r|r|r|r|r|r|",
        ["refine", "mesh", "$k_0$", "vs 0.866901 (pcm)", "vs 0.867053 (pcm)", "ramp worth (\\$)",
         "CPU (s)"], rows)

# Exhibit A comparison
cols = [run(1, 0.02), run(2, 0.02), run(4, 0.02), run(8, 0.02)]
rows = []
for t in TS:
    rows.append([f"{t:g}", f"{PREF[t]:.3f}", f"{VX['power'][str(t)]:.3f}",
                 vv.sf(100 * (VX["power"][str(t)] / PREF[t] - 1), 1)]
                + [vv.sf(100 * (P(c, t) / PREF[t] - 1), 1) for c in cols])
R.table("exhibit_a.tex", "|r|r|r|r|r|r|r|r|",
        ["$t$ (s)", "Exhibit A", "vertex FD", "vertex", "FV $r=1$", "FV $r=2$", "FV $r=4$", "FV $r=8$\\textsuperscript{*}"],
        rows)

rows = []
ref = run(2, 0.01, "bdf2")
for r in sorted([r for r in TR["runs"] if r["refine"] == 2], key=lambda r: (r["scheme"], -r["dt"])):
    dev = max(abs(P(r, t) / P(ref, t) - 1) for t in TS)
    rows.append([r["scheme"].replace("backward-euler", "BE").replace("bdf2", "BDF2"), f"{r['dt']:g}",
                 f"{P(r, 1.0):.4f}", f"{P(r, 4.0):.4f}",
                 vv.e(dev, 1) if r is not ref else "reference", f"{r['steps']}", f"{r['seconds']:.1f}"])
R.table("dt.tex", "|l|r|r|r|r|r|r|",
        ["scheme", "$\\Delta t$ (s)", "$P(1)$", "$P(4)$", "max dev. vs BDF2 10 ms", "steps", "CPU (s)"], rows)

rows = [[vv.tex_escape(e["solver"]), f"{e['k']:.9f}", vv.e(abs(e["k"] - DV["eigen"][0]["k"]), 1)]
        for e in DV["eigen"]]
R.table("divergence.tex", "|l|r|r|", ["linear solver / operator form", "$k_0$ ($r=1$)",
                                      "$|\\Delta k|$ vs CG"], rows)

# ------------------------------------------------------------------ numbers
R.number("kFine", f"{ST['rows'][-1]['k0']:.6f}")
R.number("kFineErr", vv.f(ST["rows"][-1]["err_pcm"], 0))
R.number("worthFine", f"{ST['rows'][-1]['worth_dollar']:.3f}")
R.number("worthVertex", f"{VX['worth_dollar']:.3f}")
R.number("worthCoarse", f"{ST['rows'][0]['worth_dollar']:.3f}")
R.number("Pfour", f"{P(run(8, 0.02), 4.0):.3f}")
R.number("Pfourvx", f"{VX['power']['4.0']:.3f}")
R.number("rampDevMax", f"{max(abs(P(run(2, 0.02), t) / PREF[t] - 1) for t in (0.2, 0.4, 0.6)) * 100:.1f}")
R.number("divDiff", vv.e(DV["max_rel_power_diff"], 1))
R.number("vxADEP", vv.f((VX["k0"] - 0.866861) * 1e5, 1))
R.number("vxOne", vv.sf(100 * (VX["power"]["1.0"] / PREF[1.0] - 1), 1))
R.number("vxMaxDev", f"{max(abs(VX['power'][f'{t:.1f}'] / PREF[t] - 1) for t in PREF if f'{t:.1f}' in VX['power']) * 100:.1f}")
R.number("runDate", TR["provenance"]["date"][:10])
R.number("runCommit", TR["provenance"]["commit"])
R.write_numbers()

# ------------------------------------------------------------------ figures
fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.4))
ax = axs[0]
for c in cols:
    st = c is STORED8
    ax.plot(c["times"], c["power"], "o:" if st else "-", ms=3, lw=1.1,
            label=f"FV, refine {c['refine']}" + (" (stored)" if st else ""))
vt = sorted(float(t) for t in VX["power"])
ax.plot(vt, [VX["power"][str(t)] for t in vt], "^--", color="0.4", ms=4, mfc="white",
        label="vertex FD, 30$\\times$28 (re-derived)")
ax.plot(TS, [PREF[t] for t in TS], "ks", ms=5, mfc="none", label="Exhibit A (TWODTA)")
ax.errorbar([4.0], [np.mean(TR["p4_spread"])], yerr=[[np.mean(TR["p4_spread"]) - TR["p4_spread"][0]],
            [TR["p4_spread"][1] - np.mean(TR["p4_spread"])]], color="k", capsize=3, lw=0.8)
ax.set(xlabel="$t$ (s)", ylabel="$P/P_0$", title="8-A1 power (BE, $\\Delta t$ = 0.02 s)")
ax.legend(fontsize=6.8)
ax = axs[1]
for c in cols:
    ax.plot(TS, [100 * (P(c, t) / PREF[t] - 1) for t in TS], "o-", ms=3.5, label=f"FV, refine {c['refine']}")
ax.plot(TS, [100 * (VX["power"][str(t)] / PREF[t] - 1) for t in TS], "^--", color="0.4", ms=4,
        mfc="white", label="vertex FD (book scheme)")
ax.axhline(0, color="k", lw=0.6)
ax.set(xlabel="$t$ (s)", ylabel="$P/P_{\\rm Exhibit\\,A} - 1$ (%)", title="Deviation from Exhibit A")
ax.legend(fontsize=6.8)
R.save_fig(fig, "power")

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.2))
ax = axs[0]
h = [8.0 / r["refine"] for r in ST["rows"]]
ax.plot(h, [r["err_pcm"] for r in ST["rows"]], "o-", label="$k_0$ vs TWODTA 0.866901")
ax.axhspan((0.866861 - ST["k_ref"]) * 1e5, 0, color="0.8", alpha=0.6, label="ADEP--TWODTA span")
ax.set(xscale="log", xlabel="$\\Delta r$ (cm)", ylabel="pcm", title="Initial eigenvalue")
ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"]); ax.minorticks_off()
ax.legend(fontsize=7)
ax = axs[1]
ax.plot(h, [r["worth_dollar"] for r in ST["rows"]], "o-", color=vv.C["red"], label="cell-centred FV")
ax.axhline(VX["worth_dollar"], color="0.4", ls="--", label="vertex FD, book mesh")
ax.set(xscale="log", xlabel="$\\Delta r$ (cm)", ylabel="frozen ramp worth (\\$)",
       title="Ramp worth $1 - k_0/k(t \\geq 1)$")
ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"]); ax.minorticks_off()
ax.legend(fontsize=7)
R.save_fig(fig, "static")
print("figures and tables written")
