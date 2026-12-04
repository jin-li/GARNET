"""Figures, tables and numbers of the transient step-convergence record (audit O12/O13).

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py

Reads only the stored JSON records; nothing is recomputed. Errors against the
independent monolithic HP-MR solve are computed here from the stored powers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
LAD = {c: json.loads((R.root / f"hpmr2d-ladder-{c}.json").read_text()) for c in ("before", "after")}
MONO = json.loads((R.root / "hpmr2d-monolithic-reference.json").read_text())
TR = json.loads((R.root / "transport-before-after.json").read_text())
TOLS = ("1e-05", "1e-06", "1e-07", "1e-08")
CASE = {"A": "A: fast absorption step ($\\Delta t$ 0.02 s, 6 steps)",
        "B": "B: slow insertion ($\\Delta t$ 0.05 s, 40 steps)"}
CCOL = {"before": vv.C["grey"], "after": vv.C["red"]}


def mono_err(case, run):
    return float(run["power"][-1] / MONO[case]["power"][-1] - 1)


# ------------------------------------------------------------ HP-MR ladder
rows = []
for case in ("A", "B"):
    for tol in TOLS + ("reference",):
        for code in ("before", "after"):
            r = LAD[code][case][tol]
            lab = "$10^{-10}$ (ref.)" if tol == "reference" else vv.e(float(tol), 0)
            rows.append([case if (tol == TOLS[0] and code == "before") else "",
                         lab if code == "before" else "", code,
                         "--" if tol == "reference" else vv.e(r["max_err"], 1),
                         vv.e(mono_err(case, r), 1), f"{np.mean(r['sweeps']):.0f}",
                         "--" if tol == "reference" else f"{r['stalled']}",
                         f"{r['inner']}", f"{r['wall']:.1f}"])
R.table("hpmr.tex", "|c|r|l|r|r|r|r|r|r|",
        ["case", "tol\\_step", "code", "max err. vs own ref.", "$P$(end) err. vs monolithic",
         "sweeps/step", "stalled", "inner its.", "wall (s)"], rows, size="\\footnotesize")

# ------------------------------------------------------------- transport
TCASE = {"inf": "homogeneous medium, 0.002\\$", "bl20": "Brantley--Larsen style, $20^2$",
         "biblis2": "BIBLIS, $34^2$", "sn20": "S$_N$ core, $20^2$"}
SOLV = {"sdp1": "SDP$_1$", "sp3": "SP$_3$", "sdp3": "SDP$_3$", "sn": "S$_N$",
        "sdp3-gmres": "SDP$_3$ (GMRES)", "diffusion": "diffusion"}
runs = [r for r in TR["runs"] if r["max_rel_power_error"] > 0 or r["code"] == "before"]
rows = []
order = [(c, s) for c in ("inf", "bl20", "biblis2", "sn20")
         for s in ("sdp1", "sp3", "sdp3", "sdp3-gmres", "sn")]
for c, s in order:
    sel = [r for r in TR["runs"] if r["case"] == c and r["solver"] == s and not
           (r["code"] == "after" and r["max_rel_power_error"] == 0.0)]
    if not sel:
        continue
    first = True
    for tol in sorted({r["tol_step"] for r in sel}, reverse=True):
        b = next((r for r in sel if r["tol_step"] == tol and r["code"] == "before"), None)
        a = next((r for r in sel if r["tol_step"] == tol and r["code"] == "after"), None)

        def cells(r):
            if r is None:
                return ["--", "--", "--", "--"]
            return [vv.e(r["max_rel_power_error"], 1), f"{r['steps_unchanged']}",
                    f"{r['inner_iterations']}", f"{min(r['seconds']):.2f}"]
        rows.append([TCASE[c] if first else "", SOLV[s] if first else "", vv.e(tol, 0),
                     *cells(b), *cells(a)])
        first = False
R.table("transport.tex", "|l|l|r|r|r|r|r|r|r|r|r|",
        ["case", "solver", "tol\\_step", "err. before", "unch.", "inner", "s", "err. after",
         "unch.", "inner", "s"], rows, size="\\footnotesize")

# --------------------------------------------------------------- numbers
for case, key in (("A", "Fast"), ("B", "Slow")):
    R.number(f"hp{key}Before", vv.e(abs(mono_err(case, LAD["before"][case]["1e-06"])), 1))
    R.number(f"hp{key}After", vv.e(abs(mono_err(case, LAD["after"][case]["1e-06"])), 1))
    R.number(f"hp{key}SweepB", f"{np.mean(LAD['before'][case]['1e-06']['sweeps']):.0f}")
    R.number(f"hp{key}SweepA", f"{np.mean(LAD['after'][case]['1e-06']['sweeps']):.0f}")
R.number("slowOldRef", vv.e(abs(mono_err("B", LAD["before"]["B"]["reference"])), 1))
R.number("runDate", TR["environment"]["date"])
R.number("runHost", TR["environment"]["host"])
R.write_numbers()

# --------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5))
for ax, case in zip(axs, ("A", "B")):
    for code in ("before", "after"):
        t = [float(x) for x in TOLS] + [1e-10]
        rs = [LAD[code][case][x] for x in TOLS] + [LAD[code][case]["reference"]]
        ax.loglog(t, [abs(mono_err(case, r)) for r in rs], "o-", color=CCOL[code],
                  label=f"{code}: $P$(end) vs monolithic")
        ax.loglog(t[:-1], [LAD[code][case][x]["max_err"] for x in TOLS], "s--", mfc="white",
                  color=CCOL[code], label=f"{code}: max vs own $10^{{-10}}$ run")
    ax.loglog([1e-10, 1e-5], [8e-10, 8e-5], "k:", lw=0.8, label="8 x tol_step")
    ax.invert_xaxis()
    ax.set(xlabel="tol_step", ylabel="relative power error",
           title=CASE[case].replace("$\\Delta t$", "dt"))
    ax.legend(fontsize=6.2)
R.save_fig(fig, "hpmr_ladder")

fig, axs = plt.subplots(1, 4, figsize=(10.6, 3.0))
for ax, c in zip(axs, ("inf", "bl20", "biblis2", "sn20")):
    for k, s in enumerate(("sdp1", "sp3", "sdp3", "sdp3-gmres", "sn")):
        for code, ls, mf in (("before", "--", "white"), ("after", "-", None)):
            rs = sorted((r for r in TR["runs"] if r["case"] == c and r["solver"] == s and r["code"] == code
                         and r["max_rel_power_error"] > 0), key=lambda r: -r["tol_step"])
            if rs:
                ax.loglog([r["tol_step"] for r in rs], [r["max_rel_power_error"] for r in rs], "o" + ls,
                          ms=3.5, color=vv.CYCLE[k], mfc=mf or vv.CYCLE[k],
                          label=f"{SOLV[s]}, {code}".replace("$", ""))
    ax.invert_xaxis()
    ax.set(title={"inf": "homogeneous, 0.002 dollar", "bl20": "Brantley-Larsen style, 20x20",
                  "biblis2": "BIBLIS, 34x34", "sn20": "S_N core, 20x20"}[c], xlabel="tol_step")
    ax.title.set_fontsize(8)
    ax.legend(fontsize=5.3)
axs[0].set_ylabel("max relative power error")
R.save_fig(fig, "transport")
print("figures and tables written")
