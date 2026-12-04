"""Figures, tables and numbers of the adaptive-BDF error-norm record (audit O11).

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py

Reads only kinetics.json and lra2d.json; nothing is recomputed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.ticker
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
KIN = json.loads((R.root / "kinetics.json").read_text())
LRA = json.loads((R.root / "lra2d.json").read_text())
CASES = ("1g-step", "2g-step", "1g-ramp", "fast-step")
CLAB = {"1g-step": "1-group step", "2g-step": "2-group step", "1g-ramp": "1-group ramp",
        "fast-step": "fast step ($v=2.2\\times10^9$)"}
SLAB = {"bdf2": "BDF2", "bdf5": "BDF5 auto", "bdf5-auto": "BDF5 auto"}
NCOL = {"concatenated": vv.C["blue"], "blockwise": vv.C["red"]}


def kin(case, scheme, rtol, norm):
    return next(r for r in KIN["runs"] if r["case"] == case and r["scheme"] == scheme
                and r["rtol"] == rtol and r["norm"] == norm)


# ---------------------------------------------------------------- kinetics
rows = []
for case in CASES:
    first = True
    for scheme in ("bdf2", "bdf5"):
        for rtol in (1e-3, 1e-4, 1e-5, 1e-6):
            c, b = kin(case, scheme, rtol, "concatenated"), kin(case, scheme, rtol, "blockwise")
            rows.append([CLAB[case] if first else "", SLAB[scheme], vv.e(rtol, 0),
                         vv.e(c["max_error"], 2), f"{c['steps']}", f"{c['rejected']}",
                         vv.e(b["max_error"], 2), f"{b['steps']}", f"{b['rejected']}",
                         vv.sf(100 * (b["steps"] / c["steps"] - 1), 0)])
            first = False
R.table("kinetics.tex", "|l|l|r|r|r|r|r|r|r|r|",
        ["case", "scheme", "rtol", "conc. err.", "steps", "rej.", "block. err.", "steps", "rej.",
         "$\\Delta$steps (\\%)"], rows, size="\\footnotesize")

# --------------------------------------------------------------------- LRA
REF = next(r for r in LRA["runs"] if r["rtol"] == 1e-7 and r["norm"] == "blockwise")
REFC = next(r for r in LRA["runs"] if r["rtol"] == 1e-7 and r["norm"] == "concatenated")
runs = [r for r in LRA["runs"] if r["rtol"] > 1e-7]
rows = []
for r in runs:
    rows.append([SLAB[r["scheme"]], vv.e(r["rtol"], 0), r["norm"],
                 vv.e(r["P_peak"] / REF["P_peak"] - 1, 2), vv.e(r["t_peak"] - REF["t_peak"], 1),
                 vv.e(r["P3"] / REF["P3"] - 1, 2), vv.e(r["T3"] / REF["T3"] - 1, 1),
                 f"{r['steps']}", f"{r['rejected']}", f"{r['seconds']:.1f}"])
R.table("lra.tex", "|l|r|l|r|r|r|r|r|r|r|",
        ["scheme", "rtol", "norm", "peak $P$ err.", "$t_{\\rm peak}$ err. (s)", "$P$(3 s) err.",
         "$T$(3 s) err.", "steps", "rej.", "CPU (s)"], rows, size="\\footnotesize")

R.number("refConcP", vv.e(abs(REFC["P3"] / REF["P3"] - 1), 0))
R.number("refConcPeak", vv.e(abs(REFC["P_peak"] / REF["P_peak"] - 1), 1))
R.number("refSteps", REF["steps"])
inc = [next(b for b in runs if b["scheme"] == c["scheme"] and b["rtol"] == c["rtol"]
            and b["norm"] == "blockwise")["steps"] / c["steps"] - 1
       for c in runs if c["norm"] == "concatenated"]
R.number("lraStepMin", f"{100 * min(inc):.0f}")
R.number("lraStepMax", f"{100 * max(inc):.0f}")
R.number("runDate", KIN["environment"]["date"])
R.number("runHost", KIN["environment"]["host"])
R.write_numbers()

# ----------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.6))
for ax, scheme in zip(axs, ("bdf2", "bdf5-auto")):
    for norm in ("concatenated", "blockwise"):
        rs = sorted((r for r in runs if r["scheme"] == scheme and r["norm"] == norm),
                    key=lambda r: r["steps"])
        ax.loglog([r["steps"] for r in rs], [abs(r["P_peak"] / REF["P_peak"] - 1) for r in rs],
                  "o-", color=NCOL[norm], label=f"{norm}, peak $P$")
        ax.loglog([r["steps"] for r in rs], [abs(r["P3"] / REF["P3"] - 1) for r in rs],
                  "s--", color=NCOL[norm], mfc="white", label=f"{norm}, $P$(3 s)")
        for r in rs:
            ax.annotate(f"{r['rtol']:.0e}", (r["steps"], abs(r["P_peak"] / REF["P_peak"] - 1)),
                        fontsize=6, xytext=(3, 3), textcoords="offset points", color=NCOL[norm])
    ax.axhline(abs(REFC["P_peak"] / REF["P_peak"] - 1), color="0.5", lw=0.7, ls=":",
               label="reference-pair peak spread")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set(xlabel="accepted steps", title=f"LRA-2D, {SLAB[scheme]}")
axs[0].set_ylabel("|relative error| vs rtol $10^{-7}$ reference")
for ax in axs:
    ax.legend(fontsize=6.3)
R.save_fig(fig, "lra_error_work")

fig, axs = plt.subplots(1, 4, figsize=(10.5, 3.0), sharey=False)
for ax, case in zip(axs, CASES):
    for scheme, mk in (("bdf2", "o"), ("bdf5", "s")):
        for norm in ("concatenated", "blockwise"):
            rs = sorted((r for r in KIN["runs"] if r["case"] == case and r["scheme"] == scheme
                         and r["norm"] == norm), key=lambda r: r["steps"])
            ax.loglog([r["steps"] for r in rs], [r["max_error"] for r in rs], mk + ("-" if norm ==
                      "concatenated" else "--"), color=NCOL[norm], mfc="white" if norm == "blockwise"
                      else NCOL[norm], ms=4, label=f"{SLAB[scheme]}, {norm}")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set(title=CLAB[case].replace("$v=2.2\\times10^9$", "v=2.2e9"), xlabel="accepted steps")
axs[0].set_ylabel("max relative power error")
axs[0].legend(fontsize=5.8)
R.save_fig(fig, "kinetics_error_work")
print("figures and tables written")
