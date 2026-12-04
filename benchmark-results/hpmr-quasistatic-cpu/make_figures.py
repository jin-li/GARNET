"""Figures, tables and number macros of the 2D HP-MR quasi-static CPU report.

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py

Reads only the stored records (summary.csv, histories.csv, metadata.json);
nothing is recomputed.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
ROOT = R.root
SUM = list(csv.DictReader(open(ROOT / "summary.csv")))
HIST = list(csv.DictReader(open(ROOT / "histories.csv")))
META = json.loads((ROOT / "metadata.json").read_text())
CASES = [c["name"] for c in META["cases"]]
LAB = {c["name"]: c["label"] for c in META["cases"]}
MODES = ("full", "adiabatic", "iqs", "guarded_iqs")
MLAB = {"full": "Full diffusion", "adiabatic": "Adiabatic QS", "iqs": "Time-dependent IQS",
        "guarded_iqs": "Guarded IQS"}
MCOL = {"full": "k", "adiabatic": vv.C["blue"], "iqs": vv.C["orange"], "guarded_iqs": vv.C["red"]}


def row(case, mode):
    return next(r for r in SUM if r["scenario"] == case and r["mode"] == mode)


def num(r, k):
    return float(r[k])


# ------------------------------------------------------------------ tables
rows = []
for c in META["cases"]:
    rows.append([c["label"], f"{c['static_worth_pcm']:.1f} (\\${c['static_worth_dollars']:.3f})",
                 f"{c['t_start']:g}--{c['t_start'] + c['t_ramp']:g} s; end {c['t_end']:g} s",
                 f"{c['dt']:g} / {c['dt_thermal']:g} / {c['shape_dt']:g}", f"{c['n_frames']}",
                 f"{c['active_cells']}"])
R.table("cases.tex", "|l|r|l|r|r|r|",
        ["case", "static worth, pcm (\\$)", "drum ramp", "fine / thermal / shape $\\Delta t$ (s)",
         "frames", "cells"], rows)

rows = []
for case in CASES:
    for m in MODES:
        r = row(case, m)
        rows.append([LAB[case] if m == "full" else "", MLAB[m], f"{num(r, 'dynamic_seconds'):.2f}",
                     f"{num(r, 'dynamic_speedup_vs_full'):.2f}$\\times$", r["shape_updates"],
                     r["adjoint_solves"], r["fallback_intervals"],
                     r["neutron_inner_iterations"] if m == "full" else r["iqs_inner_iterations"]])
R.table("performance.tex", "|l|l|r|r|r|r|r|r|",
        ["case", "method", "dynamic (s)", "speedup", "shape upd.", "adjoints", "fallbacks",
         "inner its."], rows, size="\\small")

rows = []
for case in CASES:
    for m in MODES[1:]:
        r = row(case, m)
        rows.append([LAB[case] if m == "adiabatic" else "", MLAB[m],
                     f"{100 * num(r, 'max_relative_power_error'):.2f}",
                     vv.sf(100 * num(r, "peak_power_bias"), 2),
                     f"{num(r, 'max_mean_temperature_error_K'):.3f}",
                     vv.e(num(r, "final_flux_shape_l2_error"), 2),
                     f"{100 * num(r, 'max_iqs_predictor_error'):.1f}" if m != "adiabatic" else "--"])
R.table("accuracy.tex", "|l|l|r|r|r|r|r|",
        ["case", "method", "max $|P$ err.$|$ (\\%)", "peak bias (\\%)", "max $\\bar T$ err. (K)",
         "final shape $L_2$", "predictor disagr. (\\%)"], rows, size="\\small")

g = META["guarded_iqs"]
R.table("guard.tex", "|l|r|", ["guarded-IQS control", "value"],
        [["soft shape-residual threshold", f"{g['residual_tol']:g}"],
         ["hard fallback residual", f"{g['fallback_residual']:g}"],
         ["amplitude-predictor tolerance", f"{g['predictor_tol']:g}"],
         ["adjoint maximum age (corrections)", f"{g['adjoint_every']}"],
         ["adjoint early-refresh residual", f"{g['adjoint_residual_tol']:g}"]])

# ---------------------------------------------------------------- numbers
sp = {case: {m: num(row(case, m), "dynamic_speedup_vs_full") for m in MODES} for case in CASES}
er = {case: {m: 100 * num(row(case, m), "max_relative_power_error") for m in MODES} for case in CASES}
R.number("adiaMin", f"{min(sp[c]['adiabatic'] for c in CASES):.1f}")
R.number("adiaMax", f"{max(sp[c]['adiabatic'] for c in CASES):.1f}")
R.number("iqsMin", f"{min(sp[c]['iqs'] for c in CASES):.1f}")
R.number("iqsMax", f"{max(sp[c]['iqs'] for c in CASES):.1f}")
R.number("guardErrs", " / ".join(f"{er[c]['guarded_iqs']:.1f}" for c in CASES))
R.number("guardSp", " / ".join(f"{sp[c]['guarded_iqs']:.2f}" for c in CASES))
shape_ratio = [num(row(c, "adiabatic"), "final_flux_shape_l2_error")
               / num(row(c, "iqs"), "final_flux_shape_l2_error") for c in CASES]
R.number("shapeRatioMin", f"{min(shape_ratio):.0f}")
R.number("shapeRatioMax", f"{max(shape_ratio):.0f}")
R.number("totalSeconds", f"{META['total_benchmark_seconds']:.1f}")
R.number("runDate", META["timestamp"][:10])
R.write_numbers()

# ---------------------------------------------------------------- figures
H = {}
for r in HIST:
    H.setdefault((r["scenario"], r["mode"]), []).append(
        (float(r["time_s"]), float(r["power_ratio"]), float(r["mean_temperature_K"])))
H = {k: np.array(sorted(v)) for k, v in H.items()}

fig, axs = plt.subplots(2, 3, figsize=(10.0, 5.4), sharex="col")
for j, c in enumerate(META["cases"]):
    case = c["name"]
    ref = H[(case, "full")]
    for m in MODES:
        h = H[(case, m)]
        axs[0, j].plot(h[:, 0], h[:, 1], color=MCOL[m], lw=1.0 if m != "full" else 1.6,
                       ls="-" if m != "full" else "--", label=MLAB[m])
        if m != "full":
            axs[1, j].plot(h[:, 0], 100 * (h[:, 1] / ref[:, 1] - 1), color=MCOL[m], lw=1.0)
    for ax in axs[:, j]:
        ax.axvspan(c["t_start"], c["t_start"] + c["t_ramp"], color="0.9", zorder=0)
    axs[0, j].set(title=c["label"], ylabel="$P/P_0$" if j == 0 else None)
    axs[1, j].set(xlabel="time (s)", ylabel="power error vs full (%)" if j == 0 else None)
axs[0, 0].legend(fontsize=7)
R.save_fig(fig, "histories")

fig, ax = plt.subplots(figsize=(5.4, 3.6))
mk = {"slow_symmetric": "o", "fast_symmetric": "s", "asymmetric": "^"}
for case in CASES:
    for m in MODES[1:]:
        ax.plot(sp[case][m], er[case][m], mk[case], color=MCOL[m], ms=7)
for m in MODES[1:]:
    ax.plot([], [], "o", color=MCOL[m], label=MLAB[m])
for case in CASES:
    ax.plot([], [], mk[case], color="0.4", mfc="none", label=LAB[case])
ax.axvline(1.0, color="k", lw=0.6, ls=":")
ax.set(xlabel="dynamic speedup vs full diffusion", ylabel="max power-history error (%)",
       ylim=(0, None), title="Speed / accuracy trade-off (CPU, 2 groups)")
ax.legend(fontsize=6.5, ncol=2)
R.save_fig(fig, "tradeoffs")
print("figures and tables written")
