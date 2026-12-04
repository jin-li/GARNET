"""Figures, tables and numbers of the guarded-IQS GH200 record.

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py

Reads only the stored records (recheck-20261029/*/record.json, summary-1s.json,
summary-10s.json, adaptive-fallback-r4-nz20.json); nothing is recomputed.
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
RC = R.root / "recheck-20261029"
JOBS = {"reference": "241674-reference", "guarded-0.005": "241675-guarded-0.005",
        "guarded-0.01": "241676-guarded-0.01", "guarded-0.02": "241677-guarded-0.02",
        "fixed": "241678-fixed"}
REC = {k: json.loads((RC / v / "record.json").read_text()) for k, v in JOBS.items()}
S1 = json.loads((RC / "summary-1s.json").read_text())
S10 = json.loads((RC / "summary-10s.json").read_text())
AUG = json.loads((R.root / "adaptive-fallback-r4-nz20.json").read_text())
STALLS = S1["reference_stalls"]
LAB = {"guarded-0.005": "guarded 0.005", "guarded-0.01": "guarded 0.01", "guarded-0.02": "guarded 0.02",
       "fixed": "fixed cadence", "reference": "full diffusion"}
COL = {"guarded-0.02": vv.C["red"], "fixed": vv.C["blue"], "reference": "k",
       "guarded-0.005": vv.C["orange"], "guarded-0.01": vv.C["purple"]}


def stall_windows():
    """Merge consecutive 1 s stall windows."""
    out = []
    for s in sorted(STALLS, key=lambda s: s["t_from"]):
        if out and abs(out[-1][1] - s["t_from"]) < 1e-9:
            out[-1][1] = s["t_to"]
            out[-1][2] += s["stalled"]
            out[-1][3] = max(out[-1][3], s["largest_jump"])
        else:
            out.append([s["t_from"], s["t_to"], s["stalled"], s["largest_jump"]])
    return out


WIN = stall_windows()

# ----------------------------------------------------------------- tables
rows = []
cases = ("guarded-0.005", "guarded-0.01", "guarded-0.02", "fixed", "reference")
c1, c10 = S1["cases"], S10["cases"]
fields = [
    ("transient wall time (s)", lambda k: f"{c1[k]['transient_seconds']:,.0f}".replace(",", "{,}")),
    ("shape updates", lambda k: str(c1[k]["shape_updates"] or "--")),
    ("IQS shape solves", lambda k: str(c1[k]["iqs_shape_solves"] or "--")),
    ("adjoint solves", lambda k: str(c1[k]["adjoint_solves"] or "--")),
    ("full-diffusion fallbacks", lambda k: "--" if k == "reference" else str(c1[k]["fallbacks"])),
    ("predictor interval rejections", lambda k: "--" if k in ("reference", "fixed")
     else str(c1[k]["interval_rejections"])),
    ("largest predictor disagreement (\\%)", lambda k: "--" if k == "reference"
     else f"{100 * c1[k]['max_predictor_disagreement']:.2f}"),
    ("peak $P/P_0$ (time)", lambda k: f"{c1[k]['peak_power']:.4f} ({c1[k]['peak_time']:.0f} s)"),
    ("final $P/P_0$ (200 s)", lambda k: f"{c1[k]['final_power']:.4f}"),
    ("max error, 10 s samples (\\%)", lambda k: "--" if k == "reference"
     else f"{100 * c10[k]['max_abs_relative_error']:.3f}"),
    ("max error, every step outside stalls (\\%)", lambda k: "--" if k == "reference"
     else f"{100 * c1[k]['max_abs_relative_error_unstalled']:.3f}"),
]
for name, fn in fields:
    rows.append([name] + [fn(k) for k in cases])
R.table("recheck.tex", "|l|r|r|r|r|r|", ["quantity"] + [LAB[k] for k in cases], rows, size="\\small")

rows = [[f"{w[0]:g}--{w[1]:g} s", f"{w[2]}", vv.e(w[3], 1)] for w in WIN]
R.table("stalls.tex", "|l|r|r|", ["reference stall window", "stalled steps", "largest catch-up jump"],
        rows)

ref = REC["reference"]
t_ref, p_ref = np.array(ref["times"]), np.array(ref["power"])
rows = []
for t in (1, 3, 5, 10, 20, 40, 60, 110, 160, 200):
    i = int(np.argmin(np.abs(t_ref - t)))
    g, f = REC["guarded-0.02"]["power"][i], REC["fixed"]["power"][i]
    stalled = any(w[0] <= t <= w[1] for w in WIN)
    rows.append([f"{t}{'$^*$' if stalled else ''}", f"{p_ref[i]:.5f}", f"{g:.5f}",
                 vv.sf(100 * (g / p_ref[i] - 1), 3), f"{f:.5f}", vv.sf(100 * (f / p_ref[i] - 1), 3)])
R.table("samples.tex", "|r|r|r|r|r|r|", ["$t$ (s)", "full diffusion", "guarded 0.02", "error (\\%)",
                                         "fixed", "error (\\%)"], rows)

A = AUG
g, fx = A["guarded_iqs"], A["fixed_cadence_iqs_baseline"]
rows = [["Slurm job", f"{g['job_id']}", f"{fx['job_id']}"],
        ["transient (s)", f"{g['transient_s']}", f"{fx['transient_s']}"],
        ["shape updates", f"{g['shape_updates']}", f"{fx['shape_updates']}"],
        ["IQS shape solves", f"{g['iqs_shape_solves']}", f"{fx['iqs_shape_solves']}"],
        ["adjoint solves", f"{g['adjoint_solves']}", f"{fx['adjoint_solves']}"],
        ["full-diffusion fallbacks", f"{g['full_diffusion_fallbacks']}", f"{fx['full_diffusion_fallbacks']}"],
        ["peak $P/P_0$ (time)", f"{g['peak_power']} ({g['peak_power_time_s']:.0f} s)",
         f"{fx['peak_power']} ({fx['peak_power_time_s']:.0f} s)"],
        ["final $P/P_0$", f"{g['final_power']}", f"{fx['final_power']}"],
        ["max sampled error through 110 s (\\%)",
         f"{100 * A['comparison']['maximum_sampled_guarded_power_error_fraction_through_110s']:.3f}",
         f"{100 * A['comparison']['maximum_sampled_fixed_power_error_fraction_through_110s']:.3f}"]]
R.table("august.tex", "|l|r|r|", ["August 2026 calibration", "guarded IQS", "fixed-cadence IQS"], rows)

rows = [[f"{h['time_s']:.0f}", f"{h['full']:.5f}", f"{h['guarded']:.5f}", vv.sf(h["guarded_error_percent"], 3),
         f"{h['fixed']:.5f}", vv.sf(h["fixed_error_percent"], 3)] for h in A["comparison"]["power_history"]]
R.table("august_samples.tex", "|r|r|r|r|r|r|", ["$t$ (s)", "full diffusion", "guarded", "error (\\%)",
                                                "fixed", "error (\\%)"], rows, size="\\small")

# --------------------------------------------------------------- numbers
R.number("guardMax", f"{100 * c1['guarded-0.02']['max_abs_relative_error_unstalled']:.3f}")
R.number("fixedMax", f"{100 * c1['fixed']['max_abs_relative_error_unstalled']:.2f}")
R.number("costRatio", f"{c1['guarded-0.02']['transient_seconds'] / c1['fixed']['transient_seconds']:.2f}")
R.number("refRatio", f"{c1['reference']['transient_seconds'] / c1['guarded-0.02']['transient_seconds']:.1f}")
R.number("augGuard", f"{100 * A['comparison']['maximum_sampled_guarded_power_error_fraction_through_110s']:.3f}")
R.number("augFixed", f"{100 * A['comparison']['maximum_sampled_fixed_power_error_fraction_through_110s']:.2f}")
R.number("nStallSteps", sum(w[2] for w in WIN))
R.write_numbers()

# --------------------------------------------------------------- figures
fig, axs = plt.subplots(2, 1, figsize=(8.6, 5.6), sharex=True,
                        gridspec_kw=dict(height_ratios=[1.1, 1]))
for k in ("reference", "fixed", "guarded-0.02"):
    r = REC[k]
    axs[0].plot(r["times"], r["power"], color=COL[k], lw=1.6 if k == "reference" else 1.0,
                ls="--" if k == "reference" else "-", label=LAB[k])
for k in ("fixed", "guarded-0.02"):
    p = np.array(REC[k]["power"])
    axs[1].plot(t_ref, 100 * (p / p_ref - 1), color=COL[k], lw=0.9, label=LAB[k])
fb = REC["guarded-0.02"]["fallback_times"]
axs[1].plot(fb, np.zeros(len(fb)), "kx", ms=5, label="guarded fallbacks")
for ax in axs:
    for i, w in enumerate(WIN):
        ax.axvspan(w[0], w[1], color="0.85", zorder=0, label="reference stalls" if i == 0 else None)
    ax.set_xscale("symlog", linthresh=10)
axs[0].set(ylabel="$P/P_0$", title="3D HP-MR, r4/nz20, 11 groups, +0.309 \\$ drum ramp (1-5 s), GH200"
           .replace("\\$", "$"))
axs[0].title.set_text("3D HP-MR, r4/nz20, 11 groups, +0.309 dollar drum ramp (1-5 s), GH200")
axs[1].set(xlabel="time (s), linear to 10 s then log", ylabel="error vs full diffusion (%)", ylim=(-9, 5))
axs[0].legend(fontsize=7)
axs[1].legend(fontsize=7, loc="lower right")
R.save_fig(fig, "history")

fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.2))
for k in ("guarded-0.005", "guarded-0.02", "fixed"):
    r = REC[k]
    axs[0].plot(r["predictor_disagreement_times"], 100 * np.array(r["predictor_disagreement"]), ".",
                ms=3, color=COL[k], label=LAB[k])
axs[0].axhline(2.0, color=vv.C["red"], lw=0.6, ls=":", label="tol 0.02")
axs[0].axhline(0.5, color=vv.C["orange"], lw=0.6, ls=":", label="tol 0.005")
axs[0].set(xscale="symlog", xlim=(0, 210), xlabel="time (s), linear to 10 s then log", ylabel="predictor disagreement (%)",
           title="Amplitude-predictor disagreement")
axs[0].legend(fontsize=6.5)
for ax in axs:
    ax.set_xscale("symlog", linthresh=10)
r = REC["guarded-0.02"]
axs[1].semilogy(r["residual_times"], np.maximum(r["shape_residual"], 1e-8), ".", ms=2.5,
                color=vv.C["grey"], label="shape residual")
for reason, mk, c in (("residual", "o", vv.C["red"]), ("full_diffusion_fallback", "x", "k"),
                      ("maximum_interval", "|", vv.C["blue"])):
    ts = [t for t, rr in zip(r["shape_update_times"], r["shape_update_reasons"]) if rr == reason]
    axs[1].plot(ts, np.full(len(ts), 3e-2), mk, ms=4, color=c, mfc="none",
                label=f"{reason.replace('_', ' ')} ({len(ts)})")
axs[1].axhline(0.002, color=vv.C["red"], lw=0.6, ls=":")
axs[1].axhline(0.01, color="k", lw=0.6, ls=":")
axs[1].set(xscale="symlog", xlim=(0, 210), xlabel="time (s), linear to 10 s then log", ylabel="projected shape residual",
           title="Guarded 0.02: residual and shape-update reasons")
axs[1].legend(fontsize=6, loc="lower right")
axs[1].set_xscale("symlog", linthresh=10)
axs[1].set_xlim(0, 210)
R.save_fig(fig, "guard_activity")
print("figures and tables written")
