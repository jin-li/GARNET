"""Figures, tables and numbers of the shared-frequency exponential (FTM) prototype record.

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py

Reads only summary.json, proposal-error-work.csv and the LRA records in
summary.json; nothing is recomputed. The gzip raw histories are not needed.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
S = json.loads((R.root / "summary.json").read_text())
PROP = list(csv.DictReader(open(R.root / "proposal-error-work.csv")))
FAM = [("backward-euler-h", "fixed BE", vv.C["blue"], "o"),
       ("ftm-h", "fixed FTM", vv.C["red"], "s"),
       ("ftm-endpoint-heat-h", "FTM, endpoint heat", vv.C["pink"], "D"),
       ("adaptive-bdf1", "adaptive BE (BDF1)", vv.C["green"], "^"),
       ("adaptive-bdf5", "adaptive BDF1--5", vv.C["purple"], "v"),
       ("ftm-replay", "FTM on adaptive grid (replay)", vv.C["grey"], "x")]
METH = (("backward-euler", "Fixed BE"), ("bdf1", "Adaptive BE"), ("bdf5", "Adaptive BDF1--5"),
        ("ftm", "Fixed FTM"))


def family(name):
    for pre, lab, c, mk in FAM:
        if name.startswith(pre):
            return pre
    return None


def rec(case, name):
    return next(r for r in case["records"] if r["configuration"]["name"] == name)


def case_label(c):
    return c["case"] + ("" if c["thermal_width"] is None else f" / {1e3 * c['thermal_width']:g} ms")


def best_table(tier, fname):
    rows = []
    for c in S[tier]["cases"]:
        cells = []
        for key, _ in METH:
            name = c["best_passing_configuration"][key]
            if name is None:
                cells.append("none passes")
            else:
                r = rec(c, name)
                short = name
                for pre in ("backward-euler-", "adaptive-bdf1-", "adaptive-bdf5-", "ftm-"):
                    short = short.replace(pre, "")
                cells.append(f"{r['median_march_seconds']:.3f} ({short})")
        rows.append([vv.tex_escape(case_label(c)), *cells])
    R.table(fname, "|l|r|r|r|r|", ["case", *[m for _, m in METH]], rows, size="\\small")


best_table("tight", "best_tight.tex")
best_table("exploratory", "best_exploratory.tex")

# full record listing for the tight uniform-step case
c = S["tight"]["cases"][0]
rows = []
for r in c["records"]:
    sm = sorted(r["samples"], key=lambda s: s["march_seconds"])[len(r["samples"]) // 2]
    rows.append([vv.tex_escape(r["configuration"]["name"]), f"{sm['accepted']}/{sm['rejected']}",
                 vv.e(sm["max_power_error"], 2), f"{r['median_march_seconds']:.3f}",
                 "yes" if r["passes_accuracy"] else "no"])
R.table("tight_step_records.tex", "|l|r|r|r|c|", ["configuration", "acc./rej.", "max $P$ err.",
                                                 "march (s)", "passes"], rows, size="\\footnotesize")

# LRA
rows = []
ref = S["lra"]["Adaptive BDF, rtol=1e-6"]["first_peak_power_w_cm3"]
for name, r in S["lra"].items():
    rows.append([name.replace("rtol=", "rtol "), f"{r['steps']}/{r['rejected_steps']}",
                 f"{r['fgmres_applications']:,}".replace(",", "{,}"), f"{r['feedback_iterations']}",
                 f"{r['solve_seconds']:.2f}", f"{r['first_peak_time_s']:.3f}",
                 f"{r['first_peak_power_w_cm3']:.2f}", vv.sf(100 * (r["first_peak_power_w_cm3"] / ref - 1), 4)])
R.table("lra.tex", "|l|r|r|r|r|r|r|r|", ["method", "acc./rej.", "FGMRES applies", "feedback solves",
                                        "march (s)", "1st peak (s)", "1st peak (W/cm$^3$)",
                                        "vs BDF $10^{-6}$ (\\%)"], rows, size="\\small")

rows = [[vv.tex_escape(p["configuration"]), f"{float(p['maximum_power_error_percent']):.4f}", p["block_solves"],
         p["fgmres_iterations"], p["pcg_iterations"]] for p in PROP]
R.table("proposal.tex", "|l|r|r|r|r|", ["configuration", "max $P$ err. (\\%)", "block solves", "FGMRES its.",
                                       "PCG its."], rows, size="\\footnotesize")

v = S["verification"]
R.number("verPassed", v["passed"])
R.number("verSkipped", v["skipped"])
R.number("lraRefRefine", f"{S['lra_first_peak_reference_refinement_percent']:.4f}")
R.number("srcRev", S["exploratory"]["source_revision"][:7])
R.write_numbers()


# ------------------------------------------------------------- figures
def err_work(ax, c, title):
    for pre, lab, col, mk in FAM:
        rs = [r for r in c["records"] if family(r["configuration"]["name"]) == pre]
        if not rs:
            continue
        pts = sorted((r["median_march_seconds"], max(s["max_power_error"] for s in r["samples"])) for r in rs)
        ax.loglog(*zip(*pts), mk + ("-" if pre.endswith("-h") else ""), color=col, ms=4, label=lab)
    ax.axhline(S["tight" if c in S["tight"]["cases"] else "exploratory"]["budgets"]["power"], color="k", lw=0.7,
               ls=":", label="power budget")
    ax.set(xlabel="median march time (s)", title=title)


fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5))
for ax, c in zip(axs, S["tight"]["cases"]):
    err_work(ax, c, f"{c['case']} (tight screen)")
axs[0].set_ylabel("max relative power error")
axs[0].legend(fontsize=6)
R.save_fig(fig, "error_work_uncoupled")

fig, axs = plt.subplots(1, 4, figsize=(11.0, 3.0), sharey=True)
for ax, c in zip(axs, S["exploratory"]["cases"][2:]):
    err_work(ax, c, case_label(c))
    ax.title.set_fontsize(8)
axs[0].set_ylabel("max relative power error")
axs[0].legend(fontsize=5.5)
R.save_fig(fig, "error_work_coupled")

fig, ax = plt.subplots(figsize=(5.4, 3.5))
for pre, lab, col in (("backward-euler", "BE", vv.C["blue"]), ("crank-nicolson", "Crank-Nicolson", vv.C["orange"]),
                      ("ftm", "FTM", vv.C["red"]), ("adaptive-bdf1", "adaptive BDF1", vv.C["green"]),
                      ("adaptive-bdf5", "adaptive BDF5", vv.C["purple"])):
    ps = [p for p in PROP if p["configuration"].startswith(pre + ("-h" if not pre.startswith("adaptive") else ""))]
    pts = sorted((int(p["block_solves"]), float(p["maximum_power_error_percent"])) for p in ps)
    ax.loglog(*zip(*pts), "o-", color=col, label=lab)
ax.set(xlabel="block solves", ylabel="max power error (%)", title="Proposal review: error vs work")
ax.legend(fontsize=7)
R.save_fig(fig, "proposal_error_work")
print("figures and tables written")
