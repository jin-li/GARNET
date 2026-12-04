"""Tables and figure of the transient-acceleration record index and its HP-MR JSON records.

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py

Reads README.md (step index), hpmr-adaptive-bdf-refine2.json (step 07i) and
hpmr-bdf-speedup-diagnosis.json (step 07j); nothing is recomputed.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
README = (R.root / "README.md").read_text()
I7 = json.loads((R.root / "hpmr-adaptive-bdf-refine2.json").read_text())
J7 = json.loads((R.root / "hpmr-bdf-speedup-diagnosis.json").read_text())

# step index, parsed from the README table
rows = []
for line in README.splitlines():
    m = re.match(r"\| (\w+) \| \[(.+?)\]\((.+?)\) \| (.+?) \|$", line)
    if m:
        step, title, link, decision = m.groups()
        rows.append([step, vv.tex_escape(title).replace("--", "--"), f"\\code{{{vv.tex_escape(link)}}}",
                     vv.tex_escape(decision)])
R.table("index.tex", "|l|>{\\raggedright}p{0.42\\textwidth}|>{\\raggedright\\arraybackslash}p{0.44\\textwidth}|",
        ["step", "experiment (note \\code{step-<step>-*.md})", "decision"],
        [[r[0], r[1], r[3]] for r in rows], size="\\small")
R.number("nSteps", len(rows))

# step 07i
rows = []
for r in I7:
    oc = r["order_counts"]
    rows.append([r["case"], f"{r['reference_steps']}", f"{r['reference_wall_s']:.1f}", f"{r['accepted_steps']}/{r['rejected_steps']}",
                 f"{r['wall_s']:.1f}", f"{r['speedup_vs_reference']:.2f}", f"{r['fgmres_applications']} ({r['rejected_fgmres_applications']})",
                 vv.e(r["max_power_relative_error"], 1), vv.e(r["final_flux_relative_error"], 1),
                 " / ".join(f"{oc.get(str(q), 0)}" for q in range(1, 6))])
R.table("step07i.tex", "|l|r|r|r|r|r|r|r|r|l|",
        ["case", "BE steps", "BE (s)", "acc./rej.", "BDF (s)", "speedup", "FGMRES (rej.)", "max $P$ err.",
         "final flux err.", "order 1/2/3/4/5"], rows, size="\\footnotesize")

# step 07j
LAB = {"fine_backward_euler": "fine BE (64 steps)", "adaptive_backward_euler_rtol_1e-3": "adaptive BE, rtol $10^{-3}$",
       "automatic_bdf5_rtol_1e-3": "automatic BDF5, rtol $10^{-3}$",
       "fixed_maximum_bdf5_rtol_1e-3": "fixed maximum BDF5, rtol $10^{-3}$",
       "adaptive_backward_euler": "adaptive BE", "automatic_bdf5": "automatic BDF5"}
CASE = {"uncoupled_11_group_slow_symmetric": "11 groups, uncoupled, slow symmetric",
        "coupled_2_group_feedback_stress": "2 groups, coupled, thermal mass $\\times0.005$",
        "coupled_11_group_physical_thermal_mass": "11 groups, coupled, physical thermal mass"}
rows = []
for case, d in J7.items():
    first = True
    if "fine_backward_euler_steps" in d:
        rows.append([CASE[case], "fine BE", f"{d['fine_backward_euler_steps']}/0", "--",
                     f"{d['fine_backward_euler_seconds']:.1f}", "--", "--", ""])
        first = False
    for k, v in d.items():
        if not isinstance(v, dict):
            continue
        acc = v.get("accepted_steps", v.get("steps"))
        oc = v.get("order_counts")
        rows.append([CASE[case] if first else "", LAB[k], f"{acc}/{v.get('rejected_steps', 0)}",
                     f"{v['inner_iterations']}", f"{v['seconds']:.1f}",
                     vv.e(v["max_power_relative_error"], 1) if "max_power_relative_error" in v else "--",
                     f"{v['max_mean_temperature_error_k']:.1e}" if "max_mean_temperature_error_k" in v else "--",
                     " / ".join(f"{oc.get(str(q), 0)}" for q in range(1, 6)) if oc else ""])
        first = False
R.table("step07j.tex", "|p{0.2\\textwidth}|l|r|r|r|r|r|l|",
        ["case", "method", "acc./rej.", "inner its.", "CPU (s)", "max $P$ err.", "max $\\bar T$ err. (K)",
         "order 1--5"], rows, size="\\footnotesize")
R.number("spMin", f"{min(r['speedup_vs_reference'] for r in I7):.2f}")
R.number("spMax", f"{max(r['speedup_vs_reference'] for r in I7):.2f}")
R.write_numbers()

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.2))
x = np.arange(len(I7))
axs[0].bar(x - 0.2, [r["reference_wall_s"] for r in I7], 0.4, color=vv.C["grey"], label="fine BE, 64 steps")
axs[0].bar(x + 0.2, [r["wall_s"] for r in I7], 0.4, color=vv.C["red"], label="adaptive BDF, rtol 1e-3")
axs[0].set_xticks(x, [r["case"] for r in I7])
axs[0].set(ylabel="CPU time (s)", title="Step 07i: HP-MR 2D, 11 groups, refine 2")
axs[0].legend(fontsize=7)
for k, r in enumerate(I7):
    oc = r["order_counts"]
    bottom = 0
    for q, c in zip(range(1, 6), vv.CYCLE):
        n = oc.get(str(q), 0)
        axs[1].bar(k, n, bottom=bottom, color=c, label=f"order {q}" if k == 0 and n else None)
        bottom += n
axs[1].set_xticks(x, [r["case"] for r in I7])
axs[1].set(ylabel="accepted steps", title="Orders used by automatic BDF (pre-O15)")
axs[1].legend(fontsize=7)
R.save_fig(fig, "step07i")
print("figures and tables written")
