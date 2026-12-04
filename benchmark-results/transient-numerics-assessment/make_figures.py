"""Tables and figure of the independent analytic probes (no GARNET solver).

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py

Reads only analytic-probes.json (written by tools/assess_transient_numerics.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
D = json.loads((R.root / "analytic-probes.json").read_text())
PK = D["point_kinetics"]
WLAB = {"prompt_jump_and_tail": "prompt jump and tail, 0--10 s",
        "tail_with_exact_initial_state_and_previous_sample": "tail only, 0.5--10 s, exact start"}

rows = []
for w in PK["windows"]:
    first = True
    for r in w["rows"]:
        rows.append([WLAB[w["name"]] if first else "", f"{r['width_s']:g}", f"{r['backward-euler']['steps']}",
                     vv.e(r["backward-euler"]["max_endpoint_relative_population_error"], 2),
                     vv.e(r["lagged-ftm"]["max_endpoint_relative_population_error"], 2)])
        first = False
R.table("pk.tex", "|l|r|r|r|r|", ["window", "width (s)", "steps", "backward Euler", "lagged FTM"], rows)

rows = [[f"{r['precursor_unit_multiplier']:g}", f"{r['flux_relative_defect']:g}", f"{r['precursor_defect']:g}",
         f"{r['rtol']:g}", f"{r['combined_norm']:.4g}", "accept" if r["passes_norm_test"] else "reject"]
        for r in D["raw_error_norm_unit_sensitivity"]]
R.table("norm.tex", "|r|r|r|r|r|l|", ["precursor unit $\\times$", "flux rel. defect", "precursor defect",
                                     "rtol", "joined norm $E$", "test"], rows)

rows = [[f"{r['neutronics_fraction']:g}", f"{r['attempt_count_reduction']:g}",
         f"{r['cost_per_attempt_multiplier']:g}", f"{r['hypothetical_total_speedup']:.3f}"]
        for r in D["illustrative_cost_model"]]
R.table("cost.tex", "|r|r|r|r|", ["neutronics fraction", "attempt reduction", "cost per attempt",
                                  "hypothetical speedup"], rows)

R.table("params.tex", "|l|r|", ["point-kinetics parameter", "value"],
        [["$\\beta$", f"{PK['beta']}"], ["$\\lambda$ (s$^{-1}$)", f"{PK['decay_per_s']}"],
         ["$\\Lambda$ (s)", f"{PK['generation_time_s']}"], ["$\\rho$", f"{PK['reactivity']}"],
         ["eigenvalues (s$^{-1}$)", ", ".join(f"{x:.5g}" for x in PK["eigenvalues_per_s"])]])
R.number("srcRev", D["source_revision"][:7])
R.number("selfChecks", D["self_checks"])
R.write_numbers()

fig, ax = plt.subplots(figsize=(5.4, 3.4))
for w, ls in zip(PK["windows"], ("-", "--")):
    h = [r["width_s"] for r in w["rows"]]
    for m, c in (("backward-euler", vv.C["blue"]), ("lagged-ftm", vv.C["red"])):
        ax.loglog(h, [r[m]["max_endpoint_relative_population_error"] for r in w["rows"]], "o" + ls,
                  color=c, label=f"{m.replace('-', ' ')}, {WLAB[w['name']].replace('--', '-')}")
ax.set(xlabel="step width (s)", ylabel="max endpoint relative error", title="One-family point kinetics, rho = 0.002")
ax.legend(fontsize=6)
R.save_fig(fig, "pk")
print("figures and tables written")
