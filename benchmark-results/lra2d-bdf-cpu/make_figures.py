"""Figures, tables and number macros of the LRA-2D coupled BDF CPU record, from data/.

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py

Reads data/lra2d-refine4.json (run_cases.py) and, if present, the refine-2 cost
probe data/lra2d-refine2.json. The 18 August 2026 values are transcribed from
the README (that record has no machine-readable data). Nothing is recomputed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
D = R.load_json("lra2d-refine4.json")
P2 = R.load_json("lra2d-refine2.json") if (R.data / "lra2d-refine2.json").exists() else None
G, ANL, FEM = D["garnet"], D["anl_reference"], D["cherezov_femcore"]
PROV = D["provenance"]

# 18 Aug 2026 README record (refine 4, same command, pre-audit code)
OLD = {"rods_in": 0.99623051, "rods_out": 1.01481578, "steps": 461, "rejected_steps": 21,
       "first_peak_time_s": 1.47008, "first_peak_power_w_cm3": 5599.35,
       "second_peak_power_w_cm3": 807.20, "power_at_3s_w_cm3": 98.8317,
       "mean_temperature_at_3s_k": 1084.68, "peak_temperature_at_3s_k": 2953.17,
       "fgmres_applications": 14889, "inner_iterations": 352629, "feedback_iterations": 496,
       "solve_seconds": 31.07}

QTY = [("rods_in", "$k$ rods in", "{:.8f}"), ("rods_out", "$k$ rods out", "{:.8f}"),
       ("first_peak_time_s", "first peak time (s)", "{:.5f}"),
       ("first_peak_power_w_cm3", "first peak power (W/cm$^3$)", "{:.2f}"),
       ("second_peak_power_w_cm3", "second peak power (W/cm$^3$)", "{:.2f}"),
       ("power_at_3s_w_cm3", "power at 3 s (W/cm$^3$)", "{:.4f}"),
       ("mean_temperature_at_3s_k", "mean temperature at 3 s (K)", "{:.2f}"),
       ("peak_temperature_at_3s_k", "peak assembly temperature at 3 s (K)", "{:.2f}")]


def rel(a, b):
    return f"{100 * (a / b - 1):+.2f}".replace("-", "\\ensuremath{-}").replace("+", "\\ensuremath{+}")


rows = []
for k, lab, fmt in QTY:
    rows.append([lab, fmt.format(G[k]), fmt.format(OLD[k]), rel(G[k], OLD[k]) if k not in ("rods_in", "rods_out")
                 else ("same 8 digits" if abs(G[k] - OLD[k]) < 5e-9 else f"{(G[k] - OLD[k]) * 1e5:+.3f} pcm"), fmt.format(ANL[k]) if k in ANL else "--",
                 rel(G[k], ANL[k]) if k in ANL else "--", fmt.format(FEM[k]) if k in FEM else "--",
                 rel(G[k], FEM[k]) if k in FEM else "--"])
R.table("results.tex", "|l|r|r|r|r|r|r|r|",
        ["quantity", "now", "18 Aug.", "now vs Aug.\\ (\\%)", "ANL ref.", "vs ANL (\\%)", "FEMCORE",
         "vs FEMCORE (\\%)"], rows, size="\\small")

oc = G["order_counts"]
rows = [["accepted / rejected steps", f"{G['steps']} / {G['rejected_steps']}",
         f"{OLD['steps']} / {OLD['rejected_steps']}"],
        ["FGMRES applications (rejected)", f"{G['fgmres_applications']} ({G['rejected_fgmres_applications']})",
         f"{OLD['fgmres_applications']}"],
        ["inner iterations", f"{G['inner_iterations']}", f"{OLD['inner_iterations']}"],
        ["feedback constituent solves", f"{G['feedback_iterations']}", f"{OLD['feedback_iterations']}"],
        ["steps at order 1/2/3/4/5", " / ".join(str(oc.get(str(q), 0)) for q in range(1, 6)), "not recorded"],
        ["min / max step (s)", f"{vv.e(G['min_step_s'], 1)} / {G['max_step_s']:.3g}", "not recorded"],
        ["transient march time (s)", f"{G['solve_seconds']:.2f}", f"{OLD['solve_seconds']:.2f}"],
        ["whole process wall time (s)", f"{D['process_wall_seconds']:.1f}", "not recorded"]]
if P2 is not None:
    g2 = P2["garnet"]
    rows.append(["refine-2 probe: steps, march (s)", f"{g2['steps']} / {g2['rejected_steps']}, "
                 f"{g2['solve_seconds']:.1f} s", "--"])
R.table("cost.tex", "|l|r|r|", ["cost", "now", "18 Aug."], rows)

R.number("runDate", PROV["date"][:10])
R.number("runCommit", PROV["commit"])
R.number("wall", f"{D['process_wall_seconds']:.0f}")
R.number("march", f"{G['solve_seconds']:.1f}")
R.number("nAcc", G["steps"])
R.number("nRej", G["rejected_steps"])
R.number("kSame", "all 8 stored digits" if max(abs(G[k] - OLD[k]) for k in ("rods_in", "rods_out")) < 5e-9
         else "%.3f / %.3f pcm" % tuple((G[k] - OLD[k]) * 1e5 for k in ("rods_in", "rods_out")))
for k, key in (("first_peak_power_w_cm3", "dPeak"), ("first_peak_time_s", "dTpeak"),
               ("power_at_3s_w_cm3", "dPthree"), ("second_peak_power_w_cm3", "dPsecond")):
    R.number(key, rel(G[k], OLD[k]))
    R.number(key + "Anl", rel(G[k], ANL[k]))
R.number("innerRatio", f"{G['inner_iterations'] / OLD['inner_iterations']:.2f}")
# ------------------------------------------------------- static-convergence ladder (run_static.py)
S = R.load_json("lra2d-static-ladder.json")
OLDS = {1: (1.00389122, 1.02826090), 2: (0.99749892, 1.01677507), 4: (0.99623051, 1.01481578),
        8: (0.99624987, 1.01508744), 15: (0.99632537, 1.01532020)}   # 18 Aug README table
REFS = S["references"]
rows, same = [], True
for refine in S["setup"]["refines"]:
    ri = next(r for r in S["rows"] if r["refine"] == refine and r["control"] == "in")
    ro = next(r for r in S["rows"] if r["refine"] == refine and r["control"] == "out")
    oi, oo = OLDS[refine]
    same &= abs(round(ri["k_eff"], 8) - oi) < 5e-9 and abs(round(ro["k_eff"], 8) - oo) < 5e-9
    rows.append([f"{ri['cell_cm']:.4g}", str(refine), f"{ri['k_eff']:.8f}", f"{ro['k_eff']:.8f}",
                 f"{(ri['k_eff'] - oi) * 1e5:+.4f} / {(ro['k_eff'] - oo) * 1e5:+.4f}",
                 vv.neg(f"{(ri['k_eff'] - REFS['anl_original']['in']) * 1e5:+.1f}"),
                 vv.neg(f"{(ro['k_eff'] - REFS['anl_original']['out']) * 1e5:+.1f}"),
                 f"{ri['outer_iterations']} / {ro['outer_iterations']}",
                 f"{ri['inner_iterations']} / {ro['inner_iterations']}",
                 f"{ri['solve_seconds']:.2f} / {ro['solve_seconds']:.2f}"])
rows.append(["ANL original", "--", f"{REFS['anl_original']['in']:.5f}", f"{REFS['anl_original']['out']:.5f}",
             "--", "0", "0", "--", "--", "--"])
rows.append(["FEMCORE", "--", f"{REFS['cherezov_femcore']['in']:.5f}", f"{REFS['cherezov_femcore']['out']:.5f}",
             "--", "--", "--", "--", "--", "--"])
R.table("static.tex", "|r|r|r|r|r|r|r|r|r|r|",
        ["cell (cm)", "refine", "$k$ rods in", "$k$ rods out", "now $-$ Aug.\\ (pcm, in / out)",
         "in vs ANL (pcm)", "out vs ANL (pcm)", "outers in / out", "inners in / out", "solve (s) in / out"],
        rows, size="\\footnotesize")
R.number("staticSame", "identical to all 8 printed digits" if same else "changed (see table)")
R.number("staticCommit", S["provenance"]["commit"])
R.number("staticDate", S["provenance"]["date"][:10])
R.write_numbers()

# ------------------------------------------------------------------ figure
H = D["adaptive_history"]
t = np.array(H["times_s"])
p = np.array(H["power_w_cm3"])
fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.1))
fig.subplots_adjust(wspace=0.42)
axs[0].semilogy(t, p, color=vv.C["red"], lw=1.0)
axs[0].plot([ANL["first_peak_time_s"]], [ANL["first_peak_power_w_cm3"]], "x", color="k", label="ANL ref. peak")
axs[0].plot([FEM["first_peak_time_s"]], [FEM["first_peak_power_w_cm3"]], "+", color=vv.C["blue"],
            label="FEMCORE peak")
axs[0].set(xlabel="time (s)", ylabel="core-average power (W/cm$^3$)", title="Power")
axs[0].legend(fontsize=7)
axs[1].plot(t, H["mean_temperature_k"], color=vv.C["orange"], label="mean")
axs[1].plot(t, H["peak_assembly_temperature_k"], color=vv.C["brown"], label="peak assembly")
axs[1].set(xlabel="time (s)", ylabel="temperature (K)", title="Temperature")
axs[1].legend(fontsize=7)
w = np.array(H["widths_s"])
q = np.array(H["orders"])
sc = axs[2].scatter(t[1:], w, c=q, s=6, cmap="viridis", vmin=1, vmax=5)
axs[2].set(yscale="log", xlabel="time (s)", ylabel="accepted step (s)", title="Step width (colour: order)")
fig.colorbar(sc, ax=axs[2], ticks=range(1, 6))
R.save_fig(fig, "history")
print("figures and tables written")
