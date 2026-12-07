"""Tables and figure of the transient-acceleration record index and its HP-MR JSON records.

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py

Reads README.md (step index), hpmr-adaptive-bdf-refine2.json (step 07i) and
hpmr-bdf-speedup-diagnosis.json (step 07j), both August 2026, and the
current-code rerun data/hpmr-bdf-<case>.json (run_cases.py, 4 December 2026);
nothing is recomputed.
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
# ------------------------------------------------ 07i/07j rerun (current code)
CASES = ("slow-symmetric", "fast-symmetric", "fast-asymmetric")
NEW = {c: R.load_json(f"hpmr-bdf-{c}.json") for c in CASES}
PROV = NEW[CASES[0]]["provenance"]
RLAB = {"ref": "BDF2 reference", "check": "BDF2, half steps", "be64": "fixed BE, 64 steps",
        "adaptive_be": "adaptive BE", "automatic_bdf5": "automatic BDF5"}


def run(c, label, rtol=None):
    return next(r for r in NEW[c]["runs"] if r["label"] == label
                and (rtol is None or r.get("adaptive_rtol") == rtol))


def orders(r):
    oc = r["order_counts"]
    return " / ".join(f"{oc.get(str(q), 0)}" for q in range(1, 6))


RTOLS = sorted({r["adaptive_rtol"] for r in NEW[CASES[0]]["runs"] if r.get("adaptive_rtol")}, reverse=True)
rows = []
for c in CASES:
    d = NEW[c]
    first = True
    seq = [("ref", None), ("check", None), ("be64", None)] + [(l, t) for t in RTOLS
                                                             for l in ("adaptive_be", "automatic_bdf5")]
    for label, rtol in seq:
        r = run(c, label, rtol)
        v = r.get("vs_ref")
        rows.append([f"{c} ({d['setup']['duration_s']:g} s)" if first else "",
                     RLAB[label] + (f", rtol {vv.e(rtol, 0)}" if rtol else
                                    f" ({r['requested_steps']})" if label in ("ref", "check") else ""),
                     f"{r['accepted_steps']}/{r['rejected_steps']}", orders(r), f"{r['inner_iterations']}",
                     f"{r['fgmres_applications']}", f"{r['wall_s']:.1f}",
                     vv.e(v["max_power_relative_error"], 1) if v else "(ref.)",
                     vv.e(v["final_flux_relative_error"], 1) if v else "",
                     vv.e(r["vs_be64"]["max_power_relative_error"], 1) if "vs_be64" in r else "--"])
        first = False
R.table("rerun.tex", "|l|l|r|l|r|r|r|r|r|r|",
        ["case", "method", "acc./rej.", "order 1/2/3/4/5", "inner its.", "FGMRES", "CPU (s)",
         "max $P$ err.", "final flux err.", "max $P$ err.\\ vs BE64"], rows, size="\\footnotesize")

# old (Aug, 07i) vs new: automatic BDF5 at rtol 1e-3 against the 64-step BE run
rows = []
for c in CASES:
    o = next(r for r in I7 if r["case"] == c)
    n, be = run(c, "automatic_bdf5", 1e-3), run(c, "be64")
    rows.append([c, f"{o['accepted_steps']}/{o['rejected_steps']}", f"{n['accepted_steps']}/{n['rejected_steps']}",
                 " / ".join(f"{o['order_counts'].get(str(q), 0)}" for q in range(1, 6)), orders(n),
                 f"{o['inner_iterations']}", f"{n['inner_iterations']}",
                 vv.e(o["max_power_relative_error"], 1), vv.e(n["vs_be64"]["max_power_relative_error"], 1),
                 vv.e(n["vs_ref"]["max_power_relative_error"], 1),
                 f"{o['speedup_vs_reference']:.2f}", f"{be['wall_s'] / n['wall_s']:.2f}"])
R.table("oldnew.tex", "|l|r|r|l|l|r|r|r|r|r|r|r|",
        ["case", "acc./rej.\\ Aug.", "now", "orders Aug.", "orders now", "inner Aug.", "inner now",
         "$P$ err.\\ vs BE64 Aug.", "now", "now vs ref.", "speedup vs BE64 Aug.", "now"],
        rows, size="\\footnotesize")


# matched error: adaptive-BE inner work at the BDF5 error, log-log interpolation of the two BE points
import math  # noqa: E402
rows, matched = [], {}
for c in CASES:
    be = [run(c, "adaptive_be", t) for t in RTOLS]
    x = [math.log(r["inner_iterations"]) for r in be]
    y = [math.log(r["vs_ref"]["max_power_relative_error"]) for r in be]
    slope = (y[1] - y[0]) / (x[1] - x[0])
    for t in RTOLS:
        b = run(c, "automatic_bdf5", t)
        e = math.log(b["vs_ref"]["max_power_relative_error"])
        w = math.exp(x[0] + (e - y[0]) / slope)
        inside = min(y) <= e <= max(y)
        matched[(c, t)] = (w / b["inner_iterations"], inside)
        rows.append([c if t == RTOLS[0] else "", vv.e(t, 0), vv.e(b["vs_ref"]["max_power_relative_error"], 1),
                     f"{b['inner_iterations']}", f"{w:.0f}", f"{w / b['inner_iterations']:.2f}",
                     "interpolated" if inside else "extrapolated", f"{slope:.2f}"])
R.table("matched.tex", "|l|r|r|r|r|r|l|r|",
        ["case", "BDF5 rtol", "BDF5 max $P$ err.", "BDF5 inner", "BE inner at that err.", "BE / BDF5",
         "BE curve", "BE slope"], rows, size="\\small")
mi = [v for (c, t), (v, ins) in matched.items() if ins]
me = [v for (c, t), (v, ins) in matched.items() if not ins]
R.number("matchInMin", f"{min(mi):.1f}")
R.number("matchInMax", f"{max(mi):.1f}")
R.number("matchExMin", f"{min(me):.1f}")
R.number("matchExMax", f"{max(me):.1f}")
R.number("innerSpMin", f"{min(run(c, 'be64')['inner_iterations'] / run(c, 'automatic_bdf5', 1e-3)['inner_iterations'] for c in CASES):.1f}")
R.number("innerSpMax", f"{max(run(c, 'be64')['inner_iterations'] / run(c, 'automatic_bdf5', 1e-3)['inner_iterations'] for c in CASES):.1f}")


R.number("newCommit", PROV["commit"])
R.number("newDate", PROV["date"][:10])
R.number("newSpMin", f"{min(run(c, 'be64')['wall_s'] / run(c, 'automatic_bdf5', 1e-3)['wall_s'] for c in CASES):.1f}")
R.number("newSpMax", f"{max(run(c, 'be64')['wall_s'] / run(c, 'automatic_bdf5', 1e-3)['wall_s'] for c in CASES):.1f}")
R.number("refErrMax", vv.e(max(run(c, "check")["vs_ref"]["max_power_relative_error"] for c in CASES), 1))
R.number("beErrs", " / ".join(vv.e(run(c, "be64")["vs_ref"]["max_power_relative_error"], 1) for c in CASES))
R.number("maxOrder", max(max(int(q) for q in r["order_counts"]) for c in CASES for r in NEW[c]["runs"]
                         if r["label"] == "automatic_bdf5"))
R.number("refSteps", NEW[CASES[0]]["setup"]["reference"]["steps"])
R.number("refTol", vv.e(NEW[CASES[0]]["setup"]["reference"]["tol_step"], 0))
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

# rerun: error against work, per case
fig, axs = plt.subplots(1, 3, figsize=(10.0, 3.2))
MK = {1e-3: "o", 1e-4: "s", 1e-5: "^"}
for ax, c in zip(axs, CASES):
    be = run(c, "be64")
    ax.loglog(be["inner_iterations"], be["vs_ref"]["max_power_relative_error"], "D", color=vv.C["grey"],
              label="fixed BE, 64 steps")
    chk = run(c, "check")
    ax.loglog(chk["inner_iterations"], chk["vs_ref"]["max_power_relative_error"], "v", color="k",
              label=f"BDF2, {chk['requested_steps']} steps")
    for label, col in (("adaptive_be", vv.C["blue"]), ("automatic_bdf5", vv.C["red"])):
        rs = [run(c, label, t) for t in RTOLS]
        ax.loglog([r["inner_iterations"] for r in rs], [r["vs_ref"]["max_power_relative_error"] for r in rs],
                  "-", color=col, lw=0.8)
        for t, r in zip(RTOLS, rs):
            ax.loglog(r["inner_iterations"], r["vs_ref"]["max_power_relative_error"], MK.get(t, "o"),
                      color=col, label=f"{RLAB[label]}, rtol {t:g}")
    ax.set(xlabel="inner iterations", title=c)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks([3e4, 1e5, 3e5], ["$3\\times10^4$", "$10^5$", "$3\\times10^5$"])
axs[0].set(ylabel="max $|P/P_{ref}-1|$")
axs[2].legend(fontsize=6, loc="lower left")
R.save_fig(fig, "rerun_work")

# ------------------------------------------------ 07j coupled gates rerun (run_coupled.py)
GATES = ("stress-2g", "physical-11g")
GLAB = {"stress-2g": "2 groups, thermal mass $\\times0.005$", "physical-11g": "11 groups, physical thermal mass"}
CP = {g: R.load_json(f"hpmr-coupled-{g}.json") for g in GATES}


def crun(g, label, rtol=None):
    return next(r for r in CP[g]["runs"] if r["label"] == label
                and (rtol is None or r.get("adaptive_rtol") == rtol))


CRT = sorted({r["adaptive_rtol"] for r in CP[GATES[0]]["runs"] if r.get("adaptive_rtol")}, reverse=True)
rows = []
for g in GATES:
    first = True
    for label, rtol in [("ref", None), ("check", None), ("be64", None)] + [
            (lab, t) for t in CRT for lab in ("adaptive_be", "automatic_bdf5")]:
        r = crun(g, label, rtol)
        v = r.get("vs_ref")
        rows.append([GLAB[g] if first else "",
                     RLAB[label] + (f", rtol {vv.e(rtol, 0)}" if rtol else
                                    f" ({r['requested_steps']})" if label in ("ref", "check") else ""),
                     f"{r['accepted_steps']}/{r['rejected_steps']}", orders(r), f"{r['inner_iterations']}",
                     f"{r['wall_s']:.1f}",
                     vv.e(v["max_power_relative_error"], 1) if v else "(ref.)",
                     vv.e(v["max_mean_temperature_error_k"], 1) if v else "",
                     vv.e(v["max_peak_temperature_error_k"], 1) if v else "",
                     vv.e(v["final_flux_shape_relative_error"], 1) if v else ""])
        first = False
R.table("coupled.tex", "|p{0.15\\textwidth}|l|r|l|r|r|r|r|r|r|",
        ["gate", "method", "acc./rej.", "order 1/2/3/4/5", "inner its.", "CPU (s)", "max $P$ err.",
         "max $\\bar T$ err.\\ (K)", "max $T_{max}$ err.\\ (K)", "final flux err."], rows, size="\\footnotesize")

# August (07j, vs 64-step BE) against now, rtol 1e-3
JOLD = {"stress-2g": J7["coupled_2_group_feedback_stress"], "physical-11g": J7["coupled_11_group_physical_thermal_mass"]}
rows = []
for g in GATES:
    for key, label in (("adaptive_backward_euler", "adaptive_be"), ("automatic_bdf5", "automatic_bdf5")):
        o, n = JOLD[g][key], crun(g, label, 1e-3)
        rows.append([GLAB[g] if key.startswith("adaptive") else "", RLAB[label],
                     f"{o['accepted_steps']}/{o['rejected_steps']}", f"{n['accepted_steps']}/{n['rejected_steps']}",
                     f"{o['inner_iterations']}", f"{n['inner_iterations']}", f"{o['seconds']:.2f}",
                     f"{n['wall_s']:.2f}", vv.e(o["max_power_relative_error"], 1),
                     vv.e(n["vs_be64"]["max_power_relative_error"], 1),
                     vv.e(n["vs_ref"]["max_power_relative_error"], 1),
                     vv.e(o["max_mean_temperature_error_k"], 1), vv.e(n["vs_ref"]["max_mean_temperature_error_k"], 1)])
R.table("coupledoldnew.tex", "|p{0.13\\textwidth}|l|r|r|r|r|r|r|r|r|r|r|r|",
        ["gate", "method", "acc./rej.\\ Aug.", "now", "inner Aug.", "now", "CPU Aug.", "now",
         "$P$ err.\\ vs BE64 Aug.", "now", "now vs ref.", "$\\bar T$ err.\\ Aug.\\ (vs BE64)", "now (vs ref.)"],
        rows, size="\\scriptsize")

# matched power error and matched mean-T error, as for the uncoupled rerun
rows, cm = [], {}
for g in GATES:
    for qty, key in (("$P$", "max_power_relative_error"), ("$\\bar T$", "max_mean_temperature_error_k")):
        be = [crun(g, "adaptive_be", t) for t in CRT]
        x = [math.log(r["inner_iterations"]) for r in be]
        y = [math.log(r["vs_ref"][key]) for r in be]
        slope = (y[1] - y[0]) / (x[1] - x[0])
        for t in CRT:
            b = crun(g, "automatic_bdf5", t)
            e = math.log(b["vs_ref"][key])
            w = math.exp(x[0] + (e - y[0]) / slope)
            inside = min(y) <= e <= max(y)
            cm[(g, key, t)] = (w / b["inner_iterations"], inside)
            rows.append([GLAB[g] if (qty == "$P$" and t == CRT[0]) else "", qty if t == CRT[0] else "",
                         vv.e(t, 0), vv.e(b["vs_ref"][key], 1), f"{b['inner_iterations']}", f"{w:.0f}",
                         f"{w / b['inner_iterations']:.2f}", "interpolated" if inside else "extrapolated",
                         f"{slope:.2f}"])
R.table("coupledmatched.tex", "|p{0.17\\textwidth}|l|r|r|r|r|r|l|r|",
        ["gate", "error", "BDF5 rtol", "BDF5 err.", "BDF5 inner", "BE inner at that err.", "BE / BDF5",
         "BE curve", "BE slope"], rows, size="\\footnotesize")
R.number("cpCommit", CP[GATES[0]]["provenance"]["commit"])
R.number("cpDate", CP[GATES[0]]["provenance"]["date"][:10])
R.number("cpRefSteps", CP[GATES[0]]["setup"]["reference"]["steps"])
R.number("cpRefErrP", vv.e(max(crun(g, "check")["vs_ref"]["max_power_relative_error"] for g in GATES), 1))
R.number("cpRefErrT", vv.e(max(crun(g, "check")["vs_ref"]["max_mean_temperature_error_k"] for g in GATES), 1))
R.number("cpMatchPPhys", f"{cm[('physical-11g', 'max_power_relative_error', 1e-3)][0]:.1f}")
R.number("cpMatchPStress", f"{cm[('stress-2g', 'max_power_relative_error', 1e-3)][0]:.1f}")
R.number("cpRiseStress", f"{crun('stress-2g', 'ref')['mean_temperature_rise_k']:.3f}")
R.number("cpRisePhys", f"{crun('physical-11g', 'ref')['mean_temperature_rise_k']:.4f}")
R.write_numbers()

fig, axs = plt.subplots(1, 4, figsize=(12.0, 3.0))
for k, g in enumerate(GATES):
    for j, (key, ylab) in enumerate((("max_power_relative_error", "max $|P/P_{ref}-1|$"),
                                     ("max_mean_temperature_error_k", "max $|\\bar T-\\bar T_{ref}|$ (K)"))):
        ax = axs[2 * k + j]
        be = crun(g, "be64")
        ax.loglog(be["inner_iterations"], be["vs_ref"][key], "D", color=vv.C["grey"], label="fixed BE, 64 steps")
        chk = crun(g, "check")
        ax.loglog(chk["inner_iterations"], chk["vs_ref"][key], "v", color="k",
                  label=f"BDF2, {chk['requested_steps']} steps")
        for label, col in (("adaptive_be", vv.C["blue"]), ("automatic_bdf5", vv.C["red"])):
            rs = [crun(g, label, t) for t in CRT]
            ax.loglog([r["inner_iterations"] for r in rs], [r["vs_ref"][key] for r in rs], "-", color=col, lw=0.8)
            for t, r in zip(CRT, rs):
                ax.loglog(r["inner_iterations"], r["vs_ref"][key], MK.get(t, "o"), color=col,
                          label=f"{RLAB[label]}, rtol {t:g}")
        ax.set(xlabel="inner iterations", ylabel=ylab, title=g)
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
axs[0].legend(fontsize=5.5, loc="lower left")
fig.subplots_adjust(wspace=0.5)
R.save_fig(fig, "coupled_work")
print("figures and tables written")
