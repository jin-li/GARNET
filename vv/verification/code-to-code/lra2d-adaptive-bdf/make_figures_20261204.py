"""Figures and tables of the 2026-12-04 edition (blockwise error norm, current code).

    MPLCONFIGDIR=/tmp/garnet-matplotlib PYTHONPATH=../../../.. python make_figures_20261204.py

Reads the new records data-2026-12-04/*.json (run_edition_20261204.py) and the
old ones data/*.json + benchmark-summary.json + data/rejection-policy-summary.json
(concatenated norm, August/October 2026), and writes figures/e1204_*.pdf and
tables/e1204_*.tex plus tables/e1204_numbers.tex. Nothing is recomputed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OLD, NEW = ROOT / "data", ROOT / "data-2026-12-04"
FIG, TAB = ROOT / "figures", ROOT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 7.5, "figure.dpi": 160,
                     "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.25})
SUMMARY = json.loads((ROOT / "benchmark-summary.json").read_text())
REJ = json.loads((OLD / "rejection-policy-summary.json").read_text())
ANL = SUMMARY["anl_reference"]
NUM: dict[str, str] = {}


def load(d, name):
    p = d / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def m(payload):
    """Solver metrics of a record (new key 'garnet', old key 'ndgpu')."""
    return payload.get("garnet") or payload["ndgpu"]


def tex_table(name, spec, header, rows, size="\\small"):
    lines = [f"{{{size}", f"\\begin{{tabular}}{{{spec}}}", "\\hline", " & ".join(header) + " \\\\", "\\hline"]
    lines += [" & ".join(str(c) for c in r) + " \\\\" for r in rows]
    lines += ["\\hline", "\\end{tabular}", "}"]
    (TAB / f"e1204_{name}.tex").write_text("\n".join(lines) + "\n")


def rt(r):
    """'2e-4' -> '$2\\times10^{-4}$', '1e-4' -> '$10^{-4}$'."""
    mant, ex = r.split("e-")
    return "$" + ("" if mant == "1" else mant + "\\times") + "10^{-" + str(int(ex)) + "}$"


def pct(x, nd=2):
    s = f"{x:+.{nd}f}"
    return s.replace("-", "$-$").replace("+", "$+$")


def save(fig, name):
    fig.savefig(FIG / f"e1204_{name}.pdf")
    fig.savefig(FIG / f"e1204_{name}.png")
    plt.close(fig)


PROV = load(NEW, "bdf5-cell-refine4-rtol-1e-3")["provenance"]
NUM["eCommit"] = PROV["commit"]
NUM["eDate"] = PROV["date"][:10]

# ---------------------------------------------------------------- 1. ANL accuracy at 1 cm (cell-local, 1e-5)
KEYS = [("first_peak_time_s", "first-peak time"), ("first_peak_power_w_cm3", "first-peak power"),
        ("second_peak_power_w_cm3", "second-peak power"), ("power_at_3s_w_cm3", "power at 3 s"),
        ("mean_temperature_at_3s_k", "mean temperature at 3 s"),
        ("peak_temperature_at_3s_k", "peak assembly temperature at 3 s")]
o15, n15 = m(load(OLD, "bdf5-cell-refine15-rtol-1e-5")), m(load(NEW, "bdf5-cell-refine15-rtol-1e-5"))
rows, mx_old, mx_new = [], 0.0, 0.0
for k, lab in KEYS:
    eo, en = 100 * (o15[k] / ANL[k] - 1), 100 * (n15[k] / ANL[k] - 1)
    if k not in ("mean_temperature_at_3s_k", "peak_temperature_at_3s_k"):
        mx_old, mx_new = max(mx_old, abs(eo)), max(mx_new, abs(en))
    rows.append([lab, f"{ANL[k]:g}", f"{o15[k]:.5g}", pct(eo), f"{n15[k]:.5g}", pct(en),
                 pct(100 * (n15[k] / o15[k] - 1), 3)])
rows.append(["$k$ rods in / out", f"{ANL['rods_in']} / {ANL['rods_out']}",
             f"{o15['rods_in']:.6f} / {o15['rods_out']:.6f}", "", f"{n15['rods_in']:.6f} / {n15['rods_out']:.6f}",
             "", f"{1e5 * (n15['rods_in'] - o15['rods_in']):+.3f} / {1e5 * (n15['rods_out'] - o15['rods_out']):+.3f} pcm"])
tex_table("anl", "|l|r|r|r|r|r|r|", ["observable (1 cm, cell-local, rtol $10^{-5}$)", "ANL", "old", "old vs ANL (\\%)",
                                     "new", "new vs ANL (\\%)", "new vs old (\\%)"], rows)
NUM["eAnlMaxOld"] = f"{mx_old:.2f}"
NUM["eAnlMaxNew"] = f"{mx_new:.2f}"
# 1 cm temporal check (rtol 1e-6, new code): temporal error of the 1e-5 runs, old and new
t15 = load(NEW, "bdf5-cell-refine15-rtol-1e-6")
if t15 is not None:
    t15 = m(t15)
    rows = []
    for k, lab in KEYS:
        rows.append([lab, f"{t15[k]:.5g}", pct(100 * (n15[k] / t15[k] - 1), 3), pct(100 * (o15[k] / t15[k] - 1), 3),
                     pct(100 * (t15[k] / ANL[k] - 1))])
    tex_table("fine_tight", "|l|r|r|r|r|", ["observable, 1 cm", "new, rtol $10^{-6}$",
                                           "new $10^{-5}$ vs it (\\%)", "old $10^{-5}$ vs it (\\%)",
                                           "$10^{-6}$ vs ANL (\\%)"], rows)
    NUM["eFineTightSteps"] = f"{t15['steps']}/{t15['rejected_steps']}"
    NUM["eFineTightWall"] = f"{t15['solve_seconds'] / 60:.0f}"
    NUM["eFineNewPOneErr"] = pct(100 * (n15["first_peak_power_w_cm3"] / t15["first_peak_power_w_cm3"] - 1), 2)
    NUM["eFineOldPOneErr"] = pct(100 * (o15["first_peak_power_w_cm3"] / t15["first_peak_power_w_cm3"] - 1), 2)
    NUM["eFineTightAnlMax"] = f"{max(abs(100 * (t15[k] / ANL[k] - 1)) for k, _ in KEYS[:4]):.2f}"

# ---------------------------------------------------------------- 2. matched temporal error (cell-local, 3.75 cm)
REF_OLD = m(load(OLD, "bdf5-cell-refine4-rtol-1e-6"))
REF_NEW = m(load(NEW, "bdf5-cell-refine4-rtol-1e-6"))


def p1err(rec, ref):
    return m(rec)["first_peak_power_w_cm3"] / ref["first_peak_power_w_cm3"] - 1


def best_wall(d, name):
    walls = [m(r)["solve_seconds"] for r in (load(d, name), load(d, f"{name}-repeat2"), load(d, f"{name}-repeat3"))
             if r is not None]
    return min(walls), len(walls)


def avail(prefix, rtols):
    out = {r: load(NEW, f"{prefix}-rtol-{r}") for r in rtols}
    return {r: v for r, v in out.items() if v is not None}


BDF_R = avail("bdf5-cell-refine4", ("3e-2", "1e-2", "3e-3", "1e-3"))
BE_R = avail("backward-euler-cell-refine4", ("1e-3", "3e-4", "2e-4", "1e-4", "5e-5", "3e-5", "1e-5", "5e-6"))
bdf_old, be_old = load(OLD, "bdf5-cell-refine4-rtol-1e-3"), load(OLD, "backward-euler-cell-refine4-rtol-1e-4")
pts = sorted(((abs(p1err(v, REF_NEW)), m(v)) for v in BE_R.values()), key=lambda t: t[0])


def be_at(err, key):
    """BE work at |P1 error| = err: log-log interpolation in the BE runs (or end-segment extrapolation)."""
    xs = [math.log(e) for e, _ in pts]
    ys = [math.log(g[key]) for _, g in pts]
    x = math.log(err)
    if xs[0] <= x <= xs[-1]:
        return math.exp(float(np.interp(x, xs, ys))), True
    i = 0 if x < xs[0] else len(xs) - 2
    s = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
    return math.exp(ys[i] + s * (x - xs[i])), False


rows = []
for d, recs, ref, lab, meth in ((OLD, {"1e-3": bdf_old}, REF_OLD, "old", "BDF5 auto"),
                                (NEW, BDF_R, REF_NEW, "new", "BDF5 auto"),
                                (OLD, {"1e-4": be_old}, REF_OLD, "old", "BE"),
                                (NEW, BE_R, REF_NEW, "new", "BE")):
    for r, rec in sorted(recs.items(), key=lambda kv: -float(kv[0])):
        g = m(rec)
        rows.append([f"{meth}, {rt(r)} ({lab})", f"{g['steps']}/{g['rejected_steps']}", f"{g['fgmres_applications']}",
                     f"{g['inner_iterations']}", f"{g['solve_seconds']:.1f}", pct(100 * p1err(rec, ref), 3),
                     pct(100 * (g["first_peak_time_s"] / ref["first_peak_time_s"] - 1), 3)])
tex_table("matched_runs", "|l|r|r|r|r|r|r|", ["run (cell-local, 3.75 cm)", "acc./rej.", "FGMRES", "inner", "CPU (s)",
                                              "$P_1$ error (\\%)", "$t_1$ error (\\%)"], rows, size="\\footnotesize")

rows, inside_ratios = [], []
for r, rec in sorted(BDF_R.items(), key=lambda kv: -float(kv[0])):
    g, e = m(rec), abs(p1err(rec, REF_NEW))
    rat = {k: be_at(e, k) for k in ("steps", "fgmres_applications", "inner_iterations", "solve_seconds")}
    ins = rat["inner_iterations"][1]
    if ins:
        inside_ratios.append((r, e, {k: v[0] / g[k] for k, v in rat.items()}))
    rows.append([rt(r), pct(100 * p1err(rec, REF_NEW), 3), f"{g['inner_iterations']}",
                 f"{rat['inner_iterations'][0]:.0f}"] +
                [f"{rat[k][0] / g[k]:.2f}" for k in ("steps", "fgmres_applications", "inner_iterations",
                                                      "solve_seconds")] +
                ["interpolated" if ins else "extrapolated"])
o = SUMMARY["cell_local_matched_performance"]["backward_euler_over_bdf5"]
rows.append([f"old: {rt('1e-3')}", "$-$3.113", "315381", "1512769 (BE $10^{-4}$, $-$2.92\\%)", f"{o['accepted_steps']:.2f}",
             f"{o['fgmres']:.2f}", f"{o['inner']:.2f}", f"{o['seconds']:.2f}", "paired"])
tex_table("matched_ratio", "|l|r|r|r|r|r|r|r|l|", ["BDF5 rtol", "$P_1$ err.\\ (\\%)", "BDF5 inner",
                                                  "BE inner at that err.", "BE/BDF5 steps", "FGMRES", "inner",
                                                  "CPU", "BE curve"], rows, size="\\footnotesize")
if inside_ratios:
    NUM["eMatchInnerMin"] = f"{min(x[2]['inner_iterations'] for x in inside_ratios):.1f}"
    NUM["eMatchInnerMax"] = f"{max(x[2]['inner_iterations'] for x in inside_ratios):.1f}"
    NUM["eMatchWallMin"] = f"{min(x[2]['solve_seconds'] for x in inside_ratios):.1f}"
    NUM["eMatchWallMax"] = f"{max(x[2]['solve_seconds'] for x in inside_ratios):.1f}"
    NUM["eMatchErrRange"] = (f"{100 * min(x[1] for x in inside_ratios):.2g}--"
                             f"{100 * max(x[1] for x in inside_ratios):.2g}")
    NUM["eMatchRtols"] = ", ".join(rt(x[0]) for x in inside_ratios)
gb = m(BDF_R["1e-3"])
e_b = abs(p1err(BDF_R["1e-3"], REF_NEW))
w_ex, _ = be_at(e_b, "inner_iterations")
NUM["eBdfErr"] = pct(100 * p1err(BDF_R["1e-3"], REF_NEW), 3)
NUM["eBdfInner"] = str(gb["inner_iterations"])
NUM["eBdfSteps"] = f"{gb['steps']}/{gb['rejected_steps']}"
NUM["eBeErr"] = pct(100 * p1err(BE_R["1e-4"], REF_NEW), 2)
NUM["eBeInner"] = str(m(BE_R["1e-4"])["inner_iterations"])
NUM["eBeSteps"] = f"{m(BE_R['1e-4'])['steps']}/{m(BE_R['1e-4'])['rejected_steps']}"
NUM["ePairInner"] = f"{m(BE_R['1e-4'])['inner_iterations'] / gb['inner_iterations']:.1f}"
NUM["ePairWall"] = f"{m(BE_R['1e-4'])['solve_seconds'] / gb['solve_seconds']:.1f}"
NUM["eExtrapRatio"] = f"{w_ex / gb['inner_iterations']:.0f}"
NUM["eErrRatio"] = f"{abs(p1err(BE_R['1e-4'], REF_NEW)) / e_b:.0f}"
bw, nrep = best_wall(NEW, "bdf5-cell-refine4-rtol-1e-3")
NUM["eBdfBestWall"] = f"{bw:.1f}"
NUM["eBdfRepeats"] = str(nrep)

fig, ax = plt.subplots(figsize=(6.2, 4.1))
for d, rb, re_, ref, mk, lab in ((OLD, {"1e-3": bdf_old}, {"1e-4": be_old}, REF_OLD, "s", "old (concatenated)"),
                                 (NEW, BDF_R, BE_R, REF_NEW, "o", "new (blockwise)")):
    for recs, col, meth in ((re_, "#009988", "adaptive BE"), (rb, "#0077bb", "automatic BDF5")):
        items = sorted(recs.items(), key=lambda kv: float(kv[0]))
        x = [m(v)["inner_iterations"] for _, v in items]
        y = [100 * abs(p1err(v, ref)) for _, v in items]
        ax.loglog(x, y, mk + "-", color=col, mfc="white" if d is OLD else col, lw=0.8, ms=6,
                  label=f"{meth}, {lab}")
        if d is NEW:
            for (r, _), xi, yi in zip(items, x, y):
                ax.annotate(r, (xi, yi), xytext=(4, 3), textcoords="offset points", fontsize=6.5)
ax.set(xlabel="inner iterations", ylabel=r"$|P_1/P_{1,ref}-1|$ (%)",
       title="First-peak temporal error vs work, cell-local 3.75 cm")
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.legend(fontsize=7)
save(fig, "matched")

# ---------------------------------------------------------------- 3. steps and work: tolerance ladder and spatial ladder
rows = []
OT = next(x for x in SUMMARY["tolerance_ladder"] if abs(x["rtol"] - 1e-6) < 1e-12)["first_peak_power_w_cm3"]
NT = m(load(NEW, "bdf5-rtol-1e-6"))["first_peak_power_w_cm3"]
for r in ("1e-3", "1e-4", "1e-5", "1e-6"):
    old = next(x for x in SUMMARY["tolerance_ladder"] if abs(x["rtol"] - float(r)) < 1e-12)
    n = m(load(NEW, f"bdf5-rtol-{r}"))
    oc = n["order_counts"]
    tail = r == "1e-6"
    rows.append([f"BDF5 auto, {rt(r)}", f"{old['accepted']}/{old['rejected']}", f"{n['steps']}/{n['rejected_steps']}",
                 f"{old['inner']}", f"{n['inner_iterations']}", f"{old['seconds']:.1f}", f"{n['solve_seconds']:.1f}",
                 f"{old['first_peak_power_w_cm3']:.1f}", f"{n['first_peak_power_w_cm3']:.1f}",
                 "(ref.)" if tail else pct(100 * (old["first_peak_power_w_cm3"] / OT - 1)),
                 "(ref.)" if tail else pct(100 * (n["first_peak_power_w_cm3"] / NT - 1)),
                 " / ".join(str(oc.get(str(q), 0)) for q in range(1, 6))])
    NUM["eLadErr" + {"1e-3": "A", "1e-4": "B", "1e-5": "C", "1e-6": "D"}[r]] = \
        pct(100 * (n["first_peak_power_w_cm3"] / NT - 1), 3)
c5, c6 = m(load(NEW, "bdf5-cell-refine4-rtol-1e-5")), REF_NEW
NUM["eCellTempErr"] = f"{100 * abs(c5['first_peak_power_w_cm3'] / c6['first_peak_power_w_cm3'] - 1):.3f}"
NUM["eCellOtherMax"] = f"{100 * max(abs(c5[k] / c6[k] - 1) for k in ('second_peak_power_w_cm3', 'power_at_3s_w_cm3', 'mean_temperature_at_3s_k', 'peak_temperature_at_3s_k')):.4f}"
ob, nb = SUMMARY["matched_backward_euler"], m(load(NEW, "backward-euler-rtol-1e-4"))
rows.append(["BE, 1e-4", f"{ob['accepted']}/{ob['rejected']}", f"{nb['steps']}/{nb['rejected_steps']}",
             f"{ob['inner']}", f"{nb['inner_iterations']}", f"{ob['seconds']:.1f}", f"{nb['solve_seconds']:.1f}",
             f"{ob['first_peak_power_w_cm3']:.1f}", f"{nb['first_peak_power_w_cm3']:.1f}",
             pct(100 * (ob["first_peak_power_w_cm3"] / OT - 1)), pct(100 * (nb["first_peak_power_w_cm3"] / NT - 1)),
             "--"])
tex_table("ladder", "|l|r|r|r|r|r|r|r|r|r|r|l|", ["assembly zones, 3.75 cm", "acc./rej.\\ old", "new", "inner old",
                                                 "new", "CPU old (s)", "new", "$P_1$ old", "$P_1$ new",
                                                 "$P_1$ err.\\ old (\\%)", "new (\\%)", "orders new 1/2/3/4/5"],
          rows, size="\\footnotesize")

rows = []
for refine in (1, 2, 4, 8, 15):
    o, n = m(load(OLD, f"bdf5-cell-refine{refine}-rtol-1e-5")), m(load(NEW, f"bdf5-cell-refine{refine}-rtol-1e-5"))
    rows.append([f"{15 / refine:g}", f"{o['steps']}/{o['rejected_steps']}", f"{n['steps']}/{n['rejected_steps']}",
                 f"{o['inner_iterations']}", f"{n['inner_iterations']}", f"{o['solve_seconds']:.1f}",
                 f"{n['solve_seconds']:.1f}", f"{o['first_peak_power_w_cm3']:.1f}", f"{n['first_peak_power_w_cm3']:.1f}",
                 f"{o['power_at_3s_w_cm3']:.3f}", f"{n['power_at_3s_w_cm3']:.3f}"])
tex_table("spatial", "|r|r|r|r|r|r|r|r|r|r|r|", ["cell (cm)", "acc./rej.\\ old", "new", "inner old", "new",
                                                "CPU old (s)", "new", "$P_1$ old", "$P_1$ new", "$P(3s)$ old",
                                                "$P(3s)$ new"], rows, size="\\footnotesize")
n4 = m(load(NEW, "bdf5-cell-refine4-rtol-1e-5"))
NUM["ePaperWall"] = f"{n4['solve_seconds']:.1f}"
NUM["ePaperSteps"] = f"{n4['steps']}/{n4['rejected_steps']}"
NUM["eFineWall"] = f"{n15['solve_seconds']:.0f}"

# ---------------------------------------------------------------- 4. rejection policy, 5. norm attribution
rows = []
for r, key in (("1e-3", "practical_rtol_1e-3"), ("1e-5", "tight_rtol_1e-5")):
    for pol, okey, suffix in (("factor two", "factor_two", ""), ("error-scaled, cap 0.5", "error_scaled_cap_0_5",
                                                                   "-errscaled")):
        o = REJ[key][okey]
        name = f"bdf5-cell-refine4-rtol-{r}{suffix}"
        n = m(load(NEW, name))
        w, k = best_wall(NEW, name)
        ow = o.get("median_solve_seconds", o.get("solve_seconds"))
        rows.append([r, pol, f"{o['accepted_steps']}/{o['rejected_steps']}", f"{n['steps']}/{n['rejected_steps']}",
                     f"{o['inner_iterations']}", f"{n['inner_iterations']}",
                     f"{ow:.1f}" + (" (med.\\ 3)" if "median_solve_seconds" in o else ""),
                     f"{w:.1f}" + (f" (best {k})" if k > 1 else "")])
tex_table("rejection", "|l|l|r|r|r|r|r|r|", ["rtol", "rejection", "acc./rej.\\ old", "new", "inner old", "new",
                                            "CPU old (s)", "new (s)"], rows, size="\\footnotesize")
nf, ne = m(load(NEW, "bdf5-cell-refine4-rtol-1e-3")), m(load(NEW, "bdf5-cell-refine4-rtol-1e-3-errscaled"))
NUM["eRejMore"] = f"{100 * (ne['inner_iterations'] / nf['inner_iterations'] - 1):.1f}"

rows = []
for name, lab in (("bdf5-cell-refine4-rtol-1e-3", "automatic BDF5, $10^{-3}$"),
                  ("backward-euler-cell-refine4-rtol-1e-4", "backward Euler, $10^{-4}$")):
    o, c, n = m(load(OLD, name)), m(load(NEW, f"{name}-concatenated")), m(load(NEW, name))
    for g, lab2 in ((o, "old code, concatenated (record)"), (c, "current code, concatenated"),
                    (n, "current code, blockwise (default)")):
        rows.append([lab, lab2, f"{g['steps']}/{g['rejected_steps']}", f"{g['inner_iterations']}",
                     f"{g['solve_seconds']:.1f}", f"{g['first_peak_power_w_cm3']:.2f}",
                     f"{g['first_peak_time_s']:.5f}"])
        lab = ""
tex_table("norm", "|l|l|r|r|r|r|r|", ["run (cell-local, 3.75 cm)", "code, norm", "acc./rej.", "inner", "CPU (s)",
                                     "$P_1$ (W/cm$^3$)", "$t_1$ (s)"], rows, size="\\footnotesize")

# ---------------------------------------------------------------- figure: histories old vs new
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
for name, col, lab in (("bdf5-cell-refine4-rtol-1e-6", "#0077bb", "cell 3.75 cm, $10^{-6}$"),
                       ("bdf5-cell-refine15-rtol-1e-5", "#aa4499", "cell 1 cm, $10^{-5}$"),
                       ("bdf5-rtol-1e-3", "#ee7733", "assembly 3.75 cm, $10^{-3}$")):
    for d, ls, tag in ((OLD, "--", "old"), (NEW, "-", "new")):
        rec = load(d, name)
        h = rec["adaptive_history"]
        axs[0].plot(h["times_s"], h["power_w_cm3"], ls, color=col, lw=1.0, label=f"{lab}, {tag}")
        t = np.asarray(h["times_s"])[1:]
        axs[1].semilogy(t, h["widths_s"], ls, color=col, lw=0.8, label=f"{lab}, {tag}")
axs[0].scatter([ANL["first_peak_time_s"], 3.0], [ANL["first_peak_power_w_cm3"], ANL["power_at_3s_w_cm3"]],
               marker="D", color="k", s=25, zorder=5, label="ANL points")
axs[0].set(xlim=(1.3, 1.6), xlabel="time (s)", ylabel="power (W/cm$^3$)", title="First peak, old (dashed) vs new")
axs[0].legend(fontsize=6)
axs[1].set(xlabel="time (s)", ylabel="accepted step (s)", title="Step widths, old (dashed) vs new")
save(fig, "history")

(TAB / "e1204_numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in NUM.items()))
print("edition 2026-12-04 figures and tables written")
for k, v in NUM.items():
    print(f"  {k} = {v}")
