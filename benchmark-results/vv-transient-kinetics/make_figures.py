"""Figures, tables and number macros of the transient kinetics report, from data/.

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
J = {n: R.load_json(f"{n}.json") for n in ("ode", "ramp", "step", "adaptive", "spectra", "dense",
                                            "events", "pk", "pkfloor", "equilibrium", "iqs", "slowstep")}
PROV = J["ramp"]["provenance"]


def order_last(dts, errs):
    return math.log(errs[-2] / errs[-1]) / math.log(dts[-2] / dts[-1])


def orders(dts, errs):
    return [""] + [vv.f(p, 2) for p in vv.observed_order(dts, errs)]


def nominor(ax):
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter())


def guide(ax, x0, y0, p, span=8.0, label=None):
    xs = np.array([x0, x0 * span])
    ax.loglog(xs, y0 * (xs / x0) ** p, "k:", lw=0.8)
    ax.text(xs[1], y0 * span ** p, f" {p}", fontsize=7, va="center")


# ================================================================ tables
# --- BDF recurrences on y' = -4y
ode = J["ode"]
dts = ode["cases"][0]["dt"]
rows = []
for c in ode["cases"]:
    rows.append([f"BDF{c['order']}"] + [vv.e(x, 1) for x in c["err"]]
                + [vv.f(order_last(dts, c["err"]), 2)])
R.table("ode.tex", "|l|" + "r|" * (len(dts) + 1),
        ["scheme"] + [f"$\\Delta t={d:g}$" for d in dts] + ["order"], rows, size="\\small")

# --- ramp ladder
ramp = J["ramp"]
ns = [r["n"] for r in ramp["cases"][0]["rows"]]
rows = []
for c in ramp["cases"]:
    errs = [r["err"] for r in c["rows"]]
    d = [r["dt"] for r in c["rows"]]
    # order from the last pair not on the round-off/tolerance floor
    k = len(errs)
    while k > 2 and errs[k - 1] < 5e-11:
        k -= 1
    rows.append([c["label"]] + [vv.e(x, 2) for x in errs] + [vv.f(order_last(d[:k], errs[:k]), 2),
                                                             f"{sum(r['seconds'] for r in c['rows']):.1f}"])
R.table("ramp.tex", "|l|" + "r|" * (len(ns) + 2),
        ["scheme"] + [f"$T/{n}$" for n in ns] + ["order", "CPU (s)"], rows, size="\\footnotesize")

# --- step insertion
st = J["step"]
ns = [r["n"] for r in st["cases"][0]["rows"]]
rows = []
for c in st["cases"]:
    e_end = [r["err_end"] for r in c["rows"]]
    d = [r["dt"] for r in c["rows"]]
    rows.append([c["label"], "end"] + [vv.e(x, 2) for x in e_end] + [vv.f(order_last(d, e_end), 2)])
    e_max = [r["err_max"] for r in c["rows"]]
    rows.append(["", "max"] + [vv.e(x, 2) for x in e_max] + [vv.f(order_last(d, e_max), 2)])
R.table("step.tex", "|l|l|" + "r|" * (len(ns) + 1),
        ["scheme", "error"] + [f"$T/{n}$" for n in ns] + ["order"], rows, size="\\footnotesize")

# --- adaptive
ad = J["adaptive"]
rtols = ad["rtols"]
for prob in ("step", "ramp"):
    rows = []
    for c in ad[prob]:
        cells = []
        for r in c["rows"]:
            if "failed" in r:
                cells.append("failed")
            else:
                cells.append(f"{vv.e(r['err_end'], 1)} / {r['accepted']}+{r['rejected']}")
        rows.append([c["label"]] + cells)
    R.table(f"adaptive_{prob}.tex", "|l|" + "r|" * len(rtols),
            ["controller"] + [f"rtol $10^{{{int(round(math.log10(x)))}}}$" for x in rtols], rows,
            size="\\footnotesize")

# --- delayed spectra
rows = []
for c in J["spectra"]["cases"]:
    rows.append([c["case"], f"{c['p_end']:.4f}", vv.sf(100 * c["ignored_shift"], 1) + "\\%"]
                + [vv.e(r["err_end"], 1) for r in c["rows"]]
                + [vv.e(c["rows"][-1]["err_late"], 1),
                   vv.f(order_last([1 / r["n"] for r in c["rows"]], [r["err_end"] for r in c["rows"]]), 2)])
nsp = [r["n"] for r in J["spectra"]["cases"][0]["rows"]]
R.table("spectra.tex", "|l|r|r|" + "r|" * (len(nsp) + 2),
        ["delayed spectrum", "$P(T)$ exact", "if $\\chi_d$ ignored"] + [f"$T/{n}$" for n in nsp]
        + [f"max, $t\\ge T/2$, $T/{nsp[-1]}$", "order"], rows, size="\\footnotesize")

rows = []
for c in J["dense"]["cases"]:
    rows.append(["per family" if c["per_family"] else "shared", c["scheme"], c["step_solver"],
                 vv.e(c["power"], 1), vv.e(c["flux"], 1), vv.e(c["precursors"], 1),
                 f"{c['p_end']:.6f}", vv.pf(max(c["power"], c["flux"], c["precursors"]) < 2e-9)])
R.table("dense.tex", "|l|l|l|r|r|r|r|c|",
        ["$\\chi_d$", "scheme", "step solver", "power", "flux", "precursors", "$P$(0.08 s)",
         "$<2\\times10^{-9}$"], rows, size="\\small")

# --- events
ev = J["events"]
ns = [r["n"] for r in ev["cases"][0]["rows"]]
rows = []
for c in ev["cases"]:
    errs = [r["err"] for r in c["rows"]]
    rows.append([c["label"]] + [vv.e(x, 2) for x in errs]
                + [vv.f(order_last([r["dt"] for r in c["rows"]], errs), 2)])
R.table("events.tex", "|l|" + "r|" * (len(ns) + 1),
        ["case"] + [f"$T/{n}$" for n in ns] + ["order"], rows, size="\\footnotesize")

# --- point kinetics
pk = J["pk"]
rows = []
for lad in pk["ladders"]:
    d = [r["dt"] for r in lad["rows"]]
    em = [r["err_max"] for r in lad["rows"]]
    for r, p in zip(lad["rows"], orders(d, em)):
        rows.append([f"{'BE' if lad['scheme'] == 'backward-euler' else 'BDF2'}, tol\\_step {lad['tol']}"
                     if r is lad["rows"][0] else "", f"{r['dt'] * 1e3:g}", vv.e(r["err_max"], 2),
                     vv.e(r["err_end"], 2), p, f"{r['seconds']:.1f}"])
R.table("pk_ladder.tex", "|l|r|r|r|r|r|",
        ["diffusion scheme", "$\\Delta t$ (ms)", "max rel. error", "error at 0.1 s", "order", "CPU (s)"],
        rows, size="\\small")
rows = [[m["model"], f"{m['k0']:.6f}", f"{m['p_end']:.4f}",
         vv.e(m["err_max"], 2), vv.pf(m["err_max"] < 5e-4), f"{m['seconds']:.0f}"] for m in pk["models"]]
R.table("pk_models.tex", "|l|r|r|r|c|r|",
        ["model (BE, 0.1 ms, default tol.)", "$k_0$", "$P$(0.1 s)", "max rel. error",
         "$<5\\times10^{-4}$", "CPU (s)"],
        rows, size="\\small")

rows = []
for lad in J["pkfloor"]["ladders"]:
    d = [r["dt"] for r in lad["rows"]]
    em = [r["err_max"] for r in lad["rows"]]
    for r, p in zip(lad["rows"], orders(d, em)):
        rows.append(["BE" if lad["scheme"] == "backward-euler" else "BDF2" if r is lad["rows"][0] else "",
                     f"{r['dt'] * 1e3:g}", vv.e(r["err_max"], 2), f"{r['t_at_max']:.3f}",
                     vv.e(r["err_end"], 2), p, f"{r['seconds']:.0f}"])
    rows[-len(lad["rows"])][0] = "BE" if lad["scheme"] == "backward-euler" else "BDF2"
R.table("pk_floor.tex", "|l|r|r|r|r|r|r|",
        ["scheme", "$\\Delta t$ (ms)", "max rel. error", "at $t$ (s)", "error at 0.5 s", "order",
         "CPU (s)"], rows, size="\\small")
pf = {l["scheme"]: l["rows"] for l in J["pkfloor"]["ladders"]}
R.number("floorBDF", vv.e(pf["bdf2"][-1]["err_max"], 1))
R.number("floorBE", vv.e(pf["backward-euler"][-1]["err_max"], 1))

# --- equilibrium
eq = J["equilibrium"]
solvers = list(dict.fromkeys(r["solver"] for r in eq["spn"]))
rows = []
for s in solvers:
    cells = []
    for g in ("cartesian", "cylindrical"):
        for dt in (5e-4, 5e-2):
            cells.append(vv.e(max(r["drift"] for r in eq["spn"]
                                  if r["solver"] == s and r["geometry"] == g and r["dt"] == dt), 1))
    worst = max(r["drift"] for r in eq["spn"] if r["solver"] == s)
    rows.append([s.upper() if s != "diffusion" else "diffusion"] + cells + [vv.pf(worst < 1e-8)])
R.table("equilibrium.tex", "|l|r|r|r|r|c|",
        ["solver", "x-z, 0.5 ms", "x-z, 50 ms", "r-z, 0.5 ms", "r-z, 50 ms", "$<10^{-8}$"], rows,
        size="\\small")
rows = [[f"BDF{b['order']}", ", ".join(map(str, b["orders"])), vv.e(b["drift"], 1),
         vv.pf(b["drift"] < 1e-8)] for b in eq["bdf"]]
R.table("equilibrium_bdf.tex", "|l|l|r|c|", ["scheme", "orders used per step", "max $|P-1|$",
                                            "$<10^{-8}$"], rows, size="\\small")

# --- IQS
iq = J["iqs"]
rows = []
for c in iq["cases"]:
    e_iqs = [r["iqs"] for r in c["rows"]]
    sd = [r["shape_dt"] for r in c["rows"]]
    oo = orders(sd[:-1], e_iqs[:-1]) + [""]
    for r, p in zip(c["rows"], oo):
        rows.append(["", f"{r['shape_dt'] * 1e3:g}", vv.e(r["iqs"], 2), p, vv.e(r["adiabatic"], 2),
                     f"{r['shape_solves']}", f"{r['corrector_iterations']}",
                     f"{r['rejections']} / {r['unconverged']}", f"{r['iqs_s']:.1f}"])
    rows[-len(c["rows"])][0] = "x-z" if c["geometry"] == "xz" else "r-z"
R.table("iqs.tex", "|l|r|r|r|r|r|r|r|r|",
        ["geom.", "shape $\\Delta t$ (ms)", "IQS max err.", "order", "adiabatic max err.", "shape solves",
         "corrector its", "rej. / unconv.", "IQS CPU (s)"], rows, size="\\footnotesize")

# --- slow steps
rows = [[c["model"], f"{c['dollars']:g}", vv.e(c["dev"], 1), f"{c['frozen']} / {c['steps']}",
         vv.pf(c["dev"] < 1e-5 and c["frozen"] == 0), f"{c['seconds']:.1f}"] for c in J["slowstep"]["cases"]]
R.table("slowstep.tex", "|l|r|r|r|c|r|",
        ["model", "\\$", "max rel. deviation", "steps not moving", "", "CPU (s)"], rows, size="\\small")

# ================================================================ numbers
rc = {c["label"]: c for c in ramp["cases"]}


def rord(label):
    c = rc[label]
    return order_last([r["dt"] for r in c["rows"]], [r["err"] for r in c["rows"]])


R.number("ordBE", vv.f(rord("BE"), 2))
R.number("ordCN", vv.f(rord("CN"), 2))
R.number("ordBDFtwo", vv.f(rord("BDF2"), 2))
c = rc["BDF4 graded start"]
R.number("ordBDFfourGraded", vv.f(order_last([r["dt"] for r in c["rows"]][:4],
                                             [r["err"] for r in c["rows"]][:4]), 2))
R.number("ordBDFthreeGraded", vv.f(rord("BDF3 graded start"), 2))
R.number("ordUniformHigh", vv.f(rord("BDF6 uniform start"), 2))
R.number("stepRef", f"{st['p_end_reference']:.6f}")
R.number("rhoDollars", f"{st['rho_dollars']:.3f}")
pkm = {m["model"]: m for m in pk["models"]}
R.number("pkDiff", vv.e(pkm["diffusion"]["err_max"], 1))
R.number("pkSDPone", vv.e(pkm["SDP1"]["err_max"], 1))
R.number("pkSDPthree", vv.e(pkm["SDP3"]["err_max"], 1))
R.number("eqWorst", vv.e(max(r["drift"] for r in eq["spn"]), 1))
R.number("eqRuns", len(eq["spn"]))
R.number("denseWorst", vv.e(max(max(c["power"], c["flux"], c["precursors"]) for c in J["dense"]["cases"]), 1))
xz = iq["cases"][0]["rows"]
R.number("iqsRatio", vv.f(xz[2]["iqs"] / xz[3]["iqs"], 1))
gain = [r["adiabatic"] / r["iqs"] for c in iq["cases"] for r in c["rows"][:-1]]
R.number("iqsGainMin", vv.f(min(gain), 1))
R.number("iqsGainMax", vv.f(max(gain), 0))
R.number("runDate", PROV["date"][:10])
R.number("runCommit", PROV["commit"])
R.write_numbers()

# ================================================================ figures
fig, ax = plt.subplots(figsize=(4.6, 3.5))
for c in ode["cases"]:
    ax.loglog(c["dt"], c["err"], "o-", ms=3.5, label=f"BDF{c['order']}")
    guide(ax, c["dt"][-1] * 0.9, c["err"][-1] * 0.25, c["order"], span=4)
ax.set(xlabel="$\\Delta t$", ylabel="relative error at $t=2$",
       title="BDF$q$ recurrence, $y'=-4y$, exact start")
ax.legend(fontsize=6.5, ncol=2)
R.save_fig(fig, "ode_orders")

fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.7), sharey=True)
groups = [("BE", "CN", "BDF2", "BDF3 graded start", "BDF4 graded start"),
          ("BDF2", "BDF3 uniform start", "BDF4 uniform start", "BDF5 uniform start", "BDF6 uniform start")]
titles = ["Ramp vs Radau: full-order schemes", "Uniform BDF1/BDF2 start caps order 3--6 at 2"]
for ax, grp, ttl in zip(axs, groups, titles):
    for lab in grp:
        c = rc[lab]
        ax.loglog([r["dt"] for r in c["rows"]], [r["err"] for r in c["rows"]], "o-", ms=3.5, label=lab)
    ax.set(xlabel="$\\Delta t$ (s)", title=ttl)
    ax.legend(fontsize=6.8)
guide(axs[0], 3.5e-4, 1e-4, 1, span=10)
guide(axs[0], 3.5e-4, 5e-8, 2, span=10)
guide(axs[1], 3.5e-4, 3e-8, 2, span=10)
axs[0].set_ylabel("$|P(T)/P_{\\rm ref}(T) - 1|$")
R.save_fig(fig, "ramp_convergence")

fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5))
tr = st["trajectories"]
axs[0].plot(tr["reference"]["t"], tr["reference"]["p"], "k-", lw=1.2, label="exact (expm)")
for sch, lab, mk in (("backward-euler", "BE", "o"), ("bdf2", "BDF2", "s"), ("crank-nicolson", "CN", "^")):
    axs[0].plot(tr[sch]["t"], tr[sch]["p"], mk, ms=3, label=f"{lab}, $\\Delta t = T/40$")
axs[0].set(xlabel="$t$ (s)", ylabel="$P(t)$",
           title=f"{st['rho_dollars']:.3f} \\$ absorption step, 6 families")
axs[0].legend(fontsize=7)
for c in st["cases"]:
    axs[1].loglog([r["dt"] for r in c["rows"]], [r["err_end"] for r in c["rows"]], "o-", ms=3.5,
                  label=f"{c['label']}, $t=T$")
    axs[1].loglog([r["dt"] for r in c["rows"]], [r["err_max"] for r in c["rows"]], "x--", ms=4,
                  color=axs[1].lines[-1].get_color(), lw=0.8)
axs[1].set(xlabel="$\\Delta t$ (s)", ylabel="relative power error",
           title="Error at $T$ (solid) and max over $t$ (dashed)")
axs[1].legend(fontsize=6.8)
R.save_fig(fig, "step_insertion")

fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=False)
for ax, prob, ttl in zip(axs, ("step", "ramp"), ("Step (vs expm)", "Ramp (vs Radau)")):
    for c in ad[prob]:
        ok = [r for r in c["rows"] if "failed" not in r]
        ax.loglog([r["accepted"] + r["rejected"] for r in ok], [r["err_end"] for r in ok], "o-",
                  ms=3.5, label=c["label"])
    ax.set(xlabel="attempted steps (accepted + rejected)", ylabel="$|P(T)/P_{\\rm ref}-1|$",
           title=f"Adaptive BDF, rtol $10^{{-2}}$--$10^{{-7}}$: {ttl}")
    ax.legend(fontsize=6.5)
R.save_fig(fig, "adaptive_work")

fig, ax = plt.subplots(figsize=(4.8, 3.5))
for c in ev["cases"]:
    ax.loglog([r["dt"] for r in c["rows"]], [r["err"] for r in c["rows"]], "o-", ms=3.5, label=c["label"])
ax.set(xlabel="$\\Delta t$ (s)", ylabel="$|P(T)/P_{\\rm ref}-1|$", title="Interior event at $t=T/2$")
ax.legend(fontsize=6)
nominor(ax)
R.save_fig(fig, "events")

fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.4))
t = pk["trajectory"]
axs[0].plot(t["t"], t["ref"], "k-", lw=1.2, label="point kinetics (Radau)")
axs[0].plot(t["t"][::8], t["p"][::8], "o", ms=2.5, color=vv.C["red"],
            label="diffusion $12^3$, BE, $\\Delta t=0.1$ ms")
axs[0].set(xlabel="$t$ (s)", ylabel="$P(t)$", title="+0.5 \\$ uniform absorption step")
axs[0].legend(fontsize=7)
for lad in pk["ladders"]:
    axs[1].loglog([r["dt"] for r in lad["rows"]], [r["err_max"] for r in lad["rows"]],
                  "o-" if lad["tol"] != "default" else "x--", ms=3.5,
                  label=f"diffusion, {'BE' if lad['scheme'] == 'backward-euler' else 'BDF2'}, "
                        f"tol {lad['tol']}")
for m, mk in zip(pk["models"], ("o", "s", "D")):
    axs[1].loglog([m["dt"]], [m["err_max"]], mk, ms=6, mfc="none", label=f"{m['model']}, BE")
axs[1].set(xlabel="$\\Delta t$ (s)", ylabel="max relative error, $0 \\leq t \\leq 0.1$ s",
           title="Space-time vs point kinetics")
axs[1].legend(fontsize=6.3)
nominor(axs[1])
R.save_fig(fig, "point_kinetics")

fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.4))
for c, col in zip(iq["cases"], (vv.C["blue"], vv.C["red"])):
    g = "x-z" if c["geometry"] == "xz" else "r-z"
    axs[0].plot(np.asarray(c["t"]) * 1e3, c["p"], "-", color=col, label=f"full diffusion, {g}")
    sd = [r["shape_dt"] for r in c["rows"]]
    axs[1].loglog(sd, [r["iqs"] for r in c["rows"]], "o-", color=col, label=f"IQS, {g}")
    axs[1].loglog(sd, [r["adiabatic"] for r in c["rows"]], "s--", color=col, mfc="none",
                  label=f"adiabatic, {g}")
axs[0].set(xlabel="$t$ (ms)", ylabel="$P(t)$", title="Localized thermal-absorption decrease")
axs[0].legend(fontsize=7)
guide(axs[1], 6e-4, 8e-5, 2, span=5)
guide(axs[1], 6e-4, 8e-4, 1, span=5)
axs[1].set(xlabel="shape $\\Delta t$ (s)", ylabel="max $|P/P_{\\rm full}-1|$",
           title="Quasi-static error vs full transient")
axs[1].legend(fontsize=6.5)
nominor(axs[1])
R.save_fig(fig, "iqs")
print("figures and tables written")
