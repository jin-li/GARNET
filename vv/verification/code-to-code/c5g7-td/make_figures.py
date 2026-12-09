"""Figures, tables and number macros of the C5G7-TD report, from data/.

    MPLCONFIGDIR=/tmp/garnet-matplotlib PYTHONPATH=../../../.. python make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.ticker  # noqa: F401  (log-axis tick labels)
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
ST = R.load_json("static.json")
TR = R.load_json("transient.json")
DT = R.load_json("dt.json")
CK = R.load_json("checks.json")
DR = R.load_json("dt_ratio.json")
CASES = {  # garnet.benchmarks.c5g7_td.CASES (kept here so figures need no garnet import)
    "TD0-1": "1", "TD0-2": "3", "TD0-3": "4", "TD0-4": "1, 3, 4", "TD0-5": "1--4",
    "TD1-1": "1", "TD1-2": "3", "TD1-3": "4", "TD1-4": "1, 3, 4", "TD1-5": "1--4",
    "TD2-1": "1", "TD2-2": "3", "TD2-3": "4",
    "TD3-1": "$\\omega=0.95$", "TD3-2": "$\\omega=0.90$", "TD3-3": "$\\omega=0.85$", "TD3-4": "$\\omega=0.80$"}
LAW = {0: "rod step 10\\% (0--1 s), 5\\% (1--2 s)", 1: "rod ramp to 1\\% at 1 s, out at 2 s",
       2: "rod ramp to 10\\% at 1 s, out at 2 s", 3: "moderator density to $\\omega$ at 1 s, back at 2 s"}

# ------------------------------------------------------------------ tables
rows = []
for r in ST["rows"]:
    rows.append([r["case"], CASES[r["case"]], LAW[r["exercise"]] if r["case"].endswith("-1") else "",
                 f"{r['t']:g}", f"{r['k']:.6f}", vv.f(r["rho_pcm"], 1), f"{r['seconds']:.1f}"])
R.table("static.tex", "|l|l|l|r|r|r|r|",
        ["case", "banks / $\\omega$", "perturbation", "$t$ (s)", "static $k(t)$",
         "$\\rho$ (pcm)", "CPU (s)"], rows, size="\\small")

marks = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
rows = []
for r in TR["runs"]:
    p = np.interp(marks, r["times"], r["power"])
    rows.append([r["case"]] + [f"{x:.4f}" for x in p] + [f"{min(r['power']):.4f}", f"{r['inners']}",
                                                          f"{r['seconds']:.0f}"])
R.table("traces.tex", "|l|" + "r|" * (len(marks) + 3),
        ["case"] + [f"$P({m:g})$" for m in marks] + ["$P_{\\min}$", "inners", "CPU (s)"], rows,
        size="\\small")

ref = DT["runs"][-1]
rows = []
for r in DT["runs"]:
    dev = np.max(np.abs(np.interp(ref["times"], r["times"], r["power"]) / np.asarray(ref["power"]) - 1))
    rows.append([f"{r['dt']:g}", f"{np.interp(1.0, r['times'], r['power']):.5f}",
                 f"{r['power'][-1]:.5f}", vv.e(dev, 1) if r is not ref else "reference",
                 f"{r['inners']}", f"{r['seconds']:.0f}"])
R.table("dt.tex", "|r|r|r|r|r|r|", ["$\\Delta t$ (s)", "$P(1)$", "$P(2)$",
                                    "max dev. vs 0.05 s", "inners", "CPU (s)"], rows)

t0, o, d3 = CK["td0"], CK["td1_order"], CK["td3"]
order = ("TD1-3", "TD1-2", "TD1-1", "TD1-4", "TD1-5")
rng = lambda r: f"{r[0]:.4f}--{r[1]:.4f}"  # noqa: E731
rows = [
    ["$t=0$ equals steady C5G7 builder", f"{ST['k0']:.9f} vs {ST['k_steady_builder']:.9f}",
     "$|\\Delta k| \\le 10^{-9}$", vv.pf(abs(ST["k0"] - ST["k_steady_builder"]) <= 1e-9)],
    ["TD0-1: static worth $1-k_0/k_1$", f"{vv.f(t0['worth_pcm'], 0)} pcm = {vv.f(t0['worth_dollar'], 2)}\\,\\$",
     "$< -6$\\,\\$", vv.pf(t0["worth_dollar"] < -6.0)],
    ["TD0-1: adjoint-weighted IK / worth (0.04--0.2 s)", rng(t0["adj_ratio"]), "$1.0025 \\pm 0.0025$",
     vv.pf(all(abs(x - 1.0025) <= 0.0025 for x in t0["adj_ratio"]))],
    ["TD0-1: plain IK / worth (0.04--0.2 s)", rng(t0["plain_ratio"]), "$0.911 \\pm 0.01$",
     vv.pf(all(abs(x - 0.911) <= 0.01 for x in t0["plain_ratio"]))],
    ["TD0-1: monotone decay", "yes" if t0["monotone"] else "no", "", vv.pf(t0["monotone"])],
    ["TD1: $P(1)$ ordering, $\\Delta t = 0.2$ s",
     " $>$ ".join(f"{o[c]:.4f}" for c in order), "TD1-3 $>$ -2 $>$ -1 $>$ -4 $>$ -5",
     vv.pf(all(o[a] > o[b] for a, b in zip(order, order[1:])))],
    ["TD3-4: dip at 1 s, minimum at 1--1.1 s", f"$P(1) = {d3['p1']:.4f}$, min at {d3['tmin']:g} s",
     "$P(1) < 0.2$", vv.pf(d3["p1"] < 0.2 and d3["tmin"] <= 1.1 + 1e-9)],
    ["TD3-4: recovery", f"$P(3) = {d3['p3']:.4f}$", "$P(1)+0.5 < P(3) < 1$",
     vv.pf(d3["p1"] + 0.5 < d3["p3"] < 1.0)],
    ["TD3-4: adjoint-weighted IK / worth at 1 s", f"{d3['adj_ratio']:.4f}", "$1.0056 \\pm 0.004$",
     vv.pf(abs(d3["adj_ratio"] - 1.0056) <= 0.004)],
    ["TD3-4: plain IK / worth at 1 s", f"{d3['plain_ratio']:.4f}", "$0.927 \\pm 0.01$",
     vv.pf(abs(d3["plain_ratio"] - 0.927) <= 0.01)],
    ["TD3-4: discrete (BE) identity / worth $-1$ at 1 s", vv.e(d3["be_identity_minus_1"], 1),
     "$|\\cdot| < 10^{-4}$", vv.pf(abs(d3["be_identity_minus_1"]) < 1e-4)],
    ["TD3-4: back to $\\rho = 0$ after 2 s (BE identity, $\\phi_0^\\dagger$)",
     vv.e(d3["restored_be_max_dollar"], 1) + "\\,\\$", "$< 2\\times10^{-5}$\\,\\$",
     vv.pf(d3["restored_be_max_dollar"] < 2e-5)],
]
R.table("checks.tex", "|l|l|l|c|", ["acceptance check (unit test)", "measured", "criterion", ""], rows,
        size="\\small")

# dt ladder (dt_ratio.py): reactivity read off the trace / static worth 1 - k0/k1
lad = []
for key, tr in (("TD0-1", "t=0.2"), ("TD3-4", "t=1.0")):
    for r in DR[key]["runs"]:
        x = r[tr]
        lad.append([key if r is DR[key]["runs"][0] else "", f"{r['dt']:g}", f"{x['test_ratio']:.4f}",
                    f"{x['adj0_ratio']:.4f}", f"{x['adj1_ratio']:.4f}", f"{x['adj1+dT_ratio']:.4f}",
                    vv.e(abs(x["adj1BE_ratio"] - 1.0), 0), f"{r['seconds']:.0f}"])
R.table("ladder.tex", "|l|r|r|r|r|r|r|r|",
        ["case ($t$)", "$\\Delta t$ (s)", "plain", "$\\phi_0^\\dagger$", "$\\phi_1^\\dagger$",
         "$\\phi_1^\\dagger$ + prompt", "$|\\phi_1^\\dagger$ BE $- 1|$", "CPU (s)"], lad, size="\\small")
rec = []
for r in DR["TD3-4"]["runs"]:
    m = r["restored_max_abs_dollar"]
    rec.append([f"{r['dt']:g}", f"{m['test']:.4f}", f"{m['adj0+dT']:.4f}", vv.e(m["adj0BE"], 1)])
R.table("recovery.tex", "|r|r|r|r|",
        ["$\\Delta t$ (s)", "plain", "$\\phi_0^\\dagger$ + prompt term", "$\\phi_0^\\dagger$ BE identity"],
        rec, size="\\small")
brk = []
for name in ("beta x1.05", "beta x0.95", "decay x1.1", "decay x0.9", "chi_delayed = chi_UO2"):
    a0 = DR["breaks"][f"TD0-1 {name}"]["runs"][0]["t=0.2"]
    b3 = DR["breaks"][f"TD3-4 {name}"]["runs"][0]
    x3, m3 = b3["t=1.0"], b3["restored_max_abs_dollar"]
    brk.append([vv.tex_escape(name).replace("chi\\_UO2", "$\\chi_{\\mathrm{UO_2}}$")
                .replace("chi\\_delayed", "$\\chi_d$"),
                f"{a0['adj1_ratio']:.4f}", f"{x3['test_ratio']:.4f}", f"{x3['adj1_ratio']:.4f}",
                vv.e(abs(x3["adj1BE_ratio"] - 1.0), 1), f"{m3['test']:.4f}", vv.e(m3["adj0BE"], 1)])
nom0 = DR["TD0-1"]["runs"][1]["t=0.2"]
nom3 = next(r for r in DR["TD3-4"]["runs"] if abs(r["dt"] - 0.1) < 1e-12)
brk.insert(0, ["nominal", f"{nom0['adj1_ratio']:.4f}", f"{nom3['t=1.0']['test_ratio']:.4f}",
               f"{nom3['t=1.0']['adj1_ratio']:.4f}", vv.e(abs(nom3["t=1.0"]["adj1BE_ratio"] - 1.0), 1),
               f"{nom3['restored_max_abs_dollar']['test']:.4f}",
               vv.e(nom3["restored_max_abs_dollar"]["adj0BE"], 1)])
brk.insert(1, ["test window", "$1.0025\\pm0.0025$", "$0.927\\pm0.01$", "$1.0056\\pm0.004$",
               "$<10^{-4}$", "(was $<0.012$)", "$<2\\times10^{-5}$"])
R.table("breaks.tex", "|l|r|r|r|r|r|r|",
        ["transient kinetics", "TD0-1 $\\phi_1^\\dagger$", "TD3-4 plain", "TD3-4 $\\phi_1^\\dagger$",
         "TD3-4 BE $-1$", "rec.\\ plain (\\$)", "rec.\\ BE (\\$)"], brk, size="\\small")

# full-length traces (run_full.py): data/full/<case>_s<s>_dt<dt>.json
FULL = {}
for p in sorted((R.data / "full").glob("*.json")):
    d = R.load_json(f"full/{p.name}")
    FULL[(d["case"], d["cells_per_pin"], d["dt"])] = d


def devs(a, b, skip_after=()):
    """(max |P_a/P_b - 1|, its time, P_a/P_b - 1 at the end) on b's times (a interpolated
    onto b; the grids used here share b's times), skipping (t_j, t_j + 0.045] for t_j in skip_after."""
    tb = np.asarray(b["times"])
    m = np.ones(tb.shape, bool)
    for tj in skip_after:
        m &= ~((tb > tj + 1e-9) & (tb <= tj + 0.045))
    r = np.interp(tb, a["times"], a["power"]) / np.asarray(b["power"]) - 1.0
    i = int(np.argmax(np.where(m, np.abs(r), -1.0)))
    return float(abs(r[i])), float(tb[i]), float(r[-1])


def maxdev(a, b):
    return devs(a, b)[0]


fmarks = (0.5, 1.0, 2.0, 4.0, 10.0)
frows, dev_s, dev_t, k0s, tmin = [], [], [], {}, []
STEP_T = (0.0, 1.0, 2.0)  # TD0 rod-step discontinuities
for case in CASES:
    d = FULL.get((case, 2, 0.01))
    if d is None:
        continue
    k0s[2] = d["k0"]
    p = np.interp(fmarks, d["times"], d["power"])
    i = int(np.argmin(d["power"]))
    d1, d2 = FULL.get((case, 1, 0.01)), FULL.get((case, 2, 0.02))
    ds = devs(d1, d) if d1 else None
    dtv = devs(d, d2, STEP_T if case.startswith("TD0") else ()) if d2 else None
    if d1:
        k0s[1] = d1["k0"]
        dev_s.append((ds[0], ds[1], case))
    if d2:
        dev_t.append((dtv[0], dtv[1], case, devs(d, d2)))
    tmin.append(d["times"][i])
    frows.append([case] + [f"{x:.4f}" for x in p] + [
                  f"{vv.e(ds[0], 1)} ({ds[1]:g})" if ds else "", vv.e(abs(ds[2]), 1) if ds else "",
                  f"{vv.e(dtv[0], 1)} ({dtv[1]:g})" if dtv else "",
                  f"{d['inners'] / 1e6:.2f}", f"{d['wall_seconds'] / 60:.0f}"])
R.table("full.tex", "|l|" + "r|" * (len(fmarks) + 5),
        ["case"] + [f"$P({m:g})$" for m in fmarks] +
        ["$s{=}1$: max ($t$)", "at 10 s", "$\\Delta t{=}0.02$ ($t$)", "inners (M)", "CPU (min)"],
        frows, size="\\footnotesize")
# the stored 4 s traces (s = 1, dt = 0.1) against s = 1, dt = 0.01 (time-step error of that record)
orows = []
for r in TR["runs"]:
    d1 = FULL.get((r["case"], 1, 0.01))
    if d1 is None:
        continue
    orows.append([r["case"], f"{np.interp(1.0, r['times'], r['power']):.4f}",
                  f"{np.interp(1.0, d1['times'], d1['power']):.4f}",
                  vv.e(maxdev(d1, r), 1)])  # on the old record's own 0-4 s times
if orows:
    R.table("old_vs_fine.tex", "|l|r|r|r|",
            ["case", "$P(1)$, $\\Delta t = 0.1$ s", "$P(1)$, $\\Delta t = 0.01$ s",
             "max dev.\\ to 4 s"], orows, size="\\small")
fprov = next(iter(FULL.values()))["provenance"] if FULL else {"date": "n/a", "commit": "n/a"}
R.number("nFull", len(frows))
R.number("fullDate", fprov["date"][:10])
R.number("fullCommit", fprov["commit"])
R.number("fullTminAll", "yes" if tmin and all(abs(t - 1.0) < 1e-9 for t in tmin) else "no")
R.number("fullMaxS", vv.e(max(dev_s)[0], 1) if dev_s else "n/a")
R.number("fullMaxT", vv.e(max(dev_t)[0], 1) if dev_t else "n/a")
td0dt = next((x for x in dev_t if x[2] == "TD0-1"), None)
if td0dt:
    R.number("fullFirstStep", f"{100 * td0dt[3][0]:.1f}")
    R.number("fullFirstStepT", f"{td0dt[3][1]:g}")
if k0s.get(1) and k0s.get(2):
    R.number("kzeroSone", f"{k0s[1]:.6f}")
    R.number("kzeroStwo", f"{k0s[2]:.6f}")
    R.number("kzeroDpcm", vv.f(1e5 * (k0s[2] - k0s[1]), 0))
R.number("fullCpuH", f"{sum(d['wall_seconds'] for k, d in FULL.items() if k[1] == 2 and k[2] == 0.01) / 3600:.1f}")

# ------------------------------------------------------------------ numbers
R.number("kzero", f"{ST['k0']:.5f}")
R.number("nPass", sum("pass" in r[-1] for r in rows))
R.number("nChecks", len(rows))
R.number("runDate", ST["provenance"]["date"][:10])
R.number("runCommit", ST["provenance"]["commit"])
R.number("checkDate", CK["provenance"]["date"][:10])
R.number("checkCommit", CK["provenance"]["commit"])
R.number("ladderDate", DR["provenance"]["date"][:10])
R.number("ladderCommit", DR["provenance"]["commit"])
R.number("tdzeroWorth", vv.f(CK['td0']['worth_pcm'], 0))
R.number("tdthreeWorth", vv.f(CK['td3']['worth_pcm'], 0))
R.number("recBE", vv.e(CK["td3"]["restored_be_max_dollar"], 1))
R.number("recPlain", f"{CK['td3']['restored_plain_max_dollar']:.4f}")
R.write_numbers()

# ------------------------------------------------------------------ figures
fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.4))
for r in TR["runs"]:
    ax = axs[1] if r["case"].startswith("TD3") or r["case"] == "TD1-1" or r["case"] == "TD1-5" else axs[0]
    ax.plot(r["times"], r["power"], lw=1.2, label=r["case"])
for ax, title in zip(axs, ("Strong rod insertions", "Weak insertion and moderator dip")):
    ax.axvspan(0, 2, color="0.9", zorder=0)
    ax.set(xlabel="$t$ (s)", ylabel="$P/P_0$", title=title)
    ax.legend(fontsize=7)
R.save_fig(fig, "traces")

fig, ax = plt.subplots(figsize=(5.6, 3.2))
ex_col = {0: vv.C["blue"], 1: vv.C["red"], 2: vv.C["green"], 3: vv.C["orange"]}
names = [r["case"] for r in ST["rows"]]
ax.bar(range(len(names)), [-r["rho_pcm"] for r in ST["rows"]],
       color=[ex_col[r["exercise"]] for r in ST["rows"]])
ax.set_xticks(range(len(names)), names, rotation=60, fontsize=7)
ax.set(yscale="log", ylabel="$-\\rho$ at peak perturbation (pcm)", title="Static worth of each case")
R.save_fig(fig, "worth")

fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.4), constrained_layout=True)
for ax, key, tr, title in ((axs[0], "TD0-1", "t=0.2", "TD0-1 at $t = 0.2$ s"),
                           (axs[1], "TD3-4", "t=1.0", "TD3-4 at $t = 1$ s")):
    runs = DR[key]["runs"]
    dts = [r["dt"] for r in runs]
    for est, lab, col, mk in (("test", "plain", vv.C["grey"], "s"),
                              ("adj0", "$\\phi_0^\\dagger$-weighted", vv.C["orange"], "^"),
                              ("adj1", "$\\phi_1^\\dagger$-weighted", vv.C["blue"], "o"),
                              ("adj1BE", "$\\phi_1^\\dagger$, BE identity", vv.C["green"], "D")):
        ax.plot(dts, [r[tr][f"{est}_ratio"] for r in runs], marker=mk, ms=4, lw=1.4, color=col,
                label=lab)
    ax.axhline(1.0, color="0.2", lw=0.8, ls="--")
    ax.set(xscale="log", xlabel="$\\Delta t$ (s)", title=title)
    ax.set_xticks(dts, [f"{d:g}" for d in dts])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axs[0].set_ylabel("IK reactivity / $(1 - k_0/k_1)$")
axs[0].legend(fontsize=7)
ax = axs[2]
runs = DR["TD3-4"]["runs"]
dts = [r["dt"] for r in runs]
for est, lab, col, mk in (("test", "plain", vv.C["grey"], "s"),
                          ("adj0+dT", "$\\phi_0^\\dagger$ + prompt term", vv.C["orange"], "^"),
                          ("adj0BE", "$\\phi_0^\\dagger$, BE identity", vv.C["green"], "D")):
    ax.plot(dts, [r["restored_max_abs_dollar"][est] for r in runs], marker=mk, ms=4, lw=1.4,
            color=col, label=lab)
ax.axhline(2e-5, color=vv.C["green"], lw=0.8, ls=":")
ax.set(xscale="log", yscale="log", xlabel="$\\Delta t$ (s)", ylabel="max $|\\rho|$ for $t \\geq 2$ s (\\$)",
       title="TD3-4 after restoration")
ax.set_xticks(dts, [f"{d:g}" for d in dts])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.legend(fontsize=7)
R.save_fig(fig, "ladder")

if FULL:
    fig, axs = plt.subplots(2, 2, figsize=(9.0, 6.4), constrained_layout=True)
    titles = {0: "TD0: rod steps", 1: "TD1: 1% rod ramps", 2: "TD2: 10% rod ramps", 3: "TD3: moderator density"}
    for ex, ax in zip(range(4), axs.ravel()):
        for j, case in enumerate(c for c in CASES if c.startswith(f"TD{ex}")):
            col = vv.CYCLE[j]
            d = FULL.get((case, 2, 0.01))
            if d is not None:
                ax.plot(d["times"], d["power"], lw=1.2, color=col, label=case)
            d1 = FULL.get((case, 1, 0.01))
            if d1 is not None:
                ax.plot(d1["times"], d1["power"], lw=0.8, ls="--", color=col)
        ax.axvspan(0, 2, color="0.92", zorder=0)
        ax.set(xlabel="$t$ (s)", ylabel="$P/P_0$", title=titles[ex], xlim=(0, 10))
        ax.legend(fontsize=7)
    R.save_fig(fig, "full_traces")
print("figures and tables written")
