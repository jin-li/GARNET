"""Figures, tables and number macros of the C5G7-TD report, from data/.

    MPLCONFIGDIR=/tmp/garnet-matplotlib PYTHONPATH=../.. python make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
ST = R.load_json("static.json")
TR = R.load_json("transient.json")
DT = R.load_json("dt.json")
CK = R.load_json("checks.json")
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

pj, o, d3 = CK["td0_prompt"], CK["td1_order"], CK["td3_dip"]
order = ("TD1-3", "TD1-2", "TD1-1", "TD1-4", "TD1-5")
rows = [
    ["$t=0$ equals steady C5G7 builder", f"{ST['k0']:.9f} vs {ST['k_steady_builder']:.9f}",
     "$|\\Delta k| \\le 10^{-9}$", vv.pf(abs(ST["k0"] - ST["k_steady_builder"]) <= 1e-9)],
    ["TD0-1: static worth", f"{pj['rho'] * 1e5:.0f} pcm", "$< -2000$ pcm", vv.pf(pj["rho"] < -0.02)],
    ["TD0-1: $P(0.2)$ in prompt-jump bracket", f"{pj['p']:.4f} in [{pj['lo']:.4f}, {pj['hi']:.4f}]",
     "bracket", vv.pf(pj["lo"] < pj["p"] < pj["hi"])],
    ["TD0-1: monotone decay", "yes" if pj["monotone"] else "no", "", vv.pf(pj["monotone"])],
    ["TD1: $P(1)$ ordering (spec Sec.~2.2.2)",
     " $>$ ".join(f"{o[c]:.4f}" for c in order), "TD1-3 $>$ -2 $>$ -1 $>$ -4 $>$ -5",
     vv.pf(all(o[a] > o[b] for a, b in zip(order, order[1:])))],
    ["TD3-4: dip at 1 s", f"$P(1) = {d3['p1']:.4f}$", "$< 0.9$", vv.pf(d3["p1"] < 0.9)],
    ["TD3-4: recovery", f"$P(3) = {d3['p3']:.4f}$", "$P(1)+0.05 < P(3) < 1$",
     vv.pf(d3["p1"] + 0.05 < d3["p3"] < 1.0)],
]
R.table("checks.tex", "|l|l|l|c|", ["acceptance check (unit test)", "measured", "criterion", ""], rows,
        size="\\small")

# ------------------------------------------------------------------ numbers
R.number("kzero", f"{ST['k0']:.5f}")
R.number("nPass", sum("pass" in r[-1] for r in rows))
R.number("nChecks", len(rows))
R.number("runDate", ST["provenance"]["date"][:10])
R.number("runCommit", ST["provenance"]["commit"])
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
print("figures and tables written")
