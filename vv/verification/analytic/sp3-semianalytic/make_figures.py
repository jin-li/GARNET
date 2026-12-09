"""data/*.json -> figures/, tables/ (no recomputation)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
PUB = R.load_json("published.json")
LAD = R.load_json("ladders.json")["cases"]
SPN = R.load_json("spn.json")["cases"]
BRK = R.load_json("breaks.json")
PROF = R.load_json("profiles.json")["cases"]

# ---------------------------------------------------------------- module vs paper
rows = []
for r in PUB["rows"]:
    rows.append([r["geometry"], f"{r['size']:.6f}", f"{r['k']:.8f}", f"{r['k_paper']:.5f}",
                 f"{r['critical']:.6f}", f"{r['critical_paper']:.6f}",
                 f"{r['BA']:.5e}", f"{r['BA_paper']:.5e}", f"{r['C']:.6f}", f"{r['C_paper']:.6f}"])
R.table("published.tex", "|l|r|r|r|r|r|r|r|r|r|",
        ["geometry", "size (cm)", "$k$", "$k$ paper", "critical (cm)", "paper",
         "$B/A$", "paper", "$C$", "paper"], rows, size="\\footnotesize")
R.number("capK", f"{PUB['capilla_k']:.8f}")
R.number("Bone", f"{PUB['rows'][0]['B1']:.6e}")
R.number("Btwo", f"{PUB['rows'][0]['B2']:.5f}")
R.number("modeRatio", f"{PUB['rows'][0]['phi2_over_phi0']:.4e}")
R.number("normSlab", f"{PUB['rows'][0]['phi2_max_norm']:.3f}")
R.number("normCyl", f"{PUB['rows'][1]['phi2_max_norm']:.3f}")
R.number("normSph", f"{PUB['rows'][2]['phi2_max_norm']:.2f}")
pn = PUB["pn_capilla"]
R.table("pn.tex", "|l|r|r|r|r|r|", ["", "$N=1$", "3", "5", "7", "9"],
        [["Capilla 2 cm slab, $k$ of P$_N$"] + [f"{pn[str(N)]:.8f}" for N in (1, 3, 5, 7, 9)],
         ["Table 1, 1 m slab"] + [f"{PUB['pn_table1_slab100'][str(N)]:.8f}" for N in (1, 3, 5, 7, 9)]],
        size="\\small")

# ---------------------------------------------------------------- ladders
LAB = {"crit_slab": "critical slab 43.003868 cm", "crit_cyl": "critical cylinder R = 33.791853",
       "slab_1m": "1 m slab (paper Sec. 5.1)", "cyl_paper": "cylinder R = 77.453155 (Sec. 5.2)",
       "capilla": "Capilla 2 cm slab (isotropic)"}
rows = []
for key, c in LAD.items():
    rs = c["rows"]
    for i, r in enumerate(rs):
        order = "--" if i == 0 else f"{np.log2(rs[i-1]['dk_pcm'] / r['dk_pcm']):.2f}"
        rows.append([LAB[key] if i == 0 else "", f"{c['k_ref']:.10f}" if i == 0 else "",
                     r["n"], f"{r['k']:.10f}", vv.sf(r["dk_pcm"], 4), order,
                     vv.e(r["phi0_err"], 1), vv.e(r["phi2_err"], 1)])
R.table("ladders.tex", "|l|r|r|r|r|r|r|r|",
        ["case", "semi-analytic $k$", "cells", "\\garnet{} SP$_3$ $k$", "$\\Delta k$ (pcm)",
         "order", "$\\phi_0$ err", "$\\phi_2$ err"], rows, size="\\footnotesize")
fine = {k: c["rows"][-1] for k, c in LAD.items()}
R.number("critSlabFine", vv.sf(fine["crit_slab"]["dk_pcm"], 4))
R.number("critCylFine", vv.sf(fine["crit_cyl"]["dk_pcm"], 4))
R.number("capFine", vv.sf(fine["capilla"]["dk_pcm"], 4))
orders = [np.log2(c["rows"][-2]["dk_pcm"] / c["rows"][-1]["dk_pcm"]) for c in LAD.values()]
R.number("ordMin", f"{min(orders):.2f}")
R.number("ordMax", f"{max(orders):.2f}")

rows = []
for key, c in SPN.items():
    rs = c["rows"]
    rows.append([("critical slab" if c["case"] == "crit_slab" else "Capilla") + f", SP$_{c['N']}$",
                 f"{c['k_ref']:.10f}"] + [vv.sf(r["dk_pcm"], 4) for r in rs]
                + [f"{np.log2(rs[-2]['dk_pcm'] / rs[-1]['dk_pcm']):.2f}"])
R.table("spn.tex", "|l|r|r|r|r|r|r|",
        ["case", "P$_N$ slab $k$", "100", "200", "400", "800", "order"], rows, size="\\footnotesize")

# ---------------------------------------------------------------- breaks
b = BRK["bounds"]
rows = []
# LaTeX labels for the break names stored in data/breaks.json
TEX_NAME = {"Sigma3 from Sigma1": "$\\Sigma_3$ taken from $\\Sigma_1$",
            "P3 dropped": "P$_3$ dropped", "P2 dropped": "P$_2$ dropped",
            "P2 and P3 dropped": "P$_2$ and P$_3$ dropped"}
for name in BRK["cases"]["crit_slab"]:
    row = [TEX_NAME.get(name, name)]
    for key, geo in (("crit_slab", "slab"), ("crit_cyl", "cylinder")):
        r = BRK["cases"][key][name]
        worst = max(abs(r["dk_pcm"]) / b[geo]["k_pcm"], r["phi2_err"] / b[geo]["phi2"])
        row += [vv.sf(r["dk_pcm"], 3), vv.e(r["phi2_err"], 1), f"{worst:.1f}"]
    rows.append(row)
R.table("breaks.tex", "|l|r|r|r|r|r|r|",
        ["800 cells", "slab $\\Delta k$", "$\\phi_2$ err", "/bound", "cyl. $\\Delta k$",
         "$\\phi_2$ err", "/bound"], rows, size="\\footnotesize")
R.number("kBoundSlab", f"{b['slab']['k_pcm']}")
R.number("kBoundCyl", f"{b['cylinder']['k_pcm']}")

# ---------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6))
for key, st in (("crit_slab", "o-"), ("crit_cyl", "s-"), ("slab_1m", "^--"), ("cyl_paper", "v--"),
                ("capilla", "D:")):
    c = LAD[key]
    h = [r["n"] for r in c["rows"]]
    axs[0].loglog(h, [abs(r["dk_pcm"]) for r in c["rows"]], st, ms=4, label=LAB[key])
    axs[1].loglog(h, [r["phi2_err"] for r in c["rows"]], st, ms=4, label=LAB[key])
for ax, lab in ((axs[0], "$|k - k_{\\rm ref}|$ (pcm)"), (axs[1], "max $\\phi_2$ cell error / max $\\phi_2$")):
    n = np.array([50, 800])
    y0 = ax.get_lines()[0].get_ydata()[0]
    ax.loglog(n, y0 * (n / 50.0) ** -2, "k:", lw=0.8, label="slope 2")
    ax.set(xlabel="cells", ylabel=lab)
    ax.set_xticks([50, 100, 200, 400, 800], ["50", "100", "200", "400", "800"])
    ax.minorticks_off()
axs[0].set_title("SP$_3$ eigenvalue vs semi-analytic")
axs[1].set_title("second moment $\\phi_2$")
axs[1].legend(fontsize=6.5)
R.save_fig(fig, "convergence")

fig, axs = plt.subplots(2, 2, figsize=(9.5, 5.2), sharex="col")
for j, (key, title) in enumerate((("crit_slab", "critical slab"), ("crit_cyl", "critical cylinder"))):
    p = PROF[key]
    for i, m in enumerate(("phi0", "phi2")):
        ax = axs[i, j]
        ax.plot(p["x"], p[f"ref_{m}"], "-", color=vv.C["grey"], lw=1.2, label="semi-analytic")
        ax.plot(p["x_cells"], p[f"garnet_{m}"], "o", ms=2.2, color=vv.C["blue"], mfc="white",
                label="\\garnet{} SP$_3$, 100 cells".replace("\\garnet{}", "GARNET"))
        ax.set(ylabel=f"$\\{m[:3]}_{m[3]}$")
        if i == 0:
            ax.set_title(title)
        else:
            ax.set_xlabel("x (cm)" if key == "crit_slab" else "r (cm)")
axs[0, 0].legend(fontsize=7)
R.save_fig(fig, "profiles")

prov = PUB["provenance"]
R.number("runDate", prov["date"][:10])
R.number("runCommit", prov["commit"])
R.write_numbers()
print("figures and tables written")
