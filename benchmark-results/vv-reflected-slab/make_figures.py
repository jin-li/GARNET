"""Figures, tables and number macros of the reflected-slab report, from data/slab.json."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
D = R.load_json("slab.json")
rows, S, P = D["rows"], D["summary"], D["provenance"]

h = [r["h"] for r in rows]
ok = vv.observed_order(h, [r["err_pcm"] for r in rows])
of = vv.observed_order(h, [r["flux_max_rel"] for r in rows])
R.table("ladder.tex", "|r|r|r|r|r|r|r|r|",
        ["cells", "$h$ (cm)", "$k$", "$k-k_{\\rm exact}$ (pcm)", "order", "max flux error", "order",
         "CPU (s)"],
        [[r["cells"], f"{r['h']:.4g}", f"{r['k']:.10f}", vv.f(r["err_pcm"], 4),
          "" if i == 0 else vv.f(ok[i - 1], 2), vv.e(r["flux_max_rel"], 2),
          "" if i == 0 else vv.f(of[i - 1], 2), f"{r['seconds']:.2f}"] for i, r in enumerate(rows)])

R.table("setup.tex", "|l|r|r|r|r|",
        ["region", "width (cm)", "$D$ (cm)", "$\\Sigma_a$ (cm$^{-1}$)", "$\\nu\\Sigma_f$ (cm$^{-1}$)"],
        [["core (half, reflective at $x=0$)", "25", f"{S['core']['D']:g}", f"{S['core']['sa']:g}",
          f"{S['core']['nsf']:g}"],
         ["reflector (zero flux at $x=45$)", "20", f"{S['reflector']['D']:g}", f"{S['reflector']['sa']:g}",
          "0"]])

R.table("summary.tex", "|l|r|",
        ["quantity", "value"],
        [["$k_\\infty = \\nu\\Sigma_f/\\Sigma_a$ (core)", f"{S['k_inf']:.6f}"],
         ["bare half-core, exact", f"{S['k_bare']:.10f}"],
         ["reflected slab, exact", f"{S['k_reflected']:.10f}"],
         ["reflector savings (pcm)", f"{S['savings_pcm']:.1f}"],
         ["\\code{garnet.Model}, 90 cells", f"{S['k_model']:.10f}"],
         ["\\code{DiffusionEigenSolver}, 90 cells", f"{S['k_low_90']:.10f}"],
         ["Model $-$ low level (pcm)", vv.e(abs(S['k_model'] - S['k_low_90']) * 1e5, 1)
          if S['k_model'] != S['k_low_90'] else "0 (bitwise)"],
         ["Model $-$ exact (pcm)", vv.f((S['k_model'] - S['k_reflected']) * 1e5, 3)]])

R.number("errFinest", vv.f(rows[-1]["err_pcm"], 4))
R.number("cellsFinest", rows[-1]["cells"])
R.number("ordK", vv.f(ok[-1], 2))
R.number("ordFlux", vv.f(of[-1], 2))
R.number("savings", f"{S['savings_pcm']:.0f}")
R.number("modelDiff", "0" if S["k_model"] == S["k_low_90"] else vv.e(abs(S['k_model'] - S['k_low_90']), 1))
R.number("runDate", P["date"][:10])
R.number("runCommit", P["commit"])
R.write_numbers()

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.4))
E = D["exact"]
ax = axs[0]
ax.plot(E["x"], E["phi"], "k-", lw=1, label="exact ($\\cos$ / $\\sinh$)")
for (c, pr), col, mk in zip(D["profiles"].items(), (vv.C["red"], vv.C["blue"]), ("o", ".")):
    ax.plot(pr["x"], pr["phi"], mk, ms=4 if mk == "o" else 3, color=col, label=f"FV, {c} cells")
ax.axvline(25, color="0.5", ls="--", lw=0.8)
ax.text(25.5, 0.1, "core | reflector", fontsize=7, color="0.4")
ax.set(xlabel="$x$ (cm)", ylabel="$\\phi$ (unit RMS)", title="Flux shape")
ax.legend(fontsize=7)
ax = axs[1]
ax.loglog(h, [abs(r["err_pcm"]) for r in rows], "o-", color=vv.C["red"], label="$|k-k_{\\rm exact}|$ (pcm)")
ax.loglog(h, [r["flux_max_rel"] * 1e5 for r in rows], "s-", color=vv.C["blue"],
          label="max flux error $\\times 10^5$")
hh = np.array([h[-1], h[0]])
ax.loglog(hh, abs(rows[-1]["err_pcm"]) / 3 * (hh / h[-1]) ** 2, "k:", lw=0.8, label="slope 2")
ax.set(xlabel="cell size $h$ (cm)", title="Convergence")
ax.legend(fontsize=7)
R.save_fig(fig, "slab")
print("ok")
