"""Figures, tables and number macros of the VVER-440 report, from data/vver440.json."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import RegularPolygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
D = R.load_json("vver440.json")
rows, PROV, KREF = D["rows"], D["provenance"], D["k_reference"]
SITES = [tuple(s) for s in D["sites"]]
MATS = D["materials"]
fine = np.array(rows[-1]["assembly_power"], float)
fuel = np.isfinite(fine)
for r in rows:
    a = np.array(r["assembly_power"], float)
    rel = np.abs(a[fuel] - fine[fuel]) / fine[fuel]
    r["_max"], r["_rms"] = float(rel.max()), float(np.sqrt(np.mean(rel ** 2)))

h = [14.7 / (math.sqrt(3) * r["refine"]) for r in rows]
R.table("ladder.tex", "|r|r|r|r|r|r|r|r|r|",
        ["refine", "triangle side (cm)", "cells", "$k$", "$k-k_{\\rm ref}$ (pcm)", "max $|\\Delta P|$",
         "RMS $\\Delta P$", "outers / inners", "CPU (s)"],
        [[r["refine"], f"{hh:.3f}", f"{r['cells']:,}".replace(",", "\\,"), f"{r['k']:.7f}",
          vv.f(r["err_pcm"], 2), "--" if r is rows[-1] else f"{100 * r['_max']:.2f}\\%",
          "--" if r is rows[-1] else f"{100 * r['_rms']:.2f}\\%",
          f"{r['outers']} / {r['inners']}", f"{r['seconds']:.1f}"] for r, hh in zip(rows, h)])

tr = D["transient"]
G = D["gmsh"]
checks = [
    ["active triangles at refine 1 $= 421\\times6$", rows[0]["cells"], 421 * 6,
     vv.pf(rows[0]["cells"] == 2526)],
    ["assembly map invariant under 60$^\\circ$ rotation (8 $\\to$ 5)", "yes" if D["symmetry_60"] else "no",
     "yes", vv.pf(D["symmetry_60"])],
    ["refine 1 $|k - k_{\\rm ref}|$ (test: $<250$ pcm)", vv.f(abs(rows[0]["err_pcm"]), 1), "$<250$",
     vv.pf(abs(rows[0]["err_pcm"]) < 250)],
    ["bulk $+0.1\\$$ step: $P(1\\,{\\rm s})$ (test: 1.08--1.20, monotone)", f"{tr['P'][-1]:.4f}",
     "1.08--1.20", vv.pf(1.08 < tr["P"][-1] < 1.20 and abs(tr["P"][-1] - max(tr["P"])) < 1e-6 * max(tr["P"]))],
]
if G:
    checks.append([f"Gmsh mesh ({G['cells']} cells): $k-k_{{\\rm ref}}$ (pcm, test $<100$)",
                   vv.f(G["err_pcm"], 1), "$<100$", vv.pf(abs(G["err_pcm"]) < 100)])
R.table("checks.tex", "|l|r|r|c|", ["check", "value", "expected", ""], checks)

R.number("kFirst", vv.f(rows[0]["err_pcm"], 0))
R.number("kLast", vv.f(rows[-1]["err_pcm"], 1))
R.number("refLast", rows[-1]["refine"])
R.number("powPrev", f"{100 * rows[-2]['_max']:.2f}")
R.number("refPrev", rows[-2]["refine"])
R.number("PEnd", f"{tr['P'][-1]:.4f}")
R.number("gmshNote", "the FEMFFUSION Gmsh mesh is solved in Table~\\ref{tab:checks}" if G else
         "the FEMFFUSION Gmsh-mesh tests were \\textbf{skipped}: no FEMFFUSION checkout was found "
         "(\\code{tests/\\_femffusion.py})")
e = [r["err_pcm"] for r in rows[-3:]]
ratio = (e[1] - e[0]) / (e[2] - e[1])
R.number("pObs", vv.f(math.log2(ratio), 2))
R.number("kLimit", vv.sf(e[2] + (e[2] - e[1]) / (ratio - 1.0), 1))
R.number("runDate", PROV["date"][:10])
R.number("runCommit", PROV["commit"])
R.write_numbers()

# ---------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.4))
ax = axs[0]
ax.plot([r["refine"] for r in rows], [r["err_pcm"] for r in rows], "o-", color=vv.C["blue"])
ax.axhline(0, color="k", lw=0.6)
ax.set(xscale="log", xlabel="refine (triangles per assembly $= 6r^2$)", ylabel="$k - k_{\\rm ref}$ (pcm)",
       title="Eigenvalue vs FEMFFUSION ($k_{\\rm ref}=1.00349$)")
ax.set_xticks([r["refine"] for r in rows], [str(r["refine"]) for r in rows])
ax.minorticks_off()
ax = axs[1]
ax.plot(tr["t"], tr["P"], "-", color=vv.C["red"])
ax.set(xlabel="$t$ (s)", ylabel="$P/P_0$", title="Bulk $+0.1\\$$ step (refine 1, $\\Delta t = 0.02$ s)")
R.save_fig(fig, "k_transient")


def hexmap(ax, val, title, cmap, vmin, vmax, fmt=None):
    pitch = 1.0
    xy = np.array([(pitch * (C + Rr / 2.0), pitch * math.sqrt(3) / 2 * Rr) for Rr, C in SITES])
    xy -= xy.mean(axis=0)
    patches, vals = [], []
    for (x, y), v, m in zip(xy, val, MATS):
        patches.append(RegularPolygon((x, y), 6, radius=pitch / math.sqrt(3), orientation=0))
        vals.append(v if np.isfinite(v) else np.nan)
    pc = PatchCollection(patches, cmap=cmap, edgecolor="0.6", linewidth=0.2)
    va = np.array(vals)
    pc.set_array(np.ma.masked_invalid(va))
    pc.set_clim(vmin, vmax)
    pc.cmap.set_bad("0.85")
    ax.add_collection(pc)
    ax.set(xlim=(xy[:, 0].min() - 1, xy[:, 0].max() + 1), ylim=(xy[:, 1].min() - 1, xy[:, 1].max() + 1),
           aspect="equal")
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    ax.set_title(title, fontsize=8.5)
    plt.colorbar(pc, ax=ax, shrink=0.75)


fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.6))
hexmap(axs[0], fine, f"assembly power, refine {rows[-1]['refine']}", "YlOrRd", np.nanmin(fine), np.nanmax(fine))
for ax, r in ((axs[1], rows[0]), (axs[2], rows[-2])):
    err = 100 * (np.array(r["assembly_power"], float) - fine) / fine
    lim = np.nanmax(np.abs(err))
    hexmap(ax, err, f"error (%), refine {r['refine']} vs {rows[-1]['refine']}", "RdBu_r", -lim, lim)
R.save_fig(fig, "maps")
print("ok")
