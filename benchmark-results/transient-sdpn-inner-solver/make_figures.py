"""Figures, tables and numbers of the transient SDPN inner-solver record (audit O7).

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py

Reads only brantley-larsen-style.json and biblis.json (and, for the post-O13
re-measurement, ../transient-step-convergence/transport-before-after.json);
nothing is recomputed. Errors are recomputed from the stored power histories
against the stored GMRES tol_step 1e-11 reference.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
BL = json.loads((R.root / "brantley-larsen-style.json").read_text())
BB = json.loads((R.root / "biblis.json").read_text())
POST = json.loads((R.root.parent / "transient-step-convergence" / "transport-before-after.json").read_text())
VLAB = {"bicgstab": "BiCGStab", "bicgstab-tight": "BiCGStab $\\times0.1$", "gmres": "GMRES"}
VCOL = {"bicgstab": vv.C["red"], "bicgstab-tight": vv.C["orange"], "gmres": vv.C["blue"]}


def table(d, key, meshlab):
    refs = {r[key]: np.array(r["power"]) for r in d["runs"] if r["tol_step"] == 1e-11}
    rows, recs = [], []
    for m in sorted(refs):
        first = True
        for tol in (1e-6, 1e-8):
            for v in ("bicgstab", "bicgstab-tight", "gmres"):
                r = next((x for x in d["runs"] if x[key] == m and x["variant"] == v and x["tol_step"] == tol),
                         None)
                if r is None:
                    continue
                err = float(np.max(np.abs(np.array(r["power"]) / refs[m] - 1)))
                ms = 1e3 * r["seconds"] / r["inners"]
                rows.append([meshlab(m) if first else "", VLAB[v], vv.e(tol, 0), vv.e(err, 2),
                             f"{r['inners']}", f"{r['seconds']:.2f}", f"{ms:.3f}",
                             f"{max(r['all_seconds']) / min(r['all_seconds']):.2f}"])
                recs.append(dict(mesh=m, variant=v, tol=tol, err=err, inners=r["inners"], s=r["seconds"]))
                first = False
    return rows, recs, refs


HDR = ["mesh", "solver", "tol\\_step", "max $|\\Delta P|/P$", "inners", "$t$ (s)", "ms/apply",
       "max/min of 3"]
rows_bl, rec_bl, ref_bl = table(BL, "n", lambda n: f"${n}\\times{n}$")
R.table("bl.tex", "|l|l|r|r|r|r|r|r|", HDR, rows_bl, size="\\small")
rows_bb, rec_bb, ref_bb = table(BB, "r", lambda r: f"${17 * r}\\times{17 * r}$")
R.table("biblis.tex", "|l|l|r|r|r|r|r|r|", HDR, rows_bb, size="\\small")

rows = []
for n in sorted(ref_bl):
    k0 = next(x["k0"] for x in BL["runs"] if x["n"] == n)
    rows.append([f"Brantley--Larsen ${n}^2$", f"{k0:.7f}", f"{ref_bl[n][-1]:.5f} (0.5 s)"])
for r in sorted(ref_bb):
    k0 = next(x["k0"] for x in BB["runs"] if x["r"] == r)
    rows.append([f"BIBLIS ${17 * r}^2$ (FEMFFUSION data)", f"{k0:.7f}", f"{ref_bb[r][-1]:.5f} (0.2 s)"])
R.table("ref.tex", "|l|r|r|", ["case", "$k_0$", "reference $P(t_{\\rm end})$"], rows)

# post-O13 re-measurement from the step-convergence record
rows = []
for case, lab in (("bl20", "Brantley--Larsen $20^2$"), ("biblis2", "BIBLIS $34^2$")):
    first = True
    for tol in (1e-6, 1e-8):
        for s, v in (("sdp3", "bicgstab"), ("sdp3-gmres", "gmres")):
            r = next(x for x in POST["runs"] if x["code"] == "after" and x["case"] == case
                     and x["solver"] == s and x["tol_step"] == tol)
            rows.append([lab if first else "", VLAB[v], vv.e(tol, 0), vv.e(r["max_rel_power_error"], 2),
                         f"{r['inner_iterations']}", f"{min(r['seconds']):.2f}"])
            first = False
save = []
for case in ("bl20", "biblis2"):
    for tol in (1e-6, 1e-8):
        b, g = (min(next(x for x in POST["runs"] if x["code"] == "after" and x["case"] == case
                         and x["solver"] == s and x["tol_step"] == tol)["seconds"])
                for s in ("sdp3", "sdp3-gmres"))
        save.append(1 - b / g)
R.number("postSaveMin", f"{100 * min(save):.0f}")
R.number("postSaveMax", f"{100 * max(save):.0f}")
R.table("post.tex", "|l|l|r|r|r|r|", ["case", "solver", "tol\\_step", "max $|\\Delta P|/P$", "inners",
                                     "$t$ (s)"], rows, size="\\small")

# ----------------------------------------------------------------- numbers
slow = []
for recs in (rec_bl, rec_bb):
    for r in recs:
        if r["variant"] == "gmres":
            b = next(x for x in recs if x["variant"] == "bicgstab" and x["mesh"] == r["mesh"]
                     and x["tol"] == r["tol"])
            slow.append(r["s"] / b["s"] - 1)
R.number("gmresSlowMin", f"{100 * min(slow):.0f}")
R.number("gmresSlowMax", f"{100 * max(slow):.0f}")
R.number("runDate", BL["environment"]["date"])
R.number("runHost", BL["environment"]["host"])
R.number("runCommit", BL["environment"]["garnet_commit"])
R.write_numbers()

# ----------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5))
for ax, recs, title, lab in ((axs[0], rec_bl, "Brantley-Larsen style, SDP3, 1 group", "n={}"),
                             (axs[1], rec_bb, "BIBLIS, SDP3, 2 groups", "r={}")):
    for v in ("bicgstab", "bicgstab-tight", "gmres"):
        for m, mk in zip(sorted({r["mesh"] for r in recs}), ("o", "s")):
            rs = [r for r in recs if r["variant"] == v and r["mesh"] == m]
            if rs:
                ax.loglog([r["s"] for r in rs], [r["err"] for r in rs], mk + "-", color=VCOL[v],
                          label=f"{VLAB[v].replace('$\\times0.1$', 'x0.1')}, {lab.format(m)}")
    ax.set(xlabel="CPU time, best of 3 (s)", ylabel="max relative power error", title=title)
    ax.legend(fontsize=6.3)
R.save_fig(fig, "error_time")
print("figures and tables written")
