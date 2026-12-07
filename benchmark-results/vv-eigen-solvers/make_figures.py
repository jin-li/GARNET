"""Figures, tables and number macros of the eigen-solver report, from data/.

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
OUT = R.load_json("outer.json")
INN = R.load_json("inner.json")
ADJ = R.load_json("adjoint.json")
PER = R.load_json("perturbation.json")
STR = R.load_json("structure.json")
PROV = OUT["provenance"]
pcm = 1e5

# ------------------------------------------------------------- outer
rows, last = [], None
for r in OUT["runs"]:
    case = r["case"]
    if case == "BIBLIS SDP$_3$ (non-symmetric)":   # stored before the 2026-12-04 label
        case = "BIBLIS SDP$_3$ (non-symmetric, FEMFFUSION data)"
    grp = case if r["case"] != last else ""
    last = r["case"]
    dk = r.get("dk")
    rows.append([grp, r["label"], f"{r['k']:.9f}", "ref." if dk is None else (vv.e(dk, 0) if dk > 0 else "0"),
                 "" if dk is None else vv.e(r["dshape"], 0), f"{r['outers']}",
                 f"{r['multigroup']}" if r["multigroup"] else "", f"{r['inners']}", f"{r['seconds']:.1f}",
                 "" if r["converged"] else "\\fail"])
R.table("outer.tex", "|l|l|r|r|r|r|r|r|r|l|",
        ["problem", "outer scheme", "$k$", "$|\\Delta k|$", "$|\\Delta\\hat\\phi|_\\infty$", "outers", "FGMRES",
         "inners", "CPU (s)", ""], rows, size="\\footnotesize")
so = OUT["stop_on_error"]

# ------------------------------------------------------------- inner
rows = [[f"{p['degree']}", f"{p['iterations']}", f"{p['seconds']:.2f}", vv.e(p["dx"], 1) if p["dx"] else "ref."]
        for p in INN["polyn"]]
R.table("polyn.tex", "|r|r|r|r|", ["Neumann degree", "CG its", "CPU (s)", "max $|\\Delta x|/|x|$"], rows)
rows = [[f"{p['degree']}", f"{p['k']:.9f}", f"{p['outers']}", f"{p['inners']}", f"{p['seconds']:.1f}"]
        for p in INN["polyn_eigen"]]
R.table("polyn_eigen.tex", "|r|r|r|r|r|", ["degree", "$k$", "outers", "inners", "CPU (s)"], rows)
rows = [[s["label"], "--" if s["iterations"] is None else f"{s['iterations']}"] for s in INN["sp7"]]
R.table("sp7.tex", "|l|r|", ["SP$_7$ block preconditioner", "CG its"], rows)
rows, last = [], None
for k in INN["krylov"]:
    grp = k["system"] if k["system"] != last else ""
    last = k["system"]
    rows.append([grp, k["solver"], "--" if k["iterations"] is None else f"{k['iterations']}",
                 k.get("note", "") if k["err"] is None else (vv.e(k["err"], 1) if k["err"] else "ref.")])
R.table("krylov.tex", "|l|l|r|r|", ["system", "solver", "iterations", "error / residual"], rows)
rows = [[e["solver"].upper() if e["solver"] == "cg" else ("GMRES" if e["solver"] == "gmres" else "BiCGStab"),
         f"{e['k']:.10f}", vv.e(abs(e["k"] - INN["eigen_cyl"][0]["k"]), 0) if e is not INN["eigen_cyl"][0] else "ref.",
         f"{e['outers']}", f"{e['inners']}", f"{e['seconds']:.1f}",
         (vv.e(INN["transient"][e["solver"]]["max_rel_diff"], 1) if "max_rel_diff" in INN["transient"][e["solver"]]
          else "ref.")] for e in INN["eigen_cyl"]]
R.table("eigen_krylov.tex", "|l|r|r|r|r|r|r|",
        ["inner solver", "$k$ (r-z core)", "$|\\Delta k|$", "outers", "inners", "CPU (s)",
         "TWIGL $\\max|P/P_{\\rm CG}-1|$"], rows)

# ------------------------------------------------------------- adjoint
d = ADJ["diffusion"]
rows = [[c["case"].replace("_", "\\_"), f"{c['k_dense']:.10f}", vv.e(c["rel_fwd"], 1) if c["rel_fwd"] else "0",
         vv.e(c["rel_adj"], 1) if c["rel_adj"] else "0", vv.e(c["importance_err"], 1), f"{c['seconds']:.1f}"]
        for c in ADJ["dense"]]
R.table("dense.tex", "|l|r|r|r|r|r|", ["case", "$k$ dense", "fwd rel. err.", "adj rel. err.",
                                      "importance err.", "CPU (s)"], rows, size="\\small")

# ------------------------------------------------------------- perturbation
rows = []
for nm, lst in (("Cartesian $20^3$, thermal $\\Sigma_a$", PER["cartesian"]), ("r-z, near-axis thermal $\\Sigma_a$",
                                                                               PER["rz"])):
    for i, p in enumerate(lst):
        err = abs(p["pt"] - p["exact"])
        rows.append([nm if i == 0 else "", vv.e(p["eps"], 0), vv.e(p["exact"], 3), vv.e(p["pt"], 3),
                     vv.e(err / abs(p["exact"]), 1)])
tri = PER["tri"]
for nm, key in (("HP-MR tri, fuel $\\Sigma_{a2}+10^{-3}$", "weak"), ("HP-MR tri, drum $180^\\circ\\to0^\\circ$", "drum")):
    p = tri[key]
    rows.append([nm, "--", vv.e(p["exact"], 3), vv.e(p["pt"], 3), vv.e(abs(p["pt"] - p["exact"]) / abs(p["exact"]), 1)])
R.table("perturbation.tex", "|l|r|r|r|r|", ["case", "$\\epsilon$", "$\\Delta\\rho$ direct",
                                           "$\\Delta\\rho$ 1st order", "rel. error"], rows, size="\\small")

# ------------------------------------------------------------- structure
rows = []
for i in STR["identities"]:
    rows.append([i["name"], vv.e(i["diff"], 1) if i["diff"] > 0 else "0", vv.e(i["tol"], 0), vv.pf(i["diff"] <= i["tol"])])
R.table("identities.tex", "|l|r|r|c|", ["identity", "$|\\Delta|$", "test tolerance", ""], rows, size="\\small")
lad = STR["ladder"]
kd = lad[0]["k"]
rows = [[l["method"], f"{l['k']:.7f}", vv.sf((l["k"] - kd) * pcm, 1), f"{l['outers']}", f"{l['seconds']:.2f}"]
        for l in lad]
R.table("ladder.tex", "|l|r|r|r|r|", ["closure", "$k$", "vs diffusion (pcm)", "outers", "CPU (s)"], rows)

# ---------------------------------------------------------------- numbers
runs = OUT["runs"]
R.number("maxDkShift", vv.e(max(r.get("dk", 0) for r in runs if "Wielandt" in r["label"] and "default" not in r["label"]), 0))
up = {r["label"]: r for r in runs if r["case"] == "3-group upscatter core"}
R.number("upPlainOuters", up["power + Anderson, default tol"]["outers"])
R.number("upPlainDk", vv.e(up["power + Anderson, default tol"]["dk"], 0))
R.number("upShiftOuters", up["Wielandt 0.3 fixed, default tol"]["outers"])
R.number("upShiftDk", vv.e(up["Wielandt 0.3 fixed, default tol"]["dk"], 0))
R.number("stopShape", vv.e(so["shape_error"], 1))
R.number("polynFactor", f"{INN['polyn'][0]['iterations'] / INN['polyn'][3]['iterations']:.1f}")
R.number("denseMax", vv.e(max(max(c["rel_fwd"], c["rel_adj"]) for c in ADJ["dense"]), 0))
R.number("impMax", vv.e(max(c["importance_err"] for c in ADJ["dense"]), 0))
R.number("nDense", len(ADJ["dense"]))
R.number("nId", len(STR["identities"]))
R.number("nIdPass", sum(i["diff"] <= i["tol"] for i in STR["identities"]))
R.number("drumRatio", vv.f(tri["drum"]["pt"] / tri["drum"]["exact"], 1))
R.number("rzRatio", vv.e(ADJ["rz"]["ratio_spread"], 0))
R.number("robinPcm", vv.f(STR["per_moment_robin_pcm"], 0))
R.number("diffAdjDk", vv.e(abs(d["k_adjoint"] - d["k_forward"]), 0))
R.number("fwdRatio", vv.f(d["fwd_fast_over_thermal"], 2))
R.number("adjRatio", vv.f(d["adj_fast_over_thermal"], 2))
def run_of(case, label):
    return next(r for r in runs if r["case"] == case and r["label"] == label)


R.number("sdpPlainOuters", run_of("IAEA-3D SDP$_3$", "power + Anderson")["outers"])
R.number("sdpPlainSec", f'{run_of("IAEA-3D SDP$_3$", "power + Anderson")["seconds"]:.0f}')
R.number("sdpShiftOuters", run_of("IAEA-3D SDP$_3$", "Wielandt 0.1, fixed")["outers"])
R.number("spThreeOuters", run_of("IAEA-3D SP$_3$", "power + Anderson")["outers"])
R.number("adjPlainOuters", run_of("IAEA-3D diffusion, adjoint", "power + Anderson")["outers"])
R.number("fwdPlainOuters", run_of("IAEA-3D diffusion, forward", "power + Anderson")["outers"])
R.number("adjFixedOuters", run_of("IAEA-3D diffusion, adjoint", "Wielandt 0.1, fixed")["outers"])
R.number("adjAdaptOuters", run_of("IAEA-3D diffusion, adjoint", "Wielandt 0.1, adaptive")["outers"])
R.number("upAdaptDk", vv.e(up["Wielandt 0.3 adaptive, default tol"]["dk"], 0))
kd_ = {}
for c in ADJ["dense"]:
    kd_.setdefault(c["k_dense"], []).append(c["case"])
dups = [v for v in kd_.values() if len(v) > 1]
R.number("dupGroups", "; ".join(", ".join(x.replace("_", "\\_") for x in v) for v in dups))
pl = INN["polyn"]
R.number("polynTimeRatio", vv.f(pl[3]["seconds"] / pl[0]["seconds"], 1))
R.number("runDate", PROV["date"][:10])
R.number("runCommit", PROV["commit"])
R.write_numbers()

# ---------------------------------------------------------------- figures
H = OUT["histories"]


def plot_hist(ax, keys, title, field="source"):
    for key, lab in keys:
        if key not in H:
            continue
        h = H[key]
        y = np.array(h[field]) if field == "source" else np.abs(np.array(h["k"]) - h["k_final"]) * pcm
        y = np.maximum(y, 1e-14 if field == "source" else 1e-9)
        ax.semilogy(np.arange(1, len(y) + 1), y, "-", lw=1.1, label=f"{lab} ({len(y)})")
    ax.set(xlabel="outer iteration", ylabel="fission-source change" if field == "source" else "$|k_n-k|$ (pcm)",
           title=title)
    ax.legend(fontsize=6.5)


fig, axs = plt.subplots(1, 3, figsize=(10.8, 3.3))
plot_hist(axs[0], (("iaea_forward_plain", "power + Anderson"), ("iaea_forward_fixed", "Wielandt fixed"),
                   ("iaea_forward_adaptive", "Wielandt adaptive")), "IAEA-3D diffusion")
plot_hist(axs[1], (("up_plain_tight", "power, tight tol"), ("up_plain_default", "power, default tol"),
                   ("up_fixed_default", "Wielandt fixed"), ("up_adaptive_default", "Wielandt adaptive")),
          "3-group upscatter core", field="k")
plot_hist(axs[2], (("box_depth1", "depth 1 (plain)"), ("box_depth2", "depth 2"), ("box_depth4", "depth 4"),
                   ("box_depth8", "depth 8")), "Anderson depth, bare $24^3$ box")
R.save_fig(fig, "outer_history")

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.3))
ts = INN["tol_sweep"]
for (sysname, solver), ls in zip(sorted({(t["system"], t["solver"]) for t in ts}), ("-", "--", ":", "-.", "-", "--")):
    pts = [t for t in ts if t["system"] == sysname and t["solver"] == solver]
    axs[0].semilogx([p["rtol"] for p in pts], [p["iterations"] for p in pts], "o" + ls, ms=3,
                    label=f"{solver}, {sysname}")
axs[0].invert_xaxis()
axs[0].set(xlabel="relative tolerance", ylabel="iterations", title="Krylov iterations against tolerance")
axs[0].legend(fontsize=6.5)
pc = PER["cartesian"]
eps = np.array([p["eps"] for p in pc])
axs[1].loglog(eps, [abs(p["pt"] - p["exact"]) for p in pc], "o-", color=vv.C["blue"], label="Cartesian, error")
axs[1].loglog(eps, [abs(p["exact"]) for p in pc], "s--", color="0.5", mfc="white", label="Cartesian, $|\\Delta\\rho|$")
pr = PER["rz"]
axs[1].loglog([p["eps"] for p in pr], [abs(p["pt"] - p["exact"]) for p in pr], "o-", color=vv.C["red"],
              label="r-z, error")
axs[1].loglog(eps[[0, -1]], abs(pc[0]["pt"] - pc[0]["exact"]) * (eps[[0, -1]] / eps[0]) ** 2, "k:", lw=0.8,
              label="slope 2")
axs[1].set(xlabel="thermal $\\delta\\Sigma_a$ (cm$^{-1}$)", ylabel="reactivity (absolute)",
           title="First-order perturbation theory")
axs[1].legend(fontsize=6.5)
R.save_fig(fig, "inner_perturbation")
print("figures and tables written")
