"""Figures, tables and number macros of the analytic diffusion report, from data/.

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
LAD = {d["name"]: d for d in R.load_json("ladders.json")["ladders"]}
INV = R.load_json("invariants.json")["invariants"]
COND = {c["kind"]: c for c in R.load_json("conduction.json")["cases"]}
PROV = R.load_json("ladders.json")["provenance"]

GROUPS = [
    ("Structured Cartesian / r-z / tri-z", ("cart_1g", "cart_2g", "sp3_1g", "sp3_2g", "cyl", "triz")),
    ("Unstructured meshes", ("hex3d", "skew_corr", "jitter", "skew_tpfa")),
]


def last_order(d):
    rows = d["rows"]
    h = [r["h"] for r in rows]
    e = [r["err_pcm"] for r in rows]
    return vv.observed_order(h, e)


# ----------------------------------------------------------------- tables
rows = []
for _, names in GROUPS:
    for nm in names:
        d = LAD[nm]
        orders = last_order(d)
        r0, r1 = d["rows"][0], d["rows"][-1]
        rows.append([d["label"], f"{d['k_exact']:.6f}", f"{r0['n']}--{r1['n']}",
                     vv.f(r0["err_pcm"], 2), vv.f(r1["err_pcm"], 3),
                     ", ".join(vv.f(p, 2) for p in orders)])
R.table("ladders.tex", "|l|r|r|r|r|l|",
        ["case", "$k_{\\rm exact}$", "$n$", "err. coarse (pcm)", "err. finest (pcm)",
         "observed orders"], rows, size="\\small")

# full ladder detail
rows = []
for _, names in GROUPS:
    for nm in names:
        d = LAD[nm]
        orders = [""] + [vv.f(p, 2) for p in last_order(d)]
        for r, p in zip(d["rows"], orders):
            rows.append([d["label"] if r is d["rows"][0] else "", f"{r['n']}", f"{r['h']:.3g}",
                         f"{r['k']:.8f}", vv.f(r["err_pcm"], 3), p, f"{r['seconds']:.1f}"])
R.table("ladder_detail.tex", "|l|r|r|r|r|r|r|",
        ["case", "$n$", "$h$ (cm)", "$k$", "$k-k_{\\rm exact}$ (pcm)", "order", "CPU (s)"], rows,
        size="\\footnotesize")

rows = [[i["name"], vv.e(i["diff"], 1) if i["diff"] > 0 else "0", vv.e(i["tol"], 0),
         vv.pf(i["diff"] <= i["tol"])] for i in INV]
R.table("invariants.tex", "|l|r|r|c|", ["exact invariant", "$|\\Delta k|$", "test tolerance", ""], rows)

rows = []
for kind, lab in (("dirichlet", "imposed $T$"), ("robin", "convective")):
    rs = COND[kind]["rows"]
    orders = [""] + [vv.f(p, 2) for p in vv.observed_order([r["h"] for r in rs],
                                                           [r["max_err_K"] for r in rs])]
    for r, p in zip(rs, orders):
        rows.append([lab if r is rs[0] else "", f"{r['n']}", vv.e(r["max_err_K"], 2),
                     vv.e(r["max_err_K"] / r["span_K"], 2), p])
R.table("conduction.tex", "|l|r|r|r|r|", ["outer face", "$n$", "max $|T-T_{\\rm exact}|$ (K)",
                                         "relative to swing", "order"], rows)

# ---------------------------------------------------------------- numbers
structured = [p for nm in GROUPS[0][1] for p in last_order(LAD[nm])[-1:]]
R.number("ordMin", vv.f(min(structured), 2))
R.number("ordMax", vv.f(max(structured), 2))
R.number("tpfaFinest", vv.f(LAD["skew_tpfa"]["rows"][-1]["err_pcm"], 0))
R.number("corrFinest", vv.f(LAD["skew_corr"]["rows"][-1]["err_pcm"], 1))
R.number("jitterFinest", vv.f(LAD["jitter"]["rows"][-1]["err_pcm"], 1))
R.number("nInvariants", len(INV))
R.number("nInvPass", sum(i["diff"] <= i["tol"] for i in INV))
R.number("runDate", PROV["date"][:10])
R.number("runCommit", PROV["commit"])
R.write_numbers()

# ---------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.6))
for ax, (title, names) in zip(axs, GROUPS):
    for nm in names:
        d = LAD[nm]
        h = np.array([r["h"] for r in d["rows"]])
        e = np.abs([r["err_pcm"] for r in d["rows"]])
        ax.loglog(h, e, "o-", ms=4, label=d["label"])
    # second-order guide anchored 3x below the first case's finest point
    d0 = LAD[names[0]]["rows"]
    h0, e0 = d0[-1]["h"], abs(d0[-1]["err_pcm"]) / 3
    hh = np.array([h0 * 0.5, h0 * 8])
    ax.loglog(hh, e0 * (hh / h0) ** 2, "k:", lw=0.8, label="slope 2")
    ax.set(xlabel="cell size $h$ (cm)", ylabel="$|k - k_{\\rm exact}|$ (pcm)", title=title)
    ax.legend(fontsize=6.3)
axs[1].set_ylim(3e-1, 2e4)
R.save_fig(fig, "k_convergence")

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.3))
P = COND["dirichlet"]["profile_n40"]
axs[0].plot(P["x"], P["exact"], "k-", lw=1, label="exact (cosh)")
axs[0].plot(P["x"][::2], P["T"][::2], "o", ms=3, color=vv.C["red"], label="FV, $n=40$ (every 2nd cell)")
P = COND["robin"]["profile_n40"]
axs[0].plot(P["x"], P["exact"], "k--", lw=1)
axs[0].plot(P["x"][::2], P["T"][::2], "s", ms=3, color=vv.C["blue"], label="FV, convective face")
axs[0].set(xlabel="$x$ (cm)", ylabel="$T$ (K)", title="Sinked slab: temperature profiles")
axs[0].legend(fontsize=7)
for kind, c, lab in (("dirichlet", vv.C["red"], "imposed $T$"), ("robin", vv.C["blue"], "convective")):
    rs = COND[kind]["rows"]
    axs[1].loglog([r["h"] for r in rs], [r["max_err_K"] for r in rs], "o-", color=c, label=lab)
hh = np.array([0.03, 1.0])
axs[1].loglog(hh, 0.05 * hh ** 2, "k:", lw=0.8, label="slope 2")
axs[1].set(xlabel="$h$ (cm)", ylabel="max $|T - T_{\\rm exact}|$ (K)", title="Conduction error")
axs[1].legend(fontsize=7)
R.save_fig(fig, "conduction")
print("figures and tables written")
