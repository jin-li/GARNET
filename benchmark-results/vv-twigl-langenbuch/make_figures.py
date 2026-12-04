"""Figures, tables and number macros of the TWIGL / Langenbuch report, from data/.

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
TW = R.load_json("twigl.json")
LM = R.load_json("langenbuch.json")
PREF = {k: {float(t): v for t, v in d.items()} for k, d in TW["p_ref"].items()}
KREF = TW["k_ref"]

# --------------------------------------------------------------- TWIGL tables
st = TW["static"]
rows = []
for i, r in enumerate(st):
    ratio = vv.f(st[i - 1]["err_pcm"] / r["err_pcm"], 2) if i else ""
    rows.append([f"{r['c']}", f"{r['h']:g}", f"{r['k']:.6f}", vv.f(r["err_pcm"], 2), ratio,
                 f"{r['seconds']:.2f}"])
R.table("twigl_static.tex", "|r|r|r|r|r|r|",
        ["cells / 8 cm", "$h$ (cm)", "$k_0$", "$k_0-0.91321$ (pcm)", "error ratio (4 = 2nd order)", "CPU (s)"],
        rows)

rows = []
for pert in ("step", "ramp"):
    for r in [m for m in TW["mesh"] if m["perturbation"] == pert]:
        rows.append([pert if r["c"] == 1 else "", f"{r['c']}", f"{r['k0']:.5f}",
                     f"{r['P01']:.4f}", vv.sf(r["P01"] - PREF[pert][0.1], 4),
                     f"{r['P05']:.4f}", vv.sf(r["P05"] - PREF[pert][0.5], 4),
                     f"{r['inners']}", f"{r['seconds']:.1f}"])
    rows.append(["", "ref.", f"{KREF}", f"{PREF[pert][0.1]:.2f}", "", f"{PREF[pert][0.5]:.2f}", "", "", ""])
R.table("twigl_mesh.tex", "|l|r|r|r|r|r|r|r|r|",
        ["case", "cells / 8 cm", "$k_0$", "$P(0.1)$", "$-P_{\\rm ref}$", "$P(0.5)$", "$-P_{\\rm ref}$",
         "inners", "CPU (s)"], rows, size="\\small")

rows = []
for a in TW["model_api"]:
    rows.append([a["perturbation"], f"{a['P01']:.4f}", vv.sf(a["P01"] - PREF[a["perturbation"]][0.1], 4),
                 f"{a['P05']:.4f}", vv.sf(a["P05"] - PREF[a["perturbation"]][0.5], 4),
                 vv.pf(abs(a["P01"] - PREF[a["perturbation"]][0.1]) <= 0.005
                       and abs(a["P05"] - PREF[a["perturbation"]][0.5]) <= 0.005), f"{a['seconds']:.1f}"])
R.table("twigl_api.tex", "|l|r|r|r|r|c|r|",
        ["case", "$P(0.1)$", "$-P_{\\rm ref}$", "$P(0.5)$", "$-P_{\\rm ref}$", "$\\pm0.005$", "CPU (s)"],
        rows)

rows = []
dl = TW["dt_ladder"]
for pert in ("step", "ramp"):
    for scheme, lab in (("backward-euler", "BE"), ("bdf2", "BDF2")):
        rs = [d for d in dl if d["perturbation"] == pert and d["scheme"] == scheme]
        od = [""] + [vv.f(p, 2) for p in vv.observed_order([d["dt"] for d in rs],
                                                           [d["max_rel_err"] for d in rs])]
        for d, o in zip(rs, od):
            rows.append([f"{pert}, {lab}" if d is rs[0] else "", f"{d['dt'] * 1e3:g}",
                         vv.e(d["max_rel_err"], 2), o, f"{d['P05']:.4f}", f"{d['seconds']:.1f}"])
R.table("twigl_dt.tex", "|l|r|r|r|r|r|",
        ["case", "$\\Delta t$ (ms)", "max $|P/P_{\\rm fine}-1|$", "order", "$P(0.5)$", "CPU (s)"], rows,
        size="\\small")

# ---------------------------------------------------------- Langenbuch tables
fem = LM["femffusion"]
rows = []
for r in LM["static"]:
    rows.append([f"{r['refine']}", f"{r['h']:g}", f"{r['k']:.6f}", vv.f(r["err_pcm"], 1),
                 f"{r['seconds']:.1f}"])
rows.append(["FEMFFUSION FE3", "limit", f"{fem['k']:.6f}", f"$\\pm${fem['uncertainty_pcm']:.1f}", ""])
R.table("lmw_static.tex", "|l|r|r|r|r|", ["refine", "$h$ (cm)", "$k_0$", "$k_0-k_{\\rm FE3}$ (pcm)",
                                         "CPU (s)"], rows)
pk = LM["peak_reference"]
rows = []
for r in LM["transient"]:
    rows.append([f"{r['refine']}", f"{r['h'] if 'h' in r else 20 / r['refine']:g}", f"{r['dt']:g}",
                 f"{r['k0']:.5f}", f"{r['p_peak']:.4f}", f"{r['t_peak']:.2f}", f"{r['p_end']:.4f}",
                 f"{r['steps']}", f"{r['seconds']:.0f}"])
rows.append(["literature", "", "", "", f"$\\approx${pk['p']}", f"$\\approx${pk['t']:g}", "", "", ""])
R.table("lmw_transient.tex", "|r|r|r|r|r|r|r|r|r|",
        ["refine", "$h$ (cm)", "$\\Delta t$ (s)", "$k_0$", "$P_{\\max}$", "$t_{\\max}$ (s)", "$P(60)$",
         "steps", "CPU (s)"], rows)

# ------------------------------------------------------------------- numbers
fine = {m["perturbation"]: m for m in TW["mesh"] if m["c"] == 8}
R.number("twRatios", ", ".join(f"{st[i - 1]['err_pcm'] / st[i]['err_pcm']:.1f}" for i in range(2, len(st))))
R.number("twStaticFine", vv.f(st[-1]["err_pcm"], 1))
R.number("twMaxDev", f"{max(abs(fine[p]['P' + s] - PREF[p][t]) for p in fine for s, t in (('01', .1), ('05', .5))):.4f}")
R.number("lmwFine", vv.f(LM["static"][-1]["err_pcm"], 1))
R.number("lmwPeak", f"{LM['transient'][-1]['p_peak']:.3f}")
R.number("lmwTpeak", f"{LM['transient'][-1]['t_peak']:.1f}")
p1 = next(r for r in LM["transient"] if r["refine"] == 1 and r["dt"] == 0.25)
p2 = next(r for r in LM["transient"] if r["refine"] == 2 and r["dt"] == 0.25)
R.number("lmwPeakOne", f"{p1['p_peak']:.3f}")
R.number("lmwPeakTwo", f"{p2['p_peak']:.3f}")
R.number("lmwCoarseErr", vv.f(LM["static"][0]["err_pcm"], 0))
c1 = {m["perturbation"]: m for m in TW["mesh"] if m["c"] == 1}
R.number("twCoarseDev", f"{max(abs(c1[p]['P' + s] - PREF[p][t]) for p in c1 for s, t in (('01', .1), ('05', .5))):.3f}")
R.number("runDate", TW["provenance"]["date"][:10])
R.number("runCommit", TW["provenance"]["commit"])
R.write_numbers()

# ------------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.4))
for ax, pert in zip(axs, ("step", "ramp")):
    for m in [m for m in TW["mesh"] if m["perturbation"] == pert]:
        ax.plot(m["times"], m["power"], lw=1.1, label=f"{m['c']} cells / 8 cm")
    ax.plot(list(PREF[pert]), list(PREF[pert].values()), "ks", ms=6, mfc="none",
            label="Hageman \\& Yasinsky".replace("\\&", "&"))
    ax.set(xlabel="$t$ (s)", ylabel="$P/P_0$", title=f"TWIGL {pert} (BDF2, $\\Delta t$ = 2 ms)")
    ax.legend(fontsize=7, loc="lower right")
R.save_fig(fig, "twigl_history")

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.3))
ax = axs[0]
ax.semilogy([r["h"] for r in st], [abs(r["err_pcm"]) for r in st], "o-", color=vv.C["blue"],
            label="$|k_0 - 0.91321|$")
ax.semilogy([r["h"] for r in st[:-1]], [abs(r["k"] - st[-1]["k"]) * 1e5 for r in st[:-1]], "s--",
            color=vv.C["red"], mfc="white", label="$|k_0 - k_0(h=0.5)|$")
ax.set(xscale="log", xlabel="$h$ (cm)", ylabel="pcm", title="TWIGL static eigenvalue")
ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
ax.minorticks_off()
ax.legend(fontsize=7)
ax = axs[1]
for pert, mk in (("step", "o"), ("ramp", "s")):
    for scheme, c, lab in (("backward-euler", vv.C["orange"], "BE"), ("bdf2", vv.C["purple"], "BDF2")):
        rs = [d for d in dl if d["perturbation"] == pert and d["scheme"] == scheme]
        ax.loglog([d["dt"] * 1e3 for d in rs], [d["max_rel_err"] for d in rs], mk + "-", color=c,
                  mfc="white" if pert == "ramp" else c, label=f"{pert}, {lab}")
hh = np.array([1.25, 20])
ax.loglog(hh, 2e-3 * hh / 20, "k:", lw=0.8, label="slopes 1, 2")
ax.loglog(hh, 2e-4 * (hh / 20) ** 2, "k:", lw=0.8)
ax.set(xlabel="$\\Delta t$ (ms)", ylabel="max $|P/P_{\\rm fine} - 1|$", title="TWIGL time-step convergence")
ax.set_xticks([1.25, 2.5, 5, 10, 20], ["1.25", "2.5", "5", "10", "20"])
ax.minorticks_off()
ax.legend(fontsize=6.5)
R.save_fig(fig, "twigl_convergence")

fig, ax = plt.subplots(figsize=(6.0, 3.3))
for r in LM["transient"]:
    ax.plot(r["times"], r["power"], lw=1.1, label=f"refine {r['refine']}, $\\Delta t$ = {r['dt']:g} s")
ax.plot([pk["t"]], [pk["p"]], "ks", ms=7, mfc="none", label="literature peak (approx.)")
for t0, lab in ((7.5, "bank 2 starts"), (26.7, "bank 1 out"), (47.5, "bank 2 in")):
    ax.axvline(t0, color="0.6", lw=0.6, ls="--")
    ax.text(t0 + 0.4, 0.2, lab, fontsize=6.5, rotation=90, color="0.4")
ax.set(xlabel="$t$ (s)", ylabel="$P/P_0$", title="Langenbuch / LMW 3D (BDF2)")
ax.legend(fontsize=7)
R.save_fig(fig, "lmw_history")
print("figures and tables written")
