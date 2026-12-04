"""Figures, tables and number macros of the neutron-noise report, from data/.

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
TF = R.load_json("transfer.json")
FF = {c["angular"]: c for c in R.load_json("femffusion.json")["cases"]}
LOC = R.load_json("localization.json")
PROV = TF["provenance"]
ANG = {"diffusion": "diffusion", "sp3": "SP$_3$", "sp5": "SP$_5$"}

# ----------------------------------------------------------------- tables
rows = []
for s in TF["sweeps"]:
    pts = s["points"]
    rows.append([s["geometry"], ANG[s["angular"]], s["families"], f"{s['Lambda']:.4e}",
                 vv.f(s["d_rho"] * 1e5, 2), f"{len(pts)}",
                 vv.e(max(p["rel_err"] for p in pts), 1), vv.e(max(p["flatness"] for p in pts), 1),
                 f"{min(p['sweeps'] for p in pts)}--{max(p['sweeps'] for p in pts)}",
                 f"{s['solve_s']:.2f}",
                 vv.pf(all(p["converged"] for p in pts) and max(p["rel_err"] for p in pts) < 1e-6)])
R.table("transfer.tex", "|l|l|l|r|r|r|r|r|r|r|c|",
        ["mesh", "angular", "delayed data", "$\\Lambda$ (s)", "$\\delta\\rho$ (pcm)", "freq.",
         "max $|A/A_{\\rm PK}-1|$", "max flatness", "sweeps", "CPU (s)", "$<10^{-6}$"], rows,
        size="\\small")

rows = []
for ang in ("diffusion", "sp3"):
    c = FF[ang]
    for r in c["rows"]:
        g1, g2 = r["groups"]
        rows.append([ANG[ang] if r is c["rows"][0] else "", f"{r['cells']}", f"{r['k']:.6f}",
                     vv.sf(r["dk_pcm"], 2), vv.e(g1["rel_l2"], 2), vv.e(g2["rel_l2"], 2),
                     vv.sf((g1["peak_amp_ratio"] - 1) * 100, 2), vv.sf(g1["peak_phase_deg"], 3),
                     vv.sf((g2["peak_amp_ratio"] - 1) * 100, 2), vv.sf(g2["peak_phase_deg"], 3),
                     f"{r['sweeps']}", f"{r['seconds']:.1f}"])
R.table("femffusion.tex", "|l|r|r|r|r|r|r|r|r|r|r|r|",
        ["angular", "cells", "$k$", "$\\Delta k$ (pcm)", "L2 g1", "L2 g2", "peak g1 (\\%)",
         "phase g1 ($^\\circ$)", "peak g2 (\\%)", "phase g2 ($^\\circ$)", "sweeps", "CPU (s)"], rows,
        size="\\small")

rows = [[f"{p['f']:g}", f"{p['cos']:.4f}", f"{p['sweeps']}", vv.pf(p["converged"]),
         f"{p['seconds']:.2f}"] for p in LOC["points"]]
R.table("localization.tex", "|r|r|r|c|r|", ["$f$ (Hz)", "cos($|\\delta\\phi_2|$, $\\phi_{0,2}$)",
                                            "sweeps", "converged", "CPU (s)"], rows)

# checks summary
c60 = {a: FF[a]["rows"][0] for a in FF}
checks = [
    ("PK transfer function, every mesh/angular/delayed set, 29 frequencies",
     vv.e(max(p["rel_err"] for s in TF["sweeps"] for p in s["points"]), 1), "$10^{-6}$",
     max(p["rel_err"] for s in TF["sweeps"] for p in s["points"]) < 1e-6),
    ("response spatially flat (max $|\\delta\\phi/\\phi_0 - A|/|A|$)",
     vv.e(max(p["flatness"] for s in TF["sweeps"] for p in s["points"]), 1), "$10^{-9}$",
     max(p["flatness"] for s in TF["sweeps"] for p in s["points"]) < 1e-9),
    ("prompt asymptote slope, 1--10 kHz", vv.f(TF["prompt_slope"], 6), "$-1\\pm10^{-3}$",
     abs(TF["prompt_slope"] + 1) < 1e-3),
    ("triangular = Cartesian (flat slab, 1 Hz)", vv.e(TF["tri_vs_cart"], 1), "$10^{-9}$",
     TF["tri_vs_cart"] < 1e-9),
]
for a in ("diffusion", "sp3"):
    r = c60[a]
    checks.append((f"FEMFFUSION {ANG[a]}, 60 cells: $|\\Delta k|$", f"{abs(r['dk_pcm']):.2f} pcm", "5 pcm",
                   abs(r["dk_pcm"]) < 5))
    checks.append((f"FEMFFUSION {ANG[a]}, 60 cells: max L2", vv.e(max(g['rel_l2'] for g in r['groups']), 2),
                   "$10^{-2}$", max(g["rel_l2"] for g in r["groups"]) < 1e-2))
    checks.append((f"FEMFFUSION {ANG[a]}, 60 cells: peak amp. / phase",
                   f"{max(abs(g['peak_amp_ratio'] - 1) for g in r['groups']) * 100:.2f}\\% / "
                   f"{max(abs(g['peak_phase_deg']) for g in r['groups']):.3f}$^\\circ$",
                   "3\\% / 0.1$^\\circ$",
                   max(abs(g["peak_amp_ratio"] - 1) for g in r["groups"]) < 0.03
                   and max(abs(g["peak_phase_deg"]) for g in r["groups"]) < 0.1))
cos = {p["f"]: p["cos"] for p in LOC["points"]}
checks.append(("TWIGL: shape $\\approx$ fundamental at 0.01 Hz", f"{cos[0.01]:.4f}", "$>0.99$", cos[0.01] > 0.99))
checks.append(("TWIGL: localizes at 100 Hz (drop in cos)", f"{cos[0.01] - cos[100.0]:.4f}", "$>0.02$",
               cos[0.01] - cos[100.0] > 0.02))
R.table("checks.tex", "|l|r|r|c|", ["check (test assertion)", "measured", "limit", ""],
        [[a, b, c, vv.pf(d)] for a, b, c, d in checks])

# ---------------------------------------------------------------- numbers
R.number("pkWorst", vv.e(max(p["rel_err"] for s in TF["sweeps"] for p in s["points"]), 1))
R.number("nChecks", len(checks))
R.number("nPass", sum(c[3] for c in checks))
R.number("ffDiffLtwo", vv.e(c60["diffusion"]["groups"][0]["rel_l2"], 1))
R.number("ffSpLtwo", vv.e(c60["sp3"]["groups"][0]["rel_l2"], 1))
R.number("ffDiffPlateau", vv.e(FF["diffusion"]["rows"][-1]["groups"][0]["rel_l2"], 1))
R.number("ffSpPlateau", vv.e(FF["sp3"]["rows"][-1]["groups"][0]["rel_l2"], 1))
R.number("cosHigh", f"{cos[1000.0]:.2f}")
R.number("promptSlope", vv.f(TF["prompt_slope"], 5))
R.number("runDate", PROV["date"][:10])
R.number("runCommit", PROV["commit"])
R.write_numbers()

# ---------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3))
for fam, ls, c in (("1-family", "-", vv.C["blue"]), ("6-family U-235", "--", vv.C["red"])):
    s = next(s for s in TF["sweeps"] if s["families"] == fam and s["angular"] == "diffusion"
             and s["geometry"] == "Cartesian")
    f = np.array([p["f"] for p in s["points"]])
    amp = np.array([complex(p["amp_re"], p["amp_im"]) for p in s["points"]]) / s["d_rho"]
    pred = np.array([complex(p["pred_re"], p["pred_im"]) for p in s["points"]]) / s["d_rho"]
    axs[0].loglog(f, np.abs(pred), ls, color="k", lw=0.8)
    axs[0].loglog(f, np.abs(amp), "o", ms=3, color=c, label=f"GARNET, {fam}")
    axs[1].semilogx(f, np.degrees(np.angle(pred)), ls, color="k", lw=0.8)
    axs[1].semilogx(f, np.degrees(np.angle(amp)), "o", ms=3, color=c, label=f"GARNET, {fam}")
axs[0].plot([], [], "k-", lw=0.8, label="point kinetics $G(\\omega)$")
axs[0].set(xlabel="frequency (Hz)", ylabel="$|\\delta\\phi/\\phi_0| / |\\delta\\rho|$",
           title="Zero-power transfer function: gain")
axs[0].legend(fontsize=6.5)
axs[1].set(xlabel="frequency (Hz)", ylabel="phase (deg)", title="Phase")
axs[1].legend(fontsize=6.5)
for i, s in enumerate(TF["sweeps"]):
    f = [p["f"] for p in s["points"]]
    axs[2].loglog(f, [max(p["rel_err"], 1e-16) for p in s["points"]], "o-", ms=2.5, lw=0.7,
                  label=f"{s['geometry'][:4]}., {ANG[s['angular']]}, {s['families'][:1]}-fam.")
axs[2].axhline(1e-6, color="k", ls=":", lw=0.8)
axs[2].set(xlabel="frequency (Hz)", ylabel="$|A/A_{\\rm PK} - 1|$", title="Deviation from point kinetics",
           ylim=(1e-16, 1e-4))
axs[2].legend(fontsize=5.5, ncol=2, loc="upper left")
R.save_fig(fig, "transfer_function")

fig, axs = plt.subplots(2, 2, figsize=(9.0, 5.6), sharex=True)
for j, ang in enumerate(("diffusion", "sp3")):
    c = FF[ang]
    x = np.array(c["x"])
    r60 = c["rows"][0]
    for g, col in ((0, vv.C["blue"]), (1, vv.C["red"])):
        ref = np.array(c["ref"][g]["re"]) + 1j * np.array(c["ref"][g]["im"])
        d = np.array(r60["groups"][g]["garnet_re"]) + 1j * np.array(r60["groups"][g]["garnet_im"])
        axs[0, j].plot(x, np.abs(ref), "-", color=col, lw=1, label=f"FEMFFUSION g{g + 1}")
        axs[0, j].plot(x, np.abs(d), "o", ms=2.5, color=col, mfc="white", label=f"GARNET g{g + 1}")
        axs[1, j].plot(x, np.degrees(np.angle(ref)), "-", color=col, lw=1)
        axs[1, j].plot(x, np.degrees(np.angle(d)), "o", ms=2.5, color=col, mfc="white")
    axs[0, j].axvspan(115, 120, color="0.8", alpha=0.6, lw=0)
    axs[0, j].set(ylabel="$|\\delta\\phi|$ (a.u.)", title=f"1D slab, 1 Hz, {ANG[ang]}, 60 cells")
    axs[1, j].set(xlabel="$x$ (cm)", ylabel="phase (deg)")
    axs[0, j].legend(fontsize=6.5)
R.save_fig(fig, "femffusion_profiles")

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.2))
for ang, c in (("diffusion", vv.C["blue"]), ("sp3", vv.C["red"])):
    rs = FF[ang]["rows"]
    h = [300 / r["cells"] for r in rs]
    axs[0].loglog(h, [r["groups"][0]["rel_l2"] for r in rs], "o-", color=c, label=f"{ANG[ang]}, g1")
    axs[0].loglog(h, [r["groups"][1]["rel_l2"] for r in rs], "s--", color=c, mfc="white",
                  label=f"{ANG[ang]}, g2")
axs[0].set_xticks([5, 2.5, 1.25, 0.625], ["5", "2.5", "1.25", "0.625"])
axs[0].minorticks_off()
axs[0].set(xlabel="GARNET cell size (cm)", ylabel="rel. L2 difference to FEMFFUSION",
           title="Against the fixed 60-element FEMFFUSION output")
axs[0].legend(fontsize=7)
fs = [p["f"] for p in LOC["points"]]
axs[1].semilogx(fs, [p["cos"] for p in LOC["points"]], "o-", color=vv.C["green"])
axs[1].set(xlabel="frequency (Hz)", ylabel="cos similarity to $\\phi_{0,2}$",
           title="TWIGL: global-to-local transition (thermal noise)")
R.save_fig(fig, "convergence_localization")

fig, axs = plt.subplots(1, 3, figsize=(9.0, 3.0))
for ax, (arr, t) in zip(axs, ((LOC["phi0"], "static $\\phi_{0,2}$"),
                              (LOC["maps"]["0.01"], "$|\\delta\\phi_2|$, 0.01 Hz"),
                              (LOC["maps"]["1000.0"], "$|\\delta\\phi_2|$, 1 kHz"))):
    im = ax.imshow(np.array(arr).T, origin="lower", cmap="viridis", vmin=0, vmax=1)
    ax.plot(*LOC["source_cell"], "r+", ms=8)
    ax.set(title=t, xticks=[], yticks=[])
    ax.grid(False)
fig.colorbar(im, ax=axs, shrink=0.8, label="normalized")
R.save_fig(fig, "localization_maps")
print("figures and tables written")
