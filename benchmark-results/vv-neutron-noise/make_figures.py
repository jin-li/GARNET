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

# diffusion: GARNET against every FEMFFUSION reference (60 printed; 120-480 refined)
DR = FF["diffusion"]["rows"]
rows = []
for r in DR:
    m = r["refined"].get(str(r["cells"]))
    rows.append([f"{r['cells']}", vv.sf(r["dk_matched_pcm"], 2) if r["dk_matched_pcm"] is not None else "--",
                 vv.e(m[0], 2) if m else "--", vv.e(m[1], 2) if m else "--",
                 vv.e(r["refined"]["480"][0], 2), vv.e(r["refined"]["480"][1], 2),
                 vv.e(r["refined"]["240"][0], 2), vv.e(r["refined"]["60"][0], 2)])
R.table("femffusion_refined.tex", "|r|r|r|r|r|r|r|r|",
        ["\\garnet{} cells", "$\\Delta k$, same mesh (pcm)", "L2 g1, same mesh", "L2 g2, same mesh",
         "L2 g1 vs 480", "L2 g2 vs 480", "L2 g1 vs 240", "L2 g1 vs 60"], rows, size="\\small")
ffk = FF["diffusion"]["ff_k_ladder"]
R.table("femffusion_ffk.tex", "|r|r|r|r|",
        ["FEMFFUSION elements", "$k$ (printed)", "printed peak $|\\delta\\phi_1|$",
         "corrected peak ($\\times 2^r$)"],
        [[e, f"{ffk[e]:.7f}",
          f"{FF['diffusion']['ff_refined_peak_printed'][e]:.4e}" if e != "60" else
          f"{max(abs(complex(a, b)) for a, b in zip(FF['diffusion']['ref'][0]['re'], FF['diffusion']['ref'][0]['im'])):.4e}",
          f"{FF['diffusion']['ff_refined_peak'][e]:.4e}" if e != "60" else "--"] for e in ffk])

# SP3: GARNET against FEMFFUSION's Full-SPN ladder (power-normalized)
FR = FF["sp3"]["rows"]
R.table("femffusion_fsp3.tex", "|r|r|r|r|r|r|r|",
        ["\\garnet{} cells", "FEMFFUSION Full-SPN $k$", "$\\Delta k$, same mesh (pcm)",
         "L2 g1, same mesh", "L2 g2, same mesh", "L2 g1 vs 480", "L2 g2 vs 480"],
        [[f"{r['cells']}",
          f"{FF['sp3']['ff_k_ladder_fsp3'][str(r['cells'])]:.7f}" if str(r['cells']) in r["refined_fsp3"] else "--",
          vv.sf(r["dk_matched_fsp3_pcm"], 2) if r["dk_matched_fsp3_pcm"] is not None else "--",
          vv.e(r["refined_fsp3"][str(r["cells"])][0], 2) if str(r["cells"]) in r["refined_fsp3"] else "--",
          vv.e(r["refined_fsp3"][str(r["cells"])][1], 2) if str(r["cells"]) in r["refined_fsp3"] else "--",
          vv.e(r["refined_fsp3"]["480"][0], 2), vv.e(r["refined_fsp3"]["480"][1], 2)] for r in FR],
        size="\\small")

SR = [r for r in FF["sp3"]["rows"] if "spn" in r]
R.table("femffusion_spn.tex", "|r|r|r|r|r|r|r|",
        ["elements = \\garnet{} cells", "FEMFFUSION SPN $k$", "$\\Delta k$ (pcm)", "L2 g1", "L2 g2",
         "FEMFFUSION/\\garnet{} $|\\delta\\phi_1|$, left / right cell", "SPN static asym."],
        [[r["cells"], f"{r['spn']['k']:.8f}", vv.sf(r["spn"]["dk_pcm"], 2), vv.e(r["spn"]["rel_l2"][0], 2),
          vv.e(r["spn"]["rel_l2"][1], 2),
          f"{r['spn']['edge_ratio'][0][0]:.3f} / {r['spn']['edge_ratio'][0][1]:.3f}",
          f"{100 * r['spn']['static_asym']:.2f}\\%"] for r in SR], size="\\small")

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
mm = np.array([DR[i]["refined"][str(DR[i]["cells"])] for i in range(4)])   # 60..480, mesh-matched
fx = np.array([DR[i]["refined"]["480"] for i in range(4)])
checks.append(("FEMFFUSION diffusion, same mesh 60$\\to$480: min L2 ratio per halving",
               f"{(mm[:-1] / mm[1:]).min():.2f}", "$\\ge 3$", (mm[:-1] / mm[1:]).min() >= 3))
checks.append(("FEMFFUSION diffusion, same mesh, 480: L2 g1 / g2",
               f"{vv.e(mm[-1][0], 2)} / {vv.e(mm[-1][1], 2)}", "$10^{-4}$ / $1.3\\cdot10^{-4}$",
               mm[-1][0] < 1e-4 and mm[-1][1] < 1.3e-4))
fr = fx[:-1] / fx[1:]
checks.append(("FEMFFUSION diffusion vs 480 elements: L2 ratios 60$\\to$120$\\to$240 / 240$\\to$480",
               f"{fr[:2].min():.2f} / {fr[2].min():.2f}", "$\\ge 3$ / $\\ge 2$",
               fr[:2].min() >= 3 and fr[2].min() >= 2))
dkm = [DR[i]["dk_matched_pcm"] for i in range(4)]
checks.append(("FEMFFUSION diffusion, same mesh: $|\\Delta k|$ at 60 / 480",
               f"{abs(dkm[0]):.2f} / {abs(dkm[-1]):.3f} pcm", "1 / 0.1 pcm",
               abs(dkm[0]) < 1 and abs(dkm[-1]) < 0.1))
sm = np.array([FR[i]["refined_fsp3"][str(FR[i]["cells"])] for i in range(4)])  # SP3 mesh-matched
sf = np.array([FR[i]["refined_fsp3"]["480"] for i in range(4)])
smr, sfr = sm[:2] / sm[1:3], sf[:2] / sf[1:3]
checks.append(("FEMFFUSION Full-SP$_3$, same mesh 60$\\to$120$\\to$240: min L2 ratio per halving",
               f"{smr.min():.2f}", "$\\ge 3$", smr.min() >= 3))
checks.append(("FEMFFUSION Full-SP$_3$, same mesh, 480: L2 g1 / g2",
               f"{vv.e(sm[-1][0], 2)} / {vv.e(sm[-1][1], 2)}", "$1.5\\cdot10^{-4}$ / $1.8\\cdot10^{-4}$",
               sm[-1][0] < 1.5e-4 and sm[-1][1] < 1.8e-4))
checks.append(("FEMFFUSION Full-SP$_3$ vs 480 elements: L2 ratios 60$\\to$120$\\to$240",
               f"{sfr.min():.2f}", "$\\ge 3$", sfr.min() >= 3))
dks = [FR[i]["dk_matched_fsp3_pcm"] for i in range(4)]
checks.append(("FEMFFUSION Full-SP$_3$, same mesh: $|\\Delta k|$ at 60 / 480",
               f"{abs(dks[0]):.2f} / {abs(dks[-1]):.3f} pcm", "1.5 / 0.1 pcm",
               abs(dks[0]) < 1.5 and abs(dks[-1]) < 0.1))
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
R.number("ffDiffPlateau", vv.e(FF["diffusion"]["rows"][3]["groups"][0]["rel_l2"], 1))
R.number("ffSpPlateau", vv.e(FF["sp3"]["rows"][3]["groups"][0]["rel_l2"], 1))
R.number("jointA", vv.e(mm[0][0], 1))
R.number("jointB", vv.e(mm[1][0], 1))
R.number("jointC", vv.e(mm[2][0], 1))
R.number("jointD", vv.e(mm[3][0], 1))
R.number("jointRatioMin", f"{(mm[:-1, 0] / mm[1:, 0]).min():.1f}")
R.number("jointRatioMax", f"{(mm[:-1, 0] / mm[1:, 0]).max():.1f}")
R.number("fixedNineSixty", vv.e(DR[4]["refined"]["480"][0], 1))
R.number("dkMatchedA", vv.sf(dkm[0], 2))
R.number("dkMatchedD", vv.sf(dkm[3], 2))
R.number("fspA", vv.e(sm[0][0], 1))
R.number("fspB", vv.e(sm[1][0], 1))
R.number("fspC", vv.e(sm[2][0], 1))
R.number("fspD", vv.e(sm[3][0], 1))
R.number("fspRatioMin", f"{smr[:, 0].min():.1f}")
R.number("fspRatioMax", f"{smr[:, 0].max():.1f}")
R.number("fspNineSixty", vv.e(FR[4]["refined_fsp3"]["480"][0], 1))
_fit = FR[4]["fsp3_factor_960_vs_480"]
R.number("fspPhase", vv.e(max(abs(f["im"]) for f in _fit), 1))
R.number("fspAmp", vv.e(max(abs(f["re"] - 1) for f in _fit), 1))
R.number("fspResidual", vv.e(max(f["residual"] for f in _fit), 1))
R.number("fspDkA", vv.sf(dks[0], 2))
R.number("fspDkD", vv.sf(dks[3], 2))
R.number("spnLtwo", vv.e(SR[-1]["spn"]["rel_l2"][0], 1))
R.number("spnEdge", f"{SR[-1]['spn']['edge_ratio'][0][0]:.2f}")
R.number("spnDk", vv.sf(SR[-1]["spn"]["dk_pcm"], 2))
R.number("spnAsymZero", f"{100 * SR[0]['spn']['static_asym']:.1f}")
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

fig, axs = plt.subplots(1, 2, figsize=(10.0, 4.4))
ax = axs[0]
h = np.array([300 / r["cells"] for r in DR])
styles = [("480", "o-", vv.C["blue"], "vs FEMFFUSION 480 elements"),
          ("240", "^-", vv.C["green"], "vs FEMFFUSION 240 elements"),
          ("60", "s--", "0.45", "vs FEMFFUSION 60 elements (former reference)")]
for key, st, col, lab in styles:
    ax.loglog(h, [r["refined"][key][0] for r in DR], st, color=col, ms=4, lw=1, label=lab)
mh = [300 / r["cells"] for r in DR if str(r["cells"]) in r["refined"]]
mv = [r["refined"][str(r["cells"])][0] for r in DR if str(r["cells"]) in r["refined"]]
ax.loglog(mh, mv, "D-", color=vv.C["red"], ms=4, lw=1.4, label="vs FEMFFUSION on the same mesh")
hh = np.array([5.0, 0.625])
ax.loglog(hh, mv[0] * 0.5 * (hh / 5.0) ** 2, "k:", lw=0.8, label="slope 2")
ax.set_xticks([5, 2.5, 1.25, 0.625, 0.3125], ["5", "2.5", "1.25", "0.625", "0.3125"])
ax.minorticks_off()
ax.invert_xaxis()
ax.set(xlabel="GARNET cell size (cm)", ylabel="rel. L2 difference, $\\delta\\phi_1$",
       title="Diffusion: GARNET vs FEMFFUSION refined references")
ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
ax = axs[1]
SPr = FF["sp3"]["rows"]
ax.loglog([300 / r["cells"] for r in SPr], [r["refined_fsp3"]["480"][0] for r in SPr], "o-",
          color=vv.C["blue"], ms=4, lw=1, label="vs FEMFFUSION Full-SP$_3$ 480 elements")
ax.loglog([300 / r["cells"] for r in SPr[:4]], [r["refined_fsp3"][str(r["cells"])][0] for r in SPr[:4]],
          "D-", color=vv.C["red"], ms=4, lw=1.4, label="vs FEMFFUSION Full-SP$_3$, same mesh")
ax.loglog(hh, SPr[0]["refined_fsp3"]["60"][0] * 0.5 * (hh / 5.0) ** 2, "k:", lw=0.8, label="slope 2")
ax.loglog([300 / r["cells"] for r in SPr], [r["groups"][0]["rel_l2"] for r in SPr], "s--", color="0.45",
          ms=4, lw=1, label="vs FEMFFUSION Full-SP$_3$, 60 elements")
ax.loglog([300 / r["cells"] for r in SR], [r["spn"]["rel_l2"][0] for r in SR], "D-", color=vv.C["orange"],
          ms=4, lw=1, label="vs FEMFFUSION SPN ($N=3$), same mesh")
ax.set_xticks([5, 2.5, 1.25, 0.625, 0.3125], ["5", "2.5", "1.25", "0.625", "0.3125"])
ax.minorticks_off()
ax.invert_xaxis()
ax.set(xlabel="GARNET cell size (cm)", ylabel="rel. L2 difference, $\\delta\\phi_1$",
       title="SP$_3$ (coupled Marshak) vs FEMFFUSION Full-SP$_3$ / SPN")
ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
fig.tight_layout()
R.save_fig(fig, "femffusion_convergence")

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.2))
axs[0].loglog(mh, [abs(r["dk_matched_pcm"]) for r in DR if r["dk_matched_pcm"] is not None], "D-",
              color=vv.C["red"], ms=4, label="diffusion vs FEMFFUSION, same mesh")
FLOOR = 6e-3                         # |dk| below this is drawn as a down-triangle on the floor
sh = np.array([300 / r["cells"] for r in SR])
sd = np.array([abs(r["spn"]["dk_pcm"]) for r in SR])
axs[0].loglog(sh, np.maximum(sd, FLOOR), "-", color=vv.C["orange"], lw=1)
axs[0].loglog(sh[sd >= FLOOR], sd[sd >= FLOOR], "o", color=vv.C["orange"], ms=4,
              label="SP$_3$ vs FEMFFUSION SPN, same mesh")
axs[0].loglog(sh[sd < FLOOR], np.full((sd < FLOOR).sum(), FLOOR), "v", color=vv.C["orange"], ms=5,
              label=f"SP$_3$: $|\\Delta k| < {FLOOR}$ pcm")
fsh = [300 / r["cells"] for r in FR[:4]]
axs[0].loglog(fsh, [abs(r["dk_matched_fsp3_pcm"]) for r in FR[:4]], "s-", color=vv.C["blue"], ms=4,
              label="SP$_3$ vs FEMFFUSION Full-SP$_3$, same mesh")
axs[0].axhline(0.05, color="k", ls=":", lw=0.8)
axs[0].text(4.8, 0.055, "FEMFFUSION print resolution", fontsize=6.5, va="bottom")
axs[0].set_xticks([5, 2.5, 1.25, 0.625], ["5", "2.5", "1.25", "0.625"])
axs[0].minorticks_off()
axs[0].invert_xaxis()
axs[0].set(xlabel="cell size (cm)", ylabel="$|k_{\\rm GARNET} - k_{\\rm FEMFFUSION}|$ (pcm)",
           title="Eigenvalue, both codes refined", ylim=(5e-3, 5))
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
