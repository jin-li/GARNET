"""Figures, tables and number macros of the thermal-coupling report, from data/.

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
FB = R.load_json("feedback.json")
ST = R.load_json("steady.json")
SL = R.load_json("slab.json")
TR = R.load_json("transients.json")
EX = R.load_json("exact.json")["identities"]
PROV = FB["provenance"]

# ----------------------------------------------------------------- tables
rows = [[i["name"], vv.e(i["diff"], 1) if i["diff"] > 0 else "0",
         ("rel. " if i["kind"] == "rel" else "") + (vv.e(i["tol"], 0) if i["tol"] > 0 else "exact"),
         vv.pf(i["diff"] <= i["tol"])] for i in EX]
R.table("exact.tex", "|l|r|r|c|", ["identity", "measured", "limit", ""], rows, size="\\small")

rows = []
for r in ST["runs"]:
    rows.append([r["method"], "warm" if r["warm_start"] else "cold", f"{r['iterations']}",
                 f"{r['k']:.9f}", f"{r['peak_T']:.3f}", f"{r['mean_fuel_T']:.3f}",
                 f"{r['sink_W'] / r['source_W'] * 100:.2f}", vv.e(r["balance_residual"], 1),
                 f"{r['seconds']:.1f}"])
R.table("steady.tex", "|l|l|r|r|r|r|r|r|r|",
        ["iteration", "start", "iter.", "$k$", "peak $T$ (K)", "mean fuel $T$ (K)", "sink / $P$ (\\%)",
         "balance res.", "CPU (s)"], rows, size="\\small")

L = ST["limits"]
zp = L["zero_power"]
rows = [["isothermal $k$ (every material at its $T_{\\rm ref}$)", f"{L['k_isothermal_reference']:.9f}"],
        ["cold $k$ (core at ambient, %.0f K)" % zp["T_ambient"], f"{L['k_cold']:.9f}"],
        ["coupled $k$ at rated power", f"{ST['runs'][0]['k']:.9f}"],
        ["temperature defect (pcm)", vv.f(L["temperature_defect_pcm"], 1)],
        ["zero feedback: coupled $k$ / iterations", f"{L['zero_feedback']['k']:.9f} / {L['zero_feedback']['iterations']}"],
        ["zero power: fuel $T$ range (K)", f"{zp['T_min_fuel']:.2f} -- {zp['T_max_fuel']:.2f}"],
        ["zero power: bounds ambient / sink (K)", f"{zp['T_ambient']:.0f} / {zp['T_sink']:.0f}"],
        ["zero power: heat-pipe power (W, $<0$: pipes heat the vessel)", vv.f(zp["sink_W"], 1)],
        ["zero power: iterations", f"{zp['iterations']}"]]
R.table("limits.tex", "|l|r|", ["HP-MR 2D, refine 3, drums at 180$^\\circ$", "value"], rows)

rows = [[r["method"], f"{r['iterations']}", f"{r['k']:.10f}", vv.e(r["residual_history"][-1], 1),
         vv.e(r["reapplied_residual"], 1), vv.e(r["tol"], 0), vv.pf(r["reapplied_residual"] < r["tol"]),
         f"{r['seconds']:.2f}"] for r in SL["runs"]]
R.table("slab.tex", "|l|r|r|r|r|r|c|r|", ["iteration", "iter.", "$k$", "last res.",
                                         "$\\max|G(T)-T|/{\\rm span}$", "tol", "", "CPU (s)"], rows)

lin = FB["linearity"]
a0 = next(x for x in lin if x["c_d"] == 1e-3)["pcm_per_K"]
rows = [[vv.e(x["c_d"], 1), vv.f(x["pcm_per_K"], 4), f"{x['pcm_per_K'] / a0:.4f}",
         f"{x['c_d'] / 1e-3:.4f}"] for x in lin]
R.table("linearity.tex", "|r|r|r|r|", ["$c_D$", "$\\alpha$ (pcm/K)", "$\\alpha/\\alpha_{10^{-3}}$",
                                      "$c_D/10^{-3}$"], rows)
rows = [[vv.f(c["target"], 2), vv.f(c["measured"], 4), vv.e(abs(c["measured"] / c["target"] - 1), 1),
         vv.e(c["c_d"], 3), f"{c['c_d_reflector']:g}", f"{c['seconds']:.1f}"] for c in FB["calibration"]]
R.table("calibration.tex", "|r|r|r|r|r|r|", ["target (pcm/K)", "measured", "rel. error", "fuel $c_D$",
                                            "refl. $c_D$", "CPU (s)"], rows)
ad = FB["additivity"]
rows = [["Doppler alone", vv.f(ad["doppler"], 3)], ["expansion alone", vv.f(ad["expansion"], 3)],
        ["sum", vv.f(ad["doppler"] + ad["expansion"], 3)], ["both together", vv.f(ad["both"], 3)],
        ["cross term: both $-$ sum (pcm/K)", vv.e(ad["both"] - ad["doppler"] - ad["expansion"], 2)]]
R.table("additivity.tex", "|l|r|", ["mechanism ($c_D=10^{-3}$, $\\beta=10^{-4}$/K)", "$\\alpha$ (pcm/K)"], rows)

h = TR["hold"]
nf = TR["no_feedback"]
rows = [["steady-state hold, 2 s, $\\Delta t=0.05$", f"max $|P-1|$ = {vv.e(h['max_power_dev'], 1) if h['max_power_dev'] else '0'}; "
         f"peak-$T$ spread {vv.e(h['peak_T_ptp'], 1) if h['peak_T_ptp'] else '0'} K", f"{h['seconds']:.1f}"],
        ["zero feedback vs plain transient, 0.5 s ramp", f"max rel. $\\Delta P$ = {vv.e(nf['max_rel_diff'], 1) if nf['max_rel_diff'] else '0'}",
         f"{nf['seconds']:.1f}"]]
for key, lab in (("light_feedback", "withdrawal, light thermal mass, feedback"),
                 ("light_no_feedback", "withdrawal, light thermal mass, no feedback"),
                 ("real_mass", "withdrawal, real thermal mass, feedback")):
    d = TR[key]
    rows.append([lab, f"$P(3\\,{{\\rm s}})$ = {d['power'][-1]:.4f}; $\\Delta\\bar T$ = {d['mean_T'][-1] - d['mean_T'][0]:.3f} K",
                 f"{d['seconds']:.1f}"])
R.table("transients.tex", "|l|l|r|", ["coupled transient (HP-MR 2D)", "result", "CPU (s)"], rows, size="\\small")
sub = TR["substep"]
pref = sub[0]["P_end"]
rows = [[f"{s['dt_thermal']:g}", f"{s['P_end']:.6f}", vv.e(abs(s["P_end"] / pref - 1), 1) if s is not sub[0] else "--",
         f"{s['meanT_end']:.4f}", f"{s['seconds']:.1f}"] for s in sub]
R.table("substep.tex", "|r|r|r|r|r|", ["$\\Delta t_{\\rm th}$ (s)", "$P(2\\,{\\rm s})$", "rel. to 0.05 s",
                                      "mean $T$ (K)", "CPU (s)"], rows)

# ---------------------------------------------------------------- numbers
R.number("nIdent", len(EX))
R.number("nIdentPass", sum(i["diff"] <= i["tol"] for i in EX))
R.number("kSpread", vv.e(max(r["k"] for r in ST["runs"]) - min(r["k"] for r in ST["runs"]), 1))
R.number("itPicard", ST["runs"][0]["iterations"])
R.number("itAnderson", next(r for r in ST["runs"] if r["method"].startswith("Anderson"))["iterations"])
R.number("itRelaxed", next(r for r in ST["runs"] if "0.5" in r["method"])["iterations"])
R.number("tDefect", vv.f(L["temperature_defect_pcm"], 0))
R.number("linDev", vv.e(max(abs(x["pcm_per_K"] / a0 / (x["c_d"] / 1e-3) - 1) for x in lin), 1))
R.number("calDev", vv.e(max(abs(c["measured"] / c["target"] - 1) for c in FB["calibration"]), 1))
R.number("crossTerm", vv.e(ad["both"] - ad["doppler"] - ad["expansion"], 1))
R.number("PlightFb", f"{TR['light_feedback']['power'][-1]:.3f}")
R.number("PlightNo", f"{TR['light_no_feedback']['power'][-1]:.3f}")
R.number("dTreal", f"{TR['real_mass']['mean_T'][-1] - TR['real_mass']['mean_T'][0]:.2f}")
R.number("subDev", vv.e(max(abs(s["P_end"] / pref - 1) for s in sub), 1))
R.number("runDate", PROV["date"][:10])
R.number("runCommit", PROV["commit"])
R.write_numbers()

# ---------------------------------------------------------------- figures
fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.3))
for r in ST["runs"]:
    if r["warm_start"]:
        continue
    axs[0].semilogy(range(1, len(r["residual_history"]) + 1), r["residual_history"], "o-", ms=3,
                    label=r["method"])
axs[0].set(xlabel="coupling iteration", ylabel="$\\max|G(T) - T|$ (K)", title="HP-MR 2D (cold start)")
axs[0].legend(fontsize=7)
for r in SL["runs"]:
    axs[1].semilogy(range(1, len(r["residual_history"]) + 1), r["residual_history"], "-", lw=1.2,
                    label=r["method"])
axs[1].axhline(1e-6, color="k", ls=":", lw=0.8)
axs[1].set(xlabel="coupling iteration", ylabel="$\\max|G(T)-T|$ / span", title="1D slab")
axs[1].legend(fontsize=7)
R.save_fig(fig, "residuals")

fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.1))
c = np.array([x["c_d"] for x in lin])
a = np.array([x["pcm_per_K"] for x in lin])
axs[0].loglog(c, -a, "o", color=vv.C["red"], label="measured")
axs[0].loglog(c, -a0 * c / 1e-3, "k-", lw=0.8, label="linear through $c_D=10^{-3}$")
axs[0].set_xticks(c, [f"{v:.2g}" for v in c], rotation=45, fontsize=6.5)
axs[0].minorticks_off()
axs[0].set(xlabel="Doppler amplitude $c_D$", ylabel="$-\\alpha$ (pcm/K)", title="Linearity in the amplitude")
axs[0].legend(fontsize=7)
d = FB["probe_dT"]
axs[1].plot([x["dT"] for x in d], [x["pcm_per_K"] for x in d], "o-", color=vv.C["blue"])
axs[1].set(xlabel="central-difference probe $\\Delta T$ (K)", ylabel="$\\alpha$ (pcm/K)",
           title="Probe-size dependence ($c_D = 10^{-3}$)")
pe = SL["power_edit"]
x = np.array(pe["x"])
axs[2].plot(x, pe["static"], "-", color="0.5", label="no expansion in the edit")
axs[2].plot(x, pe["expected"], "k-", lw=1, label="independent edit with $f(T)$")
axs[2].plot(x, pe["q"], "o", ms=3, color=vv.C["red"], label="neutronics_step")
axs[2].set(xlabel="$x$ (cm)", ylabel="$q'''$ (W/cm$^3$)", title="Power edit follows expansion")
axs[2].legend(fontsize=6.5)
R.save_fig(fig, "feedback")

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.3))
for key, lab, col in (("light_feedback", "light mass, feedback", vv.C["red"]),
                      ("light_no_feedback", "light mass, no feedback", vv.C["blue"]),
                      ("real_mass", "real mass, feedback", vv.C["green"])):
    dd = TR[key]
    axs[0].plot(dd["times"], dd["power"], "-", color=col, label=lab)
    axs[1].plot(dd["times"], np.array(dd["mean_T"]) - dd["mean_T"][0], "-", color=col, label=lab)
axs[0].plot(TR["hold"]["times"], TR["hold"]["power"], "k:", label="steady hold (no ramp)")
axs[0].axvspan(0.1, 0.5, color="0.85", lw=0)
axs[0].set(xlabel="$t$ (s)", ylabel="$P/P_0$", title="Drum withdrawal 150$\\to$156$^\\circ$ (grey: ramp)")
axs[0].legend(fontsize=7)
axs[1].set(xlabel="$t$ (s)", ylabel="$\\bar T - \\bar T_0$ (K)", title="Mean temperature rise")
axs[1].legend(fontsize=7)
R.save_fig(fig, "transients")
print("figures and tables written")
