"""Figures, tables and number macros of the SPH report, from data/.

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
J = {n: R.load_json(f"{n}.json") for n in ("formulation", "hpmr", "sphdf", "table", "snhom")
     if (R.data / f"{n}.json").exists()}


def pcm(x, nd=2):
    if x == 0:
        return "0"
    return vv.e(x, 1) if abs(x) < 10 ** -nd else vv.f(x, nd)


# ------------------------------------------------------------ formulation
F = J["formulation"]["cases"]
rows = []
for key in ("assembly", "nodemesh", "vacuum_normalized", "vacuum_fixedk", "vacuum_fixedk_jfnk", "floor",
            "slab_normalized", "slab_fixedk"):
    c = F[key]
    rows.append([c["title"], pcm(c["err_homog_pcm"]), pcm(c["err_sph_pcm"]), vv.e(c["residual"], 0),
                 "yes" if c["converged"] else "\\textbf{no}", f"{c['iterations']}"])
R.table("formulation.tex", "|p{0.42\\textwidth}|r|r|r|c|r|",
        ["case (reference: fine SP$_3$ or diffusion)", "homog. $\\Delta k$ (pcm)", "SPH $\\Delta k$ (pcm)",
         "residual", "conv.", "solves"], rows, size="\\small")

g = F["gauge"]["gauge"]
rows = [[f"{r['group']}", f"{r['scale']:g}", pcm(r["dk_direct_pcm"], 4), pcm(r["dk_inverse_pcm"], 1)]
        for r in g]
R.table("gauge.tex", "|r|r|r|r|", ["group", "factor scale $c$", "$\\Delta k$, $\\tilde D = \\mu D$ (pcm)",
                                  "$\\Delta k$, $\\tilde D = D/\\mu$ (pcm)"], rows)
kin = F["kinetics"]
R.number("rateErr", vv.e(F["rates"]["max_rel_rate_error"], 0))
R.number("genTimeV", vv.sf(100 * (kin["ratio_v"] - 1), 1))
R.number("genTimeMu", vv.sf(100 * (kin["ratio_v_over_mu"] - 1), 2))
R.number("gaugeInvMax", f"{max(abs(r['dk_inverse_pcm']) for r in g):.0f}")
R.number("gaugeDirMax", vv.e(max(abs(r["dk_direct_pcm"]) for r in g), 0))
R.number("jfnkDiff", vv.e(F["vacuum_fixedk_jfnk"]["max_factor_diff"], 0))

# ------------------------------------------------------------------ HP-MR
H = J["hpmr"]
names = H["materials"]
rows = []
for r in H["rows"]:
    mu = np.array(r["factors"])
    rows.append([f"{r['refine']}", f"{r['angle']:g}$^\\circ$", r["family"].replace("SP3", "SP$_3$")
                 .replace("SDP1", "SDP$_1$").replace("SDP2", "SDP$_2$"), f"{r['k_ref']:.6f}",
                 vv.f(r["err_diff_pcm"], 1), pcm(r["err_sph_pcm"]), f"{mu[5, 0]:.4f}", f"{mu[5, 1]:.4f}",
                 f"{np.abs(mu[[1, 2, 4]] - 1).max():.4f}", f"{r['iterations']}",
                 f"{r['seconds_ref']:.0f} / {r['seconds_sph']:.0f}"])
R.table("hpmr.tex", "|r|r|l|r|r|r|r|r|r|r|r|",
        ["refine", "drums", "reference", "$k_{\\rm ref}$", "diffusion $\\Delta k$", "SPH $\\Delta k$",
         "$\\mu_{\\rm B_4C,1}$", "$\\mu_{\\rm B_4C,2}$", "max $|\\mu-1|$ other", "solves", "CPU ref / SPH (s)"],
        rows, size="\\small")
r4 = [r for r in H["rows"] if r["refine"] == 4 and r["angle"] == 0.0]
mu_th = [np.array(r["factors"])[5, 1] for r in r4]
R.number("muThFour", f"{[np.array(r['factors'])[5, 1] for r in H['rows'] if r['refine'] == 4 and r['angle'] == 0.0 and r['family'] == 'SP3'][0]:.3f}")
sp3 = {(r["refine"], r["angle"]): r for r in H["rows"] if r["family"] == "SP3"}
for word, rf in (("Six", 6), ("Eight", 8), ("Twelve", 12)):
    R.number(f"muTh{word}", f"{np.array(sp3[(rf, 0.0)]['factors'])[5, 1]:.3f}")
    R.number(f"muThOut{word}", f"{np.array(sp3[(rf, 180.0)]['factors'])[5, 1]:.3f}")
    R.number(f"diffIn{word}", f"{sp3[(rf, 0.0)]['err_diff_pcm']:.0f}")
R.number("muThOutFour", f"{np.array(sp3[(4, 180.0)]['factors'])[5, 1]:.3f}")
R.number("diffInFour", f"{sp3[(4, 0.0)]['err_diff_pcm']:.0f}")
R.number("otherInMax", f"{max(np.abs(np.array(r['factors'])[[1, 2, 4]] - 1).max() for r in H['rows'] if r['angle'] == 0.0 and r['refine'] == 4):.3f}")
R.number("otherOutMax", f"{max(np.abs(np.array(r['factors'])[[1, 2, 4]] - 1).max() for r in H['rows'] if r['angle'] == 180.0 and r['refine'] == 4):.3f}")
R.number("muThMin", f"{min(mu_th):.3f}")
R.number("muThMax", f"{max(mu_th):.3f}")
R.number("muSpread", f"{max(mu_th) - min(mu_th):.4f}")
R.number("diffGapMin", f"{min(abs(r['err_diff_pcm']) for r in H['rows'] if r['angle'] == 0.0):.0f}")
R.number("diffGapMax", f"{max(abs(r['err_diff_pcm']) for r in H['rows'] if r['angle'] == 0.0):.0f}")
R.number("diffOutMin", f"{min(r['err_diff_pcm'] for r in H['rows'] if r['angle'] == 180.0):.0f}")
R.number("diffOutMax", f"{max(r['err_diff_pcm'] for r in H['rows'] if r['angle'] == 180.0):.0f}")
R.number("sphGapMax", vv.e(max(abs(r["err_sph_pcm"]) for r in H["rows"]), 0))

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.4), gridspec_kw=dict(width_ratios=[1.6, 1]))
corr = [1, 2, 4, 5]
SHORT = {1: "fuel", 2: "central", 4: "drum Be", 5: "B$_4$C"}
lab = [f"{SHORT[i]}\ng{g + 1}" for i in corr for g in range(2)]
x = np.arange(len(lab))
H4 = [r for r in H["rows"] if r["refine"] == 4]
w = 0.8 / len(H4)
for j, r in enumerate(H4):
    mu = np.array(r["factors"])
    ax.bar(x + (j - (len(H4) - 1) / 2) * w, [mu[i, g] - 1 for i in corr for g in range(2)], w,
           label=f"{r['family']}, {r['angle']:g}$^\\circ$")
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(x, [s.replace("_", " ") for s in lab])
ax.set(ylabel="$\\mu - 1$", title="refine 4 (fixed $k$; Be reflector and void uncorrected)")
ax.legend(fontsize=6.5, ncol=2)
refs = sorted({rf for (rf, _) in sp3})
for ang, mk, lab2 in ((0.0, "o-", "drums in"), (180.0, "s--", "drums out")):
    ax2.plot(refs, [np.array(sp3[(rf, ang)]["factors"])[5, 1] for rf in refs], mk, label=lab2)
ax2.set(xlabel="refine", ylabel="B$_4$C thermal $\\mu$ (SP$_3$ reference)", title="mesh dependence")
ax2.set_xticks(refs)
ax2.legend(fontsize=7)
fig.tight_layout()
R.save_fig(fig, "hpmr_factors")

# ----------------------------------------------------------------- SPH-DF
if "sphdf" in J:
    D = J["sphdf"]
    R.number("dfFv", vv.f(D["err_fv_pcm"], 1))
    R.number("dfDf", pcm(D["err_sphdf_pcm"]))
    R.number("dfRate", vv.e(D["max_rate_rel_err"], 0))
    R.number("dfLeak", vv.e(D["max_leak_rel_err"], 0))
    R.number("dfZones", D["n_zones"])
    R.number("dfIt", D["sphdf_iterations"])
    R.number("dfSec", f"{D['seconds_setup'] + D['seconds_sphdf']:.0f}")
    R.number("dfConv", "yes" if D["sphdf_converged"] else "no")
    bcf = np.array(D["bcf"])
    R.number("dfBcfMin", f"{bcf.min():.3f}")
    R.number("dfBcfMax", f"{bcf.max():.3f}")
    mu = np.array(D["factors"])
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.0))
    for gi in range(mu.shape[1]):
        axs[0].plot(mu[:, gi], "o", ms=3, label=f"group {gi + 1}")
        axs[1].plot(bcf[:, gi], "s", ms=3, label=f"group {gi + 1}")
    axs[0].set(xlabel="zone index", ylabel="$\\mu$", title=f"SPH factors, {D['n_zones']} zones")
    axs[1].set(xlabel="boundary zone index", ylabel="$\\gamma$", title="boundary factors")
    axs[0].legend(fontsize=7)
    R.save_fig(fig, "sphdf_factors")

if "table" in J:
    T = J["table"]
    R.number("tabComplete", pcm(T["err_complete_pcm"]))
    R.number("tabNoBcf", vv.f(T["err_no_bcf_pcm"], 1))
    R.number("tabHold", vv.e(T["hold_max_dev"], 0))
    R.number("tabSec", f"{T['seconds_table'] + T['seconds_transients']:.0f}")
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.plot(T["step"]["t"], T["step"]["p"], "o-", ms=3, color=vv.C["blue"], label="step 20$\\to$30$^\\circ$")
    ax.plot(T["ramp"]["t"], T["ramp"]["p"], "s-", ms=3, color=vv.C["red"], label="ramp 20$\\to$30$^\\circ$ in 0.1 s")
    ax.set(xlabel="$t$ (s)", ylabel="relative power", title="Tabulated SPH-DF transient")
    ax.legend(fontsize=7)
    R.save_fig(fig, "table_transient")
    rp, sp = T["ramp"]["p"][-1], T["step"]["p"][-1]
    R.number("tabRampEnd", f"{rp:.4f}")
    R.number("tabStepEnd", f"{sp:.4f}")

if "snhom" in J:
    R.number("snKinf", f"{J['snhom']['k_inf']:.5f}")
    R.number("snSec", f"{J['snhom']['seconds']:.0f}")

prov = J["formulation"]["provenance"]
R.number("runDate", prov["date"][:10])
R.number("runCommit", prov["commit"])
R.write_numbers()
print("figures and tables written")
