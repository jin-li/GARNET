"""data/ -> tables/*.tex, tables/numbers.tex and figures/*.pdf|png.

The tables need only numpy; the figures need matplotlib (vvtools). Without
matplotlib (``--tables-only``, or an environment without it) only the tables
and numbers are written.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "vv" / "common"))

from garnet.benchmarks import msfr_cavity as mc      # noqa: E402

METHOD_LABEL = {"diffusion": "diffusion", "sp3": "SP$_3$", "sn": "S$_N$ ($3\\times 8$)"}


def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def neg(s):
    return s.replace("-", "$-$", 1) if s.startswith("-") else s


def tabular(spec, header, rows):
    body = "\n".join(" & ".join(str(c) for c in r) + r" \\" for r in rows)
    return ("\\begin{tabular}{" + spec + "}\n\\hline\n" + " & ".join(header) + r" \\" + "\n\\hline\n"
            + body + "\n\\hline\n\\end{tabular}\n")


def tables(d, tab):
    tab.mkdir(exist_ok=True)
    steps = d["steps"]
    numbers = {}

    def step(method, cells):
        return next(r for r in steps if r["method"] == method and r["cells"] == cells)

    # GARNET: rho, drho, delayed-source discrepancy per method and mesh
    rows = []
    for m in ("diffusion", "sp3", "sn"):
        for cells in (50, 100, 200):
            r = step(m, cells)
            rows.append([METHOD_LABEL[m] if cells == 50 else "", f"{cells}$^2$",
                         f1(r["rho_static"]), neg(f2(r["drho"])), f2(r["fiss_AA"]["mean"]),
                         f2(r["DNP_AA"]["mean"]), f2(r["DNP_BB"]["mean"])])
    (tab / "garnet.tex").write_text(tabular(
        "llrrrrr", ["\\garnet{}", "cells", "$\\rho_{0.2}$ (pcm)", "$\\Delta\\rho_{1.1}$ (pcm)",
                    "fission AA$'$ (\\%)", "delayed AA$'$ (\\%)", "delayed BB$'$ (\\%)"], rows))

    # the benchmark's codes
    sp = d["spread"]
    rows = []
    for j, (code, (rho, drho)) in enumerate(d["reference_reactivity"].items()):
        rows.append([code, f1(rho), neg(f1(drho)), f2(sp["fiss_dens_AA"][j]),
                     f2(sp["DNP_AA"][j]), f2(sp["DNP_BB"][j])])
    rows.append(["Moltres (Park \\& Huff)", f1(d["moltres"][0]), neg(f1(d["moltres"][1])),
                 "--", "--", "--"])
    (tab / "codes.tex").write_text(tabular(
        "lrrrrr", ["code", "$\\rho_{0.2}$ (pcm)", "$\\Delta\\rho_{1.1}$ (pcm)",
                   "fission AA$'$ (\\%)", "delayed AA$'$ (\\%)", "delayed BB$'$ (\\%)"], rows))

    # per code at 200 x 200
    rows = []
    for m in ("diffusion", "sp3", "sn"):
        r = step(m, 200)
        rows.append([METHOD_LABEL[m]] + [f2(r["DNP_AA"]["per_code"][c]) for c in mc.CODES])
    (tab / "percode.tex").write_text(tabular(
        "l" + "r" * len(mc.CODES), ["delayed source AA$'$"] + list(mc.CODES), rows))

    # beta_eff
    rows = []
    for m in ("diffusion", "sp3"):
        for cells in (100, 200):
            r = step(m, cells)
            rows.append([METHOD_LABEL[m] if cells == 100 else "", f"{cells}$^2$",
                         f1(1e5 * r["beta_eff_static"]), f1(1e5 * r["beta_eff_circ"]),
                         f2(1e5 * (r["beta_eff_static"] - r["beta_eff_circ"])),
                         neg(f2(r["drho"])), neg(f2(r["drho_identity"])),
                         f1(1e5 * r["beta_physical_circ"])])
    (tab / "beta.tex").write_text(tabular(
        "llrrrrrr", ["", "cells", "$\\beta_\\mathrm{eff}$ static", "$\\beta_\\mathrm{eff}$ circ.",
                     "loss", "$\\Delta\\rho$ (eigen)", "$\\Delta\\rho$ (identity)",
                     "$\\sum\\lambda C/\\nu\\Sigma_f\\phi$ circ."], rows))

    # the flow copies
    rows = []
    for f in d["flows"]:
        v, t = f["velocity"], f["temperature"]
        rows.append([f["label"], f2(v["AA"]["disc_ux"]), f2(v["AA"]["disc_uy"]),
                     f2(v["BB"]["disc_ux"]), f2(v["BB"]["disc_uy"]),
                     f2(t["AA"]["disc_rise"]), f2(t["BB"]["disc_rise"]), neg(f2(f["drho_100"]))])
    rows.append(["the codes among themselves",
                 *(f"{min(sp[k]):.2f}--{max(sp[k]):.2f}" for k in ("ux_AA", "uy_AA", "ux_BB", "uy_BB",
                                                                   "T_AA", "T_BB")), "--"])
    (tab / "flows.tex").write_text(tabular(
        "lrrrrrrr", ["copy", "$u_x$ AA$'$", "$u_y$ AA$'$", "$u_x$ BB$'$", "$u_y$ BB$'$",
                     "$T-900$ AA$'$", "$T-900$ BB$'$", "$\\Delta\\rho_{1.1}$, 100$^2$"], rows))

    # numbers for the text
    ref_drho = [v[1] for v in d["reference_reactivity"].values()]
    for m, key in (("diffusion", "Diff"), ("sp", "SPt"), ("sn", "SN")):
        r = step("sp3" if m == "sp" else m, 200)
        numbers[f"drho{key}"] = neg(f2(r["drho"]))
        numbers[f"dnpAA{key}"] = f2(r["DNP_AA"]["mean"])
        numbers[f"dnpBB{key}"] = f2(r["DNP_BB"]["mean"])
    rd = step("diffusion", 200)
    numbers.update(
        refDrhoMin=neg(f1(min(ref_drho))), refDrhoMax=neg(f1(max(ref_drho))),
        refDrhoMean=neg(f1(np.mean(ref_drho))),
        rhoDiff=f1(rd["rho_static"]), betaStatic=f1(1e5 * rd["beta_eff_static"]),
        betaCirc=f1(1e5 * rd["beta_eff_circ"]),
        betaLoss=f1(1e5 * (rd["beta_eff_static"] - rd["beta_eff_circ"])),
        betaLossPct=f1(100 * (1 - rd["beta_eff_circ"] / rd["beta_eff_static"])),
        betaSum=f1(1e5 * mc.BETA.sum()),
        identityGap=f"{abs(rd['drho'] - rd['drho_identity']):.0e}".replace("e-0", "e-"),
        drhoCenterline=neg(f2(next(f["drho_100"] for f in d["flows"] if "p = 16" in f["label"]))),
        drhoCopyMin=neg(f1(min(f["drho_100"] for f in d["flows"][1:]))),
        drhoCopyMax=neg(f1(max(f["drho_100"] for f in d["flows"][1:]))),
        runDate=d["provenance"]["date"][:10], runSeconds=f"{d['seconds']:.0f}",
        dnpSpreadMax=f2(max(max(sp["DNP_AA"]), max(sp["DNP_BB"]))),
        dnpSpreadMin=f2(min(min(sp["DNP_AA"]), min(sp["DNP_BB"]))))
    (tab / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n"
                                             for k, v in numbers.items()))


def figures(d, fields):
    import vvtools as vv
    import matplotlib.pyplot as plt
    rep = vv.Report(__file__)
    ref = mc.reference_profiles()
    s = np.linspace(0, 2, 201)
    cal = d["flows"][0]
    line_only = next(f for f in d["flows"] if "p = 16" in f["label"])

    # the flow: velocity and temperature centerlines
    fig, ax = plt.subplots(2, 2, figsize=(8.2, 5.6))
    panels = [("ux_BB", "BB", "ux", "$u_x$ on BB$'$ ($x$ = 1 m)", "$y$ (m)"),
              ("uy_AA", "AA", "uy", "$u_y$ on AA$'$ ($y$ = 1 m)", "$x$ (m)")]
    for a, (name, line, comp, title, xl) in zip(ax[0], panels):
        _, table = ref[name]
        for j, code in enumerate(mc.FLOW_CODES):
            a.plot(s, table[:, j] / 100, color="0.6", lw=2.5 if j == 0 else 1.0,
                   label="benchmark codes" if j == 0 else None)
        a.plot(s, np.array(cal["velocity"][line][comp]) / 100, color=vv.C["red"], lw=1.2,
               label="calibrated copy")
        a.plot(s, np.array(line_only["velocity"][line][comp]) / 100, ":", color=vv.C["blue"],
               lw=1.2, label="centerline-only copy ($p=16$)")
        a.set_title(title)
        a.set_xlabel(xl)
        a.set_ylabel("m/s")
    ax[0, 0].legend(loc="upper left")
    for a, line in zip(ax[1], ("AA", "BB")):
        _, table = ref[f"T_{line}"]
        for j in range(table.shape[1]):
            a.plot(s, table[:, j], color="0.6", lw=2.5 if j == 0 else 1.0)
        a.plot(s, cal["temperature"][line]["T"], color=vv.C["red"], lw=1.2)
        a.plot(s, line_only["temperature"][line]["T"], ":", color=vv.C["blue"], lw=1.2)
        a.set_title(f"step 0.3: $T$ on {line}$'$")
        a.set_xlabel("$x$ (m)" if line == "AA" else "$y$ (m)")
        a.set_ylabel("K")
    fig.tight_layout()
    rep.save_fig(fig, "flow")

    # maps of the copy (Fig. B.12 / B.13 of the paper, panel V)
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.4))
    im = ax[0].imshow(fields["speed"].T, origin="lower", extent=(0, 2, 0, 2), cmap="jet",
                      vmin=0, vmax=0.5)
    fig.colorbar(im, ax=ax[0], label="speed (m/s)")
    ax[0].set_title("calibrated copy: speed")
    im = ax[1].imshow(fields["temperature"].T, origin="lower", extent=(0, 2, 0, 2), cmap="jet",
                      vmin=900, vmax=1400)
    fig.colorbar(im, ax=ax[1], label="K")
    ax[1].set_title("step 0.3 temperature")
    for a in ax:
        a.set_xlabel("$x$ (m)")
        a.set_ylabel("$y$ (m)")
        a.grid(False)
    fig.tight_layout()
    rep.save_fig(fig, "maps")

    # steps 0.2 and 1.1 profiles at 200 x 200
    steps = {r["method"]: r for r in d["steps"] if r["cells"] == 200}
    colors = {"diffusion": vv.C["red"], "sp3": vv.C["green"], "sn": vv.C["blue"]}
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3))
    for a, (key, refname, title, xl) in zip(ax, (
            ("fiss_AA", "fiss_dens_AA", "step 0.2: fission rate density, AA$'$", "$x$ (m)"),
            ("DNP_AA", "DNP_AA", "step 1.1: delayed source, AA$'$", "$x$ (m)"),
            ("DNP_BB", "DNP_BB", "step 1.1: delayed source, BB$'$", "$y$ (m)"))):
        _, table = ref[refname]
        for j in range(table.shape[1]):
            a.plot(s, table[:, j], color="0.6", lw=2.5 if j == 0 else 1.0,
                   label="benchmark codes" if j == 0 else None)
        for m, r in steps.items():
            a.plot(s, r["profiles"][key], color=colors[m], lw=1.0,
                   label=METHOD_LABEL[m].replace("$\\times$", "x"))
        if key == "DNP_AA":
            a.plot(s, steps["diffusion"]["profiles"]["DNP_AA_static"], "--", color="0.3", lw=0.8,
                   label="static fuel")
        a.set_title(title)
        a.set_xlabel(xl)
        a.set_ylabel("m$^{-3}$ s$^{-1}$")
    ax[1].legend(loc="lower center")
    fig.tight_layout()
    rep.save_fig(fig, "profiles")

    # drho: mesh ladder and the copy family
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.3))
    ref_drho = [v[1] for v in d["reference_reactivity"].values()]
    for a in ax:
        a.axhspan(min(ref_drho), max(ref_drho), color="0.85", label="benchmark codes")
    for m in ("diffusion", "sp3", "sn"):
        rs = [r for r in d["steps"] if r["method"] == m]
        ax[0].plot([200 / r["cells"] for r in rs], [r["drho"] for r in rs], "o-", color=colors[m],
                   label=METHOD_LABEL[m].replace("$\\times$", "x"))
    ax[0].set_xlabel("cell size (cm)")
    ax[0].set_ylabel("$\\Delta\\rho_{1.1}$ (pcm)")
    ax[0].set_xlim(0, 4.3)
    ax[0].legend(loc="lower left")
    ax[0].set_title("calibrated copy: mesh ladder")
    fam = d["flows"][1:]
    tr = [0.5 * (f["temperature"]["AA"]["disc_rise"] + f["temperature"]["BB"]["disc_rise"]) for f in fam]
    ax[1].plot(tr, [f["drho_100"] for f in fam], "s", color=vv.C["blue"],
               label="centerline-only copies ($p$ = 6..24)")
    for f, x in zip(fam, tr):
        ax[1].annotate(f"$p$={f['lid_power']}", (x, f["drho_100"]), fontsize=6.5,
                       xytext=(3, 2), textcoords="offset points")
    x0 = 0.5 * (cal["temperature"]["AA"]["disc_rise"] + cal["temperature"]["BB"]["disc_rise"])
    ax[1].plot([x0], [cal["drho_100"]], "*", ms=10, color=vv.C["red"], label="calibrated copy")
    lo = min(f["drho_100"] for f in fam)
    ax[1].set_ylim(lo - 3, None)
    ax[1].set_xlabel("step 0.3 temperature-rise discrepancy (%)")
    ax[1].set_ylabel("$\\Delta\\rho_{1.1}$, 100$\\times$100 (pcm)")
    ax[1].set_title("what sets the drift: the flow under the lid")
    ax[1].legend(loc="upper left")
    fig.tight_layout()
    rep.save_fig(fig, "drho")


def main():
    d = json.loads((HERE / "data" / "cases.json").read_text())
    tables(d, HERE / "tables")
    if "--tables-only" in sys.argv:
        return
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("matplotlib unavailable: tables only")
        return
    figures(d, np.load(HERE / "data" / "fields.npz"))


if __name__ == "__main__":
    main()
