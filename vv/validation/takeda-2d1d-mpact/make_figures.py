"""Figures, tables and number macros of the Takeda 2D/1D report, from data/.

    MPLCONFIGDIR=/tmp/garnet-matplotlib PYTHONPATH=../../.. python make_figures.py

Inputs: data/2d1d/*.json and data/3d/*.json (tools/bench_takeda.py records),
data/cartesian_fd.json (cartesian_fd_check.py), data/mpact_references.json
(published MPACT values). Outputs: figures/*.pdf|png, tables/*.tex,
tables/numbers.tex.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "figure.dpi": 160, "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.25,
})
C_DIFF, C_SP3, C_MPACT, C_REF = "#1f77b4", "#d62728", "#2ca02c", "0.55"

# ---------------------------------------------------------------- records
RUNS = {}
for f in sorted((DATA / "2d1d").glob("*.json")):
    r = json.loads(f.read_text())
    RUNS[(int(r["case"]), int(r["n"]), float(r["dz"]), r["axial"],
          int(r["npol"]), int(r["naz"]))] = r
RUNS3D = [json.loads(f.read_text()) for f in sorted((DATA / "3d").glob("*.json"))]
CART = json.loads((DATA / "cartesian_fd.json").read_text())
MPACT = json.loads((DATA / "mpact_references.json").read_text())
M_DIFF, M_SP3 = MPACT["stimpson2017"][0], MPACT["stimpson2017"][1]
AX = ("diffusion", "sp3")
LABEL = {"diffusion": "diffusion", "sp3": "SP$_3$"}
REGIONS = ("core", "reflector", "channel")


def run(case, n, dz, axial, npol=4, naz=64):
    return RUNS[(case, n, float(dz), axial, npol, naz)]


def dk(case, n, dz, axial, **kw):
    return run(case, n, dz, axial, **kw)["dk_pcm"]


def side(n):
    return 10.0 / (n * math.sqrt(3.0))


def richardson(a, b, c):
    """Three values on a halving sequence: (order, tail beyond c)."""
    d1, d2 = b - a, c - b
    r = d1 / d2
    return math.log2(r), d2 / (r - 1.0)


# ------------------------------------------------- mesh-converged eigenvalues
CONV = {}
for a in AX:
    p_ax, t_ax = richardson(dk(2, 10, 1, a), dk(2, 10, 0.5, a), dk(2, 10, 0.25, a))
    p_r, t_r = richardson(dk(2, 5, 2.5, a), dk(2, 10, 2.5, a), dk(2, 20, 2.5, a))
    k_ax_lim = dk(2, 10, 0.25, a) + t_ax                     # n = 10, dz -> 0
    route_a = dk(2, 20, 1, a) + (k_ax_lim - dk(2, 10, 1, a)) + t_r
    route_b = k_ax_lim + (dk(2, 20, 2.5, a) - dk(2, 10, 2.5, a)) + t_r
    CONV[a] = dict(p_axial=p_ax, tail_axial=t_ax, p_radial=p_r, tail_radial=t_r,
                   route_a=route_a, route_b=route_b, value=0.5 * (route_a + route_b),
                   additivity=(dk(2, 20, 1, a) - dk(2, 10, 1, a))
                   - (dk(2, 20, 2.5, a) - dk(2, 10, 2.5, a)))


# ------------------------------------------------------------------ helpers
def f0(x):
    return f"\\ensuremath{{-}}{abs(x):.0f}" if x < 0 else f"{x:+.0f}"


def s0(x):
    """Signed integer, minus as math minus, no plus sign for negatives."""
    return f"\\ensuremath{{-}}{abs(x):.0f}" if x < 0 else f"{x:.0f}"


def s2(x):
    return f"\\ensuremath{{-}}{abs(x):.2f}" if x < 0 else f"\\ensuremath{{+}}{x:.2f}"


def write(name, text):
    (TAB / name).write_text(text)


def tabular(spec, header, rows, size=None):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    out = (r"\begin{tabular}{" + spec + "}\n\\hline\n" + " & ".join(header) + r" \\" + "\n\\hline\n"
           + body + "\n\\hline\n\\end{tabular}\n")
    return out if size is None else "{" + size + "\n" + out + "}\n"


def timing_split(r):
    t = r["timings"]
    cmfd = t.get("cmfd_power", 0) + t.get("cmfd_assembly", 0) + t.get("diffusion_start", 0)
    planes = t.get("planes", 0)
    return planes, t.get("current_sweeps", 0), cmfd, r["solve_s"] - planes - t.get("current_sweeps", 0) - cmfd


# ------------------------------------------------------------------- tables
rows = []
for dz in (5, 2.5, 1.25, 1, 0.5, 0.25):
    d, s = run(2, 10, dz, "diffusion"), run(2, 10, dz, "sp3")
    rows.append([f"{dz:g}", s0(d["dk_pcm"]), s0(s["dk_pcm"]), f0(s["dk_pcm"] - d["dk_pcm"]),
                 f"{d['outers']} / {s['outers']}", f"{d['solve_s']:.0f} / {s['solve_s']:.0f}",
                 f"{s['peak_mb'] / 1024:.1f}"])
write("layers.tex", tabular("|r|r|r|r|r|r|r|",
      ["$\\Delta z$ (cm)", "diffusion", "SP$_3$", "SP$_3-$diff.", "outers", "solve (s)", "GPU GB"], rows))

rows = []
for dz, ns in ((2.5, (5, 10, 20)), (1, (10, 20)), (5, (10, 20))):
    for n in ns:
        d, s = run(2, n, dz, "diffusion"), run(2, n, dz, "sp3")
        rows.append([f"{dz:g}", f"{n}", f"{side(n):.2f}", f"{s['active_prisms'] / 1e6:.2f}",
                     s0(d["dk_pcm"]), s0(s["dk_pcm"]), f"{d['solve_s']:.0f} / {s['solve_s']:.0f}",
                     f"{s['peak_mb'] / 1024:.1f}"])
write("radial.tex", tabular("|r|r|r|r|r|r|r|r|",
      ["$\\Delta z$ (cm)", "$n$", "side (cm)", "prisms (M)", "diffusion", "SP$_3$",
       "solve (s)", "GPU GB"], rows))

quads = ((2, 32), (2, 64), (4, 32), (4, 64), (8, 128))
rows = [[f"{p} $\\times$ {q}" + (" (MPACT)" if (p, q) == (4, 64) else ""),
         f"{run(2, 10, 2.5, 'sp3', p, q)['directions']}",
         s0(dk(2, 10, 2.5, "sp3", npol=p, naz=q)),
         f"{run(2, 10, 2.5, 'sp3', p, q)['solve_s']:.0f}"] for p, q in quads]
write("quadrature.tex", tabular("|l|r|r|r|", ["polar $\\times$ azimuths", "directions",
                                            "$\\Delta k$ (pcm)", "solve (s)"], rows))


def flux_cells(err):
    return [s2(err[r][g]) for r in REGIONS for g in (0, 1)]


rows = [["MPACT", "NEM diffusion", "nodal planes", s0(M_DIFF["dk_pcm"]), f"{M_DIFF['outers']}",
         f"{M_DIFF['seconds']}"],
        ["MPACT", "NEM-SP$_3$", "nodal planes", s0(M_SP3["dk_pcm"]), f"{M_SP3['outers']}",
         f"{M_SP3['seconds']}"]]
for n, dz in ((10, 0.5), (10, 0.25), (20, 1)):
    for a in AX:
        r = run(2, n, dz, a)
        rows.append(["\\garnet{}", f"FD {LABEL[a]}", f"$n={n}$, {dz:g} cm", s0(r["dk_pcm"]),
                     f"{r['outers']}", f"{r['solve_s']:.0f}"])
for a in AX:
    rows.append(["\\garnet{}", f"FD {LABEL[a]}", "mesh-converged",
                 f"\\textbf{{{s0(CONV[a]['value'])}}}", "", ""])
write("mpact.tex", tabular("|l|l|l|r|r|r|", ["code", "axial solver", "mesh", "$\\Delta k$ (pcm)",
                                            "outers", "time (s)"], rows))

rows = [["MPACT NEM diffusion", *flux_cells(M_DIFF["region_error_pct"])],
        ["MPACT NEM-SP$_3$", *flux_cells(M_SP3["region_error_pct"])]]
for n, dz in ((10, 0.25), (20, 1)):
    for a in AX:
        rows.append([f"\\garnet{{}} {LABEL[a]}, $n={n}$, {dz:g} cm",
                     *flux_cells(run(2, n, dz, a)["region_flux_error_pct"])])
write("flux.tex", tabular("|l|r|r|r|r|r|r|", ["", "fuel g1", "fuel g2", "refl. g1", "refl. g2",
                                             "channel g1", "channel g2"], rows))

rows = []
for n, dz in ((10, 5), (10, 2.5), (10, 1.25), (10, 1), (10, 0.5), (5, 2.5), (20, 2.5), (20, 5)):
    d, s = run(1, n, dz, "diffusion"), run(1, n, dz, "sp3")
    rows.append([f"{n}", f"{dz:g}", s0(d["dk_pcm"]), s0(s["dk_pcm"]), f0(s["dk_pcm"] - d["dk_pcm"]),
                 f"{d['outers']} / {s['outers']}", f"{d['solve_s']:.0f} / {s['solve_s']:.0f}"])
write("case1.tex", tabular("|r|r|r|r|r|r|r|", ["$n$", "$\\Delta z$ (cm)", "diffusion", "SP$_3$",
                                              "SP$_3-$diff.", "outers", "solve (s)"], rows))


def cart(name, h, dz):
    return next(c["dk_pcm"] for c in CART if c["solver"] == name and c["h"] == h and c["dz"] == dz)


dzs = (5, 2.5, 1.25, 0.625, 0.3125)
rows = []
for name, lab in (("DiffusionEigenSolver", "3D FD diffusion"), ("SP3EigenSolver", "3D FD SP$_3$")):
    v = [cart(name, 1.25, d) for d in dzs]
    rows.append([lab] + [s0(v[0])] + [f"{s0(v[i])} ({f0(v[i] - v[i - 1])})" for i in range(1, 5)])
v = [dk(2, 10, d, "diffusion") for d in (5, 2.5, 1.25)]
rows.append(["2D/1D FD diffusion, $n=10$"] + [s0(v[0])] + [f"{s0(v[i])} ({f0(v[i] - v[i - 1])})"
                                                          for i in (1, 2)] + ["", ""])
write("cartesian.tex", tabular("|l|r|r|r|r|r|", ["$\\Delta z$ (cm)"] + [f"{d:g}" for d in dzs], rows,
                               size="\\small"))

ladder = ("SP3EigenSolver", "SDP1EigenSolver", "SP5EigenSolver", "SDP2EigenSolver",
          "SP7EigenSolver", "SDP3EigenSolver")
rows = [[f"{d:g}"] + [s0(cart(nm, 1.25, d)) for nm in ladder] for d in (1.25, 0.625)]
write("closures.tex", tabular("|r|r|r|r|r|r|r|", ["$\\Delta z$ (cm)", "SP$_3$", "SDP$_1$", "SP$_5$",
                                                 "SDP$_2$", "SP$_7$", "SDP$_3$"], rows))

rows = []
for r in sorted(RUNS3D, key=lambda r: (-int(r["case"]), -float(r["dz"]), -int(r["npol"]))):
    rows.append([r["case"], f"{float(r['dz']):g}", f"{r['npol']} $\\times$ {r['naz']}",
                 s0(r["dk_pcm"]), f"{r['outers']}", f"{r['solve_s']:.0f}", f"{r['peak_mb'] / 1024:.0f}"])
write("threed.tex", tabular("|r|r|r|r|r|r|r|", ["case", "$\\Delta z$ (cm)", "polar $\\times$ az.",
                                               "$\\Delta k$ (pcm)", "outers", "solve (s)", "GPU GB"], rows))

rows = []
for n, dz in ((10, 5), (10, 2.5), (10, 1), (10, 0.5), (10, 0.25), (20, 2.5), (20, 1)):
    r = run(2, n, dz, "sp3")
    pl, cs, cm, ot = timing_split(r)
    rows.append([f"{n}", f"{dz:g}", f"{r['active_prisms'] / 1e6:.2f}", f"{r['setup_s']:.1f}",
                 f"{pl:.0f}", f"{cs:.0f}", f"{cm:.0f}", f"{ot:.0f}", f"{r['solve_s']:.0f}",
                 f"{r['peak_mb'] / 1024:.1f}"])
write("cost.tex", tabular("|r|r|r|r|r|r|r|r|r|r|",
      ["$n$", "$\\Delta z$", "prisms (M)", "setup", "planes", "currents", "CMFD", "other", "solve",
       "GPU GB"], rows, size="\\small"))

# --------------------------------------------------------------- numbers
N = {
    "kConvDiff": s0(CONV["diffusion"]["value"]), "kConvSP": s0(CONV["sp3"]["value"]),
    "kMpactDiff": s0(M_DIFF["dk_pcm"]), "kMpactSP": s0(M_SP3["dk_pcm"]),
    "gapDiff": f"{abs(CONV['diffusion']['value'] - M_DIFF['dk_pcm']):.0f}",
    "gapSP": f"{abs(CONV['sp3']['value'] - M_SP3['dk_pcm']):.0f}",
    "closureGarnet": f0(dk(2, 10, 0.25, "sp3") - dk(2, 10, 0.25, "diffusion")),
    "closureMpact": f0(M_SP3["dk_pcm"] - M_DIFF["dk_pcm"]),
    "pAxial": f"{CONV['sp3']['p_axial']:.1f}", "pRadial": f"{CONV['sp3']['p_radial']:.1f}",
    "tailAxial": f"{CONV['sp3']['tail_axial']:.0f}", "tailRadial": f"{CONV['sp3']['tail_radial']:.0f}",
    "routeSpread": f"{max(abs(CONV[a]['route_a'] - CONV[a]['route_b']) for a in AX):.0f}",
    "additivity": f"{max(abs(CONV[a]['additivity']) for a in AX):.0f}",
    "finestDiff": s0(dk(2, 20, 1, "diffusion")), "finestSP": s0(dk(2, 20, 1, "sp3")),
    "finestTime": f"{run(2, 20, 1, 'sp3')['solve_s']:.0f}",
    "finestGB": f"{run(2, 20, 1, 'sp3')['peak_mb'] / 1024:.1f}",
}
(TAB / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in N.items()))
print(json.dumps({a: {k: round(v, 1) for k, v in CONV[a].items()} for a in AX}, indent=1))

# ---------------------------------------------------------------- figures
def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


# geometry: midplane map (n = 5) and the x-z layout
from garnet.benchmarks.takeda import build_takeda1  # noqa: E402

p = build_takeda1(case=2, n_per_5cm=5, dz=5.0)
nr, nc = p.active.shape[:2]
H = 1.0
sd = 2.0 * H / math.sqrt(3.0)
jmin = int(np.floor((-25.0 - (nr - 1) * sd / 2.0) / sd)) - 1
polys, cols = [], []
kz = p.grid.shape[-1] // 2
for i in range(nr):
    y0 = -25.0 + i * H
    for jj in range(nc):
        x0 = (jmin + jj) * sd + i * sd / 2.0
        tris = ([(x0, y0), (x0 + sd, y0), (x0 + sd / 2, y0 + H)],
                [(x0 + sd / 2, y0 + H), (x0 + sd, y0), (x0 + 1.5 * sd, y0 + H)])
        for t, tri in enumerate(tris):
            if not p.active[i, jj, t]:
                continue
            fc = p.region_fraction["core"][i, jj, t, kz]
            fch = p.region_fraction["channel"][i, jj, t, kz]
            fr = 1.0 - fc - fch
            rgb = (fc * np.array([0.95, 0.55, 0.25]) + fch * np.array([0.25, 0.25, 0.25])
                   + fr * np.array([0.65, 0.80, 0.95]))
            polys.append(tri)
            cols.append(rgb)
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.9), gridspec_kw=dict(width_ratios=[1, 1]))
ax = axs[0]
ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors="0.4", linewidths=0.15))
for x0, x1, y0, y1 in ((-15, 15, -15, 15), (15, 20, -5, 5), (-20, -15, -5, 5), (-25, 25, -25, 25)):
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "k-", lw=0.8)
ax.set(xlim=(-26, 26), ylim=(-26, 26), aspect="equal", xlabel="x (cm)", ylabel="y (cm)",
       title="Midplane, $n = 5$ rows per 5 cm (blended colours)")
ax.grid(False)
ax = axs[1]
for (x0, x1, z0, z1, c, lab) in ((-25, 25, -25, 25, (0.65, 0.80, 0.95), "reflector"),
                                  (-15, 15, -15, 15, (0.95, 0.55, 0.25), "core"),
                                  (15, 20, -25, 25, (0.25, 0.25, 0.25), "rod / void channel"),
                                  (-20, -15, -25, 25, (0.25, 0.25, 0.25), None)):
    ax.add_patch(plt.Rectangle((x0, z0), x1 - x0, z1 - z0, fc=c, ec="k", lw=0.8, label=lab))
for z in np.arange(-25, 25.1, 5):
    ax.axhline(z, color="0.3", lw=0.3, ls=":")
ax.set(xlim=(-26, 26), ylim=(-26, 26), aspect="equal", xlabel="x (cm)", ylabel="z (cm)",
       title="Plane $y = 0$ (dotted: 5 cm layers)")
ax.grid(False)
ax.legend(loc="lower center", ncol=3, fontsize=7, framealpha=0.9)
save(fig, "geometry")

def dz_ticks(ax):
    ticks = (5, 2.5, 1.25, 0.625, 0.3125)
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(6, 0.21)


# layer convergence
fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.5))
ax = axs[0]
for a, c in zip(AX, (C_DIFF, C_SP3)):
    d10 = (5, 2.5, 1.25, 1, 0.5, 0.25)
    ax.plot(d10, [dk(2, 10, d, a) for d in d10], "o-", color=c, label=f"{LABEL[a]}, $n=10$")
    d20 = (5, 2.5, 1)
    ax.plot(d20, [dk(2, 20, d, a) for d in d20], "s--", color=c, mfc="white", label=f"{LABEL[a]}, $n=20$")
    ax.axhline(CONV[a]["value"], color=c, lw=0.8, ls=":")
ax.axhline(M_DIFF["dk_pcm"], color=C_MPACT, lw=1.2, label="MPACT (Stimpson et al. 2017)")
ax.axhline(M_SP3["dk_pcm"], color=C_MPACT, lw=1.2)
ax.axhspan(-60, 60, color=C_REF, alpha=0.25, label="reference $\\pm$60 pcm")
ax.set(xscale="log", xlabel="layer thickness $\\Delta z$ (cm)", ylabel="$\\Delta k$ (pcm)",
       title="2D/1D, rodded core (dotted: mesh-converged)")
dz_ticks(ax)
ax.set_ylim(-2400, 450)
ax.text(4.6, M_SP3["dk_pcm"] + 25, "MPACT NEM-SP$_3$", color=C_MPACT, fontsize=7)
ax.text(4.6, M_DIFF["dk_pcm"] + 25, "MPACT NEM diffusion", color=C_MPACT, fontsize=7)
ax.legend(fontsize=6.5, loc="upper center", ncol=3)
ax = axs[1]
ref = {nm: cart(nm, 1.25, 0.3125) for nm in ("DiffusionEigenSolver", "SP3EigenSolver")}
ax.plot(dzs, [cart("DiffusionEigenSolver", 1.25, d) - ref["DiffusionEigenSolver"] for d in dzs],
        "o-", color=C_DIFF, label="3D FD diffusion (Cartesian)")
ax.plot(dzs, [cart("SP3EigenSolver", 1.25, d) - ref["SP3EigenSolver"] for d in dzs],
        "o-", color=C_SP3, label="3D FD SP$_3$ (Cartesian)")
d10 = (5, 2.5, 1.25, 1, 0.5, 0.25)
for a, c in zip(AX, (C_DIFF, C_SP3)):
    ax.plot(d10, [dk(2, 10, d, a) - dk(2, 10, 0.25, a) for d in d10], "^--", color=c, mfc="white",
            label=f"2D/1D {LABEL[a]}, $n=10$")
ax.set(xscale="log", xlabel="layer thickness $\\Delta z$ (cm)",
       ylabel="$k(\\Delta z) - k(\\Delta z_{\\min})$ (pcm)",
       title="Same axial FD error with and without 2D/1D")
dz_ticks(ax)
ax.legend(fontsize=7)
save(fig, "layer_convergence")

# radial convergence
fig, ax = plt.subplots(figsize=(4.6, 3.4))
for a, c in zip(AX, (C_DIFF, C_SP3)):
    ax.plot([side(n) for n in (5, 10, 20)], [dk(2, n, 2.5, a) for n in (5, 10, 20)], "o-", color=c,
            label=f"{LABEL[a]}, $\\Delta z=2.5$")
    ax.plot([side(n) for n in (10, 20)], [dk(2, n, 1, a) for n in (10, 20)], "s--", color=c,
            mfc="white", label=f"{LABEL[a]}, $\\Delta z=1$")
ax.set(xlabel="triangle side (cm)", ylabel="$\\Delta k$ (pcm)", title="Radial refinement, rodded core")
ax.set_xlim(0, 1.25)
ax.legend(fontsize=7)
save(fig, "radial_convergence")

# region fluxes
labels = [f"{r}\ng{g + 1}" for r in REGIONS for g in (0, 1)]
series = [("MPACT NEM-SP$_3$", M_SP3["region_error_pct"], C_MPACT),
          ("SP$_3$, $n=10$, 0.25 cm", run(2, 10, 0.25, "sp3")["region_flux_error_pct"], "#ff9896"),
          ("SP$_3$, $n=20$, 1 cm", run(2, 20, 1, "sp3")["region_flux_error_pct"], C_SP3)]
x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(6.4, 3.2))
w = 0.26
for k, (lab, err, c) in enumerate(series):
    ax.bar(x + (k - 1) * w, [err[r][g] for r in REGIONS for g in (0, 1)], w, color=c, label=lab)
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(x, labels)
ax.set(ylabel="region flux error (%)", title="Rodded core: region-averaged flux errors against Monte Carlo")
ax.legend(fontsize=7)
save(fig, "region_flux")

# cost split
cases = ((10, 5), (10, 2.5), (10, 1), (10, 0.5), (10, 0.25), (20, 2.5), (20, 1))
parts = np.array([timing_split(run(2, n, dz, "sp3")) for n, dz in cases])
fig, ax = plt.subplots(figsize=(6.4, 3.2))
bottom = np.zeros(len(cases))
for j, (lab, c) in enumerate((("planar sweeps", C_SP3), ("current sweeps", "#ff9896"),
                              ("CMFD", C_DIFF), ("other", "0.6"))):
    ax.bar(range(len(cases)), parts[:, j], bottom=bottom, color=c, label=lab)
    bottom += parts[:, j]
ax.set_xticks(range(len(cases)), [f"$n={n}$\n{dz:g} cm" for n, dz in cases])
ax.set(ylabel="solve time (s), one GH200", title="SP$_3$ 2D/1D, rodded core: where the time goes")
ax.legend(fontsize=7)
save(fig, "cost_split")
