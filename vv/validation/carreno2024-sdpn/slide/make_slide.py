"""One-slide C5G7 figure from the stored Carreno-2024 V&V data (no reruns).

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_slide.py

(a) GARNET pin-resolved SP3 pin powers (6.0 M cells, one GH200),
(b) their error against the NEA MCNP reference,
(c) one GH200 against one CPU core, 2-D and extruded 3-D C5G7.
Writes c5g7_slide.png (300 dpi) and c5g7_slide.pdf next to this script.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"

run = json.loads((DATA / "runs-gh200/c5g7-pin-SP3-marshak-s48.json").read_text())["runs"][0]
P = np.array(run["pin_powers"], float)
nea = json.loads((DATA / "nea-c5g7-mcnp-pin-powers.json").read_text())
ref = np.array(nea["pin_powers"], float)
summ = json.loads((DATA / "summary.json").read_text())
pins = summ["c5g7"]["pin_powers"]
perf = summ["performance"]["c5g7"]

fuel = ref > 0
err = np.full(P.shape, np.nan)
err[fuel] = 100 * (P[fuel] / ref[fuel] - 1)

# Palette: validated default instance (dataviz references/palette.md).
TEXT, TEXT2, GRID = "#1f1f1f", "#5e5e5e", "#d9d9d9"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SERIES = {"SP1": "#257de0", "SP3": "#f47230", "SDP1": "#00b894", "SDP3": "#f2a600"}
LABEL = {"SP1": "SP$_1$ (diffusion)", "SP3": "SP$_3$", "SDP1": "SDP$_1$", "SDP3": "SDP$_3$"}
seq = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
seq.set_bad("#f4f4f4")
div = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f5a0a0", "#c62f30"])
div.set_bad("#f4f4f4")

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12.5, "axes.labelsize": 11,
                     "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.edgecolor": GRID, "font.family": "DejaVu Sans"})

fig = plt.figure(figsize=(13.33, 4.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.42, left=0.02, right=0.985,
                      top=0.86, bottom=0.14)


def core_map(ax, data, cmap, vmin, vmax, title, cbar_label):
    shown = np.where(fuel, data, np.nan)[:34, :34]          # fuel assemblies only
    im = ax.imshow(shown, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax,
                   extent=(0, 34, 0, 34), interpolation="nearest")
    for x in (17,):
        ax.axvline(x, color="white", lw=2.0)
        ax.axhline(x, color="white", lw=2.0)
    for (cx, cy, lab) in ((8.5, 8.5, "UO$_2$"), (25.5, 8.5, "MOX"), (8.5, 25.5, "MOX"),
                          (25.5, 25.5, "UO$_2$")):
        ax.text(cx, cy, lab, ha="center", va="center", fontsize=10, color=TEXT,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", pad=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.set_label(cbar_label, color=TEXT2)
    return ax


ax = fig.add_subplot(gs[0])
core_map(ax, P, seq, 0.2, 2.55, "(a) Pin powers, SP$_3$, 6.0 M cells", "relative pin power")

ax = fig.add_subplot(gs[1])
core_map(ax, err, div, -3, 3, "(b) Error vs MCNP reference", "pin power error (%)")
sp3 = pins["SP3"]
ax.text(0, -2.2, f"mean |error| {sp3['avg']:.2f} %   max {sp3['max_abs']:.1f} %   "
        f"(diffusion: {pins['SP1']['avg']:.2f} %)", fontsize=9.5, color=TEXT2, va="top")

ax = fig.add_subplot(gs[2])
best = None
for m in ("SP1", "SP3", "SDP1", "SDP3"):
    pts = [p for p in perf[m]["points"] if p["speedup"]]
    for dim, mk, fill in ((1, "o", True), (2, "^", False)):
        sel = [p for p in pts if (p.get("nz", 1) == 1) == (dim == 1)]
        if not sel:
            continue
        sel.sort(key=lambda p: p["unknowns"])
        x = [p["unknowns"] for p in sel]
        y = [p["speedup"] for p in sel]
        ax.plot(x, y, "-", color=SERIES[m], lw=2, alpha=0.9 if dim == 1 else 0.6)
        ax.plot(x, y, mk, ms=8, color=SERIES[m], mfc=SERIES[m] if fill else "white",
                mew=2, mec=SERIES[m], label=LABEL[m] if dim == 1 else None)
        for p in sel:
            if best is None or p["speedup"] > best[1]["speedup"]:
                best = (m, p)
ax.axhline(1, color=TEXT2, lw=1, ls=":")
ax.text(1.0e8, 1.15, "break-even", fontsize=8.5, color=TEXT2, ha="center")
ax.set(xscale="log", yscale="log", xlabel="unknowns", ylabel="speedup (×)")
ax.set_ylim(0.5, 1500)
ax.grid(True, which="major", color=GRID, lw=0.6)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("(c) One GH200 vs one CPU core", loc="left", pad=8)
m, p = best
ax.annotate(f"{p['speedup']:.0f}×: {p['cpu'] / 3600:.1f} h → {p['gpu']:.0f} s\n"
            f"(3-D, {p['unknowns'] / 1e6:.0f} M unknowns)",
            xy=(p["unknowns"], p["speedup"]), xytext=(1.2e7, 470), fontsize=9.5, color=TEXT,
            arrowprops=dict(arrowstyle="-", color=TEXT2, lw=1))
h1 = ax.plot([], [], "o", color=TEXT2, ms=7, label="2-D (filled)")[0]
h2 = ax.plot([], [], "^", color=TEXT2, mfc="white", mew=2, ms=7, label="3-D extruded (open)")[0]
ax.legend(loc="upper left", fontsize=9, frameon=False, ncol=1, bbox_to_anchor=(0.0, 1.0))

fig.savefig(HERE / "c5g7_slide.png", dpi=300)
fig.savefig(HERE / "c5g7_slide.pdf")
print("best", m, p["unknowns"], p["speedup"], p["cpu"], p["gpu"])
