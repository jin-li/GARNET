"""QR reactor (gapped square fuel modules, solid finder squares) with the SP_N /
SDP_N hierarchy, for comparison with the S_N solution of qr_reactor.py gapfsn.

    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python qr_spn.py run METHOD S    # SP1 SP3 SP5 SDP1 SDP2
    MPLCONFIGDIR=/tmp/garnet-matplotlib python qr_spn.py compare S OUTDIR

Same geometry and C5G7 data as qr_reactor.py (kind "gapfsn"): pure fuel / water
cells, vacuum (coupled Marshak) outer faces, z reflective.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qr_reactor as q  # noqa: E402

METHODS = ("SP1", "SP3", "SP5", "SDP1", "SDP2")


def geometry(s):
    """Material map [x, y] of the gapfsn QR reactor and the fission data."""
    dark = np.load(q.DATA / "qr_modules.npy")
    pm = q.pin_map(dark).T
    n0, n = dark.shape[0], pm.shape[0]
    expanded = np.kron(pm, np.ones((s, s), dtype=np.int64))
    gap = max(1, s // 8)
    inner = np.zeros((s, s), bool)
    inner[gap:s - gap, gap:s - gap] = True
    keep = np.tile(inner, (n, n))
    fpad = np.zeros_like(pm, dtype=bool)
    for (i, j) in ((0, 0), (0, n0 - 7), (n0 - 7, 0)):
        fpad[q.QUIET + j:q.QUIET + j + 7, q.QUIET + i:q.QUIET + i + 7] = True
    keep |= np.kron(fpad, np.ones((s, s), dtype=bool))
    return np.where(keep & (expanded != 2), expanded, 2), n


def run(method, s):
    import garnet
    from garnet import Grid
    from garnet.benchmarks import c5g7
    mmap, n = geometry(s)
    mats, fis = q.materials(True)
    grid = Grid(shape=(n * s, n * s, 1), size=(n * c5g7.PIN_PITCH, n * c5g7.PIN_PITCH, 1.0))
    cls = getattr(garnet, f"{method}EigenSolver")
    t0 = time.perf_counter()
    res = cls(grid, mats, mmap[:, :, None], bc=("vacuum", "vacuum", "reflective"),
              device="cpu").solve(tol_k=1e-7, tol_source=1e-6)
    flux = res.flux_numpy[:, :, :, 0]
    rate = np.einsum("gxy,xyg->xy", flux, np.array(fis)[mmap])
    rate = rate / rate[rate > 0].mean()
    sec = time.perf_counter() - t0
    print(f"{method} s={s}: k = {res.k_eff:.5f}, {sec:.0f} s", flush=True)
    np.savez_compressed(q.DATA / f"qr-gapf-{method}-s{s}.npz", rate=rate, k=res.k_eff, s=s,
                        seconds=sec)


def module_power(rate, s):
    """Per-module fission rate (sum over the module's cells), modules with fuel only."""
    n = rate.shape[0] // s
    m = rate.reshape(n, s, n, s).sum(axis=(1, 3))
    return m


def compare(s, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ref = np.load(q.DATA / f"qr-gapfsn-s{s}.npz")
    pref = module_power(ref["rate"], s)
    fuel = pref > 0
    pref = pref / pref[fuel].mean()
    rows, fields = [], {"S$_N$": ref["rate"]}
    methods = [m for m in METHODS if (q.DATA / f"qr-gapf-{m}-s{s}.npz").exists()]
    for m in methods:
        d = np.load(q.DATA / f"qr-gapf-{m}-s{s}.npz")
        p = module_power(d["rate"], s)
        p = p / p[fuel].mean()
        err = 100 * (p[fuel] / pref[fuel] - 1)
        rows.append(dict(method=m, k=float(d["k"]), dk_pcm=1e5 * (float(d["k"]) - float(ref["k"])),
                         max_err=float(np.abs(err).max()), rms_err=float(np.sqrt(np.mean(err ** 2))),
                         seconds=float(d["seconds"])))
        fields[f"{m[:-1]}$_{m[-1]}$"] = d["rate"]
    summary = dict(reference=dict(method="S_N 2x16", k=float(ref["k"])), rows=rows)
    (outdir / "qr_spn_vs_sn.json").write_text(json.dumps(summary, indent=1))
    print(f"S_N k = {float(ref['k']):.5f}")
    for r in rows:
        print(f"{r['method']:5s} k = {r['k']:.5f} ({r['dk_pcm']:+7.0f} pcm)  module power error "
              f"max {r['max_err']:5.2f} %  RMS {r['rms_err']:5.2f} %  ({r['seconds']:.0f} s)")

    # side-by-side power maps (transparent), shared colour scale, minimal text
    vmax = 1.3 * np.percentile(ref["rate"][ref["rate"] > 0], 99.0)
    for cmap_name in ("magma", "YlGnBu"):
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad((0, 0, 0, 0))
        light = cmap_name == "YlGnBu"
        fig, axs = plt.subplots(2, 3, figsize=(15, 10.6))
        for ax in axs.flat:
            ax.set_axis_off()
        for ax, (lab, f) in zip(axs.flat, fields.items()):
            ax.imshow(np.ma.masked_where(f.T <= 0, f.T), cmap=cmap,
                      vmin=-0.55 * vmax / 1.3 if light else 0, vmax=vmax / 1.3 if light else vmax,
                      interpolation="nearest", origin="upper")
            ax.set_axis_off()
            ax.text(0.5, -0.02, lab, transform=ax.transAxes, ha="center", va="top",
                    fontsize=16, color="0.5")
        fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.04, wspace=0.03, hspace=0.08)
        fig.savefig(outdir / f"qr_reactor_hierarchy_{cmap_name}.png", dpi=200, transparent=True)
        plt.close(fig)

    # module power error maps vs S_N
    fig, axs = plt.subplots(1, len(methods), figsize=(4 * len(methods), 4.4))
    lim = max(r["max_err"] for r in rows)
    for ax, m in zip(axs, methods):
        d = np.load(q.DATA / f"qr-gapf-{m}-s{s}.npz")
        p = module_power(d["rate"], s)
        p = p / p[fuel].mean()
        e = np.where(fuel, 100 * (p / np.where(fuel, pref, 1) - 1), np.nan)
        im = ax.imshow(e.T, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="upper")
        ax.set_axis_off()
        r = next(r for r in rows if r["method"] == m)
        ax.set_title(f"{m}: {r['dk_pcm']:+.0f} pcm, RMS {r['rms_err']:.1f} %", fontsize=11)
    fig.colorbar(im, ax=axs, fraction=0.012, pad=0.01, label="module power vs S$_N$ (%)")
    fig.savefig(outdir / "qr_reactor_hierarchy_error_vs_sn.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]))
    else:
        compare(int(sys.argv[2]), sys.argv[3])
