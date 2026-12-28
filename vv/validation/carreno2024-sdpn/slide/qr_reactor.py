"""A QR code as a C5G7-like reactor: dark modules are fuel pins, light modules water.

    python qr_reactor.py modules QR.png      # sample the module grid, check it decodes
    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python qr_reactor.py sn  S   # pin cylinders, S_N
    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python qr_reactor.py spn S   # homogenized modules, SP3
    python qr_reactor.py plot S_SN S_SPN OUTDIR   # renders + decode test of every image

Each module is one 1.26 cm C5G7 pin cell: UO2 (the three finder squares MOX-8.7%)
in a dark module, C5G7 moderator in a light one, a 4-module water quiet zone
around the code, vacuum outside. Cross sections: garnet.benchmarks.c5g7.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
QUIET = 4


def sample_modules(png):
    import cv2
    im = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    ok, pts = cv2.QRCodeDetector().detect(im)
    assert ok, "no QR code found"
    x0, y0 = pts[0].min(axis=0)
    x1, y1 = pts[0].max(axis=0)
    # module size from the 7-module finder pattern: first light pixel along the top-left row
    row = im[int(y0) + 2, int(x0):int(x1)]
    m = np.argmax(row > 128) / 7.0                        # finder top edge: 7 dark modules
    n = int(round((x1 - x0) / m))
    c = x0 + (np.arange(n) + 0.5) * (x1 - x0) / n
    r = y0 + (np.arange(n) + 0.5) * (y1 - y0) / n
    dark = im[np.ix_(r.astype(int), c.astype(int))] < 128
    return dark


def render_modules(dark, px=10):
    img = np.where(np.kron(dark, np.ones((px, px))), 0, 255).astype(np.uint8)
    return np.pad(img, QUIET * px, constant_values=255)


def decode(img):
    """Decoded text (or '') of a uint8 grey / RGB image."""
    import cv2
    out = []
    for det in (cv2.QRCodeDetector(), getattr(cv2, "QRCodeDetectorAruco", cv2.QRCodeDetector)()):
        try:
            txt, _, _ = det.detectAndDecode(img)
        except cv2.error:
            txt = ""
        out.append(txt or "")
    return next((t for t in out if t), "")


def pin_map(dark):
    """Pin-type map on the padded module grid: 0 = UO2, 1 = MOX-8.7%, 2 = water."""
    n = dark.shape[0]
    pm = np.where(dark, 0, 2)
    for (i, j) in ((0, 0), (0, n - 7), (n - 7, 0)):        # finder squares -> MOX
        sub = pm[i:i + 7, j:j + 7]
        sub[sub == 0] = 1
    return np.pad(pm, QUIET, constant_values=2)


def materials(pin_resolved):
    from garnet.benchmarks import c5g7
    build = c5g7._pure_pin if pin_resolved else c5g7._homogenized_pin
    mats, fis = [], []
    for ch in ("U", "x"):
        m, f = build(ch)
        mats.append(m)
        fis.append(np.asarray(f))
    w = c5g7.C5G7_XS["Water"]
    mats.append(c5g7._material_from_xs("Water", w["total"], w["nu_fission"], w["chi"], w["scatter"]))
    fis.append(np.asarray(w["fission"]))
    return mats, fis


# S_N product quadrature for the gapfsn case: QR_SN_QUAD="n_polar,n_azi" (default 2,16)
NP, NA = (int(v) for v in os.environ.get("QR_SN_QUAD", "2,16").split(","))


def run(kind, s):
    from garnet import Grid, SP3UEigenSolver
    from garnet.benchmarks import c5g7
    dark = np.load(DATA / "qr_modules.npy")
    pm = pin_map(dark).T                                   # [x, y] with x = column
    n0 = dark.shape[0]
    n = pm.shape[0]
    grid = Grid(shape=(n * s, n * s, 1), size=(n * c5g7.PIN_PITCH, n * c5g7.PIN_PITCH, 1.0))
    expanded = np.kron(pm, np.ones((s, s), dtype=np.int64))
    t0 = time.perf_counter()
    if kind == "spn":
        mats, fis = materials(False)
        bc = ("vacuum", "vacuum", "reflective")
        res = SP3UEigenSolver(grid, mats, expanded[:, :, None], bc=bc,
                              device="cpu").solve(tol_k=1e-7, tol_source=1e-6)
        mmap = expanded
        flux = res.flux_numpy[:, :, :, 0]
    if kind == "sn":
        sys.path.insert(0, str(HERE))
        from power_maps import blend                       # volume blend of two Materials
        from garnet.sn import SNTransportSolver
        mats, fis = materials(True)
        frac = np.tile(c5g7.pin_coverage(s), (n, n))
        frac[expanded == 2] = 0.0
        mmap = np.where(frac >= 1 - 1e-9, expanded, 2)
        cache = {}
        for idx in zip(*np.nonzero((frac > 1e-9) & (frac < 1 - 1e-9))):
            key = (int(expanded[idx]), round(float(frac[idx]), 6))
            if key not in cache:
                cache[key] = len(mats)
                mats.append(blend(mats[2], mats[key[0]], key[1]))
                fis.append(key[1] * fis[key[0]] + (1 - key[1]) * fis[2])
            mmap[idx] = cache[key]
        res = SNTransportSolver(grid, mats, mmap, n_polar=2, n_azi=16, bc="vacuum",
                                device="cpu").solve(tol_k=1e-6, tol_source=1e-5)
        flux = np.asarray(res.flux).reshape(len(fis[0]), *mmap.shape)
    if kind in ("gapsn", "gapfsn"):                        # centred square fuel block + water gap
        from garnet.sn import SNTransportSolver
        mats, fis = materials(True)
        gap = max(1, s // 8)                                 # 2 cells per side at s = 16
        inner = np.zeros((s, s), bool)
        inner[gap:s - gap, gap:s - gap] = True
        keep = np.tile(inner, (n, n))
        if kind == "gapfsn":                               # solid finder squares (scannable)
            fpad = np.zeros_like(pm, dtype=bool)
            for (i, j) in ((0, 0), (0, n0 - 7), (n0 - 7, 0)):
                fpad[QUIET + j:QUIET + j + 7, QUIET + i:QUIET + i + 7] = True   # pm is [x, y]
            keep |= np.kron(fpad, np.ones((s, s), dtype=bool))
        mmap = np.where(keep & (expanded != 2), expanded, 2)
        res = SNTransportSolver(grid, mats, mmap, n_polar=NP, n_azi=NA, bc="vacuum",
                                device="cpu").solve(tol_k=1e-6, tol_source=1e-5)
        flux = np.asarray(res.flux).reshape(len(fis[0]), *mmap.shape)
    if kind == "sqsn":                                     # whole module = fuel, S_N
        from garnet.sn import SNTransportSolver
        mats, fis = materials(True)
        mmap = expanded
        res = SNTransportSolver(grid, mats, mmap, n_polar=2, n_azi=16, bc="vacuum",
                                device="cpu").solve(tol_k=1e-6, tol_source=1e-5)
        flux = np.asarray(res.flux).reshape(len(fis[0]), *mmap.shape)
    rate = np.einsum("gxy,xyg->xy", flux, np.array(fis)[mmap])
    rate = rate / rate[rate > 0].mean()
    print(f"{kind} s={s}: {rate.shape} cells, {len(mats)} materials, k = {res.k_eff:.5f}, "
          f"{time.perf_counter() - t0:.0f} s", flush=True)
    tag = "" if (NP, NA) == (2, 16) else f"-q{NP}x{NA}"     # quadrature study (gapfsn only)
    np.savez_compressed(DATA / f"qr-{kind}-s{s}{tag}.npz", rate=rate, k=res.k_eff, s=s,
                        n_polar=NP, n_azi=NA)


def plot(s_sn, s_spn, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fields = {"sn": np.load(DATA / f"qr-sn-s{s_sn}.npz")["rate"],
              "spn": np.load(DATA / f"qr-spn-s{s_spn}.npz")["rate"]}
    cmaps = ("magma", "inferno", "viridis", "cividis", "YlOrRd", "YlGnBu", "Blues", "BuPu")
    results = []
    for kind, field in fields.items():
        for name in cmaps:
            cmap = plt.get_cmap(name).copy()
            cmap.set_bad((0, 0, 0, 0))
            vmax = np.percentile(field[field > 0], 99.0)
            # Start light colormaps at 35 % so the weakest fuel stays darker than
            # water (transparent); dark-low colormaps already are.
            light = name in ("YlOrRd", "YlGnBu", "Blues", "BuPu")
            vmin = -0.55 * vmax if light else 0.0
            if not light:
                vmax *= 1.3          # keep the hottest fuel off the near-white top end
            fig = plt.figure(figsize=(6, 6))
            ax = fig.add_axes((0, 0, 1, 1))
            ax.imshow(np.ma.masked_where(field.T <= 0, field.T), cmap=cmap, vmin=vmin,
                      vmax=vmax, interpolation="antialiased", origin="upper")
            ax.set_axis_off()
            png = outdir / f"qr_reactor_{kind}_{name}.png"
            fig.savefig(png, dpi=200, transparent=True)
            plt.close(fig)
            # decode test on white and on black backgrounds
            import cv2
            rgba = cv2.imread(str(png), cv2.IMREAD_UNCHANGED).astype(float)
            a = rgba[..., 3:4] / 255.0
            verdict = {}
            for bg_name, bg in (("white", 255.0), ("black", 0.0)):
                comp = (rgba[..., :3] * a + bg * (1 - a)).astype(np.uint8)
                if bg == 0.0:                        # a white quiet zone around it
                    comp = cv2.copyMakeBorder(comp, 60, 60, 60, 60, cv2.BORDER_CONSTANT,
                                              value=(255, 255, 255))
                hits = 0
                for width in (400, 700, 1200):      # phone-like to full resolution
                    h = int(comp.shape[0] * width / comp.shape[1])
                    hits += bool(decode(cv2.resize(comp, (width, h), interpolation=cv2.INTER_AREA)))
                verdict[bg_name] = hits
            results.append((kind, name, verdict))
            print(f"{kind:4s} {name:8s} decodes at {verdict['white']}/3 sizes on white, "
                  f"{verdict['black']}/3 on black", flush=True)
    return results


def plot_hires(kind, s, outdir, cmaps=("magma", "inferno", "viridis", "cividis", "YlOrRd",
                                         "YlGnBu", "Blues", "BuPu"), px=4800):
    """Square-module renders at px x px (transparent), each decode-tested."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cv2
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    field = np.load(DATA / f"qr-{kind}-s{s}.npz")["rate"]
    for name in cmaps:
        cmap = plt.get_cmap(name).copy()
        cmap.set_bad((0, 0, 0, 0))
        vmax = np.percentile(field[field > 0], 99.0)
        light = name in ("YlOrRd", "YlGnBu", "Blues", "BuPu")
        vmin = -0.55 * vmax if light else 0.0
        if not light:
            vmax *= 1.3
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.imshow(np.ma.masked_where(field.T <= 0, field.T), cmap=cmap, vmin=vmin, vmax=vmax,
                  interpolation="nearest", origin="upper")
        ax.set_axis_off()
        png = outdir / f"qr_reactor_{kind}_{name}.png"
        fig.savefig(png, dpi=px / 8, transparent=True)
        plt.close(fig)
        rgba = cv2.imread(str(png), cv2.IMREAD_UNCHANGED).astype(float)
        a = rgba[..., 3:4] / 255.0
        comp = (rgba[..., :3] * a + 255.0 * (1 - a)).astype(np.uint8)
        hits = sum(bool(decode(cv2.resize(comp, (w, w), interpolation=cv2.INTER_AREA)))
                   for w in (400, 700, 1200, 2400))
        print(f"{name:8s} decodes at {hits}/4 sizes on white", flush=True)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "modules":
        dark = sample_modules(sys.argv[2])
        txt = decode(render_modules(dark))
        print(dark.shape, "re-rendered module grid decodes to:", repr(txt))
        assert txt, "sampled grid does not decode"
        np.save(DATA / "qr_modules.npy", dark)
    elif what == "plothires":
        plot_hires(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif what == "plot":
        plot(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        run(what, int(sys.argv[2]))
