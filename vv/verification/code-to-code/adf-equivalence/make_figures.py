"""Figures, tables and number macros of the ADF / equivalence report, from data/
and the stored CPU records in ../../../studies/adf-gh200

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)
GH = R.root.parent / "adf-gh200"
S1 = R.load_json("slab1g.json")
S2 = R.load_json("slab2g.json")
DAL = R.load_json("dallosso.json")
BER = R.load_json("bernal.json")
CS2 = R.load_json("colorset_s2.json")
STORED = {}
for name in ("colorset-cpu-s2-s4.json", "colorset-cpu-s8-s16.json"):
    for st in json.loads((GH / name).read_text())["studies"]:
        STORED[(st["layout"], st["cells_per_pin"])] = st
STORED_LIB = {}
for name in ("colorset-cpu-s2-s4.json", "colorset-cpu-s8-s16.json"):
    for lib in json.loads((GH / name).read_text())["libraries"]:
        STORED_LIB[lib["cells_per_pin"]] = lib
CONTRAST = json.loads((GH / "contrast-r6-cpu.json").read_text())
PROV = S1["provenance"]
LAYOUTS = ("checker2", "checker3", "island3")


def ord_col(h, e):
    return [""] + [vv.f(p, 2) for p in vv.observed_order(h, e)]


# ------------------------------------------------------------ pytest table
root = ET.parse(R.data / "pytest.xml").getroot()
per = defaultdict(lambda: dict(n=0, fail=0, skip=0, t=0.0))
for tc in root.iter("testcase"):
    f = tc.get("classname").split(".")[-1]
    d = per[f]
    d["n"] += 1
    d["t"] += float(tc.get("time", 0))
    if tc.find("failure") is not None or tc.find("error") is not None:
        d["fail"] += 1
    elif tc.find("skipped") is not None:
        d["skip"] += 1
rows = [[f"\\code{{{vv.tex_escape(f)}.py}}", d["n"], d["n"] - d["fail"] - d["skip"], d["fail"], d["skip"],
         f"{d['t']:.1f}"] for f, d in per.items()]
tot = {k: sum(d[k] for d in per.values()) for k in ("n", "fail", "skip", "t")}
rows.append(["\\textbf{total}", tot["n"], tot["n"] - tot["fail"] - tot["skip"], tot["fail"], tot["skip"],
             f"{tot['t']:.1f}"])
R.table("pytest.tex", "|l|r|r|r|r|r|", ["test file", "tests", "passed", "failed", "skipped", "CPU (s)"], rows)
R.number("nTests", tot["n"])
R.number("nPassed", tot["n"] - tot["fail"] - tot["skip"])
R.number("nFailed", tot["fail"])
R.number("nSkipped", tot["skip"])

# --------------------------------------------------------- one-group slab
het = S1["heterogeneous_fv"]
rows = [[f"{r['h']:g}", f"{r['k']:.9f}", vv.f(r["err_pcm"], 3), o, f"{r['cpu_seconds']:.2f}"]
        for r, o in zip(het, ord_col([r["h"] for r in het], [r["err_pcm"] for r in het]))]
R.table("slab1g_het.tex", "|r|r|r|r|r|", ["$h$ (cm)", "$k$ (6-layer FV)", "$\\Delta k$ (pcm)", "order",
                                          "CPU (s)"], rows)


def slab_rows(runs):
    by = defaultdict(dict)
    for r in runs:
        by[r["refinement"]][r["reference_factors"]] = r
    out = []
    for n, d in sorted(by.items()):
        off, on = d[False], d[True]
        out.append([n, f"{off['k']:.8f}", vv.f(off["delta_k_pcm"], 0),
                    f"{100 * off['region_flux_max_relative_error']:.2f}",
                    f"{on['k']:.8f}", vv.e(abs(on["delta_k_pcm"]), 1),
                    vv.e(on["region_flux_max_relative_error"], 1), vv.e(on["current_max_abs_error"], 1),
                    vv.e(on["relative_eigen_residual"], 1),
                    f"{off['cpu_seconds']:.2f} / {on['cpu_seconds']:.2f}"])
    return out


hdr = ["cells/region", "$k$, no ADF", "$\\Delta k$ (pcm)", "flux err (\\%)", "$k$, ref.\\ ADF",
       "$|\\Delta k|$ (pcm)", "flux err (rel.)", "$|\\Delta J|$", "residual", "CPU (s)"]
R.table("slab1g.tex", "|r|r|r|r|r|r|r|r|r|r|", hdr, slab_rows(S1["runs"]), size="\\small")
rows = [[r["refinement"], f"({vv.f(r['factors'][0][1], 5)}, {vv.f(r['factors'][1][0], 5)})",
         f"({vv.f(r['factors'][1][1], 5)}, {vv.f(r['factors'][2][0], 5)})"]
        for r in S1["runs"] if r["reference_factors"]]
R.table("slab1g_factors.tex", "|r|c|c|", ["cells/region", "interface 1: $(f_L, f_R)$",
                                          "interface 2: $(f_L, f_R)$"], rows)
R.number("slabK", f"{S1['reference']['k']:.10f}")
R.number("slabMaxAdf", vv.e(max(abs(r["delta_k_pcm"]) for r in S1["runs"] if r["reference_factors"]), 0))
R.number("slabNoAdf", vv.f(min(r["delta_k_pcm"] for r in S1["runs"] if not r["reference_factors"]), 0))
R.number("slabHetOrder", vv.f(vv.observed_order([r["h"] for r in het], [r["err_pcm"] for r in het])[-1], 2))

# --------------------------------------------------------- two-group slab
het = S2["heterogeneous_fv"]
rows = [[f"{r['h']:g}", f"{r['k']:.9f}", vv.f(r["err_pcm"], 3), o, f"{r['cpu_seconds']:.2f}"]
        for r, o in zip(het, ord_col([r["h"] for r in het], [r["err_pcm"] for r in het]))]
R.table("slab2g_het.tex", "|r|r|r|r|r|", ["$h$ (cm)", "$k$ (6-layer FV)", "$\\Delta k$ (pcm)", "order",
                                          "CPU (s)"], rows)
rows = slab_rows(S2["runs"])
for d in reversed(S2["inadmissible"]):
    rows.insert(0, [d["n"], "", "", "", "\\multicolumn{6}{l|}{" +
                    ("no positive factor exists (negative homogeneous trace)" if not d["admissible"]
                     else "admissible") + "}"])
    rows[0] = rows[0][:5]
R.table("slab2g.tex", "|r|r|r|r|r|r|r|r|r|r|", hdr, rows, size="\\small")
R.number("slabTwoK", f"{S2['reference_k']:.10f}")
R.number("slabTwoMaxAdf", vv.e(max(abs(r["delta_k_pcm"]) for r in S2["runs"] if r["reference_factors"]), 0))

# ------------------------------------------------------------- Dall'Osso
pub = DAL["published_k"]
rows = [[f"{r['dx_cm']:.5f}", f"{r['k']:.8f}", vv.f(r["delta_k_pcm"], 1),
         vv.f(1e5 * (r["k"] - DAL["shooting_k"]), 3), vv.e(r["relative_eigen_residual"], 1),
         f"{r['cpu_seconds']:.2f}"] for r in DAL["runs"]]
rows.append(["shooting", f"{DAL['shooting_k']:.8f}", vv.f(1e5 * (DAL["shooting_k"] - pub), 1), "0", "",
             f"{DAL['shooting_seconds']:.2f}"])
R.table("dallosso.tex", "|r|r|r|r|r|r|", ["$\\Delta x$ (cm)", "$k$ (heterogeneous)",
                                         "vs paper $1.04125$ (pcm)", "vs shooting (pcm)", "residual",
                                         "CPU (s)"], rows)
rows = []
for d in DAL["reference_factors"]:
    off, on = d["runs"]
    rows.append([f"{0.525 / d['refinement']:g}", f"{d['fine_reference_k']:.8f}", f"{off['k']:.8f}",
                 vv.f(off["delta_k_pcm"], 1), f"{100 * off['max_region_flux_relative_error']:.2f}",
                 f"{on['k']:.8f}", vv.e(abs(on["delta_k_pcm"]), 1),
                 vv.e(on["max_region_flux_relative_error"], 1),
                 vv.e(on["max_interface_current_absolute_error"], 1), f"{d['cpu_seconds']:.1f}"])
R.table("dallosso_ref.tex", "|r|r|r|r|r|r|r|r|r|r|",
        ["$\\Delta x$", "$k$ het.", "$k$ hom., no DF", "$\\Delta k$ (pcm)", "flux err (\\%)",
         "$k$ hom., ref.\\ DF", "$|\\Delta k|$ (pcm)", "flux err", "$|\\Delta J|$", "CPU (s)"], rows,
        size="\\small")
R.number("dalGap", vv.f(DAL["runs"][-1]["delta_k_pcm"], 1))
R.number("dalShoot", f"{DAL['shooting_k']:.8f}")

# ---------------------------------------------------------------- Bernal
runs = BER["runs"]
lat = {(r["refinement"], r["adf"]): r for r in runs if not r["axial_factors"]}
axl = {r["refinement"]: r for r in runs if r["axial_factors"]}
# ladder past r = 6 (run_bernal_ladder.py, data/bernal_ladder/r<r>.json; r = 7 rerun too)
LADDER, LADDER_PROV, TIGHT = {}, None, {}
for p in sorted((R.data / "bernal_ladder").glob("r*.json"), key=lambda p: p.name):
    d = json.loads(p.read_text())
    if p.stem.endswith("_tight"):
        for r in d["runs"]:
            TIGHT[(r["refinement"], r["adf"])] = r
        continue
    LADDER_PROV = LADDER_PROV or d["provenance"]
    for r in d["runs"]:
        if (r["refinement"], r["adf"]) not in lat:
            lat[(r["refinement"], r["adf"])] = r
            LADDER[(r["refinement"], r["adf"])] = r


def dpcm(k, ref):
    """Delta = 1e5 (k - k_ref), the benchmark skill's convention (not relative)."""
    return 1e5 * (k - ref)


def richardson(rs, key):
    """Observed order p and limit of f(r) = f_inf + C r^-p through three refinements
    (h = 1/r, any ratios); nan when the three points are not monotone."""
    from scipy.optimize import brentq
    f = [key(n) for n in rs]
    a = (f[0] - f[1]) / (f[1] - f[2])
    g = lambda p: (rs[0] ** -p - rs[1] ** -p) / (rs[1] ** -p - rs[2] ** -p) - a  # noqa: E731
    try:
        p = brentq(g, 0.05, 8.0)
    except ValueError:
        return float("nan"), float("nan")
    return p, f[2] - (f[1] - f[2]) / (rs[1] ** -p - rs[2] ** -p) * rs[2] ** -p


def richardson_p2(r2, key):
    """Limit assuming second order from the two finest refinements."""
    f = [key(n) for n in r2]
    return f[1] + (f[1] - f[0]) / ((r2[1] / r2[0]) ** 2 - 1.0)


def worth(n):
    return 1e5 * (lat[(n, True)]["k_eff"] - lat[(n, False)]["k_eff"])


koff = lambda n: lat[(n, False)]["k_eff"]  # noqa: E731
kon = lambda n: lat[(n, True)]["k_eff"]  # noqa: E731
RICH = []
for trip in ((3, 6, 12), (4, 8, 16), (6, 8, 10), (8, 10, 12), (10, 12, 14), (12, 14, 16), (14, 16, 20)):
    if all((n, a) in lat for n in trip for a in (False, True)):
        p_off, k_off = richardson(trip, koff)
        p_on, k_on = richardson(trip, kon)
        p_w, w_inf = richardson(trip, worth)
        RICH.append(dict(trip="--".join(map(str, trip)), p_off=p_off, k_off=k_off, p_on=p_on, k_on=k_on,
                         p_w=p_w, w=w_inf))
nmax = max(k[0] for k in lat)
_both = sorted(n for n in {k[0] for k in lat} if (n, False) in lat and (n, True) in lat)
pair = tuple(_both[-2:])          # the two finest refinements (14-16, or 16-20 with r = 20)
if all((n, a) in lat for n in pair for a in (False, True)):
    RICH.append(dict(trip=f"{pair[0]}--{pair[1]}, $p{{=}}2$", p_off=2.0, k_off=richardson_p2(pair, koff),
                     p_on=2.0, k_on=richardson_p2(pair, kon), p_w=2.0, w=richardson_p2(pair, worth)))
rows = []
for n in sorted({k[0] for k in lat}):
    off, on = lat[(n, False)], lat[(n, True)]
    rows.append([n, f"{on['active_cells']:,}".replace(",", "\\,"), f"{off['k_eff']:.6f}",
                 vv.f(dpcm(off["k_eff"], BER["valkin"]), 1), f"{on['k_eff']:.6f}",
                 vv.f(dpcm(on["k_eff"], BER["valkin"]), 1), vv.f(dpcm(on["k_eff"], BER["parcs"]), 1), vv.f(1e5 * (on["k_eff"] - off["k_eff"]), 1),
                 f"{axl[n]['k_eff']:.6f}" if n in axl else "",
                 f"{on['outer_iterations']} / {on['inner_iterations']}",
                 f"{off['solve_seconds']:.1f} / {on['solve_seconds']:.1f}"])
R.table("bernal.tex", "|r|r|r|r|r|r|r|r|r|r|r|",
        ["$r$", "active cells", "$k$, ADF off", "vs VALKIN", "$k$, ADF on", "vs VALKIN", "vs PARCS",
         "ADF worth", "$k$, +axial ADF", "outers / inners (on)", "CPU (s) off / on"], rows,
        size="\\footnotesize")
fin = lat[(max(k[0] for k in lat), True)]
R.number("berFinest", vv.f(dpcm(fin["k_eff"], BER["valkin"]), 1))
R.number("berFinestParcs", vv.f(dpcm(fin["k_eff"], BER["parcs"]), 1))
R.number("berFinestOff", vv.f(dpcm(lat[(nmax, False)]["k_eff"], BER["valkin"]), 1))
R.number("berR", fin["refinement"])
R.number("berWorthFin", vv.f(worth(fin["refinement"]), 1))
R.number("berLadderDate", LADDER_PROV["date"][:10] if LADDER_PROV else "n/a")
R.number("berLadderCommit", LADDER_PROV["commit"] if LADDER_PROV else "n/a")
R.number("berLadderMax", max((k[0] for k in LADDER), default=6))
rows = []
fmt = lambda v, nd: "--" if v != v else vv.f(v, nd)  # noqa: E731
for x in RICH:
    rows.append([x["trip"], fmt(x["p_off"], 2), "--" if x["k_off"] != x["k_off"] else f"{x['k_off']:.6f}",
                 fmt(dpcm(x["k_off"], BER["valkin"]), 1), fmt(x["p_on"], 2),
                 "--" if x["k_on"] != x["k_on"] else f"{x['k_on']:.6f}", fmt(dpcm(x["k_on"], BER["valkin"]), 1),
                 fmt(dpcm(x["k_on"], BER["parcs"]), 1), fmt(x["p_w"], 2), fmt(x["w"], 1)])
R.table("bernal_rich.tex", "|l|r|r|r|r|r|r|r|r|r|",
        ["$r$ points", "$p$ off", "$k_\\infty$ off", "vs VALKIN", "$p$ on", "$k_\\infty$ on", "vs VALKIN",
         "vs PARCS", "$p$ worth", "worth$_\\infty$"], rows, size="\\footnotesize")
fit, p2 = RICH[-2], RICH[-1]  # finest three-point fit and the p = 2 pair
R.number("berFitTrip", fit["trip"])
R.number("berPoff", vv.f(fit["p_off"], 2))
R.number("berPon", vv.f(fit["p_on"], 2))
R.number("berPw", vv.f(fit["p_w"], 2))
lo_hi = lambda a, b: f"{vv.f(min(a, b), 1)} to {vv.f(max(a, b), 1)}"  # noqa: E731
R.number("berLimOff", lo_hi(dpcm(fit["k_off"], BER["valkin"]), dpcm(p2["k_off"], BER["valkin"])))
R.number("berLimOn", lo_hi(dpcm(fit["k_on"], BER["valkin"]), dpcm(p2["k_on"], BER["valkin"])))
R.number("berLimOnParcs", lo_hi(dpcm(fit["k_on"], BER["parcs"]), dpcm(p2["k_on"], BER["parcs"])))
R.number("berLimW", lo_hi(fit["w"], p2["w"]))
R.number("berErrOff", vv.f(abs(dpcm(lat[(nmax, False)]["k_eff"], fit["k_off"])), 0))
R.number("berErrOn", vv.f(abs(dpcm(lat[(nmax, True)]["k_eff"], fit["k_on"])), 0))
R.number("berErrW", vv.f(abs(worth(nmax) - fit["w"]), 1))
R.number("berWallFin", f"{(lat[(nmax, False)]['solve_seconds'] + lat[(nmax, True)]['solve_seconds']) / 60:.0f}")
if TIGHT:
    R.number("berTightDk", vv.e(max(abs(t["k_eff"] - lat[k]["k_eff"]) for k, t in TIGHT.items()), 1))
    R.number("berTightR", next(iter(TIGHT))[0])

# factor contrast (stored, r = 6, CPU)
groups = defaultdict(list)
for r in CONTRAST["rows"]:
    groups[r["variant"]].append(r)
rows = []
for v, rs in groups.items():
    ks = [r["k_eff"] for r in rs if not r.get("failed")]
    g = {(r["linear_solver"], r["precond_degree"]): r for r in rs}
    rows.append([vv.tex_escape(v).replace("^", "\\^{}").replace("<=", "$\\le$"), f"{len(ks)}/{len(rs)}", vv.e(max(ks) - min(ks), 1),
                 f"{g[('gmres', 0)]['inner_iterations']} / {g[('gmres', 3)]['inner_iterations']}",
                 f"{g[('bicgstab', 0)]['inner_iterations']} / {g[('bicgstab', 3)]['inner_iterations']}",
                 f"{min(r['outer_iterations'] for r in rs)}--{max(r['outer_iterations'] for r in rs)}",
                 f"{min(r['solve_seconds'] for r in rs):.1f}--{max(r['solve_seconds'] for r in rs):.1f}"])
R.table("contrast.tex", "|l|r|r|r|r|r|r|",
        ["factors", "converged", "max $|\\Delta k|$", "GMRES inners (deg.\\ 0 / 3)",
         "BiCGStab inners (0 / 3)", "outers", "CPU (s)"], rows, size="\\small")
c_t1 = [r for r in CONTRAST["rows"] if r["variant"] == "table^1" and r["linear_solver"] == "gmres"
        and r["precond_degree"] == 0][0]
c_t0 = [r for r in CONTRAST["rows"] if r["variant"] == "table^0" and r["linear_solver"] == "gmres"
        and r["precond_degree"] == 0][0]


def match(a, b):
    d = abs(a - b)
    return vv.e(d, 1) if d > 0 else "0"


R.number("contrastKMatch", match(c_t1["k_eff"], lat[(6, True)]["k_eff"]))
R.number("contrastKMatchOff", match(c_t0["k_eff"], lat[(6, False)]["k_eff"]))
R.number("berWorth", vv.f(1e5 * (lat[(6, True)]["k_eff"] - lat[(6, False)]["k_eff"]), 0))
R.number("berWorthTwo", vv.f(1e5 * (lat[(2, True)]["k_eff"] - lat[(2, False)]["k_eff"]), 0))
R.number("contrastDate", CONTRAST["environment"]["started"][:10])

# --------------------------------------------------------------- colorset
lib_rows = []
fresh_lib = CS2["library"]
for s in sorted(STORED_LIB):
    L = STORED_LIB[s]
    lib_rows.append([s, "stored", f"{L['U']['k_inf']:.7f}", f"{L['M']['k_inf']:.7f}",
                     f"{L['U']['adf'][5][0]:.3f} / {L['U']['adf'][6][0]:.3f}",
                     f"{L['M']['adf'][5][0]:.3f} / {L['M']['adf'][6][0]:.3f}"])
lib_rows.insert(1, [2, "rerun", f"{fresh_lib['U']['k_inf']:.7f}", f"{fresh_lib['M']['k_inf']:.7f}",
                    f"{fresh_lib['U']['adf'][5][0]:.3f} / {fresh_lib['U']['adf'][6][0]:.3f}",
                    f"{fresh_lib['M']['adf'][5][0]:.3f} / {fresh_lib['M']['adf'][6][0]:.3f}"])
R.table("colorset_lib.tex", "|r|l|r|r|r|r|", ["$s$", "record", "UO$_2$ $k_\\infty$", "MOX $k_\\infty$",
                                              "UO$_2$ ADF g6 / g7", "MOX ADF g6 / g7"], lib_rows)

# fresh rerun vs stored s = 2
dk_max = 0.0
for st in CS2["studies"]:
    old = STORED[(st["layout"], 2)]
    dk_max = max(dk_max, abs(st["k_ref"] - old["k_ref"]))
    for a, b in zip(st["rows"], old["rows"]):
        if "k_eff" in a and "k_eff" in b:
            dk_max = max(dk_max, abs(a["k_eff"] - b["k_eff"]))
R.number("rerunDk", vv.e(dk_max, 1))

# isolated-assembly homogenization keeps k_inf: library k_inf vs fine assembly k_inf is exact by
# construction; the per-layout table below is the s = 16 converged reference (stored) plus fresh s = 2.
CASES = ("library XS, no ADF", "library XS + ADF", "reference XS, no DF", "reference XS + DF")


def layout_table(st):
    rows = []
    for r in st["rows"]:
        if r.get("admissible") is False:
            rows.append([vv.tex_escape(r["case"]), r["nodes"],
                         "\\multicolumn{6}{l|}{inadmissible: min.\\ trace ratio " +
                         vv.f(r["min_trace_ratio"], 2) + "}"])
            continue
        rows.append([vv.tex_escape(r["case"]), r["nodes"], f"{r['k_eff']:.7f}", vv.f(r["dpcm"], 1),
                     f"{r['power_max_pct']:.2f}", f"{r['power_rms_pct']:.2f}", f"{r['current_max_rel']:.3f}",
                     f"{r['outer_iterations']} / {r['inner_iterations']}"])
    return rows


for lay in LAYOUTS:
    st = STORED[(lay, 16)]
    R.table(f"colorset_{lay}.tex", "|l|r|r|r|r|r|r|r|",
            ["case", "$N$", "$k$", "$\\Delta k$ (pcm)", "$P_{\\max}$ (\\%)", "$P_{\\rm rms}$ (\\%)",
             "$J_{\\max}$", "outers / inners"], layout_table(st), size="\\small")
    R.number("kref" + lay.replace("2", "Two").replace("3", "Three"), f"{st['k_ref']:.7f}")
    R.number("fine" + lay.replace("2", "Two").replace("3", "Three"), f"{st['fine_cells']:,}".replace(",", "\\,"))

rows = []
for lay in LAYOUTS:
    for s in (2, 4, 8, 16):
        st = STORED[(lay, s)]
        g = {(r["case"], r["nodes"]): r for r in st["rows"]}
        off, on, eq = g[(CASES[0], 17)], g[(CASES[1], 17)], g[(CASES[3], 17)]
        rows.append([lay if s == 2 else "", s, f"{st['k_ref']:.7f}",
                     f"{vv.f(off['dpcm'], 1)} $\\to$ {vv.f(on['dpcm'], 1)}",
                     f"{off['power_max_pct']:.2f} $\\to$ {on['power_max_pct']:.2f}",
                     f"{off['power_rms_pct']:.2f} $\\to$ {on['power_rms_pct']:.2f}",
                     f"{off['current_max_rel']:.3f} $\\to$ {on['current_max_rel']:.3f}",
                     vv.e(abs(eq["dpcm"]), 0) if eq["dpcm"] != 0 else "0", f"{st['fine_seconds']:.0f}"])
R.table("colorset_n17.tex", "|l|r|r|r|r|r|r|r|r|",
        ["layout", "$s$", "$k_{\\rm ref}$", "$\\Delta k$ (pcm)", "$P_{\\max}$ (\\%)", "$P_{\\rm rms}$ (\\%)",
         "$J_{\\max}$", "ref.\\ XS+DF $|\\Delta k|$", "fine CPU (s)"], rows, size="\\small")
eq_max = max(abs({(r["case"], r["nodes"]): r for r in STORED[(lay, s)]["rows"]}[(CASES[3], 17)]["dpcm"])
             for lay in LAYOUTS for s in (2, 4, 8, 16))
R.number("eqMax", vv.e(eq_max, 0))
R.number("runDate", PROV["date"][:10])
R.number("runCommit", PROV["commit"])
R.write_numbers()

# ---------------------------------------------------------------- figures
P = S1["profile"]
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.5), gridspec_kw=dict(width_ratios=[1.45, 1]))
ax = axs[0]
# same normalization as the homogenized fluxes: region averages summed to the reference
scale = 1.0
ax.plot(P["x"], np.array(P["phi"]) * scale, "k-", lw=1.1, label="heterogeneous (exact)")
H = {(h["n"], h["adf"]): h for h in S1["homogenized"]}
for (n, on), c, lab in (((8, False), vv.C["blue"], "homogenized, no ADF, 8 cells/region"),
                        ((8, True), vv.C["red"], "homogenized + ref. ADF, 8 cells/region"),
                        ((1, True), vv.C["green"], "homogenized + ref. ADF, 1 cell/region")):
    h = H[(n, on)]
    x = np.array(h["x"])
    w = 30.0 / len(x)
    edges = np.r_[x - w / 2, x[-1] + w / 2]
    ax.stairs(h["flux"], edges, color=c, lw=1.2, label=lab)
for xb in (10, 20):
    ax.axvline(xb, color="0.5", lw=0.6, ls=":")
ref_avg = S1["reference"]["region_flux"]
for i, a in enumerate(ref_avg):
    ax.plot([10 * i, 10 * i + 10], [a, a], color="0.4", lw=0.8, ls="--",
            label="reference region average" if i == 0 else None)
ax.set(xlabel="$x$ (cm)", ylabel="flux (normalized)", title="One-group slab: flux and its homogenized forms")
ax.legend(fontsize=6.3, loc="upper left")
ax = axs[1]
for data, c, lab in ((S1["heterogeneous_fv"], vv.C["blue"], "1 group"),
                     (S2["heterogeneous_fv"], vv.C["red"], "2 groups")):
    ax.loglog([r["h"] for r in data], [abs(r["err_pcm"]) for r in data], "o-", color=c,
              label=f"6-layer FV, {lab}")
hh = np.array([0.0625, 1.0])
ax.loglog(hh, 300 * hh ** 2, "k:", lw=0.8, label="slope 2")
ax.set(xlabel="$h$ (cm)", ylabel="$|k - k_{\\rm exact}|$ (pcm)", title="Heterogeneous FV vs transfer-matrix $k$")
ax.legend(fontsize=7)
R.save_fig(fig, "slab")

# Dall'Osso fission production by fuel node
r = DAL["runs"][-1]
fig, ax = plt.subplots(figsize=(5.2, 3.0))
x = np.arange(5)
ax.bar(x - 0.2, r["paper_normalized_power"], 0.4, color="0.6", label="paper, normalized power")
ax.bar(x + 0.2, r["normalized_fission_production"], 0.4, color=vv.C["blue"],
       label=f"GARNET $\\nu\\Sigma_f\\phi$, $\\Delta x={r['dx_cm']:.4f}$ cm")
ax.set_xticks(x, ["U", "U", "U", "MOX", "MOX"])
ax.set(ylabel="normalized per 10.5 cm node", title="Dall'Osso slab: fuel-node distribution")
ax.legend(fontsize=7)
R.save_fig(fig, "dallosso")

# Bernal k vs refinement
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ns = sorted({k[0] for k in lat})
ax.plot(ns, [dpcm(lat[(n, False)]["k_eff"], BER["valkin"]) for n in ns], "o-", color=vv.C["blue"], label="ADF off")
ax.plot(ns, [dpcm(lat[(n, True)]["k_eff"], BER["valkin"]) for n in ns], "s-", color=vv.C["red"], label="lateral ADF")
na = sorted(axl)
ax.plot(na, [dpcm(axl[n]["k_eff"], BER["valkin"]) for n in na], "^--",
        color=vv.C["orange"], label="lateral + axial ADF")
if RICH:
    x = RICH[-2]
    lab = "Richardson limit (" + x["trip"].replace("--", "-") + ")"
    ax.axhline(dpcm(x["k_off"], BER["valkin"]), color=vv.C["blue"], lw=0.8, ls=":", label=lab)
    ax.axhline(dpcm(x["k_on"], BER["valkin"]), color=vv.C["red"], lw=0.8, ls=":")
ax.axhline(dpcm(BER["parcs"], BER["valkin"]), color=vv.C["green"], lw=1, label="PARCS")
ax.axhline(0, color="0.4", lw=0.8)
ax.set(xlabel="subdivisions per node axis $r$", ylabel="$k$ vs VALKIN (pcm)",
       title="Bernal 3D (map checked against the paper)")
ax.set_ylim(-250, 900)
ax.set_xscale("log")
ax.set_xticks(ns, [str(n) for n in ns])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.legend(fontsize=7)
R.save_fig(fig, "bernal")

# colorset: power errors vs s, with and without ADF
fig, axs = plt.subplots(1, 3, figsize=(9.4, 2.9), sharey=True)
for ax, lay in zip(axs, LAYOUTS):
    ss = (2, 4, 8, 16)
    for case, c, mk in ((CASES[0], vv.C["blue"], "o"), (CASES[1], vv.C["red"], "s")):
        g = [{(r["case"], r["nodes"]): r for r in STORED[(lay, s)]["rows"]}[(case, 17)] for s in ss]
        ax.plot(ss, [r["power_max_pct"] for r in g], mk + "-", color=c, label=f"{case}, $P_{{\\max}}$")
        ax.plot(ss, [r["power_rms_pct"] for r in g], mk + "--", color=c, mfc="white",
                label=f"{case}, $P_{{\\rm rms}}$")
    ax.set(xscale="log", xlabel="fine cells per pin $s$", title=f"{lay}, $N=17$")
    ax.set_xticks(ss, [str(s) for s in ss])
    ax.minorticks_off()
axs[0].set_ylabel("assembly power error (%)")
axs[0].legend(fontsize=6)
R.save_fig(fig, "colorset")
print("figures and tables written")
