"""Tables and the timing figure of the preCICE report, from data/records.json.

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
D = R.load_json("records.json")
esc = vv.tex_escape

# test inventory: what each preCICE test asserts (from the test sources)
INV = [
    ("test\\_coupled\\_precice", "mapping across preCICE is exact", "HP-MR 2D, 2 groups, refine 3",
     "power written = power read, every iteration", "string equality"),
    ("", "both participants see the same iteration count", "", "iteration lists equal", "exact"),
    ("", "lockstep with the internal driver", "", "$k$ per iteration, constant relaxation 0.5",
     "$\\max|\\Delta k| < 10^{-10}$"),
    ("", "energy balance in the external coupling", "", "balance every iteration; source = rated power",
     "$10^{-10}$; rel. $10^{-9}$"),
    ("", "quasi-Newton reaches the same fixed point", "", "IQN-ILS vs Anderson(5): $k$, peak $T$; fewer iterations",
     "$2\\times10^{-8}$; $10^{-4}$~K"),
    ("", "lockstep on the extruded core (slow)", "HP-MR 3D, refine 2, $n_z=10$", "$k$ per iteration; mapping exact",
     "$10^{-10}$"),
    ("test\\_precice\\_sn\\_steady$^\\dagger$", "one implicit window = explicit windows", "S$_N$ thermal toy",
     "22 iterations, 21 rollbacks; every iterate bit-identical", "exact"),
    ("", "relaxed implicit coupling, same fixed point", "", "final $T$, $k$ vs 40 explicit windows; 2nd iterate differs",
     "$10^{-7}$~K, $10^{-8}$; $>1$~K"),
    ("test\\_precice\\_sn\\_transient$^\\dagger$", "explicit windows = in-process explicit", "S$_N$ toy transient",
     "power trace, window 0.04", "$10^{-12}$"),
    ("", "implicit windows = in-process implicit", "", "power trace; $\\ge 2$ iterations per window", "$10^{-8}$"),
    ("", "explicit gap halves with the window", "", "gap ratio for windows 0.04, 0.02, 0.01", "1.6--2.5"),
]
R.table("inventory.tex", "|l|p{0.24\\textwidth}|p{0.15\\textwidth}|p{0.27\\textwidth}|l|",
        ["module", "test", "problem", "compared", "limit"], [list(r) for r in INV], size="\\small")

rows = []
for run in D["sn_runs"]:
    lg = run["log"]
    setup = {d["test"]: d["seconds"] for d in lg["durations"] if d["phase"] == "setup"}
    rows.append([run["label"], lg["host"], lg["job"], lg["precice_version"] or "", f"{lg['passed']}",
                 f"{setup.get('test_one_implicit_window_equals_the_explicit_windows_iterate_by_iterate', 0):.0f}",
                 f"{setup.get('test_explicit_windows_are_the_in_process_explicit_coupling', 0):.0f}",
                 f"{lg['total_s']:.0f}"])
R.table("sn_runs.tex", "|l|l|r|l|r|r|r|r|",
        ["platform", "node", "job", "preCICE", "passed", "steady (s)", "transient (s)", "total (s)"], rows)

rows = []
for r in D["hpmr_suite"]:
    st = ", ".join(sorted({c["status"] for c in r["cases"]})) or "not collected"
    rows.append([esc(r["file"]), r["host"], r["timestamp"][:16].replace("T", " "), st])
R.table("hpmr_suite.tex", "|l|l|l|l|", ["record", "node", "date", "test\\_coupled\\_precice"], rows)

rows = [[a["tier"], a["tests"], a["measured"], a["limit"]] for a in D["archived_hpmr"]]
R.table("archived_hpmr.tex", "|p{0.22\\textwidth}|p{0.27\\textwidth}|p{0.27\\textwidth}|l|",
        ["tier", "what is compared", "archived value (docs/coupling.md)", "test limit"],
        [[c.replace("|dk|", "$|\\Delta k|$") for c in r] for r in rows], size="\\small")
a = D["archived_sn_steady"]
rows = [["implicit window, no acceleration", f"{a['implicit_iterations']} iterations, {a['rollbacks']} rollbacks; bit-identical to explicit windows"],
        ["constant relaxation 0.5, rel. conv. $10^{-12}$", f"{a['relaxed_iterations']} iterations; final $T$ within {vv.e(a['relaxed_vs_explicit_T_K'], 1)}~K, $k$ within {vv.e(a['relaxed_vs_explicit_k'], 0)} of {a['explicit_windows']} explicit windows"],
        ["same, second iterate", f"differs by {a['relaxed_second_iterate_gap_K']:.1f}~K (a different path)"],
        ["real preCICE vs in-process stand-in", f"{vv.e(a['real_vs_inprocess_K'], 0)}~K (different NumPy/SciPy builds)"]]
R.table("archived_sn.tex", "|l|p{0.55\\textwidth}|", ["S$_N$ steady case (2026-12-03, CPU)", "archived value"], rows,
        size="\\small")

R.number("nSnPassed", D["sn_runs"][0]["log"]["passed"])
R.number("runDate", D["provenance"]["date"][:10])
R.write_numbers()

fig, ax = plt.subplots(figsize=(6.2, 2.8))
labels = [r["label"] for r in D["sn_runs"]]
steady, trans, other = [], [], []
for run in D["sn_runs"]:
    lg = run["log"]
    s = sum(d["seconds"] for d in lg["durations"] if "steady" in d["test"] or "implicit_window" in d["test"]
            or "relaxed" in d["test"])
    t = sum(d["seconds"] for d in lg["durations"]) - s
    steady.append(s)
    trans.append(t)
    other.append(max(lg["total_s"] - s - t, 0))
y = np.arange(len(labels))
ax.barh(y, steady, color=vv.C["blue"], label="steady test (3 couplings)")
ax.barh(y, trans, left=steady, color=vv.C["red"], label="transient test (6 couplings)")
ax.barh(y, other, left=np.array(steady) + np.array(trans), color="0.7", label="other")
ax.set_yticks(y, labels)
ax.set(xlabel="wall time (s)", title="S$_N$ preCICE tests: wall time per platform")
ax.legend(fontsize=7)
R.save_fig(fig, "timing")
print("tables written")
