"""Tables and figures of the second-order exponential (FTM2) checkpoint record.

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py

Reads only stored records (chunk*.xml, chunk1-neutrons.json, chunk7-summary.json,
chunk8-postmerge-precursor-production.json); nothing is recomputed.
"""

from __future__ import annotations

import glob
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)

# ------------------------------------------------------------ test evidence
rows, fails = [], []
for f in sorted(glob.glob(str(R.root / "chunk*.xml"))):
    root = ET.parse(f).getroot()
    s = root.find("testsuite") if root.tag == "testsuites" else root
    name = Path(f).stem
    rows.append([f"\\code{{{vv.tex_escape(name)}}}", s.get("timestamp", "")[:10], s.get("tests"),
                 s.get("failures"), s.get("skipped"), f"{float(s.get('time')):.0f}"])
    for tc in root.iter("testcase"):
        fl = tc.find("failure")
        if fl is not None:
            msg = (fl.get("message") or "").splitlines()[0]
            kind = "timeout" if "TimeoutExpired" in msg else "assertion (import traceback)"
            fails.append([f"\\code{{{vv.tex_escape(name)}}}", f"\\code{{{vv.tex_escape(tc.get('name'))}}}", kind])
R.table("tests.tex", "|l|l|r|r|r|r|", ["JUnit record", "date", "tests", "failed", "skipped", "time (s)"], rows,
        size="\\small")
R.table("failures.tex", "|l|l|l|", ["record", "failed test", "kind"], fails, size="\\small")

# ---------------------------------------------------------------- chunk 1
C1 = json.loads((R.root / "chunk1-neutrons.json").read_text())
FAM = (("backward-euler", "BE", vv.C["blue"]), ("ftm-h", "FTM (1st order)", vv.C["pink"]),
       ("ftm2", "FTM2", vv.C["red"]), ("crank-nicolson", "Crank--Nicolson", vv.C["orange"]),
       ("adaptive-bdf1", "adaptive BE", vv.C["green"]), ("adaptive-bdf5", "adaptive BDF1--5", vv.C["purple"]))


def fam(name):
    for pre, lab, c in FAM:
        if name.startswith(pre):
            return pre
    return None


rows = []
for r in C1["records"]:
    rows.append([vv.tex_escape(r["configuration"]["name"]), f"{100 * r['max_relative_power_error']:.4f}",
                 f"{100 * r['max_endpoint_relative_power_error']:.4f}", f"{r['accepted_steps']}/{r['rejected_steps']}",
                 f"{r['neutron_block_solves']}", f"{r['pcg_iterations']}", f"{r['ftm_fallbacks']}"])
R.table("chunk1.tex", "|l|r|r|r|r|r|r|", ["configuration", "max $P$ err. (\\%)", "endpoint err. (\\%)",
                                         "acc./rej.", "block solves", "PCG its.", "BE fallbacks"], rows,
        size="\\scriptsize")

fig, ax = plt.subplots(figsize=(5.6, 3.6))
for pre, lab, c in FAM:
    rs = sorted((r["neutron_block_solves"], 100 * r["max_relative_power_error"]) for r in C1["records"]
                if fam(r["configuration"]["name"]) == pre)
    if rs:
        ax.loglog(*zip(*rs), "o-", color=c, ms=4, label=lab.replace("--", "-"))
ax.axhline(100 * C1["power_error_budget"], color="k", lw=0.7, ls=":", label="0.1% budget")
ax.set(xlabel="neutron block solves (incl. rejected)", ylabel="max power error (%)",
       title="Checkpoint 1: smooth ramp, 4x4x1 FV")
ax.legend(fontsize=6.5)
R.save_fig(fig, "chunk1_error_work")

# ---------------------------------------------------------------- chunk 7
C7 = json.loads((R.root / "chunk7-summary.json").read_text())
METH = ("ftm2-history", "ftm2-doubling", "ftm-bdf2-history", "ftm-bdf2-doubling", "adaptive-be", "adaptive-bdf")
rows = []
for case, d in C7["cases"].items():
    w = d["fewest_tested_work_at_budget"]["0.001"]
    best = d["best_ftm_including_shared_mesh_at_budget"]["0.001"]
    rows.append([case.replace("-2", " $20^2$").replace("-4", " $40^2$")]
                + [str(w["implicit_solves"][m]["implicit_solves"]) if m in w["implicit_solves"] else "--"
                   for m in METH]
                + [str(best["implicit_solves"]["implicit_solves"]),
                   f"{w['krylov_iterations']['adaptive-bdf']['krylov_iterations']:,}".replace(",", "{,}"),
                   f"{best['krylov_iterations']['krylov_iterations']:,}".replace(",", "{,}")])
R.table("chunk7.tex", "|l|r|r|r|r|r|r|r|r|r|",
        ["TWIGL case", "FTM2 hist.", "FTM2 doubl.", "FTM-BDF2 hist.", "FTM-BDF2 doubl.", "adapt. BE",
         "adapt. BDF", "fewest FTM", "BDF PCG its.", "FTM PCG its."], rows, size="\\small")
au = C7["spatial_audits"]
R.number("auditTrials", au["paired_trials"])
R.number("auditFails", au["oracle_failed_state_checks"])

# ---------------------------------------------------------------- chunk 8
C8 = json.loads((R.root / "chunk8-postmerge-precursor-production.json").read_text())
MODES = ("ftm2-linear-transformed", "ftm2-linear-physical", "ftm2-quadratic-physical", "adaptive-bdf")
rows = []
for case, d in C8["cases"].items():
    fs = d["fewest_solves_at_budget"]
    cells = []
    for m in MODES:
        if m in fs and fs[m]:
            e = fs[m].get("errors", fs[m])
            cells.append(f"{fs[m]['implicit_solves']} ({100 * e['maximum_relative_power_error']:.3f})")
        else:
            ran = any((r.get("configuration") or {}).get("production", r.get("method")) == m.replace("ftm2-", "")
                      or r.get("method") == m for r in d["records"])
            cells.append("none passes" if ran else "not run")
    rows.append([vv.tex_escape(case).replace("$", "\\$"), *cells])
R.table("chunk8.tex", "|l|r|r|r|r|", ["case", "linear transformed", "linear physical", "quadratic physical",
                                     "adaptive BDF"], rows, size="\\small")
R.number("budgetEight", f"{100 * C8['budget']:.1f}")
R.write_numbers()
print("figures and tables written")
