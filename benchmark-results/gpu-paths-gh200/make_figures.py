"""Tables and figures of the GH200 GPU-path record (audit O4), from the junit XMLs.

    MPLCONFIGDIR=/tmp/garnet-matplotlib python make_figures.py

Reads only gpu-paths-gh200-20261029.xml and full-gh200-20261029.xml; nothing
is rerun.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vv-common"))
import vvtools as vv  # noqa: E402
from vvtools import plt  # noqa: E402

R = vv.Report(__file__)


def parse(name):
    root = ET.parse(R.root / name).getroot()
    suite = root.find("testsuite")
    cases = []
    for tc in suite.iter("testcase"):
        mod = tc.get("classname") or tc.get("name")
        status = "passed"
        msg = ""
        for tag in ("skipped", "failure", "error"):
            el = tc.find(tag)
            if el is not None:
                status, msg = tag, (el.get("message") or "")
        parts = mod.split(".")
        cases.append(dict(module=next((q for q in parts if q.startswith("test_")), parts[-1]), tier=mod.split(".")[1] if "." in mod else "",
                          name=tc.get("name"), time=float(tc.get("time") or 0), status=status, msg=msg))
    return suite.attrib, cases


def esc(s):
    return vv.tex_escape(s)


def by_module(cases):
    d = defaultdict(lambda: dict(passed=0, skipped=0, failure=0, error=0, time=0.0, tier=""))
    for c in cases:
        m = d[c["module"]]
        m[c["status"]] += 1
        m["time"] += c["time"]
        m["tier"] = c["tier"]
    return d


TA, TC = parse("gpu-paths-gh200-20261029.xml")
FA, FC = parse("full-gh200-20261029.xml")

# targeted run
rows = []
for mod, m in sorted(by_module(TC).items()):
    rows.append([f"\\code{{{esc(mod)}}}", m["passed"], m["skipped"], m["failure"] + m["error"],
                 f"{m['time']:.1f}"])
R.table("targeted.tex", "|l|r|r|r|r|", ["module", "passed", "skipped", "failed", "time (s)"], rows)

rows = [[f"\\code{{{esc(c['name'])}}}", c["status"], f"{c['time']:.2f}"]
        for c in TC if c["module"] == "test_gpu_paths"]
R.table("gpu_paths.tex", "|l|l|r|", ["test in \\code{test\\_gpu\\_paths.py}", "outcome", "time (s)"], rows,
        size="\\small")

# full suite, by tier and module
mods = by_module(FC)
rows = []
for tier in ("verification", "validation"):
    sel = {k: v for k, v in mods.items() if v["tier"] == tier}
    tot = {s: sum(v[s] for v in sel.values()) for s in ("passed", "skipped", "failure", "error")}
    rows.append([tier, len(sel), tot["passed"], tot["skipped"], tot["failure"] + tot["error"],
                 f"{sum(v['time'] for v in sel.values()):.0f}"])
other = {k: v for k, v in mods.items() if v["tier"] not in ("verification", "validation")}
if other:
    rows.append(["other / collection", len(other), sum(v["passed"] for v in other.values()),
                 sum(v["skipped"] for v in other.values()),
                 sum(v["failure"] + v["error"] for v in other.values()),
                 f"{sum(v['time'] for v in other.values()):.0f}"])
R.table("full_tiers.tex", "|l|r|r|r|r|r|", ["tier", "modules", "passed", "skipped", "failed",
                                           "time (s)"], rows)

# skip reasons from the pytest summary in the log (the XML has none for collection skips)
LOGSKIP = {}
for line in (R.root / "full-gh200-20261029.log").read_text().splitlines():
    if line.startswith("SKIPPED ["):
        loc, _, reason = line.split("] ", 1)[1].partition(": ")
        LOGSKIP[Path(loc.split(":")[0]).stem] = reason
rows = [[f"\\code{{{esc(c['module'])}}}", esc(LOGSKIP.get(c["module"], c["msg"])[:80])]
        for c in FC if c["status"] == "skipped"]
R.table("skips.tex", "|l|p{0.6\\textwidth}|", ["skipped module", "reason"], rows, size="\\small")

slow = sorted(FC, key=lambda c: -c["time"])[:15]
rows = [[f"\\code{{{esc(c['module'])}}}", f"\\code{{{esc(c['name'][:58])}}}", f"{c['time']:.1f}"]
        for c in slow]
R.table("slowest.tex", "|l|l|r|", ["module", "test", "time (s)"], rows, size="\\scriptsize")

# module-level listing (two columns of module counts)
items = sorted(mods.items(), key=lambda kv: (kv[1]["tier"], kv[0]))
half = (len(items) + 1) // 2
rows = []
for i in range(half):
    row = []
    for j in (i, i + half):
        if j < len(items):
            k, v = items[j]
            row += [f"\\code{{{esc(k.replace('test_', ''))}}}", f"{v['passed']}",
                    f"{v['skipped'] + v['failure'] + v['error']}", f"{v['time']:.0f}"]
        else:
            row += ["", "", "", ""]
    rows.append(row)
R.table("modules.tex", "|l|r|r|r||l|r|r|r|", ["module", "pass", "other", "s"] * 2, rows, size="\\tiny")

n_pass = sum(c["status"] == "passed" for c in FC)
R.number("fullPassed", n_pass)
R.number("fullSkipped", sum(c["status"] == "skipped" for c in FC))
R.number("fullFailed", sum(c["status"] in ("failure", "error") for c in FC))
R.number("fullTime", f"{float(FA['time']):.0f}")
R.number("fullModules", len(mods))
R.number("tgtPassed", sum(c["status"] == "passed" for c in TC))
R.number("tgtTime", f"{float(TA['time']):.0f}")
R.write_numbers()

# figure: time per module, full suite
top = sorted(mods.items(), key=lambda kv: -kv[1]["time"])[:25]
fig, ax = plt.subplots(figsize=(7.5, 5.0))
y = np.arange(len(top))[::-1]
ax.barh(y, [v["time"] for _, v in top],
        color=[vv.C["blue"] if v["tier"] == "verification" else vv.C["red"] for _, v in top])
ax.set_yticks(y, [k.replace("test_", "") for k, _ in top], fontsize=6.5)
ax.barh([], [], color=vv.C["blue"], label="verification")
ax.barh([], [], color=vv.C["red"], label="validation")
ax.set(xlabel="wall time on one GH200 (s)", title="Full suite incl. slow tests: 25 most expensive modules")
ax.legend(fontsize=7)
R.save_fig(fig, "module_times")
print("figures and tables written", n_pass)
