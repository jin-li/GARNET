"""Collect the stored preCICE validation records (no computation).

    PYTHONPATH=../../../.. python run_cases.py

pyprecice is not installed on the workstation, so this report is built from
the cluster records:
  results/precice-validation/out/task*.xml, logs/garnet-*.log  (S_N toy tests,
      jobs 11830821, 11831416 (CPU, merlin7) and 498177 (GH200), 3 Dec 2026)
  results/full-suite/{out,out-round1}/task7.xml   (test_coupled_precice: skipped, no pyprecice)
  docs/coupling.md section 6  (archived HP-MR lockstep / IQN-ILS numbers)
and the measured values quoted in the S_N test docstrings (branch
time-rollback-coupling). Writes data/records.json.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
import vvtools as vv  # noqa: E402

R = vv.Report(__file__)
REPO = vv.REPO
PV = REPO / "results" / "precice-validation"


def junit(path):
    s = path.read_text()
    suite = re.search(r"<testsuite ([^>]*)>", s).group(1)
    attrs = dict(re.findall(r'(\w+)="([^"]*)"', suite))
    cases = []
    for m in re.finditer(r'<testcase classname="([^"]*)" name="([^"]+)"[^>]*?time="([^"]+)"\s*(/>|>(.*?)</testcase>)',
                         s, re.S):
        body = m.group(5) or ""
        status = "skipped" if "<skipped" in body else ("failed" if ("<failure" in body or "<error" in body)
                                                       else "passed")
        module = m.group(1).split(".")[-1] or m.group(2).split(".")[-1]   # module-level skip: empty classname
        cases.append(dict(module=module, name=m.group(2), seconds=float(m.group(3)),
                          status=status))
    return dict(file=str(path.relative_to(REPO)), host=attrs.get("hostname"), timestamp=attrs.get("timestamp"),
                tests=int(attrs["tests"]), failures=int(attrs["failures"]), skipped=int(attrs["skipped"]),
                seconds=float(attrs["time"]), cases=cases)


def log_durations(path):
    """Setup/call durations from the pytest --durations block of a job log."""
    s = path.read_text()
    job = re.search(r"job=(\d+) host=(\S+)", s)
    env = re.search(r"\{'GARNET_TEST_DEVICE'[^}]*\}", s)
    summ = re.search(r"(\d+) passed[^\n]*in ([\d.]+)s", s)
    dur = [dict(seconds=float(a), phase=b, test=c.split("::")[-1])
           for a, b, c in re.findall(r"([\d.]+)s (setup|call|teardown)\s+(\S+)", s)]
    return dict(file=str(path.relative_to(REPO)), job=job.group(1), host=job.group(2),
                env=env.group(0) if env else "", passed=int(summ.group(1)) if summ else 0,
                total_s=float(summ.group(2)) if summ else None, durations=dur,
                precice_version=(re.search(r"preCICE ([\d.]+)", s) or [None, None])[1])


records = dict(provenance=vv.provenance())
records["sn_runs"] = [
    dict(label="merlin7 CPU, 16 threads", junit=junit(PV / "out" / "task0.xml"),
         log=log_durations(PV / "logs" / "garnet-cpu-11830821.log")),
    dict(label="merlin7 CPU, 1 thread / process", junit=None,
         log=log_durations(PV / "logs" / "garnet-cpu-11831416.log")),
    dict(label="GH200 (GPU)", junit=junit(PV / "out" / "task1.xml"),
         log=log_durations(PV / "logs" / "garnet-gh-498177.log")),
]
fs = REPO / "results" / "full-suite"
records["hpmr_suite"] = [junit(fs / d / "task7.xml") for d in ("out-round1", "out")]
for r in records["hpmr_suite"]:
    r["cases"] = [c for c in r["cases"] if "precice" in c["module"]]
# Archived numbers: docs/coupling.md section 6 (HP-MR, 2 groups, refine 3) and
# the measured values in the S_N test docstrings (2026-12-03, preCICE 3.5.0).
records["archived_hpmr"] = [
    dict(tier="mapping is the identity", tests="data crossing preCICE is bit-exact",
         measured="equal as strings, every iteration", limit="exact"),
    dict(tier="same fixed-point iteration (lockstep)",
         tests="constant relaxation 0.5 both sides, iterate by iterate",
         measured="max |dk| = 5.0e-13 over 33 iterations, same count", limit="1e-10"),
    dict(tier="same fixed point, different accelerator", tests="IQN-ILS vs Anderson(5)",
         measured="k within 2e-8; 6 iterations vs 33", limit="2e-8, fewer iterations"),
]
records["archived_sn_steady"] = dict(
    implicit_iterations=22, rollbacks=21, explicit_windows=40,
    relaxed_iterations=38, relaxed_vs_explicit_T_K=3.9e-9, relaxed_vs_explicit_k=8e-13,
    relaxed_second_iterate_gap_K=3.0, real_vs_inprocess_K=3e-12)
R.save_json("records.json", records)
for r in records["sn_runs"]:
    print(r["label"], r["log"]["passed"], "passed in", r["log"]["total_s"], "s on", r["log"]["host"])
print("HP-MR preCICE module in the GH200 full suite:",
      [(c["name"], c["status"]) for r in records["hpmr_suite"] for c in r["cases"]])
