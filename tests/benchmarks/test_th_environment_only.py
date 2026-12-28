"""The folders of the solver tests come from environment variables only.

Each test file that needs a solver is imported in a fresh process whose environment lacks
every spool and work variable (a real spool is never looked at), and the helper the file
uses to find its folders must give nothing and make the tests skip with a reason.
"""
import json
import os
import subprocess
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
VARIABLES = ("GARNET_THM_SPOOL", "GARNET_THM_WORK", "GARNET_GENFOAM_SPOOL",
             "GARNET_GENFOAM_CMD", "GARNET_GENFOAM_WORK", "GARNET_TP1_WORK",
             "GARNET_GENFOAM_EARLIER", "GARNET_GENFOAM_KEEP")


def probe(code):
    """Run ``code`` (it prints one JSON line) with the variables removed."""
    env = {k: v for k, v in os.environ.items() if k not in VARIABLES}
    out = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, cwd=HERE,
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


LOAD = """
import importlib.util, json, sys
sys.path.insert(0, {here!r})
spec = importlib.util.spec_from_file_location("probed", {path!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
"""


def load(name):
    return LOAD.format(here=HERE, path=os.path.join(HERE, name))


def test_moose_tests_have_no_default_folders():
    got = probe(load("test_th_moose_thm.py") + """
print(json.dumps(dict(spool=mod.SPOOL, work=mod.WORK, why=mod._moose_unavailable())))
""")
    assert got["spool"] == "" and got["work"] == ""
    assert "GARNET_THM_SPOOL" in got["why"]


def test_four_solvers_tests_have_no_default_folders():
    got = probe(load("test_th_four_solvers.py") + """
import pytest
reasons = []
for spool, name in ((mod.MOOSE_SPOOL, "GARNET_THM_SPOOL"),
                    (mod.GENFOAM_SPOOL, "GARNET_GENFOAM_SPOOL")):
    try:
        mod._worker_or_skip(spool, name)
        reasons.append(None)
    except pytest.skip.Exception as exc:
        reasons.append(str(exc))
print(json.dumps(dict(spools=[mod.MOOSE_SPOOL, mod.GENFOAM_SPOOL], work=mod.WORK,
                      reasons=reasons)))
""")
    assert got["spools"] == ["", ""] and got["work"] == ""
    assert "GARNET_THM_SPOOL" in got["reasons"][0]
    assert "GARNET_GENFOAM_SPOOL" in got["reasons"][1]


def test_genfoam_tests_have_no_default_spool_or_work_folder():
    got = probe(load("test_th_genfoam.py") + """
print(json.dumps(dict(spool=mod.SPOOL, command=mod.COMMAND, runner=mod.RUNNER is None,
                      why=mod.WHY_NOT, work=mod._work_folder())))
""")
    assert got["spool"] == "" and got["command"] == "" and got["runner"] is True
    assert "GARNET_GENFOAM_SPOOL" in got["why"] and got["work"] == ""
