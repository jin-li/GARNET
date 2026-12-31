"""The quickstart walkthrough (docs/quickstart.md, formerly the README section)
is examples/quickstart.py, and its quoted output is current.

Breaks checked on 2026-12-05 (each fails): one changed line in the README
code block (sync test); README output line "bank worth: 2094 pcm" (output
test); the rod bank painted at x = (60, 80) instead of (70, 90) (k, worth and
README output all fail).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples" / "quickstart.py"
MARK = "# 1. Materials"


def readme_quickstart():
    # The walkthrough moved from the README to docs/quickstart.md in ddf4523
    # (the README keeps a three-line teaser that links to it).
    text = (ROOT / "docs" / "quickstart.md").read_text()
    section = text[text.index("# Quickstart"):]
    code = section[section.index("```python") + len("```python\n"):]
    code = code[:code.index("```")]
    out = section[section.index("```text") + len("```text\n"):]
    out = out[:out.index("```")]
    return code, out


def test_readme_code_is_the_example():
    code, _ = readme_quickstart()
    script = SCRIPT.read_text()
    assert code[code.index(MARK):].rstrip() == script[script.index(MARK):].rstrip()


@pytest.fixture(scope="module")
def output():
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    run = subprocess.run([sys.executable, str(SCRIPT), "--device", "cpu"], cwd=ROOT,
                         env=env, text=True, capture_output=True, timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout


def number(pattern, text):
    match = re.search(pattern, text)
    assert match, pattern
    return float(match.group(1))


def test_quickstart_results(output):
    k = number(r"diffusion k = ([\d.]+)", output)
    assert k == pytest.approx(1.037525, abs=2e-6)
    assert number(r"adjoint k = ([\d.]+)", output) == pytest.approx(k, abs=2e-6)
    assert number(r"SP3 k = [\d.]+ \(([+-][\d.]+) pcm\)", output) == pytest.approx(82.4, abs=0.5)
    assert number(r"bank worth: ([\d.]+) pcm", output) == pytest.approx(2093, abs=1)
    p_end = number(r"P\(2 s\) = ([\d.]+) P0", output)
    assert p_end == pytest.approx(1.199, abs=2e-3)


def test_readme_output_matches_a_fresh_run(output):
    """Every quoted line that carries no timing appears verbatim in the run."""
    _, quoted = readme_quickstart()
    for line in quoted.splitlines():
        if re.search(r"\d s on |, [\d.]+ s$", line):   # wall-clock lines
            continue
        assert line in output, line
