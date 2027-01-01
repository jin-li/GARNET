"""The registry of the thermal-hydraulic adapters (garnet.th.adapters.make;
docs/th_coupling.md, section 1): every name leads to its class, the module
of an adapter is imported only when it is asked for, an unknown name is
refused with the known ones, and the internal and Rattle participants are
built through it."""

import os
import subprocess
import sys

import pytest

from garnet.th import adapters
from garnet.th import conformance as cf
from garnet.th.adapters import rattle


def _python(code):
    env = dict(os.environ, RATTLE_TH_KERNEL="")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_the_names_and_their_classes():
    assert adapters.NAMES == ("internal", "rattle", "moose_thm", "genfoam")
    out = _python(
        "import sys\n"
        "from garnet.th import adapters\n"
        "def loaded():\n"
        "    return sorted(m for m in sys.modules if m.startswith('garnet.th.adapters.'))\n"
        "print(loaded())\n"
        "for name in adapters.NAMES:\n"
        "    cls = adapters.participant_class(name)\n"
        "    print(name, cls.__module__, cls.__name__, loaded())\n")
    lines = out.splitlines()
    assert lines[0] == "[]"                                  # nothing at package import
    seen = []
    for line, (name, module, cls) in zip(lines[1:], (
            ("internal", "internal", "InternalParticipant"),
            ("rattle", "rattle", "RattleParticipant"),
            ("moose_thm", "moose_thm", "MooseTHMParticipant"),
            ("genfoam", "genfoam", "GeNFoamParticipant"))):
        seen.append(f"garnet.th.adapters.{module}")
        # each name imports its own module and no other adapter's
        assert line == f"{name} garnet.th.adapters.{module} {cls} {sorted(seen)}", line


def test_an_unknown_name_is_refused_with_the_known_ones():
    for name in ("fluent", "Rattle", "", "adapters"):
        with pytest.raises(ValueError) as refused:
            adapters.make(name, cf.reference_problem())
        text = str(refused.value)
        assert repr(name) in text and all(known in text for known in adapters.NAMES)


def test_internal_and_rattle_are_built_through_the_registry():
    from garnet.th.adapters.internal import InternalParticipant
    problem = cf.reference_problem()
    power = cf.reference_power(problem)
    made = adapters.make("internal", problem, omega_t=0.75)
    assert type(made) is InternalParticipant and made.solver.omega_t == 0.75
    direct = InternalParticipant(problem, omega_t=0.75)
    for p in (made, direct):
        p.set_input("power", power)
        p.advance(1.0)
    assert (made.output("fuel_temperature") == direct.output("fuel_temperature")).all()
    ok, why = rattle.available("python")
    if not ok:
        pytest.skip(f"the Rattle engine is not available: {why}")
    made = adapters.make("rattle", problem, engine="python", max_step=0.5)
    assert type(made) is rattle.RattleParticipant
    assert made.engine == "python" and made.max_step == 0.5 and made.problem is problem
