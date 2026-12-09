"""The model-API examples in examples/api/ reproduce their V&V records (plan PE).

Each example runs at the size its record tabulates and must give the
record's number (same model, same tolerances), and the record's comparison
with its external reference must still hold. Each also runs broken on
purpose -- the ingredient the example demonstrates removed -- and must then
miss the record by far more than the tolerance.
"""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
VV = ROOT / "vv"


def _example(name):
    spec = importlib.util.spec_from_file_location(f"api_example_{name}",
                                                  ROOT / "examples" / "api" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(path):
    return json.loads((VV / path).read_text())


def test_reflected_slab_example_reproduces_its_record(monkeypatch):
    summary = _record("verification/analytic/reflected-slab/data/slab.json")["summary"]
    ex = _example("reflected_slab")
    out = ex.run(90)
    assert out["k"] == pytest.approx(summary["k_model"], abs=1e-9)
    assert out["k_exact"] == pytest.approx(summary["k_reflected"], abs=1e-12)
    assert abs(out["error_pcm"]) < 1.0                      # +0.44 pcm at 90 cells
    # Broken on purpose: the reflector shrunk to nothing (a bare core).
    real = ex.build_reflected_slab
    monkeypatch.setattr(ex, "build_reflected_slab",
                        lambda cells: real(cells, b=1e-3 * summary_reflector_width()))
    assert abs(ex.run(90)["k"] - summary["k_model"]) > 1e-3


def summary_reflector_width():
    from garnet.benchmarks.reflected_slab import REFLECTOR_WIDTH
    return REFLECTOR_WIDTH


@pytest.mark.parametrize("case", ["crit_slab", "slab_1m"])
def test_sp3_example_reproduces_its_record(case, monkeypatch):
    rec = _record("verification/analytic/sp3-semianalytic/data/ladders.json")["cases"][case]
    row = next(r for r in rec["rows"] if r["n"] == 50)
    ex = _example("sp3_semianalytic")
    out = ex.run(50, rec["size"])
    assert out["k"] == pytest.approx(row["k"], abs=1e-9)
    assert out["k_ref"] == pytest.approx(rec["k_ref"], abs=1e-12)
    # Broken on purpose: isotropic scattering (the P1-P3 moments ignored).
    real = ex.garnet.Model.steady

    def isotropic(self, *a, solver_kwargs=None, **kw):
        return real(self, *a, solver_kwargs={**(solver_kwargs or {}),
                                             "anisotropic_scattering": False}, **kw)

    monkeypatch.setattr(ex.garnet.Model, "steady", isotropic)
    assert abs(ex.run(50, rec["size"])["k"] - row["k"]) > 1e-4


def test_hpmr_drum_worth_example_reproduces_its_record(monkeypatch):
    curve = next(c for c in _record("verification/code-to-code/hpmr/data/worth.json")["curves"]
                 if c["absorber"] == "polar" and c["refine"] == 4)
    ex = _example("hpmr_drum_worth")
    out = ex.run(4, angles=(0.0, 90.0, 180.0))
    for angle in (0.0, 90.0, 180.0):
        assert out["k"][angle] == pytest.approx(curve["k"][curve["angles"].index(angle)], abs=1e-7)
    assert out["worth_pcm"][180.0] > 2000                      # 2649 pcm all drums out
    # Broken on purpose: the centroid-raster absorber instead of the polar mix
    # (record: drums-in k 1.01004 against 1.00179 at refine 4, 825 pcm).
    real = ex.build_hpmr2d
    monkeypatch.setattr(ex, "build_hpmr2d", lambda **kw: real(**{**kw, "absorber": "raster"}))
    broken = ex.run(4, angles=(0.0,))
    assert abs(broken["k"][0.0] - curve["k"][0]) > 1e-4
