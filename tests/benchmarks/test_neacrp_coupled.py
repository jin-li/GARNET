"""The coupled NEACRP benchmark (garnet.benchmarks.neacrp_coupled;
docs/th_coupling.md, section 8), on the coarsest mesh, r = 1, nz = 14.

* Case A2, coupled steady state with the critical boron search, with the
  internal and the Rattle participants (Rattle skipped without its engine):
  criteria TP2-1 (boron within 0.05 ppm) and TP2-2 (each field within 0.05 K
  and 0.05 kg/m^3) on this mesh, as ``criteria`` evaluates them; and the
  energy statements of TP2-5 for each.
* A null transient (rod held) keeps the power of the steady state.
* The edits on a state where they follow by hand: every channel with the
  same power per rod (the mass flow is proportional to the rods, so every
  channel has the same enthalpy rise ``P / W``); the mixed outlet is then
  ``T(h(T_in) + P / W)``, the per-channel outlet temperature of the solver,
  and the Doppler average is the axial mean of one channel weighted by the
  cell heights. And case A1 at zero power, where everything is at the inlet.
* The criteria report a planted failing value as failed, a passing one as
  passed, and criteria without their runs as "not run".
* A record written as JSON and read back gives the same rows.
"""

import copy
import inspect
import json

import numpy as np
import pytest

from garnet.benchmarks import neacrp_coupled as nc
from garnet.th.water import LiquidWater

R, NZ = 1, 14


def rattle_or_skip():
    from garnet.th.adapters import rattle
    ok, why = rattle.available("app")
    if not ok:
        pytest.skip(f"the Rattle thermal engine is not available: {why}")


@pytest.fixture(scope="module")
def a2_internal():
    return nc.steady_state("A2", "internal", R, NZ)


@pytest.fixture(scope="module")
def a2_rattle():
    rattle_or_skip()
    return nc.steady_state("A2", "rattle", R, NZ)


def rows_of(rows, cid, subject_start=""):
    return [r for r in rows if r.id == cid and r.subject.startswith(subject_start)]


def test_steady_state_of_a2_converges_with_its_edits(a2_internal):
    s = a2_internal
    assert s.result.converged
    assert abs(s.result.k_eff - 1.0) <= 2e-7
    assert s.boron == s.neutronics.boron == s.model.boron
    assert [h.monitor["boron"] for h in s.result.history][-1] == s.boron
    # the power is the case's: 100 % of the quarter core's share of 2775 MW
    assert s.model.rated_power == pytest.approx(nc.RATED_POWER / 4, rel=1e-15)
    assert s.edits["power_percent"] == pytest.approx(100.0, rel=1e-12)
    # TP2-5 statements on this mesh: carried heat and the unmapped power
    assert s.edits["power_defect"] <= 1e-10
    assert s.edits["unmapped_fraction"] < 1e-3
    assert s.costs["eigen_solves"] >= s.result.iterations


def test_internal_and_rattle_agree_tp2_1_and_tp2_2(a2_internal, a2_rattle):
    rows = nc.criteria([nc.record(a2_internal), nc.record(a2_rattle)])
    for cid in ("TP2-1", "TP2-2"):
        (row,) = rows_of(rows, cid, f"A2, r={R}, nz={NZ}")
        assert row.status == "pass", row
    assert abs(a2_internal.boron - a2_rattle.boron) <= 0.05
    assert a2_rattle.edits["power_defect"] <= 1e-10


def test_a_null_transient_holds_the_power(a2_internal):
    tr = nc.rod_ejection(a2_internal, t_end=0.1, window=0.02, null=True, with_rod_worth=False)
    p = np.array([h["fission_power_W"] for h in tr.history])
    assert len(p) == 6 and [h["time"] for h in tr.history][-1] == pytest.approx(0.1)
    assert np.max(np.abs(p / p[0] - 1.0)) <= 1e-6
    assert abs(tr.summary["final_power_percent"] - 100.0) <= 1e-4
    t = np.array([h["doppler_K"] for h in tr.history])
    assert np.max(np.abs(t - a2_internal.edits["doppler_K"])) <= 1e-3
    # the rod is back at its speed after the null transient
    assert a2_internal.model.ejection["speed"] > 0.0


def test_edits_by_hand_with_equal_power_per_rod():
    from garnet.th import ChannelMap
    from garnet.th.adapters import make
    from garnet.benchmarks.neacrp import build_neacrp
    model = build_neacrp("A2", R, NZ)
    problem = model.thermal_problem()
    cmap = ChannelMap.from_grid(model.grid, model.channel, problem.z_faces,
                                z_offset=model.heated_bottom)
    thermal = make("internal", problem)
    n_rods = np.asarray(problem.n_rods)
    assert np.unique(np.round(n_rods / 264.0, 12)).size > 1        # cut assemblies present
    shape = np.sin(np.pi * (np.arange(problem.shape[1]) + 0.5) / problem.shape[1])
    total = 5.0e8
    power = np.outer(n_rods, shape)
    power *= total / power.sum()
    thermal.set_input("power", power)
    thermal.advance(1.0)
    q = np.where(model.active, 1.0, 0.0)
    q *= model.power / (q.sum() * model.grid.cell_volume)
    e = nc.edits(model, thermal, cmap, q)
    water = LiquidWater(problem.pressure)
    w = np.asarray(problem.mass_flow)
    t_in = float(problem.inlet_temperature[0])
    by_hand = float(water.temperature(np.array([float(water.enthalpy(np.array([t_in]))[0])
                                                + total / w.sum()]))[0])
    assert e["outlet_K"] == pytest.approx(by_hand, abs=1e-9)
    assert e["outlet_K"] == pytest.approx(float(np.max(thermal.output("outlet_temperature"))),
                                          abs=1e-6)
    tf = thermal.output("fuel_temperature")
    assert np.ptp(tf, axis=0).max() <= 1e-9 * tf.max()              # channels alike
    dz = np.diff(problem.z_faces)
    assert e["doppler_K"] == pytest.approx(float(np.sum(tf[0] * dz) / dz.sum()), abs=1e-9)
    assert e["centre_max_K"] == float(np.max(thermal.output("fuel_temperature_centre")))
    assert e["power_percent"] == pytest.approx(100.0, rel=1e-12)
    assert e["carried_power_W"] == pytest.approx(total, rel=1e-12)
    assert e["peaking_nodal"] == model.peaking(q)["nodal"]
    # a weighting that matters: whole assemblies at 600 K, cut ones at 1000 K; the
    # cut ones count with their part of the rods (a half or a quarter)
    whole = n_rods == 264.0
    outputs = {name: thermal.output(name) for name in thermal.fields}
    outputs["fuel_temperature"] = np.where(whole[:, None], 600.0, 1000.0) * np.ones_like(tf)

    class Planted:
        def __init__(self, inner):
            self.problem, self.inputs, self.balance = inner.problem, inner.inputs, inner.balance

        def output(self, name):
            return outputs[name].copy()

    e = nc.edits(model, Planted(thermal), cmap, q)
    cut = n_rods[~whole].sum() / 264.0
    assert e["doppler_K"] == pytest.approx((600.0 * whole.sum() + 1000.0 * cut)
                                           / (whole.sum() + cut), rel=1e-13)


def test_zero_power_edits_are_the_inlet_state():
    s = nc.steady_state("A1", "internal", R, NZ)
    assert s.result.converged and s.result.iterations <= 2
    t_in = float(s.problem.inlet_temperature[0])
    for key in ("doppler_K", "centre_max_K", "outlet_K"):
        assert abs(s.edits[key] - t_in) <= 1e-2, key
    assert s.edits["power_percent"] == pytest.approx(1e-4, rel=1e-10)


# ---- criteria on planted records ------------------------------------------------------------
def transient(case, max_p, t_max, final, scheme="implicit", window=None, refine=4,
              adapter="internal", t_end=5.0, history=None):
    return dict(format=nc.RECORD_FORMAT, kind="transient", case=case, adapter=adapter,
                refine=refine, nz=57, scheme=scheme, window=window, null=False,
                power_rule="end", t_end=t_end, finished="2026-12-25T00:00:00",
                transient=dict(summary=dict(
                    max_power_percent=max_p, time_of_max_power_s=t_max,
                    final_power_percent=final[0], final_doppler_C=final[1],
                    final_centre_C=final[2], final_outlet_C=final[3],
                    rod_worth=dict(worth_pcm=800.0, worth_dollars=1.05)),
                    history=history or []))


def steady(case, refine, boron, adapter="internal"):
    return dict(format=nc.RECORD_FORMAT, kind="steady", case=case, adapter=adapter,
                refine=refine, nz=57, finished="2026-12-25T00:00:00",
                steady=dict(critical_boron_ppm=boron,
                            edits=dict(power_defect=1e-16, unmapped_fraction=1e-5)))


def test_planted_values_pass_and_fail_and_missing_runs_are_not_run():
    good = transient("A2", 108.4, 0.11, (103.6, 556.0, 1700.0, 324.9))
    bad = transient("B2", 110.0, 0.20, (103.8, 552.0, 1588.1, 326.0))
    rows = nc.criteria([good, bad, steady("A2", 2, 1200.0), steady("A2", 4, 1180.0),
                        steady("A2", 8, 1170.0), steady("B2", 2, 1200.0),
                        steady("B2", 4, 1190.0), steady("B2", 8, 1184.0)])
    status = {(r.id, r.subject.split(",")[0]): r.status for r in rows}
    for cid in ("TP3-4", "TP3-5", "TP3-6", "TP3-7", "TP3-8", "TP3-9"):
        assert status[(cid, "A2")] == "pass", cid
        assert status[(cid, "C2")] == "not run", cid
    assert status[("TP3-4", "B2")] == "fail"            # 110.0 against 106.3 +- 1
    assert status[("TP3-5", "B2")] == "fail"            # 0.20 against 0.12 +- 0.03
    assert status[("TP3-6", "B2")] == "pass"
    assert status[("TP3-9", "B2")] == "fail"            # 326.0 against 324.7 +- 1
    assert status[("TP2-3", "A2")] == "pass"            # 20 / 10 = 2
    assert status[("TP2-3", "B2")] == "fail"            # 10 / 6 < 2
    assert status[("TP2-4", "A2")] == "pass"            # 1170 against 1160.6 +- 10
    assert status[("TP2-4", "B2")] == "pass"
    assert status[("TP2-3", "C2")] == "not run"
    for cid in ("TP2-1", "TP2-2", "TP3-1", "TP3-2", "TP3-3"):
        assert status[(cid, "A2")] == "not run", cid
    for case in ("A1", "B1", "C1"):
        assert status[("TP3-10", case)] == "not run"
        assert status[("TP3-12", case)] == "not run"
    # the zero-power peak is reported, never judged
    a1 = transient("A1", 50.0, 0.6, (19.0, 324.0, 600.0, 293.0))
    rows = nc.criteria([a1])
    (r12,) = rows_of(rows, "TP3-12", "A1")
    assert r12.status == "reported" and "50" in r12.measured
    (r10,) = rows_of(rows, "TP3-10", "A1")
    assert r10.status == "pass"
    # a run that is too short or on another mesh is not the reference run
    short = transient("A2", 108.0, 0.10, (103.5, 554.6, 1691.8, 324.6), t_end=1.0)
    other = transient("A2", 108.0, 0.10, (103.5, 554.6, 1691.8, 324.6), refine=2)
    rows = nc.criteria([short, other])
    assert rows_of(rows, "TP3-4", "A2")[0].status == "not run"


def gap_runs(gaps, p_implicit=110.0):
    out = []
    for w, g in zip((0.02, 0.01, 0.005), gaps):
        for scheme, p in (("implicit", p_implicit), ("explicit", p_implicit + g)):
            hist = [dict(time=0.0, power_percent=100.0, fission_power_W=1.0),
                    dict(time=0.5, power_percent=p, fission_power_W=1.0)]
            out.append(transient("A2", p, 0.1, (p, 0, 0, 0), scheme=scheme, window=w, refine=2,
                                 t_end=0.5, history=hist))
    return out


def test_tp3_3_ratio_of_the_gaps():
    (row,) = rows_of(nc.criteria(gap_runs((4.0, 2.0, 1.0))), "TP3-3")
    assert row.status == "pass"
    (row,) = rows_of(nc.criteria(gap_runs((4.0, 2.0, 0.5))), "TP3-3")
    assert row.status == "fail"                                   # 2 / 0.5 = 4
    (row,) = rows_of(nc.criteria(gap_runs((4.0, 2.0, 1.0))[:-1]), "TP3-3")
    assert row.status == "not run" and "explicit 5 ms" in row.measured


def later_mean_runs():
    """Mean-rule records of the TP3-3 runs, finished after the end-rule ones, with other gaps."""
    out = gap_runs((4.0, 3.0, 0.5), p_implicit=120.0)
    for r in out:
        r.update(power_rule="mean", finished="2026-12-26T00:00:00")
    return out


def test_tp3_3_takes_only_end_rule_records():
    end = gap_runs((4.0, 2.0, 1.0))
    (alone,) = rows_of(nc.criteria(end), "TP3-3")
    (both,) = rows_of(nc.criteria(end + later_mean_runs()), "TP3-3")
    assert both == alone and both.status == "pass"
    (mean_only,) = rows_of(nc.criteria(later_mean_runs()), "TP3-3")
    assert mean_only.status == "not run"


def test_tp3_3_counts_a_record_without_the_power_rule_as_end():
    old = gap_runs((4.0, 2.0, 1.0))
    (with_key,) = rows_of(nc.criteria(old), "TP3-3")
    for r in old:
        del r["power_rule"]
    (without,) = rows_of(nc.criteria(old + later_mean_runs()), "TP3-3")
    assert without == with_key and without.status == "pass"


@pytest.mark.parametrize("rule, other_rule", [("mean", "end"), ("end", "mean")])
def test_other_adapters_pairs_records_of_the_same_power_rule(rule, other_rule):
    def run(adapter, power_rule, name, day):
        rec = transient("A2", 108.0, 0.1, (103.6, 556.0, 1700.0, 324.9), adapter=adapter)
        rec.update(power_rule=power_rule, file=name, finished=f"2026-12-{day}T00:00:00",
                   steady=dict(critical_boron_ppm=1000.0, edits=dict(doppler_C=500.0)))
        return rec

    records = [run("genfoam", rule, "g.json", 25), run("internal", rule, "same.json", 25),
               run("internal", other_rule, "later.json", 26)]
    (row,) = nc.other_adapters(records)
    assert row["internal_file"] == "same.json"
    # a record without the key is an end-rule record, on either side of the pair
    for r in records:
        if r["power_rule"] == "end":
            del r["power_rule"]
    (row,) = nc.other_adapters(records)
    assert row["internal_file"] == "same.json"


def test_planted_boron_and_field_differences_fail(a2_internal):
    a = nc.record(a2_internal)
    b = copy.deepcopy(a)
    b["adapter"] = "rattle"
    b["steady"]["critical_boron_ppm"] += 0.06
    b["steady"]["response"]["coolant_density"][3][2] += 0.06
    rows = nc.criteria([a, b])
    assert rows_of(rows, "TP2-1", "A2")[0].status == "fail"
    assert rows_of(rows, "TP2-2", "A2")[0].status == "fail"
    b["steady"]["critical_boron_ppm"] -= 0.06 - 0.04
    b["steady"]["response"]["coolant_density"][3][2] -= 0.06 - 0.04
    rows = nc.criteria([a, b])
    assert rows_of(rows, "TP2-1", "A2")[0].status == "pass"
    assert rows_of(rows, "TP2-2", "A2")[0].status == "pass"


def test_json_round_trip(a2_internal, tmp_path):
    rec = nc.record(a2_internal, wall_seconds=1.0)
    path = tmp_path / "a2.json"
    nc.write_record(rec, path)
    assert not (tmp_path / "a2.json.tmp").exists()
    (back,) = nc.read_records(tmp_path)
    back.pop("file")
    assert back == json.loads(json.dumps(rec))
    assert back["steady"]["critical_boron_ppm"] == a2_internal.boron
    f = np.array(back["steady"]["response"]["fuel_temperature"])
    assert np.array_equal(f, a2_internal.result.response["fuel_temperature"])
    assert back["versions"]["sources"]["sha256"]
    assert nc.markdown_table(nc.criteria([rec])) == nc.markdown_table(nc.criteria(tmp_path))
    # not-finite numbers become null, and a stray file is ignored
    (tmp_path / "junk.json").write_text("{not json")
    assert len(nc.read_records(tmp_path)) == 1


def test_command_line_report(a2_internal, tmp_path, capsys):
    nc.write_record(nc.record(a2_internal), tmp_path / "a2.json")
    assert nc.main(["report", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("| Id | Subject | Measured | Allowed | Result |")
    assert "| TP2-5 | A2, worst of 1 runs |" in out


@pytest.mark.slow
def test_a2_ejection_on_the_coarse_mesh_rises_and_turns():
    s = nc.steady_state("A2", "internal", R, NZ)
    tr = nc.rod_ejection(s, t_end=0.3, scheme="implicit")
    assert tr.summary["unconverged_windows"] == 0
    assert 100.5 < tr.summary["max_power_percent"] < 200.0
    assert 0.05 <= tr.summary["time_of_max_power_s"] <= 0.2
    assert tr.summary["final_power_percent"] < tr.summary["max_power_percent"]
    assert tr.summary["rod_worth"]["worth_pcm"] > 0.0


# ---- the power rule: the default of the benchmark's runner -----------------------------------
def test_command_line_power_rule_defaults_to_mean_and_keeps_end():
    base = ["transient", "A2", "--out", "x.json"]
    assert nc._parser().parse_args(base).power_rule == "mean"
    for rule in ("end", "mean"):
        assert nc._parser().parse_args(base + ["--power-rule", rule]).power_rule == rule


def test_rod_ejection_power_rule_default_is_mean():
    assert inspect.signature(nc.rod_ejection).parameters["power"].default == "mean"


# ---- adapter options and the adapters outside the criteria ----------------------------------
def test_adapter_options_from_the_command_line(tmp_path):
    opts = nc.parse_adapter_options(["work_dir=/x/y", "axial_refinement=2",
                                     'solid_reference_temperature={"fuel":900.0,"clad":600.0}',
                                     '{"keep_runs": true}'])
    assert opts == dict(work_dir="/x/y", axial_refinement=2, keep_runs=True,
                        solid_reference_temperature=dict(fuel=900.0, clad=600.0))
    with pytest.raises(ValueError):
        nc.parse_adapter_options(["no_value"])
    # a spool without a live worker is refused at once, with the reason
    with pytest.raises(RuntimeError, match="no live worker"):
        nc.resolve_adapter_options(dict(runner=f"spool:{tmp_path}"))
    (tmp_path / "worker.alive").write_text("")
    from garnet.th.runner import LocalRunner, SpoolRunner
    assert isinstance(nc.resolve_adapter_options(dict(runner=f"spool:{tmp_path}"))["runner"],
                      SpoolRunner)
    assert isinstance(nc.resolve_adapter_options(dict(runner="local:echo"))["runner"],
                      LocalRunner)
    with pytest.raises(ValueError):
        nc.resolve_adapter_options(dict(runner="ssh:host"))
    assert nc.resolve_adapter_options(dict(a=1)) == dict(a=1)


def test_other_adapters_are_listed_against_internal_and_not_judged(a2_internal):
    a = nc.record(a2_internal)
    g = copy.deepcopy(a)
    g["adapter"] = "genfoam"
    g["steady"]["critical_boron_ppm"] += 5.0
    g["steady"]["edits"]["doppler_C"] -= 7.5
    g["steady"]["edits"]["power_defect"] = 1e-6          # would fail TP2-5
    rows = nc.criteria([a, g])
    assert rows_of(rows, "TP2-1", "A2")[0].status == "not run"   # internal vs rattle only
    (energy,) = rows_of(rows, "TP2-5", "A2")
    assert energy.subject == "A2, worst of 1 runs"                  # the genfoam run is not in it
    assert energy.measured.startswith(f"{a['steady']['edits']['power_defect']:.2e};")
    (row,) = nc.other_adapters([a, g])
    assert row["adapter"] == "genfoam"
    assert row["boron_difference"] == pytest.approx(5.0, abs=1e-9)
    assert row["doppler_difference"] == pytest.approx(-7.5, abs=1e-9)
    table = nc.other_adapters_table([row])
    assert "Other adapters against internal" in table and "+5.0000" in table


# ---- provenance of a record: the sources of the import, the start time ------------------------
def test_source_digest_is_that_of_the_import_and_records_carry_start_and_end(
        a2_internal, monkeypatch):
    import re
    before = nc.versions()["sources"]
    assert before["sha256"] and before == nc._SOURCES_AT_IMPORT
    names = set(before["files"])
    for must in ("garnet/th/water.py", "garnet/th/driver.py", "garnet/th/adapters/internal.py",
                 "garnet/th/adapters/rattle.py", "garnet/benchmarks/neacrp.py",
                 "garnet/benchmarks/neacrp_coupled.py", "garnet/benchmarks/data/neacrp_pwr.json"):
        assert must in names, must
    # a change of what the files hold after the import is not seen by a later record
    monkeypatch.setattr(nc, "_sources_digest", lambda: dict(sha256="changed", files={}))
    assert nc._sources_digest()["sha256"] == "changed"
    assert nc.versions()["sources"] == before
    nc.versions()["sources"]["files"].clear()                      # a copy is returned
    assert nc.versions()["sources"] == before
    rec = nc.record(a2_internal)
    assert rec["versions"]["sources"] == before
    pattern = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{4}"
    assert re.fullmatch(pattern, rec["started"]) and re.fullmatch(pattern, rec["finished"])
    assert rec["started"] == nc.STARTED_AT_IMPORT <= rec["finished"]


# ---- TP3-8b and the mesh-dependence table -----------------------------------------------------
def test_tp3_8b_passes_fails_and_is_not_run_without_its_record():
    def row(records):
        (r,) = rows_of(nc.criteria(records), "TP3-8b")
        return r
    assert row([]).status == "not run" and row([]).subject == "A2, r=8, max centre at 5 s"
    r4 = transient("A2", 108.4, 0.11, (103.6, 556.0, 1691.8, 324.9))
    assert row([r4]).status == "not run"                 # an r = 4 record is not an r = 8 one
    good = transient("A2", 108.4, 0.11, (103.6, 556.0, 1691.8 + 24.0, 324.9), refine=8)
    r = row([good])
    assert r.status == "pass" and "(+24)" in r.measured and "1691.8" in r.allowed
    assert row([transient("A2", 1, 1, (1, 1, 1691.8 - 25.5, 1), refine=8)]).status == "fail"
    # the boundary of the 25 K: 24.9 passes on both sides, 25.1 fails on both sides
    for offset, status in ((24.9, "pass"), (-24.9, "pass"), (25.1, "fail"), (-25.1, "fail")):
        edge = transient("A2", 108.4, 0.11, (103.6, 556.0, 1691.8 + offset, 324.9), refine=8)
        assert row([edge]).status == status, offset
    # the rows of r = 4 are as they were, with or without an r = 8 record
    far = transient("A2", 108.4, 0.11, (103.6, 556.0, 1000.0, 324.9), refine=8)
    base = nc.markdown_table([r for r in nc.criteria([r4]) if r.id != "TP3-8b"])
    assert nc.markdown_table([r for r in nc.criteria([r4, far]) if r.id != "TP3-8b"]) == base
    (r8,) = rows_of(nc.criteria([r4, far]), "TP3-8", "A2")
    assert r8.status == "pass"
    assert row([r4, far]).status == "fail"
    # wrong scheme, windows, adapter or short run: not the r = 8 record
    for kw in (dict(scheme="explicit"), dict(window=0.01), dict(adapter="rattle"),
               dict(t_end=1.0)):
        other = transient("A2", 1, 1, (1, 1, 1691.8, 1), refine=8, **kw)
        assert row([other]).status == "not run", kw
    # the first row stands before TP3-9
    ids = [r.id for r in nc.criteria([])]
    assert ids.index("TP3-8b") == max(i for i, x in enumerate(ids) if x == "TP3-8") + 1


def mesh_record(case, refine, boron, doppler, centre, peaking, **extra):
    rec = dict(format=nc.RECORD_FORMAT, kind="steady", case=case, adapter="internal",
               refine=refine, nz=57, finished="2026-12-25T00:00:00",
               steady=dict(critical_boron_ppm=boron,
                           edits=dict(power_defect=1e-16, unmapped_fraction=1e-5,
                                      doppler_C=doppler, centre_max_C=centre,
                                      peaking_nodal=peaking)))
    rec.update(extra)
    return rec


def test_limit_at_ratio_4_arithmetic():
    # changes of 8, 2, 0.5, ... (ratio 4): the series ends at last + d2 / 3 exactly
    assert nc.limit_at_ratio_4(8.0, 10.0) == pytest.approx(10.0 + 2.0 / 3.0, abs=1e-15)
    assert nc.limit_at_ratio_4(10.0, 10.0) == 10.0                  # defined with no change
    assert nc.limit_at_ratio_4(10.0, 9.0) == pytest.approx(9.0 - 1.0 / 3.0, abs=1e-15)
    assert nc.limit_at_ratio_4(1174.0977, 1165.6430) == pytest.approx(1162.825, abs=5e-4)


def test_geometric_series_arithmetic():
    ratio, limit = nc.geometric_series(1191.2015, 1174.0977, 1165.6430)
    assert ratio == pytest.approx(2.023, abs=5e-4) and limit == pytest.approx(1157.378, abs=5e-4)
    # an exact geometric series ends where it should: 1, 1/2, 1/4, ... -> 0 (values 0, 1/2, 3/4)
    ratio, limit = nc.geometric_series(0.0, 0.5, 0.75)
    assert ratio == 2.0 and limit == pytest.approx(1.0, abs=1e-15)
    assert nc.geometric_series(0.0, 1.0, 1.5)[1] == pytest.approx(2.0)
    # the ratio is not above 1: nothing
    assert nc.geometric_series(0.0, 1.0, 2.0) == (None, None)        # ratio 1
    assert nc.geometric_series(0.0, 1.0, 3.0) == (None, None)        # growing changes
    assert nc.geometric_series(0.0, 1.0, 0.5) == (None, None)        # turns back
    assert nc.geometric_series(0.0, 1.0, 1.0) == (None, None)        # no second change


A2_MESH = ((2, 1191.2015, 530.0, 1618.888, 2.16187), (4, 1174.0977, 531.0, 1645.205, 2.19308),
           (8, 1165.6430, 532.0, 1657.714, 2.20784))


def test_mesh_dependence_table_values_and_series():
    records = [mesh_record("A2", *m) for m in A2_MESH]
    records += [mesh_record("A2", 4, 0.0, 0.0, 0.0, 0.0, adapter="rattle"),
                mesh_record("A2", 16, 0.0, 0.0, 0.0, 0.0, th_split=2),
                mesh_record("B2", 4, 1.0, 2.0, 3.0, 4.0, th_split=1),
                mesh_record("B2", 8, 1.0, 2.0, 3.0, 4.0, nz=14),
                mesh_record("B2", 2, 7.0, 8.0, 9.0, 1.5,
                            steady=dict(critical_boron_ppm=7.0, mesh=dict(th_split=3),
                                        edits=dict(doppler_C=8.0, centre_max_C=9.0,
                                                   peaking_nodal=1.5)))]
    (a2, b2) = nc.mesh_dependence(records)
    assert a2["case"] == "A2" and a2["refines"] == [2, 4, 8]
    assert a2["values"][4] == [1174.0977, 531.0, 1645.205, 2.19308]
    ((r, parts),) = a2["series"]
    assert r == 2 and len(parts) == 4
    for (ratio, limit, limit4), want_ratio, want_end, want4 in zip(
            parts, (2.023, 1.0, 2.104, 2.114), (1157.378, None, 1669.045, 2.2211),
            (1162.825, None, 1661.884, 2.2128)):
        if want_end is None:
            assert (ratio, limit) == (None, None)           # Doppler: equal steps, ratio 1
            assert limit4 == pytest.approx(532.0 + 1.0 / 3.0, abs=1e-12)
            continue
        assert limit4 == pytest.approx(want4, abs=2e-3 if want4 > 100 else 6e-5)
        assert ratio == pytest.approx(want_ratio, abs=6e-4)
        assert limit == pytest.approx(want_end, abs=2e-3 if want_end > 100 else 6e-5)   # inputs rounded to 3 decimals
    assert b2["case"] == "B2" and b2["refines"] == [4] and b2["series"] == []  # r8 is nz 14
    text = nc.mesh_dependence_table(records)
    assert text.startswith("Mesh dependence of the steady state (internal adapter, no "
                           "criterion):")
    assert "| A2 | r=2 | 1191.2015 | 530.000 | 1618.888 | 2.16187 |" in text
    assert "| A2 | r=8 | 1165.6430 | 532.000 | 1657.714 | 2.20784 |" in text
    series = [l for l in text.splitlines() if "the band the series ends in" in l]
    assert len(series) == 1
    assert "ratio 2.0230; continued at the observed ratio: 1157.3783; continued at ratio 4: " \
        "1162.8" in series[0]
    assert "ratio 2.1038; continued at the observed ratio: 1669.046" in series[0]  # 1669.0449 from unrounded inputs
    assert "ratio 2.1145; continued at the observed ratio: 2.221" in series[0]
    assert "continued at ratio 4: 1661.88" in series[0] and "continued at ratio 4: 2.21276" in series[0]
    # the Doppler column (ratio 1): no continuation at the observed ratio, the ratio-4 one stays
    assert "ratio -; continued at the observed ratio: -; continued at ratio 4: 532.333" in series[0]
    assert "r=16" not in text and "r=2, 4, 8" in text                # no split record
    assert nc.mesh_dependence_table([]).splitlines()[-1].startswith("| none")


def test_report_prints_the_mesh_table_after_the_others(tmp_path, capsys):
    for i, m in enumerate(A2_MESH):
        nc.write_record(mesh_record("A2", *m), tmp_path / f"s{i}.json")
    assert nc.main(["report", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.index("Other adapters against internal") < out.index(
        "Mesh dependence of the steady state (internal adapter, no criterion):")
    assert "ratio 2.0230; continued at the observed ratio: 1157.378" in out


def test_progress_lines_come_as_each_window_completes(a2_internal, monkeypatch):
    import sys
    from garnet.benchmarks.neacrp import NEACRPTransientStepper

    class Stream:
        def __init__(self):
            self.lines, self.flushes = [], 0

        def write(self, text):
            self.lines += [l for l in text.splitlines() if l.strip()]
            return len(text)

        def flush(self):
            self.flushes += 1

    stream = Stream()
    seen = []                                   # lines out when each neutronics advance starts
    advance = NEACRPTransientStepper.advance

    def watching(self, *a, **k):
        seen.append(len(stream.lines))
        return advance(self, *a, **k)

    monkeypatch.setattr(NEACRPTransientStepper, "advance", watching)
    monkeypatch.setattr(sys, "stdout", stream)
    tr = nc.rod_ejection(a2_internal, t_end=0.03, window=0.01, with_rod_worth=False,
                         verbose=True)
    monkeypatch.undo()
    assert len(tr.history) == 4                              # t = 0 and three windows
    assert len(stream.lines) == 3 and all(l.startswith("  t = ") for l in stream.lines)
    # the content: the window's end time and its power, from the history of the run
    import re
    for line, h in zip(stream.lines, tr.history[1:]):
        m = re.match(r"  t = (\S+) s  P = (\S+) %  passes (\d+)  Tdop (\S+) C  Tcl (\S+) C  "
                     r"Tout (\S+) C ", line)
        assert m, line
        assert float(m.group(1)) == pytest.approx(h["time"], abs=5e-5)       # printed .4f
        assert float(m.group(2)) == pytest.approx(h["power_percent"], rel=1e-5)  # .6g
        assert int(m.group(3)) == h["passes"]
        assert float(m.group(4)) == pytest.approx(h["doppler_C"], abs=5e-4)
        assert float(m.group(5)) == pytest.approx(h["centre_max_C"], abs=5e-3)
        assert float(m.group(6)) == pytest.approx(h["outlet_C"], abs=5e-4)
    assert [float(l.split()[2]) for l in stream.lines] == [0.01, 0.02, 0.03]
    assert stream.flushes >= 3
    # the second window starts after exactly one line, the third after two
    assert sorted(set(seen)) == [0, 1, 2]
    assert seen == sorted(seen)
    # without verbose nothing is printed and the history is the same
    quiet = Stream()
    monkeypatch.setattr(sys, "stdout", quiet)
    tr2 = nc.rod_ejection(a2_internal, t_end=0.03, window=0.01, with_rod_worth=False)
    monkeypatch.undo()
    assert quiet.lines == []
    for a, b in zip(nc._plain(tr.history), nc._plain(tr2.history)):
        assert {k: v for k, v in a.items() if "seconds" not in k} == \
               {k: v for k, v in b.items() if "seconds" not in k}


# ---- TP2-3 prints the changes and their ratio with 4 decimals; the rule is unchanged --------------
@pytest.mark.parametrize("d48, status", [(8.5009, "fail"), (8.4991, "pass")])
def test_tp2_3_prints_four_decimals_and_keeps_its_rule(d48, status):
    boron = (1200.0, 1183.0, 1183.0 - d48)             # d24 = 17.0, d48 just above / below 8.5
    rows = nc.criteria([steady("B2", r, b) for r, b in zip((2, 4, 8), boron)])
    (row,) = rows_of(rows, "TP2-3", "B2")
    assert row.status == status
    ratio = 17.0 / d48
    assert f"|d24| / |d48| = 17.0000 / {d48:.4f} = {ratio:.4f}" in row.measured
    if status == "fail":
        assert "= 1.99" in row.measured                # 1.9998, not a rounded "2.00"
    else:
        assert "= 2.00" in row.measured


# ---- the checksum over the whole package ---------------------------------------------------------
def _package_reference(folder):
    import hashlib
    from pathlib import Path
    folder = Path(folder)
    files = sorted(str(p.relative_to(folder)).replace("\\", "/") for p in folder.rglob("*.py"))
    h = hashlib.sha256()
    for name in files:
        h.update(name.encode("utf-8") + (folder / name).read_bytes())
    return h.hexdigest()[:16], len(files)


def test_package_checksum_covers_every_py_file_of_the_package():
    from pathlib import Path
    package = Path(nc.__file__).resolve().parents[1]
    sources = nc._SOURCES_AT_IMPORT
    digest, count = _package_reference(package)
    assert (sources["package"], sources["package_files"]) == (digest, count)
    assert nc.versions()["sources"]["package"] == digest
    assert count > 50 and (package / "diffusion_stepper.py").is_file()
    assert (package / "th" / "channel.py").is_file()
    for name in ("diffusion_stepper.py", "th/channel.py", "transient.py"):
        assert any(p.relative_to(package).as_posix() == name for p in package.rglob("*.py"))
    # sha256 and files keep their meaning
    assert set(sources["files"]) >= {"garnet/th/water.py", "garnet/benchmarks/neacrp.py"}


def test_package_checksum_sees_one_byte_of_a_py_file_and_not_other_files(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.py").write_bytes(b"x = 1\n")
    (tmp_path / "sub" / "b.py").write_bytes(b"y = 2\n")
    first = nc._package_digest(tmp_path)
    assert first == _package_reference(tmp_path) and first[1] == 2
    (tmp_path / "data.json").write_text("{}")
    (tmp_path / "sub" / "notes.txt").write_text("hello")
    assert nc._package_digest(tmp_path) == first
    (tmp_path / "sub" / "b.py").write_bytes(b"y = 3\n")             # one byte
    changed = nc._package_digest(tmp_path)
    assert changed[0] != first[0] and changed[1] == 2
    (tmp_path / "sub" / "b.py").write_bytes(b"y = 2\n")
    assert nc._package_digest(tmp_path) == first
    (tmp_path / "c.py").write_bytes(b"")                              # a new file counts
    assert nc._package_digest(tmp_path)[1] == 3
    # the path is part of the hash: the same bytes under another name differ
    (tmp_path / "c.py").rename(tmp_path / "d.py")
    assert nc._package_digest(tmp_path)[0] != first[0]


# ---- TP4, the mesh r = 8 ----------------------------------------------------------------------
REF = nc.REFERENCES


def ref_final(case):
    return (REF["final_power_percent"][case], REF["final_doppler_temperature_C"][case],
            REF["final_centreline_temperature_C"][case], REF["final_outlet_temperature_C"][case])


def tp4_record(case, max_p=None, t_max=None, final=None, worth=None, **kw):
    """A planted r = 8 record: the published values unless given."""
    rec = transient(case, REF["max_power_percent"][case] if max_p is None else max_p,
                    REF["time_of_max_power_s"][case] if t_max is None else t_max,
                    ref_final(case) if final is None else final, refine=8, **kw)
    summary = rec["transient"]["summary"]
    if worth is False:
        del summary["rod_worth"]
    elif worth is not None:
        summary["rod_worth"] = dict(worth_pcm=worth, worth_dollars=1.0)
    return rec


def tp4_rows(records, cid=None):
    rows = nc.criteria_tp4(records)
    return rows if cid is None else [r for r in rows if r.id == cid]


def tp4_status(records, cid, subject_start=""):
    (r,) = [r for r in tp4_rows(records, cid) if r.subject.startswith(subject_start)]
    return r.status


def test_tp4_has_its_21_rows_all_not_run_without_records_and_criteria_is_unchanged():
    rows = nc.criteria_tp4([])
    counts = {}
    for r in rows:
        counts[r.id] = counts.get(r.id, 0) + 1
    assert counts == {"TP4-1": 5, "TP4-2": 1, "TP4-3": 6, "TP4-4": 3, "TP4-5": 3, "TP4-6": 3}
    assert len(rows) == 21
    assert all(r.status == "not run" and r.measured == "not run" for r in rows)
    # r = 4 and other records, and the r = 8 record of A2, give no row of TP4
    others = [transient(c, 1, 1, (1, 1, 1, 1)) for c in ("B2", "A1", "B1", "C1")]
    others.append(tp4_record("A2"))
    assert [r.status for r in nc.criteria_tp4(others)] == ["not run"] * 21
    # criteria() does not see the r = 8 records of B2, A1, B1, C1 at all
    base = nc.markdown_table(nc.criteria([]))
    five = [tp4_record(c) for c in ("B2", "A1", "B1", "C1")]
    assert nc.markdown_table(nc.criteria(five)) == base
    r4 = [transient(c, 50.0, 0.6, (19.0, 324.0, 600.0, 293.0)) for c in ("A1", "B2")]
    assert nc.markdown_table(nc.criteria(r4 + five)) == nc.markdown_table(nc.criteria(r4))
    assert nc.markdown_table(nc.criteria([])) == base


def test_tp4_1_b2_against_the_reference_with_the_allowed_values_of_tp3():
    ref = dict(zip(("max", "time", "p5", "dop", "centre", "out"),
                   (REF["max_power_percent"]["B2"], REF["time_of_max_power_s"]["B2"],
                    *ref_final("B2"))))
    rows = tp4_rows([tp4_record("B2")], "TP4-1")
    assert [r.subject for r in rows] == [
        "B2, r=8, maximum power", "B2, r=8, time of max", "B2, r=8, power at 5 s",
        "B2, r=8, Doppler at 5 s", "B2, r=8, outlet at 5 s"]
    assert all(r.status == "pass" for r in rows)
    assert [r.allowed for r in rows] == [
        f"1 % of rated (ref {ref['max']} %)", f"0.03 s (ref {ref['time']})",
        f"0.5 % of rated (ref {ref['p5']} %)", f"5 K (ref {ref['dop']})",
        f"1 K (ref {ref['out']})"]
    # (index, planted value as a keyword, allowed value)
    cases = [(0, "max_p", ref["max"], 1.0), (1, "t_max", ref["time"], 0.03),
             (2, "final", ref["p5"], 0.5), (3, "final", ref["dop"], 5.0),
             (4, "final", ref["out"], 1.0)]
    for i, what, base, tol in cases:
        for offset, status in ((0.97 * tol, "pass"), (-0.97 * tol, "pass"),
                               (1.03 * tol, "fail"), (-1.03 * tol, "fail")):
            kw = {}
            if what == "final":
                f = list(ref_final("B2"))
                f[{2: 0, 3: 1, 4: 3}[i]] = base + offset
                kw["final"] = tuple(f)
            else:
                kw[what] = base + offset
            got = tp4_rows([tp4_record("B2", **kw)], "TP4-1")[i].status
            assert got == status, (i, offset)
    # a missing value is a failure, a record of another case is no record
    assert tp4_rows([tp4_record("B2", max_p=None)], "TP4-1")[0].status == "pass"
    rec = tp4_record("B2")
    rec["transient"]["summary"]["max_power_percent"] = None
    assert tp4_rows([rec], "TP4-1")[0].measured == "no value"
    assert tp4_rows([rec], "TP4-1")[0].status == "fail"
    assert {r.status for r in tp4_rows([tp4_record("A1")], "TP4-1")} == {"not run"}


def test_tp4_2_centre_temperature_and_the_expectation():
    def row(centre):
        f = list(ref_final("B2"))
        f[2] = centre
        (r,) = tp4_rows([tp4_record("B2", final=tuple(f))], "TP4-2")
        return r
    assert tp4_rows([], "TP4-2")[0].status == "not run"
    for centre, status in ((1588.1 + 24.9, "pass"), (1588.1 - 24.9, "pass"),
                           (1588.1 + 25.1, "fail"), (1588.1 - 25.1, "fail")):
        assert row(centre).status == status, centre
    assert "1571.8 to 1572.2" in row(1572.0).allowed and "25 K" in row(1572.0).allowed
    assert row(1572.0).measured.startswith("1572.00 (-16.10); ")
    assert row(1571.84).measured.startswith("1571.84 (-16.26); inside")
    # the expectation is text and does not change the status
    for centre, where in ((1572.0, "inside"), (1571.8, "inside"), (1572.2, "inside"),
                          (1571.7, "outside"), (1572.3, "outside"), (1600.0, "outside")):
        assert f"; {where} the expectation" in row(centre).measured, centre
    assert row(1600.0).status == "pass" and row(1572.3).status == "pass"
    assert row(1650.0).status == "fail" and "outside" in row(1650.0).measured


@pytest.mark.parametrize("case", ["A1", "B1", "C1"])
def test_tp4_3_power_and_doppler_at_5_s_as_tp3_10_and_tp3_11(case):
    p, dop, centre, out = ref_final(case)
    rows = tp4_rows([tp4_record(case)], "TP4-3")
    assert [r.subject for r in rows if r.subject.startswith(case)] == [
        f"{case}, r=8, power at 5 s", f"{case}, r=8, Doppler at 5 s"]
    assert [r.status for r in rows if r.subject.startswith(case)] == ["pass", "pass"]
    assert len(rows) == 6
    mine = [r for r in rows if r.subject.startswith(case)]
    assert [r.allowed for r in mine] == [f"2 % of rated (ref {p} %)", f"10 K (ref {dop})"]
    for offset, status in ((1.9, "pass"), (-1.9, "pass"), (2.1, "fail"), (-2.1, "fail")):
        r = tp4_rows([tp4_record(case, final=(p + offset, dop, centre, out))], "TP4-3")
        assert [x.status for x in r if x.subject.startswith(f"{case}, r=8, power")] == [status]
    for offset, status in ((9.9, "pass"), (-9.9, "pass"), (10.1, "fail"), (-10.1, "fail")):
        r = tp4_rows([tp4_record(case, final=(p, dop + offset, centre, out))], "TP4-3")
        assert [x.status for x in r if x.subject.startswith(f"{case}, r=8, Doppler")] == [status]
    r = tp4_rows([tp4_record(case)], "TP4-3")
    assert [x.status for x in r if not x.subject.startswith(case)] == ["not run"] * 4


@pytest.mark.parametrize("case, uncoupled", [("A1", 813.57), ("B1", 829.27), ("C1", 954.5)])
def test_tp4_4_rod_worth_against_the_uncoupled_model(case, uncoupled):
    assert tp4_rows([], "TP4-4")[0].status == "not run"
    for offset, status in ((0.9, "pass"), (-0.9, "pass"), (1.1, "fail"), (-1.1, "fail"),
                           (0.0, "pass")):
        rec = tp4_record(case, worth=uncoupled + offset)
        assert tp4_status([rec], "TP4-4", case) == status, offset
    (row,) = [r for r in tp4_rows([tp4_record(case, worth=uncoupled + 0.5)], "TP4-4")
              if r.subject.startswith(case)]
    assert f"{uncoupled} pcm" in row.allowed and "1 pcm" in row.allowed
    assert "(+0.50)" in row.measured
    # a record without the worth, or with it empty, is not run and says so
    for gone in (False, None):
        rec = tp4_record(case)
        if gone is False:
            del rec["transient"]["summary"]["rod_worth"]
        else:
            rec["transient"]["summary"]["rod_worth"] = dict(worth_pcm=None)
        (row,) = [r for r in tp4_rows([rec], "TP4-4") if r.subject.startswith(case)]
        assert row.status == "not run" and "rod worth" in row.measured
        assert "missing" in row.measured or "no rod worth" in row.measured
    # the other cases stay not run
    others = [r for r in tp4_rows([tp4_record(case, worth=uncoupled)], "TP4-4")
              if not r.subject.startswith(case)]
    assert [r.status for r in others] == ["not run", "not run"]


@pytest.mark.parametrize("case, bound, direction", [("A1", 73.64, "above"),
                                                    ("B1", 301.97, "below"),
                                                    ("C1", 474.56, "below")])
def test_tp4_5_maximum_power_moves_the_way_of_the_margin(case, bound, direction):
    good, bad = (bound + 0.01, bound - 0.01) if direction == "above" else (
        bound - 0.01, bound + 0.01)
    assert tp4_rows([], "TP4-5")[0].status == "not run"
    assert tp4_status([tp4_record(case, max_p=good)], "TP4-5", case) == "pass"
    assert tp4_status([tp4_record(case, max_p=bad)], "TP4-5", case) == "fail"
    assert tp4_status([tp4_record(case, max_p=bound)], "TP4-5", case) == "fail"   # strict
    (row,) = [r for r in tp4_rows([tp4_record(case, max_p=good)], "TP4-5")
              if r.subject.startswith(case)]
    assert row.allowed == f"{direction} {bound} % (r=4)"
    assert sum(r.status == "not run" for r in tp4_rows([tp4_record(case, max_p=good)],
                                                       "TP4-5")) == 2


FORECAST = dict(A1=((104.0, 121.0), (0.50, 0.59)), B1=((242.0, 271.0), (0.51, 0.54)),
                C1=((417.0, 445.0), (0.255, 0.28)))


@pytest.mark.parametrize("case", ["A1", "B1", "C1"])
def test_tp4_6_is_reported_with_the_forecast_and_never_judged(case):
    (p_lo, p_hi), (t_lo, t_hi) = FORECAST[case]
    assert tp4_rows([], "TP4-6")[0].status == "not run"
    plants = [((p_lo + p_hi) / 2, (t_lo + t_hi) / 2, "inside", "inside"),
              (p_lo, t_lo, "inside", "inside"), (p_hi, t_hi, "inside", "inside"),
              (p_lo - 0.5, (t_lo + t_hi) / 2, "outside", "inside"),
              ((p_lo + p_hi) / 2, t_hi + 0.05, "inside", "outside"),
              (p_hi + 1.0, t_lo - 0.05, "outside", "outside"), (1.0, 9.0, "outside", "outside")]
    for p, t, pin, tin in plants:
        (row,) = [r for r in tp4_rows([tp4_record(case, max_p=p, t_max=t)], "TP4-6")
                  if r.subject.startswith(case)]
        assert row.status == "reported", (p, t)
        assert f"power {pin} the forecast, time {tin} the forecast" in row.measured, (p, t)
        assert f"{p_lo:g} to {p_hi:g} % at {t_lo:g} to {t_hi:g} s" in row.allowed
        assert f"published {REF['max_power_percent'][case]} % at " \
               f"{REF['time_of_max_power_s'][case]} s" in row.allowed
        assert "no criterion" in row.allowed


def test_tp4_takes_only_the_r8_implicit_internal_whole_channel_record():
    cases = ("B2", "A1", "B1", "C1")
    good = [tp4_record(c) for c in cases]
    assert "not run" not in {r.status for r in nc.criteria_tp4(good)}
    for label, change in (
            ("split", lambda r: r.update(th_split=2)),
            ("split in the steady record",
             lambda r: r.update(steady=dict(mesh=dict(th_split=2)))),
            ("null", lambda r: r.update(null=True)),
            ("adapter", lambda r: r.update(adapter="rattle")),
            ("refine 4", lambda r: r.update(refine=4)),
            ("refine 2", lambda r: r.update(refine=2)),
            ("explicit", lambda r: r.update(scheme="explicit")),
            ("window", lambda r: r.update(window=0.01)),
            ("short", lambda r: r.update(t_end=1.0)),
            ("nz", lambda r: r.update(nz=14)),
            ("steady", lambda r: r.update(kind="steady"))):
        bad = [copy.deepcopy(r) for r in good]
        for r in bad:
            change(r)
        assert {r.status for r in nc.criteria_tp4(bad)} == {"not run"}, label
    # the last record by finish time is the one judged
    late = tp4_record("B2", max_p=1.0)
    late["finished"] = "2026-12-26T00:00:00"
    assert tp4_rows([tp4_record("B2"), late], "TP4-1")[0].status == "fail"
    assert tp4_rows([late, tp4_record("B2")], "TP4-1")[0].status == "fail"


def test_report_prints_the_tp4_table_last_and_leaves_the_rest_as_it_was(tmp_path, capsys):
    base = tmp_path / "base"
    base.mkdir()
    r4 = transient("A2", 108.4, 0.11, (103.6, 556.0, 1691.8, 324.9))
    nc.write_record(r4, base / "a2.json")
    assert nc.main(["report", str(base)]) == 0
    before = capsys.readouterr().out
    head, tp4 = before.split("\nTP4, NEACRP rod ejection on the mesh r = 8:\n\n")
    assert head.startswith("| Id | Subject | Measured | Allowed | Result |")
    assert head.index("Other adapters against internal") < head.index(
        "Mesh dependence of the steady state")
    lines = tp4.strip().splitlines()
    assert lines[0] == "| Id | Subject | Measured | Allowed | Result |"
    assert len(lines) == 2 + 21 and all(" not run |" in x for x in lines[2:])
    # the same records, with the report's own text up to the heading as criteria() prints it
    assert head.split("\n\n")[0] == nc.markdown_table(nc.criteria([r4]))
    # with the TP4 records present the table shows them
    nc.write_record(tp4_record("B2"), base / "b2.json")
    assert nc.main(["report", str(base)]) == 0
    out = capsys.readouterr().out
    assert out.index("| Id | Subject") < out.index("TP4, NEACRP rod ejection")
    assert out.rstrip().splitlines()[-1].startswith("| TP4-6 | C1, r=8")
    assert "| TP4-2 | B2, r=8, max centre at 5 s | 1588.10 (+0.00)" in out
