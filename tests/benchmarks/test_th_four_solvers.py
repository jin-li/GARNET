"""Test problem TP1 (docs/th_coupling.md, section 8): one NEACRP assembly with
each thermal-hydraulic adapter, garnet.benchmarks.th_four_solvers.

Fast: the internal solver and Rattle on the real problem (criteria TP1-3 and
TP1-7), the sizing of the boron step, the matched internal solver, and the
criteria evaluation on planted values. GeN-Foam (about 50 s) and, marked slow
(``-m slow``, several minutes), MOOSE THM through their spools, each skipped
with the reason when a variable is unset or no worker is alive (``GARNET_THM_SPOOL``,
``GARNET_GENFOAM_SPOOL``: spool folders; case folders under ``GARNET_TP1_WORK``; none of
them has a default).
"""

from __future__ import annotations

import copy
import os

import numpy as np
import pytest

from garnet.benchmarks import th_four_solvers as tp1

MOOSE_SPOOL = os.environ.get("GARNET_THM_SPOOL", "").strip()
GENFOAM_SPOOL = os.environ.get("GARNET_GENFOAM_SPOOL", "").strip()
WORK = os.environ.get("GARNET_TP1_WORK", "").strip()


def _rattle_or_skip():
    rattle = pytest.importorskip("garnet.th.adapters.rattle")
    ok, why = rattle.available("app")
    if not ok:
        pytest.skip("the Rattle engine is not available: " + str(why))


def _worker_or_skip(spool, variable):
    """Skip unless ``variable`` (the name of the environment variable of the spool
    folder) and ``GARNET_TP1_WORK`` are set and a worker is alive in the spool."""
    from garnet.th.runner import SpoolRunner
    if not spool:
        pytest.skip(f"{variable} is not set (the spool folder of a live worker)")
    if not WORK:
        pytest.skip("GARNET_TP1_WORK is not set (a folder for the case files that the "
                    "worker sees under the same path)")
    if not os.path.isdir(spool) or not SpoolRunner(spool).worker_alive():
        pytest.skip(f"no live worker in the spool folder {spool} (worker.alive missing or "
                    f"older than 10 s)")


def _row(rows, cid, subject=None):
    found = [r for r in rows if r.id == cid and (subject is None or r.subject == subject)]
    assert len(found) == 1, (cid, subject, rows)
    return found[0]


@pytest.fixture(scope="module")
def fast_records(tmp_path_factory):
    """Steady state and event (i) of the internal solver and of Rattle."""
    _rattle_or_skip()
    out = tmp_path_factory.mktemp("tp1")
    for run in ("internal", "rattle"):
        tp1.run_all(run, out, events=("steady", "i"))
    return tp1.read_records(out)


def test_rattle_against_internal_steady_tp1_3(fast_records):
    row = _row(tp1.criteria(fast_records), "TP1-3")
    print(row)
    assert row.status == "pass", row


def test_rattle_against_internal_event_i_tp1_7(fast_records):
    row = _row(tp1.criteria(fast_records), "TP1-7")
    print(row)
    assert row.status == "pass", row


def test_steady_states_converge_and_balance(fast_records):
    rows = tp1.criteria(fast_records)
    for run in ("internal", "rattle"):
        assert _row(rows, "TP1-1", run).status == "pass"
        assert _row(rows, "TP1-2", run).status == "pass"
    # the runs that were not made say so
    assert all(r.status == "not run" for r in rows if r.id == "TP1-4")
    assert _row(rows, "TP1-11", "moose_thm").status == "not run"


def test_a_planted_failure_is_reported_as_failed(fast_records):
    """The same records with the Rattle boron moved by 0.02 ppm (TP1-3 allows
    0.01), one window's power by 2e-4 (TP1-7 allows 1e-4), one coolant
    value by 0.002 K, one window marked not converged and the iteration
    count above 30: each criterion says fail."""
    planted = copy.deepcopy(fast_records)
    steady = next(r for r in planted if r["run"] == "rattle" and r["kind"] == "steady")
    event = next(r for r in planted if r["run"] == "rattle" and r["kind"] == "transient")
    internal = next(r for r in planted if r["run"] == "internal" and r["kind"] == "steady")

    boron = copy.deepcopy(planted)
    next(r for r in boron if r is not None and r["run"] == "rattle"
         and r["kind"] == "steady")["critical_boron_ppm"] = internal["critical_boron_ppm"] + 0.02
    assert _row(tp1.criteria(boron), "TP1-3").status == "fail"

    coolant = copy.deepcopy(planted)
    st = next(r for r in coolant if r["run"] == "rattle" and r["kind"] == "steady")
    st["response"]["coolant_temperature"][0][3] += 0.002
    assert _row(tp1.criteria(coolant), "TP1-3").status == "fail"

    power = copy.deepcopy(planted)
    ev = next(r for r in power if r["run"] == "rattle" and r["kind"] == "transient")
    ev["history"][17]["fission_power_W"] *= 1.0 + 2e-4
    row = _row(tp1.criteria(power), "TP1-7")
    assert row.status == "fail" and 1.9e-4 < float(row.measured.split()[0]) < 2.1e-4, row

    missing = copy.deepcopy(planted)
    ev = next(r for r in missing if r["run"] == "rattle" and r["kind"] == "transient")
    del ev["history"][5]
    assert _row(tp1.criteria(missing), "TP1-7").status == "fail"

    iterations = copy.deepcopy(planted)
    next(r for r in iterations if r["run"] == "rattle"
         and r["kind"] == "steady")["iterations"] = 31
    assert _row(tp1.criteria(iterations), "TP1-1", "rattle").status == "fail"

    # untouched, everything that was run passes
    rows = tp1.criteria(planted)
    assert all(r.status in ("pass", "not run", "reported") for r in rows), rows
    assert steady["status"] == event["status"] == "done"


def test_window_convergence_and_repeat_judged_by_tp1_11(fast_records, tmp_path):
    """TP1-11 for the internal solver: all three event runs present and
    converged pass; one window with converged False, or a repeat that is not
    bit-equal, fails."""
    st = tp1.steady_state("internal")
    recs = [r for r in fast_records if r["run"] == "internal"]
    for event, repeat in (("ii", False), ("i", True)):
        tr = tp1.transient(st, event, probe=not repeat, t_end=0.2)
        recs.append(tp1._plain(tp1.transient_record(tr, repeat)))
    # the event (i) record of the fixture covers 2 s; compare like with like
    recs = [r for r in recs if not (r["kind"] == "transient" and r["event"] == "i"
                                    and not r["repeat"])]
    tr = tp1.transient(st, "i", probe=True, t_end=0.2)
    recs.append(tp1._plain(tp1.transient_record(tr)))
    row = _row(tp1.criteria(recs), "TP1-11", "internal")
    print(row)
    assert row.status == "pass", row
    bad = copy.deepcopy(recs)
    next(r for r in bad if r["kind"] == "transient" and r["event"] == "ii")[
        "history"][2]["converged"] = False
    assert _row(tp1.criteria(bad), "TP1-11", "internal").status == "fail"
    bad = copy.deepcopy(recs)
    next(r for r in bad if r["kind"] == "transient" and r.get("repeat"))[
        "history"][3]["fission_power_W"] *= 1.0 + 1e-15
    assert _row(tp1.criteria(bad), "TP1-11", "internal").status == "fail"
    # the repeat is judged on the feedback fields of every window as well
    for name in tp1.FIELDS:
        for sign in (1.0, -1.0):
            bad = copy.deepcopy(recs)
            rep = next(r for r in bad if r["kind"] == "transient" and r.get("repeat"))
            rep["history"][2]["feedback"][name][0][1] += sign * 1e-12
            assert _row(tp1.criteria(bad), "TP1-11", "internal").status == "fail", (name, sign)


def test_the_boron_step_is_a_quarter_dollar():
    """The fixed step gives 0.25 $ within 0.02 $ on the internal solver's
    steady state, with the TH fields frozen."""
    st = tp1.steady_state("internal")
    r = tp1.reactivity_dollars(st, tp1.BORON_STEP_PPM)
    print(r)
    assert abs(r["dollars"] - 0.25) <= 0.02


def test_the_boron_step_acts_after_t0_only():
    st = tp1.steady_state("internal")
    stepper = tp1.transient_stepper(st.model, boron_step=-10.0)
    assert stepper.boron_at(0.0) == st.boron
    assert stepper.boron_at(0.05) == st.boron - 10.0
    # without a step the coupled state stays (a null transient)
    tr = tp1.transient(st, "i", boron_step=0.0, t_end=0.2)
    p = np.array([h["fission_power_W"] for h in tr.history])
    assert np.max(np.abs(p / p[0] - 1.0)) < 1e-5


def test_matched_solids_are_genfoams(tmp_path):
    """The constants of the matched solver are those GeN-Foam's adapter
    derives (its constructor writes files only; nothing is run)."""
    from garnet.th.adapters.genfoam import GeNFoamParticipant

    class NoRunner:
        def run(self, *args, **kwargs):
            raise AssertionError("nothing is run here")

    problem = tp1.build_model().thermal_problem()
    gf = GeNFoamParticipant(problem, NoRunner(), str(tmp_path),
                            solid_reference_temperature=tp1.SOLID_REFERENCE)
    mine = tp1.constant_solids(problem)
    for key, value in mine.items():
        assert gf._solids[key] == value, key
    matched = tp1.matched_internal(problem)
    assert matched.solver.omega == 1.0 and matched.solver.omega_t == 1.0
    assert float(matched.problem.rod.fuel.conductivity) == mine["fuel_k"]


def test_matched_steps_are_genfoams_steps():
    """One advance of 0.05 s of the matched solver equals five steps of
    0.01 s of the internal solver with the same model."""
    from garnet.th.adapters.internal import InternalParticipant
    problem = tp1.build_model().thermal_problem()
    power = np.full(problem.shape, 1.0e6)
    a = tp1.matched_internal(problem)
    b = InternalParticipant(tp1.constant_problem(problem), omega=1.0)
    for p in (a, b):
        p.set_input("power", power)
        p.advance(1.0)
        p.start_transient()
        p.set_input("power", 1.2 * power)
    a.advance(0.05)
    for _ in range(5):
        b.advance(0.01)
    for name in tp1.FIELDS:
        assert np.array_equal(a.output(name), b.output(name)), name


def test_a_missing_worker_is_recorded_as_not_run(tmp_path):
    spool = tmp_path / "spool"
    spool.mkdir()
    files = tp1.run_all("genfoam", tmp_path / "out",
                        [f"runner=spool:{spool}", f"work_dir={tmp_path / 'cases'}"])
    recs = tp1.read_records(tmp_path / "out")
    assert len(files) == 1 and recs[0]["status"] == "not run"
    assert "no live worker" in recs[0]["reason"]
    row = _row(tp1.criteria(recs), "TP1-1", "genfoam")
    assert row.status == "not run" and "no live worker" in row.measured


# ---- the file-based adapters ----------------------------------------------------------------
@pytest.mark.slow
def test_moose_against_internal_tp1_4_tp1_8(tmp_path):
    """Steady state and event (i) with MOOSE THM (several minutes)."""
    _worker_or_skip(MOOSE_SPOOL, "GARNET_THM_SPOOL")
    for run, options in (("internal", None),
                         ("moose_thm", [f"runner=spool:{MOOSE_SPOOL}", f"work_dir={WORK}"])):
        tp1.run_all(run, tmp_path, options, events=("steady", "i"))
    rows = tp1.criteria(tmp_path)
    for cid in ("TP1-4", "TP1-8"):
        print(_row(rows, cid))
        assert _row(rows, cid).status == "pass", _row(rows, cid)


def test_genfoam_against_matched_internal_tp1_5_tp1_9(tmp_path):
    """Steady state and event (i) with GeN-Foam (coolant="cell") against the
    matched internal solver: 49 s measured with the worker shared with one
    other job, so not marked slow; longer when other jobs queue in front."""
    _worker_or_skip(GENFOAM_SPOOL, "GARNET_GENFOAM_SPOOL")
    for run, options in (("internal_matched", None),
                         ("genfoam_cell", [f"runner=spool:{GENFOAM_SPOOL}",
                                           f"work_dir={WORK}"])):
        tp1.run_all(run, tmp_path, options, events=("steady", "i"))
    rows = tp1.criteria(tmp_path)
    cell = 'genfoam (coolant="cell") vs internal_matched'
    for row in (_row(rows, "TP1-5", cell), _row(rows, "TP1-9", f"event (i), {cell}")):
        print(row)
        assert row.status == "pass", row


# ---- the matched solver with its coolant outputs at the cell's mean enthalpy ------------------
def _tilted_power(problem, total=1.7e7):
    n = problem.n_cells
    dz = np.diff(problem.z_faces)
    shape = dz * (1.0 + 0.6 * np.linspace(-1.0, 1.0, n)) * np.sin(np.pi * (np.arange(n) + 0.5) / n)
    return (total * shape / shape.sum())[None, :]


def test_mean_coolant_rebuild_equals_the_mean_enthalpy_solver():
    """Uncoupled steady solve, constant solids, tilted power: the rebuilt
    coolant outputs equal those of GARNET's solver with omega = 1/2 (which
    takes them at the cell's mean enthalpy by construction). Measured:
    temperature bit-equal, density 4.5e-13 kg/m^3. The rod and the outlet
    outputs equal those of the omega = 1 solver bit for bit."""
    from garnet.th.adapters.internal import InternalParticipant
    problem = tp1.build_model().thermal_problem()
    power = _tilted_power(problem)
    rebuilt = tp1.matched_internal(problem, mean_coolant=True)
    mean = InternalParticipant(tp1.constant_problem(problem), omega=0.5)
    upwind = tp1.matched_internal(problem)
    for p in (rebuilt, mean, upwind):
        p.set_input("power", power)
        p.advance(1.0)
    t = np.max(np.abs(rebuilt.output("coolant_temperature") - mean.output("coolant_temperature")))
    rho = np.max(np.abs(rebuilt.output("coolant_density") - mean.output("coolant_density")))
    print(f"coolant temperature {t:.2e} K, density {rho:.2e} kg/m^3")
    assert t <= 1e-9 and rho <= 1e-9
    # half a cell's rise apart from the upwind output: the rebuild did something
    half_rise = upwind.output("coolant_temperature") - rebuilt.output("coolant_temperature")
    assert np.min(half_rise) > 0.0 and np.max(half_rise) > 0.5
    for name in ("fuel_temperature", "fuel_temperature_centre", "clad_temperature_outer",
                 "heat_transfer_coefficient", "outlet_temperature", "outlet_enthalpy_rise"):
        assert np.array_equal(rebuilt.output(name), upwind.output(name)), name


def test_mean_coolant_rebuild_keeps_the_checkpoint():
    """Save, step, restore, step; the bytes round trip; a transient step from
    a state of other inlet temperature: all bit-equal where they must be."""
    problem = tp1.build_model().thermal_problem()
    power = _tilted_power(problem)
    p = tp1.matched_internal(problem, mean_coolant=True)
    p.set_input("power", power)
    p.advance(1.0)
    p.start_transient()
    p.set_input("inlet_temperature", np.asarray(problem.inlet_temperature) - 5.0)
    probe = tp1._rollback_probe(p, 1.1 * power, 0.05)
    assert max(probe.values()) == 0.0, probe
    snap = p.save_state()
    p.set_input("power", 1.1 * power)
    p.advance(0.05)
    first = p.feedback()
    p.restore_state(p.state_from_bytes(p.state_to_bytes(snap)))
    p.set_input("power", 1.1 * power)
    p.advance(0.05)
    for name in tp1.FIELDS:
        assert np.array_equal(first[name], p.feedback()[name]), name


def test_unlike_rows_and_the_b_criteria(fast_records):
    """With the internal records standing in for the GeN-Foam default, the
    matched and the rebuilt matched runs: TP1-5b passes when equal and fails
    with 0.2 ppm planted; the rows of the default against internal_matched
    are never "pass" or "fail"."""
    def renamed(run):
        out = []
        for r in fast_records:
            if r["run"] == "internal":
                c = copy.deepcopy(r)
                c["run"] = run
                out.append(c)
        return out
    recs = list(fast_records) + renamed("genfoam") + renamed("internal_matched_mean") \
        + renamed("internal_matched")
    rows = tp1.criteria(recs)
    mean = 'genfoam (coolant="mean", default)'
    assert _row(rows, "TP1-5b", f"{mean} vs internal_matched_mean").status == "pass"
    assert _row(rows, "TP1-9b", f"event (i), {mean} vs internal_matched_mean").status == "pass"
    unlike = _row(rows, "TP1-5", f"{mean} vs internal_matched").status
    assert unlike.startswith("inside the allowed values (unlike quantities")
    next(r for r in recs if r["run"] == "genfoam" and r["kind"] == "steady")[
        "critical_boron_ppm"] += 0.2
    next(r for r in recs if r["run"] == "genfoam" and r["kind"] == "transient")[
        "history"][9]["fission_power_W"] *= 1.0 + 3e-3
    rows = tp1.criteria(recs)
    assert _row(rows, "TP1-5b", f"{mean} vs internal_matched_mean").status == "fail"
    assert _row(rows, "TP1-9b", f"event (i), {mean} vs internal_matched_mean").status == "fail"
    assert _row(rows, "TP1-5", f"{mean} vs internal_matched").status.startswith(
        "outside the allowed values (unlike quantities")


def test_genfoam_default_against_rebuilt_matched_tp1_5b_tp1_9b(tmp_path):
    """Steady state and event (i) with GeN-Foam's default output against the
    matched solver with its coolant rebuilt at the mean enthalpy (32 s
    measured, so not marked slow)."""
    _worker_or_skip(GENFOAM_SPOOL, "GARNET_GENFOAM_SPOOL")
    for run, options in (("internal_matched_mean", None),
                         ("genfoam", [f"runner=spool:{GENFOAM_SPOOL}", f"work_dir={WORK}"])):
        tp1.run_all(run, tmp_path, options, events=("steady", "i"))
    rows = tp1.criteria(tmp_path)
    for cid in ("TP1-5b", "TP1-9b"):
        row = next(r for r in rows if r.id == cid)
        print(row)
        assert row.status == "pass", row



# ---- the run set-up against expectations from outside the module ----------------------------
def _kinetics_system(model, rho_dollars, lam_gen):
    """The matrix of six-group point kinetics, unknowns (P, C_1 .. C_6)."""
    beta = np.asarray(model.kinetics.beta, dtype=float)
    lam = np.asarray(model.kinetics.decay, dtype=float)
    b = beta.sum()
    m = np.zeros((7, 7))
    m[0, 0] = (rho_dollars * b - b) / lam_gen
    m[0, 1:] = lam
    m[1:, 0] = beta / lam_gen
    m[1:, 1:] = -np.diag(lam)
    return m


def _kinetics_start(model, lam_gen):
    beta = np.asarray(model.kinetics.beta, dtype=float)
    lam = np.asarray(model.kinetics.decay, dtype=float)
    return np.concatenate([[1.0], beta / (lam * lam_gen)])


def _exact_kinetics(model, rho_of_t, lam_gen, t_end, dt=1e-5):
    """P(t_end)/P0, reactivity rho_of_t(t) in dollars; implicit Euler in steps
    of 10 microseconds (360 to a prompt period)."""
    y = _kinetics_start(model, lam_gen)
    eye = np.eye(7)
    for n in range(int(round(t_end / dt))):
        y = np.linalg.solve(eye - dt * _kinetics_system(model, rho_of_t((n + 1) * dt), lam_gen), y)
    return y[0]


def _bdf_kinetics(model, rho_at_ends, lam_gen, dt):
    """P/P0 at the ends of windows of dt with the solver's start, documented
    in garnet/transient.py ("BDF ramps from order one as history becomes
    available"): one BDF1 step, then BDF2. The reactivity of each step is
    that at its end, as an implicit window gives it."""
    ys = [_kinetics_start(model, lam_gen)]
    eye = np.eye(7)
    for n, rho in enumerate(rho_at_ends):
        m = _kinetics_system(model, rho, lam_gen)
        if n == 0:
            ys.append(np.linalg.solve(eye - dt * m, ys[-1]))
        else:
            ys.append(np.linalg.solve(eye - (2.0 / 3.0) * dt * m, (4.0 * ys[-1] - ys[-2]) / 3.0))
    return [y[0] for y in ys[1:]]


def _generation_times(model, steady):
    """Lambda (s) weighted with the flux (GARNET's flux) and with the adjoint.
    The adjoint comes from the transposed operator of a two-group diffusion
    problem in z written here: the assembly is homogeneous and reflective on
    its sides, so one column is the problem. Its k is checked against
    GARNET's to 1e-8."""
    import scipy.linalg
    cmap, fill = steady.channel_map, steady.fill
    cells = {n: cmap.to_cells(steady.result.response[n], fill[n]) for n in tp1.FIELDS}
    res, _ = model.solve(cells, boron=steady.boron, tol_k=1e-10, tol_source=1e-8)
    mats, mmap = model.materials_at(cells, boron=steady.boron)
    v = np.asarray(model.kinetics.velocities, dtype=float)
    flux = np.asarray(res.flux)
    act = model.active
    ng = flux.shape[0]
    nsf = np.stack([np.asarray(m.nu_sigma_f, dtype=float) for m in mats])
    lam_flux = (sum((flux[g][act] / v[g]).sum() for g in range(ng))
                / (sum((nsf[mmap, g][act] * flux[g][act]).sum() for g in range(ng)) / res.k_eff))
    column = mmap[0, 0, :]
    assert all(np.array_equal(mmap[i, j, :], column) for i in range(2) for j in range(2))
    n, dz = column.size, model.grid.spacing[2]
    d = np.array([[mats[c].diffusion[g] for g in range(ng)] for c in column])
    a_op, f_op = np.zeros((ng * n, ng * n)), np.zeros((ng * n, ng * n))
    chi = np.asarray(mats[0].chi, dtype=float)
    for g in range(ng):
        for k in range(n):
            i = g * n + k
            a_op[i, i] += mats[column[k]].removal[g]
            for kk in (k - 1, k + 1):
                if 0 <= kk < n:      # harmonic mean of the two cells' coefficients
                    c = 2.0 * d[k, g] * d[kk, g] / (d[k, g] + d[kk, g]) / dz ** 2
                    a_op[i, i] += c
                    a_op[i, g * n + kk] -= c
                else:                # zero flux on the face, half a cell away
                    a_op[i, i] += 2.0 * d[k, g] / dz ** 2
            for gp in range(ng):
                if gp != g:
                    a_op[i, gp * n + k] -= np.asarray(mats[column[k]].sigma_s)[gp, g]
                f_op[i, gp * n + k] += chi[g] * mats[column[k]].nu_sigma_f[gp]

    def dominant(a, f):
        w, vecs = scipy.linalg.eig(f, a)
        j = int(np.argmax(w.real))
        vec = vecs[:, j].real
        return w[j].real, vec * np.sign(vec.sum())

    k_fwd, phi = dominant(a_op, f_op)
    k_adj, adj = dominant(a_op.T, f_op.T)
    assert abs(k_fwd - res.k_eff) < 1e-8 and abs(k_adj - res.k_eff) < 1e-8
    inv_v = np.concatenate([np.full(n, 1.0 / v[g]) for g in range(ng)])
    lam_adj = (adj @ (phi * inv_v)) / (adj @ (f_op @ phi)) * k_fwd
    return lam_flux, lam_adj, res.k_eff, cells


def test_event_i_follows_point_kinetics():
    """Size and sign of event (i) against six-group point kinetics, not
    against the module. rho = +0.25 $ (sized with frozen fields), so the
    prompt jump right after the step is 1/(1 - rho) = 1.333.

    Ingredients, each computed here:
    - Generation time: 2.03e-5 s with flux weighting (GARNET's flux) and
      2.38e-5 s with adjoint weighting (transposed operator of the
      assembly's column). For comparison, 2.6e-5 s was found for the full
      core by another route.
    - Feedback: the static reactivity, by two eigenvalue solves, of the
      feedback fields the run holds at each window end: -0.0082 $ at 0.05 s
      and -0.0174 $ at 0.1 s.

    Second window (0.1 s), the size of the step.
    - Exact kinetics with that feedback, linear in time: 1.3222.
    - What is left of the implicit-step error after two windows: the
      solver's start (one BDF1 step, then BDF2) applied to the same kinetics
      gives +0.0072 (flux Lambda), +0.0079 (adjoint), +0.0082 (2.6e-5 s)
      above exact. The error has not decayed by the second window: BDF2
      overshoots.
    - Feedback in time: the exact solution with the feedback held at each
      window's end value instead of linear differs by 0.0016.
    - Band: from exact (smallest over the three Lambdas) plus the smallest
      step error minus 0.0016, up to exact (largest) plus the largest step
      error plus 0.0016: [1.3279, 1.3321]. Measured 1.3308.

    First window (0.05 s): only the sign (P > 1) and the upper end (exact
    kinetics without feedback, at the largest Lambda) are judged. The
    measured 1.3035 lies 0.0086 below 1.3121, the one-step value of an
    earlier estimate that took the Doppler coefficient of a uniform 1 K
    rise. With the feedback of the run's own fields, the one-step (BDF1)
    values are 1.3065 (flux Lambda), 1.3030 (adjoint Lambda) and 1.3008
    (2.6e-5 s). The measured value lies between the first two, so the gap is
    explained by the feedback and the generation time.

    A flipped boron sign gives P < 1 in both windows. The test also reads
    the run's applied block: the boron change in the record equals the
    change in its boron history and the sized step."""
    st = tp1.steady_state("internal")
    model, cmap, fill = st.model, st.channel_map, st.fill
    rho = tp1.reactivity_dollars(st, tp1.BORON_STEP_PPM)["dollars"]
    assert 0.23 <= rho <= 0.27
    lam_flux, lam_adj, k0, _ = _generation_times(model, st)
    lambdas = (lam_flux, lam_adj, 2.6e-5)

    tr = tp1.transient(st, "i", t_end=2 * tp1.WINDOW)
    h = tr.history
    rec = tp1._plain(tp1.transient_record(tr))
    assert rec["applied"]["boron_change_ppm"] == h[1]["boron"] - h[0]["boron"]
    assert abs(rec["applied"]["boron_change_ppm"] - tp1.BORON_STEP_PPM) < 1e-9
    beta = float(np.sum(model.kinetics.beta))
    feedback = [0.0]
    for row in h[1:]:
        cells = {n: cmap.to_cells(np.asarray(row["feedback"][n]), fill[n]) for n in tp1.FIELDS}
        k = model.solve(cells, boron=st.boron, tol_k=1e-10, tol_source=1e-8)[0].k_eff
        feedback.append((1.0 / k0 - 1.0 / k) / beta)
    times = [0.0, tp1.WINDOW, 2 * tp1.WINDOW]
    linear = lambda t: rho + float(np.interp(t, times, feedback))
    held = lambda t: rho + feedback[min(int(np.ceil(t / tp1.WINDOW - 1e-9)), 2)]
    p1, p2 = (h[i]["fission_power_W"] / h[0]["fission_power_W"] for i in (1, 2))

    exact = {lg: _exact_kinetics(model, linear, lg, 2 * tp1.WINDOW) for lg in lambdas}
    bdf = {lg: _bdf_kinetics(model, [rho + f for f in feedback[1:]], lg, tp1.WINDOW)
           for lg in lambdas}
    step_error = {lg: bdf[lg][1] - exact[lg] for lg in lambdas}
    in_time = abs(_exact_kinetics(model, held, lam_flux, 2 * tp1.WINDOW) - exact[lam_flux])
    lo = min(exact.values()) + min(step_error.values()) - in_time
    hi = max(exact.values()) + max(step_error.values()) + in_time
    upper1 = max(_exact_kinetics(model, lambda t: rho, lg, tp1.WINDOW) for lg in lambdas)
    print(f"Lambda flux {lam_flux:.3e} s, adjoint {lam_adj:.3e} s; feedback "
          f"{feedback[1]:+.4f}, {feedback[2]:+.4f} $; window 2: exact "
          + ", ".join(f"{v:.4f}" for v in exact.values()) + "; step error "
          + ", ".join(f"{v:+.4f}" for v in step_error.values())
          + f"; feedback in time {in_time:.4f}; band [{lo:.4f}, {hi:.4f}], measured {p2:.4f}. "
          f"Window 1: measured {p1:.4f}, upper {upper1:.4f}, one step "
          + ", ".join(f"{bdf[lg][0]:.4f}" for lg in lambdas))
    assert 1.0 < p1 <= upper1
    assert lo <= p2 <= hi, (lo, p2, hi)


def test_event_ii_moves_the_inlet_front():
    """Event (ii) against the channel's own physics. Once the front has
    passed, the coolant of the first thermal cell is colder by the inlet step
    of 5 K, plus that cell's own change of temperature rise.
    - Its bulk temperature lies about half the cell's rise above the inlet
      (dT0 = T_cell - T_in at the steady state, 0.19 K here). A relative
      change x of the cell's heat gives about x dT0. The heat lags the power,
      but a colder film draws a little more heat, so the bound used is
      (|P/P0 - 1| + 0.5) dT0.
    - At 0.25 s, five implicit steps of 50 ms with a transit time tau of the
      cell (computed here from the mass flow) leave
      5 K (1 + dt/tau)^-5 of the front.
    Also the power must end above its start after 2 s: a colder inlet adds
    reactivity through the moderator.
    Measured: -4.98 K against -5, inside the band; P(2 s)/P0 = 1.161.
    A step of 0 gives a change of about 0 K and fails."""
    st = tp1.steady_state("internal")
    problem = st.problem
    t_in = float(problem.inlet_temperature[0])
    t0 = float(np.asarray(st.result.response["coolant_temperature"])[0, 0])
    tr = tp1.transient(st, "ii", t_end=0.25)
    t1 = float(st.thermal.output("coolant_temperature")[0, 0])
    p = tr.history[-1]["fission_power_W"] / tr.history[0]["fission_power_W"]
    rho = float(np.asarray(st.result.response["coolant_density"])[0, 0])
    velocity = float(problem.mass_flow[0]) / (rho * float(problem.flow_area[0]))
    tau = float(problem.z_faces[1] - problem.z_faces[0]) / velocity
    front = 5.0 * (1.0 + tp1.WINDOW / tau) ** -5
    half = t0 - t_in
    bound = (abs(p - 1.0) + 0.5) * half + front
    change = t1 - t0
    print(f"first cell: change {change:+.4f} K, expected -5 within {bound:.4f} K "
          f"(dT0 {half:.4f} K, P/P0 {p:.4f}, tau {tau * 1e3:.1f} ms, front left {front:.1e} K)")
    assert abs(change - (-5.0)) <= bound
    # the record says what was applied, and it is what the first cell shows
    applied = tp1._plain(tp1.transient_record(tr))["applied"]
    assert np.allclose(applied["inlet_before_K"], problem.inlet_temperature, rtol=0, atol=1e-12)
    recorded = float(np.mean(applied["inlet_after_K"]) - np.mean(applied["inlet_before_K"]))
    print(f"recorded inlet change {recorded:+.4f} K")
    assert abs(change - recorded) <= bound
    full = tp1.transient(st, "ii")
    end = full.history[-1]["fission_power_W"] / full.history[0]["fission_power_W"]
    print(f"P(2 s)/P0 = {end:.4f}")
    assert end > 1.0


@pytest.mark.parametrize("run, steps", [("internal", 1), ("internal_matched", 5),
                                        ("internal_matched_mean", 5)])
def test_thermal_steps_per_window(run, steps):
    """The number of thermal steps per window pass, counted at GARNET's
    channel solver (every call of ChannelSolver.step), not read from an
    option: internal 1 of 50 ms; the matched runs 5 of 10 ms."""
    st = tp1.steady_state(run)
    solver = st.thermal.solver
    calls = []
    original = solver.step

    def counting(state, power, dt, *args, **kwargs):
        calls.append(float(dt))
        return original(state, power, dt, *args, **kwargs)

    solver.step = counting
    tr = tp1.transient(st, "i", t_end=2 * tp1.WINDOW)
    passes = sum(h["passes"] for h in tr.history[1:])
    print(f"{run}: {len(calls)} steps in {passes} passes, dt {sorted(set(calls))}")
    assert len(calls) == steps * passes
    assert np.allclose(calls, tp1.WINDOW / steps, rtol=1e-12, atol=0.0)


def _all_runs(fast_records):
    """Every run as a copy of the internal solver's records: all differences 0."""
    out = []
    for run in tp1.ALL_RUNS:
        for r in fast_records:
            if r["run"] == "internal":
                c = copy.deepcopy(r)
                c["run"] = run
                out.append(c)
    return out


def _judged_status(recs, cid, subject):
    return _row(tp1.criteria(recs), cid, subject).status


def test_every_judged_row_at_its_limit_with_both_signs(fast_records):
    """For every judged row: each judged quantity planted at 0.9 of its limit
    passes and at 1.1 of it fails, with either sign (critical boron, each
    field in one cell, the power of one window, the balance, the
    iterations)."""
    base = _all_runs(fast_records)
    rows = tp1.criteria(base)
    judged = [r for r in rows if r.status in ("pass", "fail")]
    assert all(r.status == "pass" for r in judged), [r for r in judged if r.status != "pass"]

    def steady_of(recs, run):
        return next(r for r in recs if r["run"] == run and r["kind"] == "steady")

    def event_of(recs, run):
        return next(r for r in recs if r["run"] == run and r["kind"] == "transient")

    checked = []
    for cid, run, ref, ppm, kelvin, density, label, judged_pair in tp1.STEADY_PAIRS:
        if not judged_pair:
            continue
        subject = f"{label} vs {ref}"
        for key, limit in (("boron", ppm), ("fuel_temperature", kelvin),
                           ("coolant_temperature", kelvin), ("coolant_density", density)):
            for sign in (1.0, -1.0):
                for factor, want in ((0.9, "pass"), (1.1, "fail")):
                    recs = copy.deepcopy(base)
                    st = steady_of(recs, run)
                    if key == "boron":
                        st["critical_boron_ppm"] += sign * factor * limit
                    else:
                        st["response"][key][0][5] += sign * factor * limit
                    got = _judged_status(recs, cid, subject)
                    assert got == want, (cid, key, sign, factor, got)
        checked.append(cid)
    for cid, run, ref, rel, label, judged_pair in tp1.EVENT_PAIRS:
        if not judged_pair:
            continue
        subject = f"event (i), {label} vs {ref}"
        for sign in (1.0, -1.0):
            for factor, want in ((0.9, "pass"), (1.1, "fail")):
                recs = copy.deepcopy(base)
                event_of(recs, run)["history"][11]["fission_power_W"] *= 1.0 + sign * factor * rel
                got = _judged_status(recs, cid, subject)
                assert got == want, (cid, sign, factor, got)
        checked.append(cid)
    for run in tp1.ALL_RUNS:
        tol = steady_of(base, run)["participant"]["balance_tolerance"]
        for sign in (1.0, -1.0):
            for factor, want in ((0.9, "pass"), (1.1, "fail")):
                recs = copy.deepcopy(base)
                steady_of(recs, run)["balance"] = sign * factor * tol
                assert _judged_status(recs, "TP1-2", run) == want, (run, sign, factor)
        for iterations, converged, want in ((30, True, "pass"), (31, True, "fail"),
                                            (15, False, "fail")):
            recs = copy.deepcopy(base)
            st = steady_of(recs, run)
            st["iterations"], st["converged"] = iterations, converged
            assert _judged_status(recs, "TP1-1", run) == want, (run, iterations, converged)
    # every run must use the same host tolerances
    for run in tp1.ALL_RUNS:
        recs = copy.deepcopy(base)
        steady_of(recs, run)["tolerances"]["coolant_temperature"] *= 2.0
        assert _judged_status(recs, "TP1-1", run) == "fail", run
    checked += ["TP1-1", "TP1-2"]
    assert sorted(set(checked)) == sorted({"TP1-1", "TP1-2", "TP1-3", "TP1-4", "TP1-5",
                                           "TP1-5b", "TP1-7", "TP1-8", "TP1-9", "TP1-9b"})


def test_a_record_carries_the_sources_of_the_import_and_the_start_time():
    from garnet.benchmarks import neacrp_coupled as nc
    rec = tp1._finish(dict(kind="x"))
    assert rec["versions"]["sources"] == nc._SOURCES_AT_IMPORT
    assert rec["started"] == nc.STARTED_AT_IMPORT <= rec["finished"]
