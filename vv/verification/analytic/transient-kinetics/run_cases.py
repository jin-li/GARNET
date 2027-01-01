"""Temporal-convergence ladders and exact-reference comparisons behind the
transient kinetics verification tests.

    OMP_NUM_THREADS=1 PYTHONPATH=../../../.. python run_cases.py [section ...]   # ~10 min on one CPU thread

Sections (one data/<section>.json each): ode, ramp, step, adaptive, spectra,
dense, events, pk, equilibrium, iqs, slowstep. Without arguments all run.

Reuses the problem definitions of tests/verification/test_kinetics_reference.py,
test_transient_point_kinetics.py, test_delayed_spectra.py,
test_transient_spn_equilibrium.py, test_quasistatic_accuracy.py and
test_timescheme.py, with longer ladders than the unit tests.
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "common"))
sys.path.insert(0, str(HERE.parents[3] / "tests" / "verification"))
import vvtools as vv  # noqa: E402

import test_kinetics_reference as tk  # noqa: E402
import test_transient_point_kinetics as tp  # noqa: E402
import test_quasistatic_accuracy as tq  # noqa: E402
import test_transient_spn_equilibrium as te  # noqa: E402

from garnet import (Kinetics, Material, Model, TimeControl, TransientSDPNSolver,  # noqa: E402
                    TransientSDP3Solver, TransientSolver,
                    quasistatic_coupled_transient)
from garnet.coupling import coupled_transient  # noqa: E402
from garnet.timescheme import BDF  # noqa: E402

R = vv.Report(__file__)
PROV = vv.provenance()


def save(name, **payload):
    R.save_json(f"{name}.json", dict(provenance=PROV, **payload))
    print(f"[{name}] written", flush=True)


def timed(fn, *a, **kw):
    with vv.Timer() as t:
        out = fn(*a, **kw)
    return out, t.s


# ------------------------------------------------------------------ ode
def sec_ode():
    """BDF1-6 recurrences on y' = -4 y with exact startup values
    (test_timescheme.test_bdf_converges_on_smooth_stiff_decay)."""
    lam, t_end = -4.0, 2.0
    exact = np.exp(lam * t_end)

    def integrate(q, dt):
        s = BDF(q)
        y = np.array(1.0)
        s.start([y])
        for step in range(1, q):
            y = np.array(np.exp(lam * step * dt))
            s.push([y])
        for step in range(q, int(round(t_end / dt)) + 1):
            a0 = s.a0(step)
            y = np.array(a0 * s.carried(step)[0] / (a0 - dt * lam))
            s.push([y])
        return float(y)

    dts = [0.1, 0.05, 0.025, 0.0125, 0.00625]
    rows = [dict(order=q, dt=dts, err=[abs(integrate(q, dt) / exact - 1.0) for dt in dts])
            for q in range(1, 7)]
    save("ode", lam=lam, t_end=t_end, cases=rows)


# ----------------------------------------------------------------- ramp
RAMP_SCHEMES = [
    ("backward-euler", "BE", {}),
    ("crank-nicolson", "CN", {}),
    ("bdf2", "BDF2", {}),
    ("bdf3", "BDF3 uniform start", {}),
    ("bdf3", "BDF3 graded start", dict(bdf_startup="graded")),
    ("bdf4", "BDF4 uniform start", {}),
    ("bdf4", "BDF4 graded start", dict(bdf_startup="graded")),
    ("bdf5", "BDF5 uniform start", {}),
    ("bdf6", "BDF6 uniform start", {}),
]


def sec_ramp():
    """Smooth 0.537 $ absorption ramp over 0.2 s vs a Radau (rtol 1e-12) solve."""
    ns = [20, 40, 80, 160, 320, 640]
    cases = []
    for scheme, label, kw in RAMP_SCHEMES:
        rows = []
        for n in ns:
            res, s = timed(tk._solve, tk._ramp_problem(), dt=tk.T_END / n, time_scheme=scheme, **kw)
            rows.append(dict(n=n, dt=tk.T_END / n, steps=len(res.times) - 1,
                             err=abs(res.power[-1] / tk.RAMP_REFERENCE - 1.0), seconds=s))
        print(f"  ramp {label:20s}", [f"{r['err']:.2e}" for r in rows], flush=True)
        cases.append(dict(scheme=scheme, label=label, options=kw, rows=rows))
    save("ramp", reference=tk.RAMP_REFERENCE, t_end=tk.T_END, cases=cases)


# ----------------------------------------------------------------- step
def sec_step():
    """0.537 $ absorption step at t = 0+ with six families vs expm."""
    base, pert = tk._one_group(), tk._one_group(tk.STEP)
    cases = []
    for scheme, label in (("backward-euler", "BE"), ("bdf2", "BDF2"), ("crank-nicolson", "CN"),
                          ("bdf3", "BDF3")):
        rows = []
        for n in (20, 40, 80, 160, 320, 640):
            res, s = timed(tk._solve, tk._step_problem(base, pert), dt=tk.T_END / n,
                           time_scheme=scheme)
            ref = tk._step_reference(base, pert, tk.KIN, res.times)
            err = np.abs(res.power / ref - 1.0)
            rows.append(dict(n=n, dt=tk.T_END / n, err_end=err[-1], err_max=err.max(), seconds=s))
        print(f"  step {label:6s}", [f"{r['err_end']:.2e}" for r in rows], flush=True)
        cases.append(dict(scheme=scheme, label=label, rows=rows))
    # one trajectory at T/40 per scheme for the figure, plus the dense reference
    traj = {}
    for scheme in ("backward-euler", "bdf2", "crank-nicolson"):
        res = tk._solve(tk._step_problem(base, pert), dt=tk.T_END / 40, time_scheme=scheme)
        traj[scheme] = dict(t=res.times.tolist(), p=np.asarray(res.power).tolist())
    tt = np.linspace(0, tk.T_END, 801)
    traj["reference"] = dict(t=tt.tolist(), p=tk._step_reference(base, pert, tk.KIN, tt).tolist())
    save("step", t_end=tk.T_END, rho_dollars=tk.STEP / tk.SIGMA_A / tk.BETA.sum(),
         p_end_reference=float(traj["reference"]["p"][-1]), cases=cases, trajectories=traj)


# -------------------------------------------------------------- adaptive
def sec_adaptive():
    """Adaptive BDF on the step (vs expm) and the ramp (vs Radau): error and
    work against rtol; automatic order against fixed maximum orders."""
    base, pert = tk._one_group(), tk._one_group(tk.STEP)
    rtols = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
    configs = [("bdf1", False, "BE (bdf1)"), ("bdf2", False, "BDF2"),
               ("bdf3", False, "BDF3"), ("bdf4", False, "BDF4"), ("bdf5", False, "BDF5"),
               ("bdf5", True, "BDF1--5 automatic")]
    out = {}
    for problem in ("step", "ramp"):
        cases = []
        for scheme, auto, label in configs:
            rows = []
            for rtol in rtols:
                prob = tk._step_problem(base, pert) if problem == "step" else tk._ramp_problem()
                ab = {"rtol": rtol}
                if scheme.startswith("bdf"):
                    ab["automatic_order"] = auto
                try:
                    res, s = timed(tk._solve, prob, dt=1e-4 if problem == "ramp" else 1e-3,
                                   time_scheme=scheme, step_solver="monolithic",
                                   multigroup_kwargs={"rtol": 1e-13}, adaptive_bdf=ab)
                except Exception as exc:  # noqa: BLE001
                    rows.append(dict(rtol=rtol, failed=str(exc)[:200]))
                    continue
                if problem == "step":
                    ref = tk._step_reference(base, pert, tk.KIN, res.times)
                    err = np.abs(res.power / ref - 1.0)
                    e_end, e_max = err[-1], err.max()
                else:
                    e_end = abs(res.power[-1] / tk.RAMP_REFERENCE - 1.0)
                    e_max = None
                rows.append(dict(rtol=rtol, accepted=len(res.times) - 1,
                                 rejected=int(res.rejected_steps), err_end=e_end, err_max=e_max,
                                 seconds=s, orders=list(map(int, res.time_orders))))
            print(f"  adaptive {problem} {label:18s}",
                  [f"{r.get('err_end', float('nan')):.1e}/{r.get('accepted', -1)}" for r in rows],
                  flush=True)
            cases.append(dict(scheme=scheme, automatic=auto, label=label, rows=rows))
        out[problem] = cases
    save("adaptive", rtols=rtols, **out)


# --------------------------------------------------------------- spectra
def sec_spectra():
    """Two groups, two families, distinct delayed spectra: BDF2 vs expm."""
    out = []
    for cid, chi_d in (("total $\\chi$", None), ("single $\\chi_d$", [0.6, 0.4]),
                       ("per-family $\\chi_d$", [[0.7, 0.3], [0.5, 0.5]])):
        kin = Kinetics(velocities=[1e7, 3e5], beta=[0.0025, 0.004], decay=[0.03, 0.3],
                       chi_delayed=chi_d)
        base, pert = tk._two_group(), tk._two_group(0.0004)
        rows = []
        for n in (40, 80, 160, 320):
            res, s = timed(tk._solve, tk._step_problem(base, pert), kin, dt=tk.T_END / n,
                           time_scheme="bdf2")
            ref = tk._step_reference(base, pert, kin, res.times)
            late = res.times >= 0.5 * tk.T_END - 1e-12
            rows.append(dict(n=n, err_end=abs(res.power[-1] / ref[-1] - 1),
                             err_late=float(np.max(np.abs(res.power[late] / ref[late] - 1))),
                             seconds=s))
        plain = Kinetics(velocities=[1e7, 3e5], beta=[0.0025, 0.004], decay=[0.03, 0.3])
        p_ref = tk._step_reference(base, pert, kin, [tk.T_END])[0]
        p_ign = tk._step_reference(base, pert, plain, [tk.T_END])[0]
        out.append(dict(case=cid, p_end=p_ref, ignored_shift=p_ign / p_ref - 1, rows=rows))
        print(f"  spectra {cid}: P={p_ref:.4f}", [f"{r['err_end']:.1e}" for r in rows], flush=True)
    save("spectra", cases=out)


def sec_dense():
    """test_delayed_spectra: garnet steps vs the same BE/BDF2 recurrence on the
    dense 4x4 neutron-precursor system, every option combination."""
    rows = []
    base = Material(diffusion=[1.2, 0.4], sigma_a=[0.02, 0.08], nu_sigma_f=[0.01, 0.12],
                    chi=[0.8, 0.2], sigma_s=[[0.0, 0.025], [0.002, 0.0]])
    pert = Material(diffusion=base.diffusion, sigma_a=[0.019, 0.079], nu_sigma_f=base.nu_sigma_f,
                    chi=base.chi, sigma_s=base.sigma_s)
    spectra = np.array([[0.25, 0.75], [0.6, 0.4]])
    for per_family in (False, True):
        for scheme in ("backward-euler", "bdf2"):
            for step_solver in ("fixed-point", "monolithic"):
                sup = spectra if per_family else spectra[0]
                kin = Kinetics(velocities=[100.0, 20.0], beta=[0.02, 0.01], decay=[0.1, 0.8],
                               chi_delayed=sup)
                core = Model(size=(1, 1, 1), cells=(1, 1, 1)).fill(base)
                core.set_boundary("reflective").set_kinetics(kin)
                st = core.steady(device="cpu", tol_k=1e-12, tol_source=1e-12)
                x0 = np.r_[st.flux.reshape(2) * st.k_eff, kin.beta / kin.decay]
                fam = spectra if per_family else np.tile(sup, (2, 1))
                prompt = base.chi - kin.beta @ fam
                A = np.zeros((4, 4))
                A[:2, :2] = (-np.diag(pert.removal) + pert.sigma_s.T
                             + np.outer(prompt, base.nu_sigma_f) / st.k_eff)
                A[:2, 2:] = fam.T * kin.decay
                A[:2] *= kin.velocities[:, None]
                A[2:, :2] = np.outer(kin.beta, base.nu_sigma_f) / st.k_eff
                A[2:, 2:] = -np.diag(kin.decay)
                w, nst = 0.01, 8
                hist, pref = [x0], [1.0]
                for k in range(nst):
                    if scheme == "bdf2" and k:
                        x = np.linalg.solve(1.5 * np.eye(4) - w * A, 2 * hist[-1] - 0.5 * hist[-2])
                    else:
                        x = np.linalg.solve(np.eye(4) - w * A, hist[-1])
                    hist.append(x)
                    pref.append(base.nu_sigma_f @ x[:2] / st.k_eff)
                res, s = timed(core.transient, at=lambda t: ([base if t == 0 else pert], None),
                               device="cpu", t_end=nst * w, dt=w, initial_steady=st,
                               step_solver=step_solver, time=TimeControl(scheme=scheme), tol_step=1e-11,
                               multigroup_kwargs={"rtol": 1e-12})
                rows.append(dict(per_family=per_family, scheme=scheme, step_solver=step_solver,
                                 power=float(np.max(np.abs(np.asarray(res.power) / pref - 1))),
                                 flux=float(np.max(np.abs(res.flux_numpy.reshape(2) / hist[-1][:2] - 1))),
                                 precursors=float(np.max(np.abs(
                                     res.raw.precursors.reshape(2) / hist[-1][2:] - 1))),
                                 p_end=float(res.power[-1]), seconds=s))
    save("dense", cases=rows)


# ---------------------------------------------------------------- events
def sec_events():
    """Restarts at interior events vs piecewise expm."""
    t_e, d1, d2 = 0.5 * tk.T_END, tk.STEP, -0.0002
    base = tk._one_group()
    k0, x0 = tk._initial_state(base, tk.KIN)

    def ref_two():
        xe = expm(tk._kinetics_matrix(tk._one_group(d1), tk.KIN, k0) * t_e) @ x0
        xe = expm(tk._kinetics_matrix(tk._one_group(d2), tk.KIN, k0) * (tk.T_END - t_e)) @ xe
        return xe[0] * tk.NU_SIGMA_F / k0

    def ref_late():
        xe = expm(tk._kinetics_matrix(tk._one_group(d1), tk.KIN, k0) * (tk.T_END - t_e)) @ x0
        return xe[0] * tk.NU_SIGMA_F / k0

    two = tk._event_problem(base, tk._one_group(d1), tk._one_group(d2), t_e)
    late = tk._event_problem(base, base, tk._one_group(d1), t_e)
    specs = [
        ("BDF2, no restart", two, ref_two(), dict(time_scheme="bdf2")),
        ("BDF2, restart at event", two, ref_two(), dict(time_scheme="bdf2", bdf_restart_times=[t_e])),
        ("BDF3 uniform, restart", two, ref_two(), dict(time_scheme="bdf3", bdf_restart_times=[t_e])),
        ("BDF3 graded, restart", two, ref_two(),
         dict(time_scheme="bdf3", bdf_restart_times=[t_e], bdf_startup="graded")),
        ("CN, no restart (step at $t_e$)", late, ref_late(), dict(time_scheme="crank-nicolson")),
        ("CN, restart (step at $t_e$)", late, ref_late(),
         dict(time_scheme="crank-nicolson", bdf_restart_times=[t_e])),
        ("CN, restart (smooth ramp)", tk._ramp_problem(), tk.RAMP_REFERENCE,
         dict(time_scheme="crank-nicolson", bdf_restart_times=[t_e])),
    ]
    cases = []
    for label, prob, ref, kw in specs:
        rows = []
        for n in (40, 80, 160, 320, 640):
            res, s = timed(tk._solve, prob, dt=tk.T_END / n, **kw)
            rows.append(dict(n=n, dt=tk.T_END / n, err=abs(res.power[-1] / ref - 1), seconds=s))
        print(f"  events {label:32s}", [f"{r['err']:.2e}" for r in rows], flush=True)
        cases.append(dict(label=label, rows=rows))
    save("events", t_event=t_e, cases=cases)


# -------------------------------------------------------------------- pk
def sec_pk():
    """12^3 bare core, uniform +0.5 $ absorption step over 0.1 s (prompt jump
    and start of the delayed rise): diffusion, SDP1 and SDP3 space-time
    kinetics vs Radau point kinetics. The diffusion ladders use tol_step 1e-10
    from a tight steady state; a default-tolerance series shows the floor that
    the default tol_step sets once the step error falls below it."""
    rho, T = 0.5, 0.1
    st = tp._tight_steady()

    def reference(k0, times):
        a = tp.NU_SIGMA_F / k0
        dsa = rho * tp.BETA * a
        rhs = lambda _t, y: [tp.V * ((dsa - tp.BETA * a) * y[0] + tp.LAM * y[1]),  # noqa: E731
                             tp.BETA * a * y[0] - tp.LAM * y[1]]
        return solve_ivp(rhs, (0, T), [1.0, tp.BETA * a / tp.LAM], method="Radau",
                         t_eval=times, rtol=1e-11, atol=1e-13).y[0]

    def run_diffusion(dt, scheme, tight):
        k0 = st.k_eff if tight else tp._core().transient(
            at=lambda t: ([tp.BASE], None), device="cpu", t_end=1e-3, dt=1e-3).k0
        prob = tp.absorption_step_problem(rho * tp.BETA * tp.NU_SIGMA_F / k0)
        kw = dict(tol_step=1e-10, initial_steady=st) if tight else {}
        with vv.Timer() as t:
            res = tp._core().transient(at=prob, device="cpu", t_end=T, dt=dt, time=TimeControl(scheme=scheme), **kw)
        ref = reference(k0, res.times)
        return res, ref, np.abs(np.asarray(res.power) - ref) / ref, t.s

    ladders = []
    for scheme, tight, dts in (("backward-euler", True, (8e-4, 4e-4, 2e-4, 1e-4, 5e-5)),
                               ("bdf2", True, (8e-4, 4e-4, 2e-4, 1e-4, 5e-5)),
                               ("bdf2", False, (2e-4, 1e-4, 5e-5))):
        rows = []
        for dt in dts:
            _, _, err, s = run_diffusion(dt, scheme, tight)
            rows.append(dict(dt=dt, err_max=float(err.max()), err_end=float(err[-1]), seconds=s))
        print(f"  pk diffusion {scheme} tight={tight}", [f"{r['err_max']:.2e}" for r in rows],
              flush=True)
        ladders.append(dict(model="diffusion", scheme=scheme,
                            tol="$10^{-10}$" if tight else "default", rows=rows))
    models = []
    res, ref, err, s = run_diffusion(1e-4, "backward-euler", False)
    traj = dict(t=res.times[::5].tolist(), p=np.asarray(res.power)[::5].tolist(),
                ref=ref[::5].tolist(), err=err[::5].tolist())
    models.append(dict(model="diffusion", dt=1e-4, err_max=float(err.max()), err_end=float(err[-1]),
                       p_end=float(res.power[-1]), k0=float(res.k0), seconds=s))
    for name, cls in (("SDP1", partial(TransientSDPNSolver, order=1)), ("SDP3", TransientSDP3Solver)):
        k0 = cls(tp.GRID, lambda t: ([tp.BASE], None), tp.KIN, device="cpu").solve(
            t_end=1e-3, dt=1e-3).k0
        prob = tp.absorption_step_problem(rho * tp.BETA * tp.NU_SIGMA_F / k0)
        res, s = timed(cls(tp.GRID, prob, tp.KIN, device="cpu").solve, t_end=T, dt=1e-4)
        ref = reference(k0, res.times)
        err = np.abs(np.asarray(res.power) - ref) / ref
        models.append(dict(model=name, dt=1e-4, err_max=float(err.max()), err_end=float(err[-1]),
                           p_end=float(res.power[-1]), k0=float(res.k0), seconds=s))
        print(f"  pk {name}: max err {err.max():.2e} ({s:.0f}s)", flush=True)
    save("pk", rho_dollars=rho, t_end=T, cells=int(np.prod(tp.GRID.shape)), ladders=ladders,
         models=models, trajectory=traj)


def sec_pkfloor():
    """The same +0.5 $ step over 0.5 s (prompt jump and delayed rise, up to
    10^4 steps) at the default tol_step: BE and BDF2."""
    rho, T = 0.5, 0.5
    k0 = tp._core().transient(at=lambda t: ([tp.BASE], None), device="cpu", t_end=1e-3, dt=1e-3).k0
    a = tp.NU_SIGMA_F / k0
    dsa = rho * tp.BETA * a
    rhs = lambda _t, y: [tp.V * ((dsa - tp.BETA * a) * y[0] + tp.LAM * y[1]),  # noqa: E731
                         tp.BETA * a * y[0] - tp.LAM * y[1]]
    ladders = []
    for scheme in ("backward-euler", "bdf2"):
        rows = []
        for dt in (2e-4, 1e-4, 5e-5):
            res, s = timed(tp._core().transient, at=tp.absorption_step_problem(dsa), device="cpu",
                           t_end=T, dt=dt, time=TimeControl(scheme=scheme))
            ref = solve_ivp(rhs, (0, T), [1.0, tp.BETA * a / tp.LAM], method="Radau",
                            t_eval=res.times, rtol=1e-11, atol=1e-13).y[0]
            err = np.abs(np.asarray(res.power) - ref) / ref
            rows.append(dict(dt=dt, err_max=float(err.max()), err_end=float(err[-1]),
                             t_at_max=float(res.times[int(np.argmax(err))]), seconds=s))
        print(f"  pkfloor {scheme}", [f"{r['err_max']:.2e}" for r in rows], flush=True)
        ladders.append(dict(scheme=scheme, rows=rows))
    save("pkfloor", rho_dollars=rho, t_end=T, ladders=ladders)


# ----------------------------------------------------------- equilibrium
def sec_equilibrium():
    """Unperturbed transients from the steady state: max |P - 1| per solver,
    geometry, delayed spectrum and dt (test_transient_spn_equilibrium), and
    BDF1-6 on the 12^3 core (test_transient_point_kinetics)."""
    rows = []
    for solver in te._SOLVERS:
        cls, kw = te._SOLVERS[solver]
        for geometry in ("cartesian", "cylindrical"):
            grid, mmap = te._grid(geometry)
            for spectrum in te._SPECTRA:
                kin = Kinetics(velocities=[1e7, 3e5], beta=[0.004, 0.0025], decay=[0.08, 1.2],
                               chi_delayed=te._SPECTRA[spectrum])
                for dt in (5e-4, 5e-2):
                    res, s = timed(lambda: cls(grid, lambda t: (te.MATS, mmap), kin, bc=te.BC,
                                               device="cpu", **kw).solve(
                        t_end=4 * dt, dt=dt, tol_step=1e-11, steady_kwargs=te._TIGHT))
                    rows.append(dict(solver=solver, geometry=geometry, spectrum=spectrum, dt=dt,
                                     drift=float(np.max(np.abs(np.asarray(res.power) - 1))),
                                     seconds=s))
        print(f"  equilibrium {solver}: max drift "
              f"{max(r['drift'] for r in rows if r['solver'] == solver):.1e}", flush=True)
    bdf = []
    st = tp._tight_steady()
    for q in range(1, 7):
        res, s = timed(tp._core().transient, at=lambda _t: ([tp.BASE], None), device="cpu",
                       t_end=0.06, dt=0.01, initial_steady=st, time=TimeControl(scheme=f"bdf{q}"),
                       tol_step=1e-10)
        bdf.append(dict(order=q, drift=float(np.max(np.abs(np.asarray(res.power) - 1))),
                        orders=list(map(int, res.time_orders)), seconds=s))
    widths = [0.007, 0.011, 0.004, 0.013, 0.009, 0.016]
    res = tp._core().transient(at=lambda _t: ([tp.BASE], None), device="cpu", t_end=sum(widths),
                               dt=widths, initial_steady=st, time=TimeControl(scheme="bdf5"), tol_step=1e-10)
    bdf.append(dict(order="5 (variable widths)",
                    drift=float(np.max(np.abs(np.asarray(res.power) - 1))),
                    orders=list(map(int, res.time_orders)), seconds=None))
    save("equilibrium", spn=rows, bdf=bdf)


# ------------------------------------------------------------------- iqs
def sec_iqs():
    """Predictor-corrector IQS and adiabatic vs the full coupled diffusion
    transient at dt = 0.25 ms, localized thermal-absorption decrease."""
    out = []
    for geometry in ("xz", "rz"):
        grid = tq.grid_for(geometry)
        opts = dict(t_end=tq.T_END, dt=tq.DT, dt_thermal=tq.DT, problem_at=tq.problem(grid))
        full, s_full = timed(coupled_transient, tq.context(grid), **opts)
        rows = []
        for mult in (16, 8, 4, 2, 1):
            row = dict(shape_dt=mult * tq.DT)
            for method in ("iqs", "adiabatic"):
                res, s = timed(quasistatic_coupled_transient, tq.context(grid),
                               shape_dt=mult * tq.DT, shape_method=method, **opts)
                row[method] = float(np.max(np.abs(np.asarray(res.power) / np.asarray(full.power) - 1)))
                row[method + "_s"] = s
                if method == "iqs":
                    c = res.counters
                    row["shape_solves"] = int(c.get("iqs_shape_solves", -1))
                    row["corrector_iterations"] = int(c.get("iqs_corrector_iterations", -1))
                    row["rejections"] = int(c.get("iqs_interval_rejections", -1))
                    row["unconverged"] = int(c.get("iqs_unconverged_accepts", -1))
            rows.append(row)
            print(f"  iqs {geometry} shape_dt={mult}dt iqs={row['iqs']:.2e} "
                  f"adiabatic={row['adiabatic']:.2e}", flush=True)
        out.append(dict(geometry=geometry, full_seconds=s_full, p_end=float(full.power[-1]),
                        p_max=float(np.max(full.power)), t=np.asarray(full.times).tolist(),
                        p=np.asarray(full.power).tolist(), rows=rows))
    save("iqs", dt=tq.DT, t_end=tq.T_END, cases=out)


# -------------------------------------------------------------- slowstep
def sec_slowstep():
    """Audit O12/O13: slow near-critical steps are solved, not accepted
    unchanged. Deviation at tol_step 1e-6 against a tol_step 1e-12 diffusion
    solve, and the share of steps whose power did not move."""
    rows = []
    for dollars in (0.002, 0.02):
        prob = tk._step_problem(tk._one_group(), tk._one_group(dollars * tk.BETA.sum() * tk.SIGMA_A))
        for oname, outer in (("Anderson", {}), ("rebalanced Picard", dict(rebalance=True,
                                                                          anderson_depth=1))):
            p, s = {}, {}
            for tol in (1e-6, 1e-12):
                r, s[tol] = timed(TransientSolver(tk.GRID, prob, tk.KIN, bc="reflective",
                                                  device="cpu").solve,
                                  t_end=10.0, dt=0.05, tol_step=tol, time_scheme="backward-euler",
                                  **outer)
                p[tol] = np.asarray(r.power)
            rows.append(dict(model=f"diffusion, {oname}", dollars=dollars,
                             dev=float(np.max(np.abs(p[1e-6] / p[1e-12] - 1))),
                             frozen=int(np.sum(np.diff(p[1e-6]) <= 0)), steps=len(p[1e-6]) - 1,
                             seconds=s[1e-6]))
    prob = tk._step_problem(tk._one_group(), tk._one_group(0.002 * tk.BETA.sum() * tk.SIGMA_A))
    ref = np.asarray(TransientSolver(tk.GRID, prob, tk.KIN, bc="reflective", device="cpu").solve(
        t_end=2.0, dt=0.05, tol_step=1e-12, time_scheme="backward-euler").power)
    for name in sorted(tk._O13_MODELS):
        r, s = timed(tk._O13_MODELS[name](prob).solve, t_end=2.0, dt=0.05)
        p = np.asarray(r.power)
        rows.append(dict(model=name.upper(), dollars=0.002, dev=float(np.max(np.abs(p / ref - 1))),
                         frozen=int(np.sum(np.diff(p) <= 0)), steps=len(p) - 1, seconds=s))
    for r in rows:
        print(f"  slowstep {r['model']:28s} {r['dollars']} dev={r['dev']:.1e} frozen={r['frozen']}",
              flush=True)
    save("slowstep", cases=rows)


SECTIONS = dict(ode=sec_ode, ramp=sec_ramp, step=sec_step, adaptive=sec_adaptive,
                spectra=sec_spectra, dense=sec_dense, events=sec_events, pk=sec_pk, pkfloor=sec_pkfloor,
                equilibrium=sec_equilibrium, iqs=sec_iqs, slowstep=sec_slowstep)

if __name__ == "__main__":
    for name in (sys.argv[1:] or SECTIONS):
        with vv.Timer() as t:
            SECTIONS[name]()
        print(f"== {name}: {t.s:.0f} s", flush=True)
