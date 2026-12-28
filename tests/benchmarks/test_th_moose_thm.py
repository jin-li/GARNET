"""MOOSE's thermal-hydraulics module (THM) behind the participant contract
(garnet.th.adapters.moose_thm; docs/th_coupling.md, sections 3, 6 and 7).

Three groups of tests:

* Without a solver: the water tables, the axial mesh, the decks and data files
  the adapter writes, and the whole path from the job a runner receives to the
  contract's outputs, with a stand-in for MOOSE (:class:`FakeMoose`) that
  writes result files of a known state. These always run.
* With MOOSE: a few properties of the real solver (restart continuity, one
  process for all channels against one for each, a refused solve). They run
  through the spool worker of the container that has ``moose-opt``
  (``GARNET_THM_SPOOL``) in a folder that both containers see
  (``GARNET_THM_WORK``); there is no default for either, and the tests are
  skipped, with the reason, when a variable is unset or no worker is alive.
* The shared conformance suite (garnet.th.conformance) with the values the
  adapter states in its ``conformance`` dictionary.

Record: vv/verification/th-coupling/moose-thm.md.
"""

import glob
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import uuid

import numpy as np
import pytest

from garnet.th import OUTPUTS, ThermalParticipant, ThermalSolveError
from garnet.th import conformance as C
from garnet.th import water as W
from garnet.th.adapters.moose_thm import (MooseTHMParticipant, RunFolder, _AxialMesh,
                                          _water_properties, write_water_tables)
from garnet.th.runner import SpoolRunner

SPOOL = os.environ.get("GARNET_THM_SPOOL", "").strip()
WORK = os.environ.get("GARNET_THM_WORK", "").strip()
TESTS = [name for name, _ in C.TESTS]


def _moose_unavailable() -> str:
    """The reason the tests with MOOSE cannot run, or an empty string."""
    if not SPOOL:
        return "GARNET_THM_SPOOL is not set (the spool folder of a live MOOSE worker)"
    if not WORK:
        return "GARNET_THM_WORK is not set (a folder that the worker sees under the same path)"
    if not (os.path.isdir(SPOOL) and SpoolRunner(SPOOL).worker_alive()):
        return (f"no MOOSE worker alive on the spool {SPOOL} (worker.alive older than 10 s or "
                f"missing); start tools/th_spool_worker.sh where moose-opt is installed")
    return ""


needs_moose = pytest.mark.skipif(bool(_moose_unavailable()), reason=_moose_unavailable()
                                 or "MOOSE available")


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    """One set of water tables for the tests without a solver."""
    folder = str(tmp_path_factory.mktemp("water"))
    return folder


# ---- a stand-in for MOOSE ------------------------------------------------------------------
_LINE = re.compile(r"^\( s=\$\(date \+%s\.%N\); (.*) > (\S+) 2>&1; "
                   r"echo \$\? \$s \$\(date \+%s\.%N\) > (\S+)\.tmp; mv \S+ \S+ \) &$")


class FakeMoose:
    """A runner that does what the job script asks, without MOOSE: for each
    run line it writes the result files of a known state of its channels.

    Coolant: steady, all the power of a section goes into the coolant, so the
    total enthalpy rises linearly in each section from the inlet boundary's
    ``H0 = h(p, T_in) + u_in^2 / 2``; element values are the exact element
    means; the pressure is the problem's. Rod: ``T = A + B (1 - (r / R)^2)``
    in the pellet and linear in the cladding, the same at every height, plus
    ``1e-3 K`` times the number of restarts behind the run (kept in the
    checkpoint file), so a run restarted from the wrong checkpoint is seen.
    ``fail``: channels whose run ends with exit code 1. ``unsteady``: a
    function ``(argv) -> bool``; True makes the run's heat to the coolant
    1e-6 too small (not steady)."""

    A, B, CLAD_IN, CLAD_OUT, HW = 650.0, 400.0, 590.0, 580.0, 3.5e4

    def __init__(self, participant: MooseTHMParticipant):
        self.part = participant
        self.fail = set()
        self.unsteady = lambda argv: False
        self.jobs, self.runs = 0, []

    def run(self, argv, cwd, log, timeout=None):
        assert argv[0] == "bash" and os.path.isfile(argv[1])
        self.jobs += 1
        with open(argv[1]) as f:
            lines = f.read().splitlines()
        assert lines[0] == "#!/bin/bash" and lines[-1] == "wait"
        for line in lines:
            match = _LINE.match(line)
            if match:
                self._one(shlex.split(match.group(1)), match.group(2), match.group(3))
        open(log, "w").close()
        return 0

    # what a MOOSE run would leave
    def _one(self, argv, log, rc):
        part, mesh, problem = self.part, self.part.mesh, self.part.problem
        assert argv[:len(part.command)] == list(part.command)
        opts = dict(a.split("=", 1) for a in argv if "=" in a)
        deck = argv[argv.index("-i") + 1]
        sub = os.path.dirname(deck)
        g = int(os.path.basename(sub)[1:5])
        channels = list(part.groups[g])
        self.runs.append((g, argv))
        with open(deck) as f:
            assert f.read() == part._decks[g]
        if set(channels) & self.fail:
            with open(log, "w") as f:
                f.write("*** ERROR ***\nfake failure\n")
            with open(rc, "w") as f:
                f.write("1 0 0\n")
            return
        count = 0
        if "Problem/restart_file_base" in opts:
            with open(opts["Problem/restart_file_base"] + "-restart-0.rd/data") as f:
                count = json.load(f)["count"] + 1
        else:
            assert {"GlobalParams/initial_T", "GlobalParams/initial_p"} <= set(opts)
        times = [float(t) for t in opts["Executioner/TimeStepper/time_sequence"].split()]
        end = float(opts["Executioner/end_time"])
        assert times[0] == 0.0 and times[-1] == end
        base = opts["Outputs/file_base"]
        scal = np.loadtxt(os.path.join(sub, "scalars.csv"), delimiter=",")[-1, 1:].reshape(-1, 3)
        cols = np.loadtxt(os.path.join(sub, "power.csv"), delimiter=",", ndmin=2)
        per = 2 if problem.rod.direct_fraction > 0 else 1
        p0 = float(problem.pressure)
        lengths = np.array(mesh.lengths)
        flow_rows, fuel_rows, clad_rows, inlet_rows, post = [], [], [], [], {}
        for i, c in enumerate(channels):
            pellet, m, t_in = scal[i]
            shape = cols[:, 1 + per * i]
            heat = pellet * shape / np.sum(shape * lengths)               # W/m per section
            if per == 2:
                heat = heat + cols[:, 2 + per * i]
            q_el = np.repeat(heat * lengths / np.array(mesh.counts), mesh.counts)
            area = float(part._area[c])
            rho_in = float(W.density(p0, t_in))
            h0 = float(W.enthalpy(p0, t_in)) + 0.5 * (m / (rho_in * area)) ** 2
            rise_faces = np.concatenate([[0.0], np.cumsum(q_el)]) / m
            target = h0 + 0.5 * (rise_faces[1:] + rise_faces[:-1])       # element means of H
            t = np.full(target.shape, t_in)
            for _ in range(30):                     # H(T) = h(p0, T) + u^2 / 2 = target
                rho = W.density(p0, t)
                total = W.enthalpy(p0, t) + 0.5 * (m / (rho * area)) ** 2
                t = t - (total - target) / W.heat_capacity(p0, t)
            w = W.region1(p0, t)
            rho = 1.0 / w["v"]
            u_in = float(W.region1(p0, t_in)["u"])          # the unheated inlet element
            inlet_rows.append([p0, rho_in, h0 - p0 / rho_in - 0.5 * (m / (rho_in * area)) ** 2,
                               rho_in * area, m, i, i, 0.0, -0.01])
            assert abs(inlet_rows[-1][2] / u_in - 1.0) < 1e-12
            z = 0.5 * (mesh.nodes[1:] + mesh.nodes[:-1])
            for j in range(z.size):
                flow_rows.append([t[j], p0, rho[j], w["u"][j], rho[j] * area, m, self.HW,
                                  len(flow_rows), i, 0.0, z[j]])
            shift = 1e-3 * count
            radii = np.linspace(0.0, float(problem.rod.fuel_radius), part.fuel_elements + 1)
            for r in radii:
                for zz in mesh.nodes:
                    temp = self.A + self.B * (1.0 - (r / radii[-1]) ** 2) + shift
                    fuel_rows.append([temp, len(fuel_rows), i, r, zz])
            radii = np.linspace(problem.rod.clad_inner_radius, problem.rod.clad_outer_radius,
                                part.clad_elements + 1)
            for r in radii:
                for zz in mesh.nodes:
                    x = (r - radii[0]) / (radii[-1] - radii[0])
                    clad_rows.append([self.CLAD_IN + (self.CLAD_OUT - self.CLAD_IN) * x + shift,
                                      len(clad_rows), i, r, zz])
            lost = 1e-6 if self.unsteady(argv) else 0.0
            post.update({f"mi{i}": m, f"mo{i}": m, f"ei{i}": m * h0,
                         f"eo{i}": m * h0 + float(np.sum(q_el)),
                         f"qw{i}": pellet * (1.0 - lost), f"pin{i}": p0})
        n = len(times) + 1
        names = ",".join(post)
        with open(base + ".csv", "w") as f:
            f.write("time," + names + "\n")
            for tt in (0.0, end):
                f.write(",".join(repr(float(v)) for v in [tt, *post.values()]) + "\n")
        for tag, head, rows in (("flow", "T,p,rho,e,rhoA,rhouA,Hw_aux,id,x,y,z", flow_rows),
                                ("inlet", "p,rho,e,rhoA,rhouA,id,x,y,z", inlet_rows),
                                ("fuel", "T_solid,id,x,y,z", fuel_rows),
                                ("clad", "T_solid,id,x,y,z", clad_rows)):
            np.savetxt(f"{base}_{tag}_{n:04d}.csv", np.array(rows), delimiter=",", header=head,
                       comments="", fmt="%.17g")
        cp = f"{base}_cp/{n:04d}-restart-0.rd"
        os.makedirs(cp)
        with open(os.path.join(cp, "data"), "w") as f:
            json.dump(dict(count=count, end=end), f)
        os.makedirs(f"{base}_cp/{n:04d}-mesh.cpa.gz")
        with open(log, "w") as f:
            f.write("Finished Performing Initial Setup   [  0.10 s]\n")
            for k in range(1, len(times)):
                f.write(f"Time Step {k}, time = {times[k]}\n 0 Nonlinear |R| = 1\n"
                        " 1 Nonlinear |R| = 1e-12\n")
            f.write("Time Step 0, time = 0\nFinished Executing   [  0.30 s]\n")
        with open(rc, "w") as f:
            f.write("0 1.0 2.5\n")


def _fake(problem, work, tables, **options):
    part = MooseTHMParticipant(problem, None, str(work), table_dir=tables, **options)
    part.runner = FakeMoose(part)
    return part


def _expected_coolant(part, power):
    """Cell temperatures of the fake's coolant: IF97 at the problem's pressure
    and the exact cell mean of its piecewise-linear enthalpy."""
    p, mesh = part.problem, part.mesh
    per_rod = power / p.n_rods[:, None]
    lengths = np.array(mesh.lengths)
    knots = np.union1d(mesh.nodes, p.z_faces)
    out = np.zeros(p.shape)
    for c in range(p.n_channels):
        q = np.zeros(lengths.size)
        on = mesh.cell >= 0
        q[on] = per_rod[c, mesh.cell[on]] / mesh.plateau[mesh.cell[on]]
        m = p.mass_flow[c] / p.n_rods[c]
        rise_nodes = np.concatenate([[0.0], np.cumsum(np.repeat(q * lengths / np.array(
            mesh.counts), mesh.counts))]) / m
        h = W.enthalpy(p.pressure, p.inlet_temperature[c]) + np.interp(knots, mesh.nodes,
                                                                       rise_nodes)
        for k in range(p.n_cells):
            sel = (knots >= p.z_faces[k]) & (knots <= p.z_faces[k + 1])
            x, y = knots[sel], h[sel]
            out[c, k] = np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)) / p.dz[k]
    return W.temperature_ph(p.pressure, out)


# ---- without a solver: tables, mesh, decks ----------------------------------------------------
def test_water_tables_hold_if97(tables):
    paths = write_water_tables(tables, 15.5e6, 520.0, 623.0)
    pt = np.loadtxt(paths["pt"], delimiter=",", skiprows=1)
    with open(paths["pt"]) as f:
        head = f.readline().strip().split(",")
    ref = _water_properties(pt[:, 0], pt[:, 1])
    for j, name in enumerate(head[2:], 2):
        assert np.allclose(pt[:, j], ref[name], rtol=1e-15, atol=0.0), name
    assert paths["p_min"] <= 15.5e6 <= paths["p_max"]
    assert np.any(pt[:, 0] == 15.5e6)                    # the pressure itself is a node
    ve = np.loadtxt(paths["ve"], delimiter=",", skiprows=1)
    with open(paths["ve"]) as f:
        head = f.readline().strip().split(",")
    col = {name: ve[:, j] for j, name in enumerate(head)}
    # every node of the bicubic stencil (4 x 4) around a liquid state near the problem's
    # pressure is an IF97 node (the other nodes are continued linearly and never used there)
    vg, eg = np.unique(col["specific_volume"]), np.unique(col["internal_energy"])
    exact = W.region1(col["pressure"], col["temperature"])
    good = ((np.abs(exact["v"] / col["specific_volume"] - 1.0) < 1e-12)
            & (np.abs(exact["u"] / col["internal_energy"] - 1.0) < 1e-12))
    good = good.reshape(vg.size, eg.size)
    print(f"IF97 nodes: {good.mean():.1%} of the (v, e) table")
    for pressure in (14.5e6, 15.5e6, 16.5e6):
        t = np.linspace(525.0, float(W.saturation_temperature(15.5e6)) - 0.5, 60)
        w = W.region1(pressure, t)
        i = np.searchsorted(vg, w["v"]) - 1
        j = np.searchsorted(eg, w["u"]) - 1
        for a, b in zip(i, j):
            assert good[a - 1:a + 3, b - 1:b + 3].all(), (pressure, a, b)
    # the same request leaves the files as they are
    stamp = os.path.getmtime(paths["ve"])
    assert write_water_tables(tables, 15.5e6, 520.0, 623.0) == paths
    assert os.path.getmtime(paths["ve"]) == stamp


@pytest.mark.parametrize("refinement", (1, 2, 4))
def test_axial_mesh_and_its_maps(refinement):
    z = np.array([0.0, 0.3, 0.5, 1.1, 1.2])
    mesh = _AxialMesh(z, refinement, 1e-3)
    assert math.isclose(sum(mesh.lengths), 1.2, rel_tol=0, abs_tol=1e-15)
    assert mesh.nodes[0] == 0.0 and mesh.nodes[-1] == 1.2
    assert np.all(np.diff(mesh.nodes) > 0.0)
    assert mesh.n_elements == sum(mesh.counts)
    assert np.array_equal(mesh.counts, [max(refinement, 2), 1, refinement, 1, refinement, 1,
                                        max(refinement, 2)])
    for m in (mesh.element_mean, mesh.plateau_mean, mesh.node_mean):
        assert np.allclose(m.sum(axis=1), 1.0, rtol=0, atol=1e-14)
    # a field linear in z is mapped to its cell means: exactly by the plateau's nodes; by
    # the elements up to the plug's half lying in each cell (a plug is 1e-3 of a cell: the
    # value at its centre stands for each half, an error of 2 * slope * plug / 4 * plug / dz)
    zc = 0.5 * (mesh.nodes[1:] + mesh.nodes[:-1])
    plateau_centre = np.array([0.5 * (mesh.nodes[mesh.node_mean[k] > 0].min()
                                      + mesh.nodes[mesh.node_mean[k] > 0].max())
                               for k in range(z.size - 1)])
    assert np.allclose(mesh.node_mean @ (3.0 + 2.0 * mesh.nodes), 3.0 + 2.0 * plateau_centre,
                       rtol=0, atol=1e-13)
    assert np.allclose(mesh.element_mean @ (3.0 + 2.0 * zc), 3.0 + (z[1:] + z[:-1]),
                       rtol=0, atol=1e-6)
    assert np.allclose(mesh.factor[mesh.cell >= 0] * mesh.plateau,
                       np.diff(z), rtol=1e-14, atol=0)


def test_one_deck_for_each_group_of_channels(tmp_path, tables):
    problem = C.reference_problem(n_channels=3)
    one = _fake(problem, tmp_path / "one", tables)
    assert one.groups == ((0,), (1,), (2,)) and len(one._decks) == 3
    every = _fake(problem, tmp_path / "all", tables, channels_per_run=None)
    assert every.groups == ((0, 1, 2),) and len(every._decks) == 1
    two = _fake(problem, tmp_path / "two", tables, channels_per_run=2)
    assert two.groups == ((0, 1), (2,))
    assert len({one._mesh_id, every._mesh_id, two._mesh_id}) == 3
    for g, deck in enumerate(one._decks):
        c = one.groups[g][0]
        assert "[ch0]" in deck and "[ch1]" not in deck
        area = float(re.search(r"\n    A = (\S+)", deck).group(1))
        assert area == problem.flow_area[c] / problem.n_rods[c]
        m_dot = float(re.search(r"\n    m_dot = (\S+)", deck).group(1))
        assert m_dot == problem.mass_flow[c] / problem.n_rods[c]
        d_h = float(re.search(r"\n    D_h = (\S+)", deck).group(1))
        assert d_h == problem.hydraulic_diameter[c]
        p_hf = float(re.search(r"\n    P_hf = (\S+)", deck).group(1))
        assert p_hf == pytest.approx(2.0 * math.pi * problem.rod.clad_outer_radius, rel=1e-15)
    for i in range(3):
        assert f"[ch{i}]" in every._decks[0] and f"[dittus_boelter{i}]" in every._decks[0]
    # the film coefficient uses the channel's mass flux, not the element's
    assert "rho * abs(vel)" not in every._decks[0]
    with pytest.raises(ValueError):
        _fake(problem, tmp_path / "bad", tables, channels_per_run=0)


def test_data_files_carry_each_cells_power(tmp_path, tables):
    problem = C.reference_problem(n_channels=2, direct_fraction=0.05)
    part = _fake(problem, tmp_path / "w", tables)
    power = C.reference_power(problem, tilt=-0.3)
    power[1] *= 0.7
    inputs = dict(power=power, mass_flow=problem.mass_flow * 0.9,
                  inlet_temperature=problem.inlet_temperature - 3.0)
    mesh = part.mesh
    for g, (c,) in enumerate(part.groups):
        folder = tmp_path / f"g{g}"
        folder.mkdir()
        part._write_inputs(str(folder), inputs, g)
        cols = np.loadtxt(folder / "power.csv", delimiter=",")
        assert np.array_equal(cols[:, 0], mesh.edges)
        linear, direct = cols[:, 1], cols[:, 2]
        assert np.allclose(direct, 0.05 * linear, rtol=1e-15, atol=0)
        per_cell = np.zeros(problem.n_cells)
        np.add.at(per_cell, mesh.cell[mesh.cell >= 0], (linear * mesh.lengths)[mesh.cell >= 0])
        assert np.allclose(per_cell, power[c] / problem.n_rods[c], rtol=1e-13, atol=0)
        assert np.all(linear[mesh.cell < 0] == 0.0)      # nothing in the plugs
        scal = np.loadtxt(folder / "scalars.csv", delimiter=",")
        assert np.array_equal(scal[:, 0], [0.0, 1.0])
        assert np.allclose(scal[1, 1:], [0.95 * power[c].sum() / problem.n_rods[c],
                                         0.9 * problem.mass_flow[c] / problem.n_rods[c],
                                         problem.inlet_temperature[c] - 3.0], rtol=1e-15)
        assert (folder / "deck.i").read_text() == part._decks[g]


# ---- without a solver: the path from job to outputs ------------------------------------------
@pytest.mark.parametrize("per_run", (1, None))
def test_outputs_of_a_known_state(tmp_path, tables, per_run):
    problem = C.reference_problem(n_channels=3)
    part = _fake(problem, tmp_path / "w", tables, channels_per_run=per_run)
    power = C.reference_power(problem, factors=[1.0, 0.8, 0.6], tilt=-0.3)
    part.set_input("power", power)
    info = part.advance(1.0)
    fake, rod = part.runner, problem.rod
    assert fake.jobs == 1 and len(fake.runs) == len(part.groups)
    seconds = part.diagnostics["seconds"]
    assert seconds["processes"] == len(part.groups) and seconds["jobs"] == 1
    assert abs(info.balance) < 1e-13 and abs(part.balance()) < 1e-13
    assert np.allclose(part.output("outlet_enthalpy_rise"), power.sum(axis=1)
                       / problem.mass_flow, rtol=1e-13, atol=0)
    t_cool = _expected_coolant(part, power)
    assert np.max(np.abs(part.output("coolant_temperature") - t_cool)) < 1e-9
    assert np.allclose(part.output("coolant_density"), W.density(problem.pressure, t_cool),
                       rtol=1e-13, atol=0)
    t_out = W.temperature_ph(problem.pressure, W.enthalpy(problem.pressure,
                             problem.inlet_temperature) + power.sum(axis=1) / problem.mass_flow)
    assert np.max(np.abs(part.output("outlet_temperature") - t_out)) < 1e-9
    a = rod.doppler_weight
    expect = dict(fuel_temperature_centre=fake.A + fake.B, fuel_temperature_surface=fake.A,
                  fuel_temperature_average=fake.A + 0.5 * fake.B,
                  fuel_temperature=fake.A + (1.0 - a) * fake.B,
                  clad_temperature_inner=fake.CLAD_IN, clad_temperature_outer=fake.CLAD_OUT,
                  heat_transfer_coefficient=fake.HW)
    for name, value in expect.items():
        # the fuel average uses the law's conductivity in each ring: exact here only for the
        # constant law; with the reference problem's law, within the ring's curvature
        tol = 2.0 if name == "fuel_temperature_average" else 1e-9
        assert np.max(np.abs(part.output(name) - value)) < tol, name
    assert set(part.fields) == set(OUTPUTS)
    assert isinstance(part._state, RunFolder) and len(part._state.restarts) == len(part.groups)


def test_the_pellet_average_is_exact_for_a_parabola_with_a_constant_law(tmp_path, tables):
    problem = C.reference_problem(n_channels=1, constant_solids=True)
    part = _fake(problem, tmp_path / "w", tables)
    part.set_input("power", C.reference_power(problem))
    part.advance(1.0)
    assert np.max(np.abs(part.output("fuel_temperature_average")
                         - (FakeMoose.A + 0.5 * FakeMoose.B))) < 1e-10


def test_every_transient_run_restarts_from_its_own_channel_group(tmp_path, tables):
    """Three channels, one process each: the restart argument of the run of
    group g is the checkpoint of group g of the state the step starts from
    (inside that group's folder ``g000g_...``), and no two runs of a step
    share one. Each of two steps is checked against the state it starts from,
    not against what the previous run wrote."""
    problem = C.reference_problem(n_channels=3)
    part = _fake(problem, tmp_path / "w", tables)
    assert part.groups == ((0,), (1,), (2,))
    part.set_input("power", C.reference_power(problem))
    part.advance(1.0)
    part.start_transient()
    for _ in range(2):
        start = part._state
        assert len(start.restarts) == 3 and len(set(start.restarts)) == 3
        part.runner.runs.clear()
        part.advance(0.1)
        runs = part.runner.runs
        assert [g for g, _ in runs] == [0, 1, 2]
        bases = []
        for g, argv in runs:
            given = [a for a in argv if a.startswith("Problem/restart_file_base=")]
            assert len(given) == 1, (g, argv)
            base = given[0].split("=", 1)[1]
            assert base == start.restarts[g], (g, base, start.restarts[g])
            assert os.path.basename(os.path.dirname(os.path.dirname(base))).startswith(
                f"g{g:04d}_"), (g, base)
            assert os.path.isdir(os.path.dirname(base))
            bases.append(base)
        assert len(set(bases)) == 3
        assert part._state is not start


def test_transient_runs_restart_from_the_state_they_are_given(tmp_path, tables):
    problem = C.reference_problem(n_channels=2)
    part = _fake(problem, tmp_path / "w", tables)
    part.set_input("power", C.reference_power(problem))
    part.advance(1.0)
    part.start_transient()
    centre = lambda: float(part.output("fuel_temperature_centre")[0, 0])   # noqa: E731
    base = centre()
    snap = part.save_state()
    for _ in range(3):
        part.advance(0.1)
    assert centre() == pytest.approx(base + 3e-3, abs=1e-12)          # three restarts
    restarts = [argv for _, argv in part.runner.runs[-2:]]
    assert all(any(a.startswith("Problem/restart_file_base=") for a in r) for r in restarts)
    part.restore_state(snap)
    assert centre() == base
    part.advance(0.1)
    assert centre() == pytest.approx(base + 1e-3, abs=1e-12)
    # bytes: into a new participant in another folder
    data = part.state_to_bytes()
    other = _fake(problem, tmp_path / "other", tables)
    other.restore_state(other.state_from_bytes(data))
    assert other.mode == "transient" and other.time == part.time
    assert all(np.array_equal(other.output(n), part.output(n)) for n in part.fields)
    other.advance(0.1)
    part.advance(0.1)
    assert all(np.array_equal(other.output(n), part.output(n)) for n in part.fields)
    assert other._state.path.startswith(str(tmp_path / "other"))
    # max_time_step: one run of equal MOOSE steps
    stepper = _fake(problem, tmp_path / "steps", tables, max_time_step=0.03)
    stepper.set_input("power", C.reference_power(problem))
    stepper.advance(1.0)
    stepper.start_transient()
    stepper.advance(0.1)
    argv = stepper.runner.runs[-1][1]
    seq = [a for a in argv if a.startswith("Executioner/TimeStepper/time_sequence=")][0]
    assert np.allclose([float(t) for t in seq.split("=")[1].split()],
                       [0.0, 0.025, 0.05, 0.075, 0.1], rtol=0, atol=1e-15)


def test_a_folder_lives_as_long_as_a_snapshot_refers_to_it(tmp_path, tables):
    import gc
    problem = C.reference_problem(n_channels=1)
    part = _fake(problem, tmp_path / "w", tables)
    part.set_input("power", C.reference_power(problem))
    part.advance(1.0)
    part.start_transient()
    snap = part.save_state()
    first = part._state.path
    part.advance(0.1)
    part.advance(0.1)
    gc.collect()
    assert os.path.isdir(first)                          # the snapshot holds it
    second = part._state.path
    del snap
    gc.collect()
    assert not os.path.isdir(first) and os.path.isdir(second)
    with pytest.raises(TypeError):
        import pickle
        pickle.dumps(part._state)
    kept = _fake(problem, tmp_path / "kept", tables, keep_runs=True)
    kept.set_input("power", C.reference_power(problem))
    kept.advance(1.0)
    path = kept._state.path
    kept.advance(1.0)
    gc.collect()
    assert os.path.isdir(path)


def test_a_failed_run_changes_nothing(tmp_path, tables):
    problem = C.reference_problem(n_channels=3)
    part = _fake(problem, tmp_path / "w", tables)
    part.set_input("power", C.reference_power(problem))
    part.advance(1.0)
    part.start_transient()
    kept = {n: part.output(n) for n in part.fields}
    clock, count, state = part.time, part.step_count, part._state
    before = set(os.listdir(part.work_dir))
    part.runner.fail = {1}
    with pytest.raises(ThermalSolveError, match=r"channels \[1\]\) ended with exit code 1"):
        part.advance(0.1)
    assert (part.time, part.step_count, part._state) == (clock, count, state)
    assert all(np.array_equal(part.output(n), kept[n]) for n in kept)
    assert set(os.listdir(part.work_dir)) == before      # the failed run's folder is gone
    part.runner.fail = set()
    part.advance(0.1)
    assert part.step_count == count + 1


def test_a_steady_solve_retries_only_the_groups_that_are_not_steady(tmp_path, tables):
    problem = C.reference_problem(n_channels=3)
    part = _fake(problem, tmp_path / "w", tables)
    part.set_input("power", C.reference_power(problem))
    part.advance(1.0)
    assert part.diagnostics["attempts"] == 1 and not part.diagnostics["restarted"]
    # from the last state: a few long steps first; group 2 is not steady after them
    fake = part.runner
    short = len(part._steady_times())

    def unsteady(argv):
        seq = [a for a in argv if a.startswith("Executioner/TimeStepper/time_sequence=")][0]
        return "g0002_a1" in " ".join(argv) and len(seq.split()) - 1 < short
    fake.unsteady = unsteady
    fake.runs.clear()
    part.set_input("power", 1.05 * C.reference_power(problem))
    part.advance(1.0)
    assert [g for g, _ in fake.runs] == [0, 1, 2, 2]
    assert part.diagnostics["attempts"] == 2 and part.diagnostics["seconds"]["processes"] == 4
    assert all(os.path.isdir(os.path.dirname(r)) for r in part._state.restarts)
    assert "g0002_a2" in part._state.restarts[2]
    # never steady: refused, nothing changed
    fake.unsteady = lambda argv: True
    clock = part.time
    with pytest.raises(ThermalSolveError, match="no steady state"):
        part.advance(1.0)
    assert part.time == clock


def test_inputs_outside_the_tables_and_the_liquid_are_refused(tmp_path, tables):
    problem = C.reference_problem(n_channels=1)
    part = _fake(problem, tmp_path / "w", tables)
    part.set_input("power", C.reference_power(problem))
    part.set_input("inlet_temperature", [400.0])
    with pytest.raises(ThermalSolveError, match="outside the liquid range covered"):
        part.advance(1.0)
    part.set_input("inlet_temperature", problem.inlet_temperature)
    part.set_input("power", 2.5 * C.reference_power(problem))   # the coolant would boil
    with pytest.raises(ThermalSolveError, match="end of the liquid range"):
        part.advance(1.0)
    assert part._state is None


def test_limitations_and_stated_values(tmp_path, tables):
    stated, default = MooseTHMParticipant.conformance, ThermalParticipant.conformance
    assert set(stated) == set(default) | set(C.EXTRA_KEYS)
    part = _fake(C.reference_problem(), tmp_path / "w", tables)
    assert part.describe()["limitations"] == list(part.limitations)
    text = " ".join(part.limitations).lower()
    for words in ("compressible", "kinetic energy", "acoustic", "dittus-boelter",
                  "water tables", "axial conduction", "finite elements", "implicit euler",
                  "single-phase"):
        assert words in text, words


def test_the_adapter_imports_with_numpy_and_scipy_only():
    """In a new interpreter: every module that importing the adapter loads
    outside the standard library is GARNET's, NumPy's or SciPy's.
    ``numpy.testing`` is imported first: from NumPy 2.6 on it imports pytest
    where that is installed, and SciPy imports it."""
    code = "\n".join((
        "import sys",
        "import numpy.testing",
        "before = set(sys.modules)",
        "import garnet.th.adapters.moose_thm",
        "top = {m.split('.')[0] for m in set(sys.modules) - before}",
        "print(' '.join(sorted(t for t in top if t not in sys.stdlib_module_names "
        "and not t.startswith('_'))))",
    ))
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=300)
    assert run.returncode == 0, run.stderr
    # cython_runtime: a pseudo-module Cython-compiled parts of NumPy and SciPy register
    assert set(run.stdout.split()) <= {"garnet", "numpy", "scipy", "cython_runtime"}, run.stdout


# ---- with MOOSE ---------------------------------------------------------------------------------
@pytest.fixture()
def work():
    folder = os.path.join(WORK, uuid.uuid4().hex[:8])
    os.makedirs(folder)
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def make_moose(work_dir, **options):
    def make(problem):
        return MooseTHMParticipant(problem, SpoolRunner(SPOOL), work_dir,
                                   table_dir=os.path.join(WORK, "water"), **options)
    return make


@needs_moose
def test_steady_state_of_the_reference_problem(work):
    problem = C.reference_problem()
    part = make_moose(work)(problem)
    part.set_input("power", C.reference_power(problem))
    part.advance(1.0)
    d = part.diagnostics
    print(json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v)
                      for k, v in d.items()}, indent=1))
    assert abs(part.balance()) < part.balance_tolerance
    assert d["heat_imbalance"] < 1e-8 and d["mass_imbalance"] < 1e-8
    assert d["table_temperature"] < 1e-4 and d["failed_steps"] == 0
    assert d["seconds"]["processes"] == problem.n_channels and d["seconds"]["jobs"] == 1
    assert np.all(np.abs(d["mass_flow_in"] / problem.mass_flow - 1.0) < 1e-10)


@needs_moose
def test_one_process_for_all_channels_gives_the_same_state(work):
    """The channels are separate systems in one process too: only Newton's
    common stopping test differs."""
    problem = C.reference_problem(n_channels=3)
    power = C.reference_power(problem, factors=[1.0, 0.8, 0.6])
    out = []
    for per_run in (1, None):
        part = make_moose(os.path.join(work, str(per_run)), channels_per_run=per_run)(problem)
        part.set_input("power", power)
        part.advance(1.0)
        part.start_transient()
        part.set_input("power", 1.1 * power)
        part.advance(0.5)
        out.append({n: part.output(n) for n in part.fields})
    gap, name = C.kelvin_difference(*out)
    print(f"one process against one for each channel: {gap:.3e} K ({name})")
    assert gap < 1e-6


@needs_moose
def test_a_run_restarted_after_each_step_continues_as_one_run(work):
    """Steps of 2^-4 s, so that MOOSE's time steps inside one run (differences of
    its times) are the same numbers as those of separate runs: then the
    restart is exact to the bit. (With steps of 0.05 s the one run's third step
    is 0.15 - 0.1 = 0.04999999999999999 s, and the results differ by 1.7e-13 K.)"""
    problem = C.reference_problem(n_channels=1)
    power = C.reference_power(problem)
    results = []
    for max_step, steps in ((None, (0.0625,) * 4), (0.0625, (0.25,))):
        part = make_moose(os.path.join(work, str(max_step)), max_time_step=max_step)(problem)
        part.set_input("power", power)
        part.advance(1.0)
        part.start_transient()
        part.set_input("power", 1.2 * power)
        for dt in steps:
            part.advance(dt)
        results.append({n: part.output(n) for n in part.fields})
    gap, name = C.kelvin_difference(*results)
    print(f"four runs of one step against one run of four: {gap:.3e} K ({name})")
    assert gap == 0.0


@needs_moose
def test_a_solve_that_would_boil_is_refused_and_changes_nothing(work):
    problem = C.reference_problem(n_channels=1)
    part = make_moose(work)(problem)
    power = C.reference_power(problem)
    part.set_input("power", power)
    part.advance(1.0)
    kept = {n: part.output(n) for n in part.fields}
    part.set_input("power", 2.5 * power)
    with pytest.raises(ThermalSolveError):
        part.advance(1.0)
    assert all(np.array_equal(part.output(n), kept[n]) for n in kept)
    assert part.step_count == 1


# ---- the shared conformance suite -------------------------------------------------------------
@needs_moose
@pytest.mark.parametrize("name", TESTS)
def test_conformance(name, work):
    rows = getattr(C, "check_" + name.replace(" ", "_"))(make_moose(work))
    print(C.format_table(rows, detail=True))
    assert rows and all(row.passed is True for row in rows), rows
