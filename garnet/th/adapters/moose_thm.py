"""MOOSE's thermal-hydraulics module (THM) behind the thermal-hydraulic
participant contract (docs/th_coupling.md, section 3).

The adapter writes THM inputs (decks) from a
:class:`~garnet.th.problem.ThermalProblem`, runs ``moose-opt`` through a runner
(:mod:`garnet.th.runner`) and reads the result files. Measured on MOOSE
snapshot 167ee97da2 (``moose-opt`` of the combined modules); record:
``vv/verification/th-coupling/moose-thm.md``. Where the adapter departs from
the thermal problem, and by how much, is in ``limitations``.

Runs and processes
------------------
Each channel is a deck of its own and a MOOSE process of its own
(``channels_per_run=1``, the default; ``None`` puts all channels in one deck).
One ``advance()`` hands the runner ONE job: a shell script in the run's folder
that starts the processes, at most ``parallel`` at once, and waits for them.
Separate processes make the channels independent bit for bit (in one process
they would share Newton's stopping test) and cost less for many channels
(the LU factorisation of one large system grows faster than the number of
channels). All processes start in ``work_dir/jit``: MOOSE compiles the parsed
expressions of a deck once and keeps them in ``.jitcache`` of its working
folder (2.5 s a process otherwise).

How the thermal problem becomes a deck
--------------------------------------
Every channel is modelled by ONE rod and its share of the channel: flow area
``flow_area / n_rods``, mass flow ``mass_flow / n_rods``, power ``power /
n_rods``, heated perimeter ``2 pi r_co``, the channel's hydraulic diameter.
All outputs are intensive, so a fractional ``n_rods`` needs nothing more.

Coolant. ``FlowChannel1Phase`` (compressible one-dimensional finite volumes,
HLLC flux), ``rdg_slope_reconstruction = full``, fed by a one-element
unheated channel (the "stub", first-order fluxes, 0.1 of the first cell long)
through a ``JunctionOneToOne1Phase``. The inlet
(``InletMassFlowRateTemperature1Phase``) is THM's weak ghost-cell condition;
on the stub, whose state is uniform, the mass flow is the requested one to 12
digits. Outlet ``Outlet1Phase`` at the problem's pressure. No wall friction
and no gravity by default (the thermal problem has one pressure);
``friction="mcadams"`` (Darcy factor ``0.184 Re^-0.2``) or a constant factor,
and ``gravity``, switch them on. Wall heat transfer:
``WallTemperature1PhaseClosures`` with ``Hw = 0.023 Re^0.8 Pr^0.4 k / D_h``
from THM's element state, with ``Re = (m_dot / A) D_h / mu`` from the input
mass flow (the element's own ``rho u`` differs from it by up to 5e-4 by the
discretisation). THM's own Dittus-Boelter closure changes the exponent of Pr
when the wall is not hotter than the fluid and is not used.

Water. ``TabulatedBicubicFluidProperties`` with tables written by this module
from :mod:`garnet.th.water` (IF97 region 1, IAPWS 2008 viscosity, IAPWS 2011
conductivity with the critical enhancement): a (p, T) table and a (v, e)
table, the latter inverted here with Newton on the basic equation; (v, e)
nodes outside the liquid range are continued linearly along v and never take
part in the interpolation of a liquid state near the problem's pressure.

Rod. ``HeatStructureCylindrical`` for the pellet and another for the cladding
(linear finite elements, ``fuel_rings`` and ``clad_rings`` of them unless
``fuel_elements`` / ``clad_elements`` say otherwise), joined by a
``HeatStructure2DCoupler`` with the problem's ``gap_conductance`` on the
pellet surface. The solids' properties are materials of the deck: the
problem's laws (a constant, or the table through
``ADPiecewiseLinearInterpolationMaterial``), density 1 and the volumetric
heat capacity as specific heat. The conductivity of ring ``j`` is multiplied
by ``1 + h^2 / (12 r_m^2)`` in the pellet and ``h / (r_m ln(r_o / r_i))`` in
the cladding (``h`` the ring's width, ``r_m`` its mean radius): with these
factors linear elements give the exact nodal temperatures of a uniformly
heated cylinder and of a cylindrical shell with constant conductivity.

Axial mesh and power. Each cell is a plateau of ``axial_refinement`` equal
elements (two at least in the first and last cell); between two cells lies a
"plug", one element ``plug`` (1e-3) times the smaller cell height wide, half
in each cell. The pellet power of a cell is released uniformly in its plateau
(``HeatSourceFromTotalPower`` with a piecewise-constant shape read from
``power.csv``), the direct fraction likewise into the coolant
(``HeatSourceVolumetric1Phase``). Conductivities, heat capacities, gap
conductance and film coefficient are multiplied by cell height over plateau
length in the plateau and by 0 in the plugs, so each cell keeps its totals and
no heat passes from cell to cell through the rod.

Inputs. A deck never changes after construction. Each run has its own folder
with a copy of its deck and two data files: ``power.csv`` and ``scalars.csv``
(pellet power, mass flow and inlet temperature, set on the components by
``TimeFunctionComponentControl``). Times, the restart file and, for a cold
start, the initial state are command-line arguments.

Steady mode: a pseudo-transient with implicit Euler from ``steady_first_step``
through steps growing by ``steady_growth`` to ``steady_last_step`` (1e7 s),
taken twice, from the participant's last state when there is one (first with
``steady_restart_steps`` long steps only) and from a uniform state otherwise.
A run is accepted as steady when the heat passed to the coolant equals the
pellet power and the outlet mass flow equals the inlet's within
``steady_tolerance`` (1e-8); a group that is not is run again with the next
plan, the others are kept. THM's ``Steady`` executioner is not used.

Transient mode: one run per ``advance(dt)``, restarted from the checkpoint of
the participant's state, inputs constant, implicit Euler with ``ceil(dt /
max_time_step)`` equal steps (one when ``max_time_step`` is None). Every run
starts its clock at 0. Four runs of one step give the same bits as one run of
four steps when the steps are binary fractions (2^-4 s); with steps of 0.05 s
they differ by 1.7e-13 K, because inside one run MOOSE's steps are differences
of its times (tests/benchmarks/test_th_moose_thm.py).

State: a :class:`RunFolder`, the run's folder with one checkpoint for each
group of channels, never written again; it is deleted when no snapshot refers
to it any more (``keep_runs=True`` keeps everything). ``state_to_bytes``
packs the checkpoints' files, ``state_from_bytes`` unpacks them into a new
folder of this participant.

The outputs, precisely
----------------------
Flow elements and rod node layers are mapped to the problem's cells by
length: an element that straddles a cell face counts in each cell with the
part that lies in it ("cell mean").

* ``coolant_temperature``, ``coolant_density``: IF97 (:mod:`garnet.th.water`)
  at the problem's pressure and the enthalpy ``h(p, T_in) + (cell mean of
  H) - H_stub``, ``H = e + p / rho + u^2 / 2`` THM's total enthalpy (the
  energy a unit of mass carries; the problem has no kinetic energy) and
  ``H_stub`` that of the unheated inlet element.
* ``outlet_enthalpy_rise``: the total enthalpy at the outlet boundary minus
  that at the inlet boundary, each the boundary's energy flux over its mass
  flux (``ADFlowBoundaryFlux1Phase``); ``outlet_temperature`` is IF97 at
  ``h(p, T_in)`` plus that.
* ``heat_transfer_coefficient``: plateau mean of ``Hw`` of the flow elements.
* ``fuel_temperature_centre``, ``fuel_temperature_surface``,
  ``clad_temperature_inner``, ``clad_temperature_outer``: plateau mean of the
  nodal temperature ``T_solid`` at r = 0, r = r_fuel, r = r_ci and r = r_co.
* ``fuel_temperature_average``: the rings' means (with the conductivity
  integral as weight, exact for a steady uniform source) weighted by area.
* ``fuel_temperature``: ``(1 - a) centre + a surface``.

``diagnostics`` gives more of the last solve (actual mass flows, pressures,
wall superheat, THM's own temperatures against the outputs, the table check,
time steps, Newton iterations, and ``seconds``: ``write``, ``run`` (the job as
the runner saw it), ``read``, ``processes``, ``jobs``, ``process`` (the sum
of the processes' wall times), ``moose_setup`` and ``moose_solve`` (sums of
MOOSE's own timers)).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import shutil
import time
import weakref

import numpy as np

from ...rollback import checkpoint_from_bytes, checkpoint_to_bytes
from .. import water
from ..participant import ThermalParticipant, ThermalSolveError
from ..problem import ThermalProblem, evaluate, is_constant
from ..runner import RunnerError

__all__ = ["MooseTHMParticipant", "RunFolder", "write_water_tables"]

# ---- water tables --------------------------------------------------------------------------
_PT_COLUMNS = ("density", "enthalpy", "internal_energy", "viscosity", "k", "c", "cv", "cp",
               "entropy")
_VE_COLUMNS = ("pressure", "temperature", "enthalpy", "viscosity", "k", "c", "cv", "cp",
               "entropy")
#: bumped when the content of the table files changes
TABLE_FORMAT = 1
#: region 1 of IF97 is used as a smooth function down to this fraction of the
#: saturation pressure (the superheated liquid); checked in ``write_water_tables``
_METASTABLE = 0.8


def _water_properties(p, t) -> dict:
    """What the tables hold, from :mod:`garnet.th.water` at (p, T)."""
    w = water.region1(p, t)
    rho = 1.0 / w["v"]
    mu = water.viscosity(rho, t)
    lam = water.conductivity(rho, t) + water.conductivity_enhancement(
        rho, t, w["cp"], w["cv"], w["drho_dp"], mu)
    one = np.ones(np.broadcast(p, t).shape)
    return dict(density=rho, enthalpy=w["h"], internal_energy=w["u"], viscosity=mu, k=lam,
                c=w["w"], cv=w["cv"], cp=w["cp"], entropy=w["s"], pressure=p * one,
                temperature=t * one, v=w["v"], drho_dp=w["drho_dp"])


def _newton_ve(v, e, p, t, p_range, t_range, iterations):
    """Newton on the basic equation of IF97 region 1 for ``v(p, T) = v`` and
    ``u(p, T) = e`` from the guess (p, t), kept inside the ranges. Returns p, T
    and the relative residual."""
    for _ in range(iterations):
        w = water.region1(p, t)
        vv = w["v"]
        kappa = w["drho_dp"] * vv                            # isothermal compressibility
        alpha = np.sqrt(np.maximum((w["cp"] - w["cv"]) * kappa / (t * vv), 0.0))
        a11, a12 = -vv * kappa, vv * alpha                   # dv/dp, dv/dT
        a21, a22 = vv * (p * kappa - t * alpha), w["cp"] - p * vv * alpha   # du/dp, du/dT
        f1, f2 = vv - v, w["u"] - e
        det = a11 * a22 - a12 * a21
        p = np.clip(p - (a22 * f1 - a12 * f2) / det, p_range[0], p_range[1])
        t = np.clip(t - (-a21 * f1 + a11 * f2) / det, t_range[0], t_range[1])
    w = water.region1(p, t)
    return p, t, np.maximum(np.abs(w["v"] / v - 1.0), np.abs(w["u"] / e - 1.0))


def _invert_ve(v, e, p_ref, p_lo, p_hi, t_lo, t_hi, iterations=40):
    """(p, T) of the nodes (v, e) of a table, and the mask of the nodes whose
    solution is inside the range in which region 1 is used."""
    grid = np.linspace(t_lo, t_hi, 400)
    t = np.interp(e, water.region1(p_ref, grid)["u"], grid)
    p, t, residual = _newton_ve(v, e, np.full_like(t, p_ref), t, (0.2 * p_lo, 2.0 * p_hi),
                                (t_lo - 50.0, t_hi + 50.0), iterations)
    floor = np.minimum(p_lo, _METASTABLE * water.saturation_pressure(
        np.clip(t, water.T_MIN, water.T_CRITICAL - 1.0)))
    inside = ((residual < 1e-12) & (p >= floor) & (p <= p_hi) & (t >= t_lo) & (t <= t_hi))
    return p, t, inside


def write_water_tables(folder: str, pressure: float, t_min: float, t_max: float, *,
                       below: float = 2.0e6, above: float = 45.0e6, dp: float = 1.0e6,
                       dt: float = 0.5, n_v: int = 200, n_e: int = 160) -> dict:
    """The two files ``TabulatedBicubicFluidProperties`` reads, for liquid
    water around ``pressure``: ``water_pT.csv`` on ``[pressure - below,
    pressure + above] x [t_min, t_max]`` (steps about ``dp`` and ``dt``) and
    ``water_ve.csv`` on the rectangle of (v, e) that contains the image of that
    box (``n_v`` by ``n_e`` nodes). Returns the paths and the ranges. A folder
    that already holds the tables of the same request is left as it is.

    The wide range above ``pressure`` is what gives the image of the box a
    width of many nodes in v: a liquid's states at one pressure lie on a line
    of the (v, e) plane. (v, e) nodes outside the box, or below 0.8 of the
    saturation pressure, are continued linearly along v from the nearest two
    nodes inside; they are never states of an accepted solution."""
    below = float(dp) * max(1, round(min(float(below), 0.5 * float(pressure)) / float(dp)))
    p_lo = float(pressure) - below                       # the pressure itself is a node
    n_p = max(int((min(float(pressure) + float(above), water.P_MAX) - p_lo) / float(dp)) + 1, 8)
    p_hi = p_lo + (n_p - 1) * float(dp)
    n_t = max(int(round((float(t_max) - float(t_min)) / float(dt))) + 1, 8)
    pg = p_lo + float(dp) * np.arange(n_p)
    tg = np.linspace(float(t_min), float(t_max), n_t)
    probe = _water_properties(np.array(float(pressure)), np.array(0.5 * (tg[0] + tg[-1])))
    meta = dict(format=TABLE_FORMAT, p=[p_lo, p_hi, n_p], t=[float(tg[0]), float(tg[-1]), n_t],
                ve=[int(n_v), int(n_e)],
                probe=[float(probe[k]) for k in ("density", "viscosity", "k", "cp")])
    paths = dict(pt=os.path.join(folder, "water_pT.csv"), ve=os.path.join(folder, "water_ve.csv"),
                 p_min=p_lo, p_max=p_hi, t_min=float(tg[0]), t_max=float(tg[-1]))
    meta_path = os.path.join(folder, "meta.json")
    try:
        with open(meta_path) as f:
            if json.load(f) == meta and all(os.path.exists(paths[k]) for k in ("pt", "ve")):
                return paths
    except (OSError, ValueError):
        pass
    os.makedirs(folder, exist_ok=True)
    pp, tt = np.meshgrid(pg, tg, indexing="ij")
    with np.errstate(all="ignore"):
        q = _water_properties(pp, tt)
    sane = (np.isfinite(q["c"]) & (q["cv"] > 0.0) & (q["cp"] > q["cv"]) & (q["drho_dp"] > 0.0)
            & (q["k"] > 0.0) & (q["viscosity"] > 0.0))
    if not np.all(sane):
        raise ValueError(
            f"IF97 region 1 is not usable on the whole table range {p_lo:g} to {p_hi:g} Pa, "
            f"{tg[0]:g} to {tg[-1]:g} K (too far into the superheated liquid): narrow the "
            "pressure margin below or the temperature range")
    tag = ".%d.tmp" % os.getpid()
    np.savetxt(paths["pt"] + tag,
               np.column_stack([pp.ravel(), tt.ravel()] + [q[c].ravel() for c in _PT_COLUMNS]),
               fmt="%.17g", delimiter=",", comments="",
               header="pressure,temperature," + ",".join(_PT_COLUMNS))
    vg = np.linspace(float(q["v"].min()), float(q["v"].max()), int(n_v))
    eg = np.linspace(float(q["internal_energy"].min()), float(q["internal_energy"].max()),
                     int(n_e))
    vv, ee = np.meshgrid(vg, eg, indexing="ij")
    with np.errstate(all="ignore"):
        p, t, inside = _invert_ve(vv, ee, float(pressure), p_lo, p_hi, tg[0], tg[-1])
        qq = _water_properties(p, t)
    data = np.stack([qq[c] for c in _VE_COLUMNS], axis=-1)       # (n_v, n_e, columns)
    enough = inside.sum(axis=0) >= 2
    if not np.any(enough):
        raise ValueError("the (v, e) table holds no IF97 node: more nodes are needed")
    for b in np.nonzero(enough)[0]:
        good = np.nonzero(inside[:, b])[0]
        lo, hi = good[0], good[-1]
        for a in np.nonzero(~inside[:, b])[0]:
            a1, a2 = (lo, lo + 1) if a < lo else ((hi - 1, hi) if a > hi else (a - 1, a + 1))
            if not (inside[a1, b] and inside[a2, b]):            # a hole between inside nodes
                a1, a2 = lo, hi
            wgt = (vg[a] - vg[a1]) / (vg[a2] - vg[a1])
            data[a, b] = data[a1, b] + wgt * (data[a2, b] - data[a1, b])
    cols = np.nonzero(enough)[0]
    for b in np.nonzero(~enough)[0]:                             # continue along e
        b1, b2 = (cols[0], cols[0] + 1) if b < cols[0] else (cols[-1] - 1, cols[-1])
        wgt = (eg[b] - eg[b1]) / (eg[b2] - eg[b1])
        data[:, b] = data[:, b1] + wgt * (data[:, b2] - data[:, b1])
    np.savetxt(paths["ve"] + tag,
               np.column_stack([vv.ravel(), ee.ravel(), (1.0 / vv).ravel()]
                               + [data[..., i].ravel() for i in range(len(_VE_COLUMNS))]),
               fmt="%.17g", delimiter=",", comments="",
               header="specific_volume,internal_energy,density," + ",".join(_VE_COLUMNS))
    os.replace(paths["pt"] + tag, paths["pt"])
    os.replace(paths["ve"] + tag, paths["ve"])
    with open(meta_path + tag, "w") as f:
        json.dump(meta, f)
    os.replace(meta_path + tag, meta_path)
    return paths


# ---- axial mesh and the maps back to the problem's cells ------------------------------------
class _AxialMesh:
    """Elements of one channel along the height (module docstring).

    Each cell is a plateau of ``refinement`` equal elements (two at least in
    the first and in the last cell); between two cells lies a plug, one element of width
    ``plug`` times the smaller cell height, half of it in each cell.

    ``lengths``, ``counts``: THM's axial sections. ``edges``: where each
    section begins. ``factor``: by section, cell height over plateau length,
    0 for a plug. ``cell``: by section, the cell of a plateau, -1 for a plug.
    ``plateau``: by cell, the length of its plateau. ``nodes``: the element
    ends. Maps to the cells, each ``cells x elements`` or ``cells x nodes``:
    ``element_mean`` (elements weighted by their length inside the cell),
    ``plateau_mean`` (the plateau's elements only) and ``node_mean`` (the
    mean over the plateau of a field that is linear between its nodes)."""

    def __init__(self, z_faces, refinement: int, plug: float):
        z = np.asarray(z_faces, dtype=float)
        n = z.size - 1
        dz = np.diff(z)
        delta = np.zeros(n + 1)
        delta[1:n] = float(plug) * np.minimum(dz[:-1], dz[1:])
        lengths, counts, cell, spans, nodes = [], [], [], [], [float(z[0])]
        for k in range(n):
            flat = dz[k] - 0.5 * delta[k] - 0.5 * delta[k + 1]
            ne = max(int(refinement), 2) if k in (0, n - 1) else int(refinement)
            first, start = len(nodes) - 1, nodes[-1]
            nodes += [start + flat * (j + 1) / ne for j in range(ne)]
            spans.append((first, len(nodes) - 1))
            lengths.append(float(flat))
            counts.append(ne)
            cell.append(k)
            if k < n - 1:
                nodes.append(nodes[-1] + delta[k + 1])
                lengths.append(float(delta[k + 1]))
                counts.append(1)
                cell.append(-1)
        nodes = np.array(nodes)
        nodes[-1] = z[-1]
        self.z, self.dz, self.nodes = z, dz, nodes
        self.lengths, self.counts, self.cell = lengths, counts, np.array(cell)
        self.edges = np.concatenate([[z[0]], z[0] + np.cumsum(lengths)[:-1]])
        self.plateau = np.array([nodes[i1] - nodes[i0] for i0, i1 in spans])
        self.factor = np.where(self.cell >= 0, dz[self.cell] / self.plateau[self.cell], 0.0)
        self.n_cells, self.n_nodes, self.n_elements = n, nodes.size, nodes.size - 1
        self.smallest = float(np.min(np.diff(nodes)))
        size = np.diff(nodes)
        self.element_mean = np.zeros((n, nodes.size - 1))
        self.plateau_mean = np.zeros((n, nodes.size - 1))
        self.node_mean = np.zeros((n, nodes.size))
        for k in range(n):
            lo = np.maximum(nodes[:-1], z[k])
            hi = np.minimum(nodes[1:], z[k + 1])
            self.element_mean[k] = np.maximum(hi - lo, 0.0) / dz[k]
            i0, i1 = spans[k]
            self.plateau_mean[k, i0:i1] = size[i0:i1] / self.plateau[k]
            self.node_mean[k, i0:i1] += 0.5 * size[i0:i1] / self.plateau[k]
            self.node_mean[k, i0 + 1:i1 + 1] += 0.5 * size[i0:i1] / self.plateau[k]


# ---- the state -----------------------------------------------------------------------------
class RunFolder:
    """Handle of a finished advance: ``path`` is its folder and ``restarts``
    the base names of its checkpoints, one for each run (group of channels),
    the arguments of ``Problem/restart_file_base``. Nothing writes to the
    folder after the advance, and the handle is never changed, so a copy of
    the handle is the handle itself. When the last reference to it is gone the
    folder is removed, unless it was made with ``keep=True``."""

    __slots__ = ("path", "restarts", "__weakref__")

    def __init__(self, path: str, restarts, keep: bool = False):
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "restarts", tuple(str(r) for r in restarts))
        if not keep:
            weakref.finalize(self, shutil.rmtree, path, True)

    def __setattr__(self, name, value):
        raise AttributeError("a RunFolder is not changed once made")

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        raise TypeError("a MOOSE state is a folder: serialize it with the participant's "
                        "state_to_bytes(), not with pickle")

    def __repr__(self):
        return f"RunFolder({self.path!r})"

    def exists(self) -> bool:
        return all(os.path.isdir(os.path.dirname(r)) for r in self.restarts)

    def pack(self) -> dict:
        """The checkpoints' files as bytes, for ``state_to_bytes``: paths
        relative to the folder."""
        files, bases = {}, []
        for restart in self.restarts:
            root = os.path.dirname(restart)
            bases.append(os.path.relpath(restart, self.path).replace(os.sep, "/"))
            for folder, _, names in os.walk(root):
                for name in names:
                    full = os.path.join(folder, name)
                    with open(full, "rb") as f:
                        files[os.path.relpath(full, self.path).replace(os.sep, "/")] = f.read()
        return dict(kind="moose-thm-checkpoint", format=2, bases=bases, files=files)


_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_SECONDS = re.compile(r"Finished (Performing Initial Setup|Executing)\s*\[\s*([0-9.eE+-]+) s\]")


def _fmt(x) -> str:
    return repr(float(x))


def _row(values) -> str:
    return " ".join(repr(float(v)) for v in values)


def _read_csv(path: str) -> dict:
    with open(path) as f:
        head = f.readline().strip().split(",")
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if data.shape[1] != len(head) or data.shape[0] == 0:
        raise ValueError(f"{os.path.basename(path)} has no complete row")
    return {name: data[:, j] for j, name in enumerate(head)}


class MooseTHMParticipant(ThermalParticipant):
    """MOOSE THM behind the contract; see the module docstring.

    problem : the thermal problem.
    runner : an object with ``run(argv, cwd, log, timeout) -> exit code``
        (:class:`garnet.th.runner.LocalRunner`, ``SpoolRunner``).
    work_dir : a folder of this participant alone, visible under the same path
        where MOOSE runs. Decks, run folders and (by default) the water tables
        are written there.
    command : how MOOSE is started, for example ``("moose-opt",)`` or
        ``("mpiexec", "-n", "4", "moose-opt")`` (then ``linear_solver="mumps"``).
    axial_refinement : elements in the plateau of each cell.
    max_time_step : largest time step of MOOSE inside one ``advance(dt)`` of a
        transient; None: one step.
    ramp : width of the element in which the power goes from one cell's value
        to the next, as a fraction of the smaller cell height.
    friction : ``"none"``, ``"mcadams"`` or a constant Darcy factor.
    gravity : m/s^2, acting against the flow.
    fuel_elements, clad_elements : radial elements (default: the problem's
        ``fuel_rings`` and ``clad_rings``).
    steady_first_step, steady_growth, steady_last_step : the pseudo-time steps
        of a steady solve. steady_tolerance : what is accepted as steady.
    nl_abs_tol, nl_rel_tol : MOOSE's nonlinear tolerances (residuals in W per
        rod, kg/s, N).
    temperature_range : (lowest, highest) K of the water tables; default from
        40 to 30 K below the lowest inlet temperature (rounded to 10 K) up to
        5 K above the end of the liquid range.
    pressure_margin : (below, above) Pa of the (p, T) table around the
        problem's pressure.
    table_dir : where the water tables are kept (they are reused by every
        participant that asks for the same range); default ``work_dir/water``.
    timeout : seconds allowed for one run.
    keep_runs : keep every run folder instead of removing those no state
        refers to.
    channels_per_run : channels in one deck and one MOOSE process (default 1;
        None: all). parallel : processes at once in one job.
    """

    name = "moose-thm"
    #: observed: equal state folders and inputs give bit-equal result files
    #: (serial runs of one MOOSE build on one machine)
    deterministic = True
    #: What the conformance tests (garnet.th.conformance) may ask, with what the suite
    #: measured on its reference problem with the defaults (one MOOSE process per
    #: channel, 4 elements a cell; record: vv/verification/th-coupling/moose-thm.md) and
    #: why the value is what it is. Each looser than the base class's says so in
    #: ``limitations``.
    conformance = dict(
        ThermalParticipant.conformance,
        # K. Measured 1.7e-8 K (fuel centre): Newton stops at nl_tolerance (1e-11 of a rod's
        # energy flow); the coolant is IF97 at the inlet element's enthalpy (5e-9 K)
        zero_power=3e-8,
        # K. Measured 1.5e-5 K (1.2e-4 K with 1 element a cell): THM's compressible
        # finite volumes are not upwind only (limitations)
        causality=2e-5,
        # K. Measured 0: one MOOSE process per channel. Set to 1e-10 in __init__ when a
        # run holds several channels (measured 2.5e-11 K: one Newton test for all)
        independence=0.0,
        # relative. Measured 2.2e-10: the ring factors make linear elements exact for
        # constant conductivities; Newton's tolerance
        rod=1e-9,
        # relative. Measured 2.0e-4: THM's film is that of each element's own fluid
        # temperature, the problem's that of the cell's mean enthalpy (limitations)
        film=2.5e-4,
        # relative. Measured 2.0e-10: ring means of a parabola are exact
        average=1e-9,
        # relative. Measured 7.1e-7: linear elements with a conductivity varying in a ring
        integral=1e-6,
        # K. Measured 3.5e-3 K against IF97 at the cell's mean enthalpy (outlet enthalpy
        # rise 7e-14 K): THM's finite-volume enthalpy profile, second order in the element
        # length (1.2e-2 K with 1 element a cell)
        water=4e-3,
        # K. Measured 0 over steps of 0.01, 1 and 100 s (Newton starts converged)
        fixed_point=1e-9,
        # K. Measured 1.5e-6 K after 40 steps of 5 s: the slowest mode's tail and Newton's
        # tolerance
        relaxation=3e-6,
        # K. Measured 0: a run restarts from the snapshot's checkpoint files, never
        # changed, and MOOSE's results are bit-equal for equal files and inputs
        rollback=0.0,
        # K. Measured 0: the bytes are the checkpoint files themselves
        bytes=0.0,
    )

    def __init__(self, problem: ThermalProblem, runner, work_dir: str, *,
                 command=("moose-opt",), axial_refinement: int = 4,
                 max_time_step: float | None = None, plug: float = 1.0e-3,
                 friction="none", gravity: float = 0.0,
                 fuel_elements: int | None = None, clad_elements: int | None = None,
                 steady_first_step: float = 0.1, steady_growth: float = 5.0,
                 steady_last_step: float = 1.0e7, steady_restart_steps: int = 2,
                 steady_tolerance: float = 1.0e-8,
                 nl_tolerance: float = 1.0e-11, nl_rel_tol: float = 1.0e-12,
                 linear_solver: str = "lu", temperature_range=None,
                 pressure_margin=(2.0e6, 45.0e6), table_nodes=(200, 160),
                 table_dir: str | None = None,
                 timeout: float = 900.0, keep_runs: bool = False,
                 channels_per_run: int | None = 1, parallel: int = 8):
        super().__init__(problem)
        if int(axial_refinement) < 1:
            raise ValueError("axial_refinement must be 1 or more")
        if not 0.0 < float(plug) <= 0.2:
            raise ValueError("plug must lie in (0, 0.2]")
        if max_time_step is not None and not float(max_time_step) > 0.0:
            raise ValueError("max_time_step must be positive or None")
        if not (friction in ("none", "mcadams") or (not isinstance(friction, str)
                                                    and float(friction) >= 0.0)):
            raise ValueError("friction must be 'none', 'mcadams' or a Darcy factor")
        if linear_solver not in ("lu", "mumps"):
            raise ValueError("linear_solver must be 'lu' or 'mumps'")
        self.runner = runner
        self.work_dir = os.path.abspath(work_dir)
        self.command = tuple(str(c) for c in command)
        self.axial_refinement = int(axial_refinement)
        self.max_time_step = None if max_time_step is None else float(max_time_step)
        self.plug = float(plug)
        self.friction = friction if isinstance(friction, str) else float(friction)
        self.gravity = float(gravity)
        rod = problem.rod
        self.fuel_elements = int(rod.fuel_rings if fuel_elements is None else fuel_elements)
        self.clad_elements = int(rod.clad_rings if clad_elements is None else clad_elements)
        if self.fuel_elements < 1 or self.clad_elements < 1:
            raise ValueError("at least one radial element in pellet and cladding")
        self.steady_first_step = float(steady_first_step)
        self.steady_growth = float(steady_growth)
        self.steady_last_step = float(steady_last_step)
        self.steady_tolerance = float(steady_tolerance)
        self.steady_restart_steps = int(steady_restart_steps)
        if not (self.steady_first_step > 0.0 and self.steady_growth > 1.0
                and self.steady_last_step >= self.steady_first_step
                and self.steady_restart_steps >= 1):
            raise ValueError("steady steps: first > 0, growth > 1, last >= first, restart >= 1")
        self.nl_tolerance, self.nl_rel_tol = float(nl_tolerance), float(nl_rel_tol)
        self.linear_solver = linear_solver
        self.timeout = float(timeout)
        self.keep_runs = bool(keep_runs)

        p = float(problem.pressure)
        if not water.P_MIN < p < water.P_CRITICAL:
            raise ValueError("MOOSE THM adapter: the pressure must be below the critical one")
        self.liquid = water.LiquidWater(p)
        if temperature_range is None:
            t_lo = 10.0 * math.floor((float(problem.inlet_temperature.min()) - 30.0) / 10.0)
            t_hi = min(float(water.saturation_temperature(p)), water.T_MAX) + 5.0
            temperature_range = (max(t_lo, water.T_MIN + 1.0), t_hi)
        self.tables = write_water_tables(
            os.path.abspath(table_dir) if table_dir else os.path.join(self.work_dir, "water"),
            p, float(temperature_range[0]), float(temperature_range[1]),
            below=float(pressure_margin[0]), above=float(pressure_margin[1]),
            n_v=int(table_nodes[0]), n_e=int(table_nodes[1]))
        self.mesh = _AxialMesh(problem.z_faces, self.axial_refinement, self.plug)
        self._area = problem.flow_area / problem.n_rods            # m^2 of coolant per rod
        self._stub = 0.1 * float(problem.dz[0])
        h_in = self.liquid.enthalpy(problem.inlet_temperature)
        rho_in = self.liquid.density(problem.inlet_temperature)
        per_rod = problem.mass_flow / problem.n_rods
        self._scaling = np.column_stack([h_in, h_in * per_rod / (p * self._area),
                                         np.ones(problem.n_channels)])
        self._velocity = per_rod / (rho_in * self._area)
        self._energy_flow = per_rod * h_in                         # W of a rod's coolant
        size = problem.n_channels if channels_per_run is None else int(channels_per_run)
        if size < 1:
            raise ValueError("channels_per_run must be 1 or more, or None")
        if int(parallel) < 1:
            raise ValueError("parallel must be 1 or more")
        self.channels_per_run = size
        self.parallel = int(parallel)
        self.groups = tuple(tuple(range(c, min(c + size, problem.n_channels)))
                            for c in range(0, problem.n_channels, size))
        self._decks = [self._write_deck(self.tables["pt"], self.tables["ve"], g)
                       for g in self.groups]
        digest = hashlib.sha1()
        for g in self.groups:
            digest.update(self._write_deck("water_pT.csv", "water_ve.csv", g).encode())
        self._mesh_id = digest.hexdigest()[:16]
        os.makedirs(self.work_dir, exist_ok=True)
        self._jit_dir = os.path.join(self.work_dir, "jit")
        os.makedirs(self._jit_dir, exist_ok=True)
        self._serial = 0
        self._begin()
        self.last_run: dict = {}
        self.limitations = tuple(_LIMITATIONS) + tuple(self._option_limitations())
        if self.channels_per_run > 1 and problem.n_channels > 1:
            self.conformance = dict(type(self).conformance, independence=1e-10)

    # ---- the deck ------------------------------------------------------------------------
    def _abs_tol(self, channels) -> float:
        """MOOSE's absolute nonlinear tolerance of a run of ``channels``: the
        residuals are in W, kg/s and N of one rod; mass and momentum are
        scaled to W (by the enthalpy, and by energy flow over pressure force),
        and the norm to reach is ``nl_tolerance`` of the largest energy flow
        of a rod's coolant, times the square root of the number of channels."""
        flow = self._energy_flow[list(channels)]
        return self.nl_tolerance * float(np.max(flow)) * math.sqrt(len(flow))

    def _friction_expression(self) -> str:
        if self.friction == "none":
            return "0"
        if self.friction == "mcadams":
            return "0.184 * (rho * abs(vel) * D_h / mu)^(-0.2)"
        return _fmt(self.friction)

    def _ring_factors(self):
        """Inner radii of all rings and, for each, its factor times its mean
        radius: the conductivity of a ring is the law times this over the
        radius (module docstring, "Rod")."""
        rod = self.problem.rod
        rf, rci, rco = float(rod.fuel_radius), rod.clad_inner_radius, rod.clad_outer_radius
        edges, factors = [], []
        r = np.linspace(0.0, rf, self.fuel_elements + 1)
        for j in range(self.fuel_elements):
            h, mid = r[j + 1] - r[j], 0.5 * (r[j + 1] + r[j])
            edges.append(r[j])
            factors.append(mid * (1.0 + h * h / (12.0 * mid * mid)))
        r = np.linspace(rci, rco, self.clad_elements + 1)
        for j in range(self.clad_elements):
            h, mid = r[j + 1] - r[j], 0.5 * (r[j + 1] + r[j])
            edges.append(r[j])
            factors.append(h / math.log(r[j + 1] / r[j]))
        return edges, factors

    def _solid_materials(self, tag: str, solid, blocks: str) -> str:
        """Materials ``thermal_conductivity``, ``specific_heat`` and ``density``
        of the heat-structure blocks of one solid: the problem's laws times
        the ring factor (conductivity) and the axial factor (both)."""
        out = [f"""  [{tag}_density]
    type = ADGenericConstantMaterial
    block = '{blocks}'
    prop_names = 'density'
    prop_values = '1'
  []"""]
        terms = {}
        for prop, law in (("k", solid.conductivity), ("c", solid.volumetric_heat_capacity)):
            if is_constant(law):
                terms[prop] = (_fmt(law), "")
                continue
            terms[prop] = (f"{tag}_{prop}_law",
                           f"\n    material_property_names = '{tag}_{prop}_law'")
            out.append(f"""  [{tag}_{prop}_law]
    type = ADPiecewiseLinearInterpolationMaterial
    block = '{blocks}'
    property = {tag}_{prop}_law
    variable = T_solid
    x = '{_row(law.x)}'
    y = '{_row(law.y)}'
  []""")
        out.append(f"""  [{tag}_k]
    type = ADParsedMaterial
    block = '{blocks}'
    property_name = thermal_conductivity{terms["k"][1]}
    functor_names = 'ring axial'
    functor_symbols = 'ring axial'
    extra_symbols = 'y'
    expression = '{terms["k"][0]} * ring * axial / max(y, 1e-12)'
  []
  [{tag}_c]
    type = ADParsedMaterial
    block = '{blocks}'
    property_name = specific_heat{terms["c"][1]}
    functor_names = 'axial'
    functor_symbols = 'axial'
    expression = '{terms["c"][0]} * axial'
  []""")
        return "\n".join(out)

    def _write_deck(self, table_pt: str, table_ve: str, channels) -> str:
        """The deck of one run: the problem's ``channels`` (indices), which
        are numbered 0, 1, ... in the deck."""
        p, rod, mesh = self.problem, self.problem.rod, self.mesh
        channels = [int(c) for c in channels]
        n = len(channels)
        rf, rci, rco = float(rod.fuel_radius), rod.clad_inner_radius, rod.clad_outer_radius
        z0 = float(p.z_faces[0])
        perimeter = 2.0 * math.pi * rco
        lengths = _row(mesh.lengths)
        counts = " ".join(str(c) for c in mesh.counts)
        regions = " ".join(f"s{j}" for j in range(len(mesh.counts)))
        direct = float(rod.direct_fraction) > 0.0
        edges, factors = self._ring_factors()
        columns = 2 if direct else 1

        functions = [f"""  [ring]
    type = PiecewiseConstant
    axis = y
    direction = LEFT
    x = '{_row(edges)}'
    y = '{_row(factors)}'
  []
  [axial]
    type = PiecewiseConstant
    axis = z
    direction = LEFT
    x = '{_row(mesh.edges)}'
    y = '{_row(mesh.factor)}'
  []
  [gap]
    type = PiecewiseConstant
    axis = z
    direction = LEFT
    x = '{_row(mesh.edges)}'
    y = '{_row(mesh.factor * float(rod.gap_conductance))}'
  []"""]
        components, controls, posts, film = [], [], [], []
        # MOOSE's flow variables are shared by the channels of a deck: one scaling for all
        scaling = self._scaling[channels].max(axis=0)
        for i, c in enumerate(channels):
            area = float(self._area[c])
            m_ref = float(p.mass_flow[c] / p.n_rods[c])
            flow_common = f"""    orientation = '0 0 1'
    A = {_fmt(area)}
    D_h = {_fmt(p.hydraulic_diameter[c])}
    fp = water
    closures = closures
    p_ref = {_fmt(p.pressure)}
    T_ref = {_fmt(p.inlet_temperature[c])}
    vel_ref = {_fmt(self._velocity[c])}
    scaling_factor_1phase = '{_row(scaling)}'"""
            solid_common = f"""    position = '{i} 0 {_fmt(z0)}'
    orientation = '0 0 1'
    length = '{lengths}'
    n_elems = '{counts}'
    axial_region_names = '{regions}'"""
            functions.append(f"""  [shape{i}]
    type = PiecewiseConstant
    data_file = power.csv
    format = columns
    xy_in_file_only = false
    x_index_in_file = 0
    y_index_in_file = {1 + columns * i}
    axis = z
    direction = LEFT
  []""")
            if direct:
                functions.append(f"""  [direct{i}]
    type = PiecewiseConstant
    data_file = power.csv
    format = columns
    xy_in_file_only = false
    x_index_in_file = 0
    y_index_in_file = {2 + columns * i}
    axis = z
    direction = LEFT
    scale_factor = {_fmt(1.0 / area)}
  []""")
            # the mass flux in the Reynolds number is the channel's (the input), not that of
            # the element, which differs from it by THM's discretisation (module docstring)
            film.append(f"""  [dittus_boelter{i}]
    type = ADParsedMaterial
    block = 'ch{i}'
    property_name = dittus_boelter
    material_property_names = 'mu k cp D_h'
    functor_names = 'M{i}'
    functor_symbols = 'M'
    expression = '0.023 * (M * {_fmt(1.0 / area)} * D_h / mu)^0.8 * (cp * mu / k)^0.4 * k / D_h'
  []""")
            for j, (tag, comp, par) in enumerate((("P", f"tp{i}", "power"),
                                                  ("M", f"in{i}", "m_dot"),
                                                  ("T", f"in{i}", "T"))):
                functions.append(f"""  [{tag}{i}]
    type = PiecewiseLinear
    data_file = scalars.csv
    format = columns
    xy_in_file_only = false
    x_index_in_file = 0
    y_index_in_file = {1 + 3 * i + j}
  []""")
                controls.append(f"""  [set_{tag}{i}]
    type = TimeFunctionComponentControl
    component = {comp}
    parameter = {par}
    function = {tag}{i}
  []""")
            components.append(f"""  [st{i}]
    type = FlowChannel1Phase
    position = '{i} 0 {_fmt(z0 - self._stub)}'
    length = {_fmt(self._stub)}
    n_elems = 1
    rdg_slope_reconstruction = none
{flow_common}
  []
  [ch{i}]
    type = FlowChannel1Phase
    position = '{i} 0 {_fmt(z0)}'
    length = '{lengths}'
    n_elems = '{counts}'
    rdg_slope_reconstruction = full
{flow_common}
  []
  [jn{i}]
    type = JunctionOneToOne1Phase
    connections = 'st{i}:out ch{i}:in'
  []
  [in{i}]
    type = InletMassFlowRateTemperature1Phase
    input = 'st{i}:in'
    m_dot = {_fmt(m_ref)}
    T = {_fmt(p.inlet_temperature[c])}
  []
  [out{i}]
    type = Outlet1Phase
    input = 'ch{i}:out'
    p = {_fmt(p.pressure)}
  []
  [hs{i}]
    type = HeatStructureCylindrical
{solid_common}
    names = 'fuel'
    widths = '{_fmt(rf)}'
    n_part_elems = '{self.fuel_elements}'
  []
  [cl{i}]
    type = HeatStructureCylindrical
{solid_common}
    inner_radius = {_fmt(rci)}
    names = 'clad'
    widths = '{_fmt(rod.clad_thickness)}'
    n_part_elems = '{self.clad_elements}'
  []
  [gap{i}]
    type = HeatStructure2DCoupler
    primary_heat_structure = hs{i}
    primary_boundary = hs{i}:outer
    secondary_heat_structure = cl{i}
    secondary_boundary = cl{i}:inner
    heat_transfer_coefficient = gap
  []
  [tp{i}]
    type = TotalPower
    power = 0
  []
  [heat{i}]
    type = HeatSourceFromTotalPower
    hs = hs{i}
    regions = 'fuel'
    power = tp{i}
    power_shape_function = shape{i}
  []
  [film{i}]
    type = HeatTransferFromHeatStructure1Phase
    hs = cl{i}
    hs_side = outer
    flow_channel = ch{i}
    P_hf = {_fmt(perimeter)}
  []""")
            if direct:
                components.append(f"""  [direct{i}]
    type = HeatSourceVolumetric1Phase
    flow_channel = ch{i}
    q = direct{i}
  []""")
            for tag, boundary, equation in (("mi", f"in{i}", "mass"), ("mo", f"out{i}", "mass"),
                                            ("ei", f"in{i}", "energy"),
                                            ("eo", f"out{i}", "energy")):
                posts.append(f"""  [{tag}{i}]
    type = ADFlowBoundaryFlux1Phase
    boundary = {boundary}
    equation = {equation}
    execute_on = 'TIMESTEP_END'
    outputs = csv
  []""")
            posts.append(f"""  [qw{i}]
    type = ADHeatRateConvection1Phase
    block = ch{i}
    P_hf = {_fmt(perimeter)}
    execute_on = 'TIMESTEP_END'
    outputs = csv
  []
  [pin{i}]
    type = ElementAverageValue
    block = st{i}
    variable = p
    execute_on = 'TIMESTEP_END'
    outputs = csv
  []""")
        heated = " ".join(f"ch{i}" for i in range(n))
        stubs = " ".join(f"st{i}" for i in range(n))
        fuel_blocks = " ".join(f"hs{i}:fuel" for i in range(n))
        clad_blocks = " ".join(f"cl{i}:clad" for i in range(n))
        solver = ("'-pc_type'\n  petsc_options_value = 'lu'" if self.linear_solver == "lu" else
                  "'-pc_type -pc_factor_mat_solver_type'\n  petsc_options_value = 'lu mumps'")
        nl = "\n"
        return f"""# THM deck of garnet.th.adapters.moose_thm; inputs come from power.csv and scalars.csv
[GlobalParams]
  gravity_vector = '0 0 {_fmt(-self.gravity)}'
[]

[FluidProperties]
  [water]
    type = TabulatedBicubicFluidProperties
    fluid_property_file = '{table_pt}'
    fluid_property_ve_file = '{table_ve}'
    create_ve_interpolations = true
    interpolated_properties = 'density enthalpy internal_energy viscosity k c cv cp entropy pressure temperature'
    out_of_bounds_behavior = throw
    T_initial_guess = {_fmt(p.inlet_temperature[channels].mean())}
    p_initial_guess = {_fmt(p.pressure)}
  []
[]

[Closures]
  [closures]
    type = WallTemperature1PhaseClosures
  []
[]

[Functions]
{nl.join(functions)}
[]

[Materials]
  [f_D]
    type = ADParsedMaterial
    block = '{stubs} {heated}'
    property_name = f_D
    material_property_names = 'rho vel mu D_h'
    expression = '{self._friction_expression()}'
  []
{nl.join(film)}
  [Hw]
    type = ADParsedMaterial
    block = '{heated}'
    property_name = Hw
    material_property_names = 'dittus_boelter'
    functor_names = 'axial'
    functor_symbols = 'axial'
    expression = 'dittus_boelter * axial'
  []
{self._solid_materials("fuel", rod.fuel, fuel_blocks)}
{self._solid_materials("clad", rod.clad, clad_blocks)}
[]

[Components]
{nl.join(components)}
[]

[ControlLogic]
{nl.join(controls)}
[]

[AuxVariables]
  [Hw_aux]
    family = MONOMIAL
    order = CONSTANT
    block = '{heated}'
  []
[]

[AuxKernels]
  [Hw_aux]
    type = ADMaterialRealAux
    variable = Hw_aux
    property = dittus_boelter
    block = '{heated}'
    execute_on = 'TIMESTEP_END'
  []
[]

[Postprocessors]
{nl.join(posts)}
[]

[VectorPostprocessors]
  [inlet]
    type = ElementValueSampler
    block = '{stubs}'
    variable = 'p rho e rhoA rhouA'
    sort_by = id
    execute_on = 'FINAL'
    outputs = csv
  []
  [flow]
    type = ElementValueSampler
    block = '{heated}'
    variable = 'T p rho e rhoA rhouA Hw_aux'
    sort_by = id
    execute_on = 'FINAL'
    outputs = csv
  []
  [fuel]
    type = NodalValueSampler
    block = '{fuel_blocks}'
    variable = T_solid
    sort_by = id
    unique_node_execute = true
    execute_on = 'FINAL'
    outputs = csv
  []
  [clad]
    type = NodalValueSampler
    block = '{clad_blocks}'
    variable = T_solid
    sort_by = id
    unique_node_execute = true
    execute_on = 'FINAL'
    outputs = csv
  []
[]

[Convergence]
  [newton]
    type = DefaultNonlinearConvergence
    nl_abs_tol = {_fmt(self._abs_tol(channels))}
    nl_rel_tol = {_fmt(self.nl_rel_tol)}
    nl_max_its = 20
  []
[]

[Preconditioning]
  [smp]
    type = SMP
    full = true
  []
[]

[Executioner]
  type = Transient
  scheme = implicit-euler
  start_time = 0
  end_time = 1
  [TimeStepper]
    type = TimeSequenceStepper
    time_sequence = '0 1'
  []
  solve_type = NEWTON
  nonlinear_convergence = newton
  line_search = none
  l_tol = 1e-10
  l_max_its = 50
  petsc_options_iname = {solver}
  abort_on_solve_fail = false
[]

[Outputs]
  print_linear_residuals = false
  [csv]
    type = CSV
    precision = 17
    execute_on = 'FINAL'
  []
  [cp]
    type = Checkpoint
    num_files = 1
    execute_on = 'FINAL'
  []
[]
"""

    # ---- what the adapter states about itself ----------------------------------------------
    @property
    def balance_tolerance(self) -> float:
        """Bound of ``|balance()|`` in a steady state of the current inputs.

        ``outlet_enthalpy_rise`` is the rise of THM's total enthalpy (energy
        flux over mass flux at the two boundaries), which THM conserves: in a
        steady state it equals power over mass flow within what is accepted
        as steady, ``steady_tolerance`` in the heat passed to the coolant and
        in the mass flow; twice that is the bound. With gravity the coolant's
        work against it, ``g H`` per unit mass, comes on top."""
        bound = 2.0 * self.steady_tolerance
        if self.gravity != 0.0:
            power = float(np.sum(self.inputs.get("power", 0.0)))
            height = float(self.problem.z_faces[-1] - self.problem.z_faces[0])
            work = abs(self.gravity) * height * float(np.sum(self.inputs["mass_flow"]))
            bound += work / power if power > 0.0 else math.inf
        return bound

    def _option_limitations(self) -> list:
        notes = []
        if self.friction != "none" or self.gravity != 0.0:
            notes.append(
                "friction and/or gravity are switched on: the pressure then falls along the "
                "channel (the problem has one pressure), so water properties are taken at the "
                "local pressure, the coolant cools a little with no power, and with gravity the "
                "enthalpy rise is smaller than power / mass flow by g times the height")
        return notes

    def checkpoint_fingerprint(self) -> dict:
        return dict(super().checkpoint_fingerprint(), deck=self._mesh_id)

    def describe(self) -> dict:
        info = super().describe()
        info.update(command=list(self.command), axial_refinement=self.axial_refinement,
                    max_time_step=self.max_time_step, plug=self.plug, friction=self.friction,
                    gravity=self.gravity, fuel_elements=self.fuel_elements,
                    clad_elements=self.clad_elements, elements_per_channel=self.mesh.n_elements,
                    channels_per_run=self.channels_per_run, parallel=self.parallel,
                    water="tables from garnet.th.water (IF97 region 1, IAPWS 2008 viscosity, "
                          "IAPWS 2011 conductivity with the critical enhancement)")
        if self.last_run:
            info["last_run"] = dict(self.last_run)
        return info

    @property
    def diagnostics(self) -> dict:
        """Of the last solve this participant made (not part of its state):
        mass flow in and out and heat passed to the coolant of each channel,
        pressures, whether the wall is above saturation, THM's density against
        IF97 at THM's density and energy (``table_temperature`` in K, ``table_pressure`` in Pa), the distance
        of THM's own averaged element temperatures and densities from the
        outputs, how steady the result is, MOOSE's time steps and Newton
        iterations, and the wall time in ``seconds``: ``write`` (input files),
        ``run`` (the whole MOOSE run as the runner saw it) and ``read`` (result
        files); of ``run``, MOOSE reports ``moose_setup`` (its initial setup,
        mostly reading the water tables) and ``moose_solve`` (time steps and
        writing results); the rest of ``run`` is starting the program."""
        if not self.last_run:
            raise RuntimeError("no solution yet: advance() first")
        return dict(self.last_run)

    # ---- one MOOSE run ----------------------------------------------------------------------
    def _new_folder(self, prefix: str) -> str:
        while True:
            self._serial += 1
            path = os.path.join(self.work_dir, f"{prefix}_{self._serial:06d}")
            try:
                os.makedirs(path)
                return path
            except FileExistsError:
                continue

    def _check_inputs(self, inputs: dict) -> None:
        t_in = inputs["inlet_temperature"]
        lo, hi = self.tables["t_min"] + 5.0, self.liquid.t_max
        if np.any(t_in < lo) or np.any(t_in >= hi):
            raise ThermalSolveError(
                f"{self.name}: inlet temperature {float(t_in.min()):.2f} to "
                f"{float(t_in.max()):.2f} K is outside the liquid range covered by the water "
                f"tables ({lo:.2f} to {hi:.2f} K); see temperature_range")

    def _write_inputs(self, folder: str, inputs: dict, g: int) -> None:
        """Deck and data files of the run of group ``g`` in ``folder``."""
        p, mesh = self.problem, self.mesh
        ch = list(self.groups[g])
        fraction = float(p.rod.direct_fraction)
        per_rod = inputs["power"][ch] / p.n_rods[ch, None]              # W per rod and cell
        plateau = mesh.cell >= 0
        linear = np.zeros((len(ch), mesh.cell.size))                    # W/m by section
        linear[:, plateau] = per_rod[:, mesh.cell[plateau]] / mesh.plateau[mesh.cell[plateau]]
        columns = [mesh.edges]
        pellet = (1.0 - fraction) * per_rod.sum(axis=1)
        for i in range(len(ch)):
            columns.append(linear[i] if per_rod[i].sum() > 0.0 else plateau.astype(float))
            if fraction > 0.0:
                columns.append(fraction * linear[i])
        np.savetxt(os.path.join(folder, "power.csv"), np.column_stack(columns), fmt="%.17g",
                   delimiter=",")
        scalars = np.column_stack([pellet, inputs["mass_flow"][ch] / p.n_rods[ch],
                                   inputs["inlet_temperature"][ch]]).ravel()
        np.savetxt(os.path.join(folder, "scalars.csv"),
                   np.vstack([np.concatenate([[0.0], scalars]),
                              np.concatenate([[1.0], scalars])]), fmt="%.17g", delimiter=",")
        with open(os.path.join(folder, "deck.i"), "w") as f:
            f.write(self._decks[g])

    def _log_tail(self, log: str, lines: int = 25) -> str:
        try:
            with open(log, errors="replace") as f:
                text = _ANSI.sub("", f.read())
        except OSError:
            return "(no log)"
        kept = [ln for ln in text.splitlines() if ln.strip()
                and not re.match(r"^\s*\d+: ", ln)]                     # drop stack frames
        return "\n".join(kept[-lines:])

    def _run(self, inputs: dict, times, start: RunFolder | None, groups, folder: str,
             tag: str) -> dict:
        """Run MOOSE over the time sequence ``times`` (from 0) for each of
        ``groups`` (indices into ``self.groups``), each in its own sub-folder
        ``<folder>/g<group>_<tag>``, all as one job of the runner with at most
        ``parallel`` processes at once. Returns group -> raw results, or the
        ThermalSolveError of that group; RunnerError becomes ThermalSolveError
        of all."""
        times = [float(t) for t in times]
        first = float(np.min(np.diff([0.0] + times)))
        common = ["Executioner/end_time=" + _fmt(times[-1]),
                  "Executioner/dtmin=" + _fmt(first / 1024.0),
                  "Executioner/TimeStepper/time_sequence=" + _row([0.0] + times)]
        lines = ["#!/bin/bash", "# written by garnet.th.adapters.moose_thm: one job, "
                 f"{len(groups)} MOOSE runs, at most {self.parallel} at once",
                 "export OMP_NUM_THREADS=1"]
        if not any(os.path.basename(c) in ("mpiexec", "mpirun", "srun") for c in self.command):
            # a process of its own needs no shared memory: without this Open MPI puts a
            # 16 MB segment into /dev/shm for each process (64 MB in a container by default)
            lines.append("export OMPI_MCA_btl=self")
        # MOOSE compiles the parsed expressions of the deck once and keeps them in .jitcache
        # of the working folder: one folder for all runs (else 2.5 s a process)
        lines.append(f"cd {shlex.quote(self._jit_dir)} || exit 97")
        subs = {}
        t0 = time.perf_counter()
        for g in groups:
            sub = os.path.join(folder, f"g{g:04d}_{tag}")
            os.makedirs(sub)
            subs[g] = sub
            self._write_inputs(sub, inputs, g)
            argv = [*self.command, "-i", os.path.join(sub, "deck.i"),
                    "Outputs/file_base=" + os.path.join(sub, "out"), *common]
            if start is None:
                ch = list(self.groups[g])
                t_ref = float(np.mean(inputs["inlet_temperature"][ch]))
                rho = float(self.liquid.density(np.array(t_ref)))
                velocity = float(np.mean(inputs["mass_flow"][ch]
                                         / (rho * self.problem.flow_area[ch])))
                argv += ["GlobalParams/initial_T=" + _fmt(t_ref),
                         "GlobalParams/initial_p=" + _fmt(self.problem.pressure),
                         "GlobalParams/initial_vel=" + _fmt(velocity)]
            else:
                argv.append("Problem/restart_file_base=" + start.restarts[g])
            out = shlex.quote(os.path.join(sub, "rc"))
            lines.append(f"( s=$(date +%s.%N); {shlex.join(argv)} > "
                         f"{shlex.quote(os.path.join(sub, 'run.log'))} 2>&1; "
                         f"echo $? $s $(date +%s.%N) > {out}.tmp; mv {out}.tmp {out} ) &")
            lines.append(f'while [ "$(jobs -rp | wc -l)" -ge {self.parallel} ]; '
                         "do wait -n; done")
        lines.append("wait")
        script = os.path.join(folder, f"job_{tag}.sh")
        with open(script, "w") as f:
            f.write("\n".join(lines) + "\n")
        t1 = time.perf_counter()
        try:
            code = self.runner.run(["bash", script], cwd=folder,
                                   log=os.path.join(folder, f"job_{tag}.log"),
                                   timeout=self.timeout)
        except RunnerError as err:
            raise ThermalSolveError(f"{self.name}: MOOSE could not be run: {err}") from err
        t2 = time.perf_counter()
        if code != 0:
            raise ThermalSolveError(f"{self.name}: the job of the MOOSE runs ended with exit "
                                    f"code {code}:\n{self._log_tail(script[:-3] + '.log')}")
        results = {}
        for g, sub in subs.items():
            log = os.path.join(sub, "run.log")
            try:
                with open(os.path.join(sub, "rc")) as f:
                    words = f.read().split()
                rc = int(words[0])
                process = float(words[2]) - float(words[1])
            except (OSError, ValueError, IndexError):
                rc, process = None, float("nan")
            if rc != 0:
                results[g] = ThermalSolveError(
                    f"{self.name}: MOOSE (channels {list(self.groups[g])}) ended with exit "
                    f"code {rc}. End of its log:\n{self._log_tail(log)}")
                continue
            try:
                results[g] = self._read(sub, log, times[-1], g)
                results[g]["process"] = process
            except ThermalSolveError as err:
                results[g] = err
        t3 = time.perf_counter()
        self._seconds["write"] += t1 - t0
        self._seconds["run"] += t2 - t1
        self._seconds["read"] += t3 - t2
        self._seconds["processes"] += len(groups)
        self._seconds["jobs"] += 1
        return results

    def _read(self, folder: str, log: str, end_time: float, g: int) -> dict:
        """The result files of the run of group ``g`` as arrays;
        ThermalSolveError if any is missing or the run did not reach its end
        time."""
        mesh = self.mesh
        n = len(self.groups[g])

        def only(pattern):
            found = sorted(f for f in os.listdir(folder) if re.fullmatch(pattern, f))
            if not found:
                raise FileNotFoundError(pattern)
            return os.path.join(folder, found[-1])
        try:
            scalars = _read_csv(os.path.join(folder, "out.csv"))
            flow = _read_csv(only(r"out_flow_\d+\.csv"))
            inlet = _read_csv(only(r"out_inlet_\d+\.csv"))
            fuel = _read_csv(only(r"out_fuel_\d+\.csv"))
            clad = _read_csv(only(r"out_clad_\d+\.csv"))
            marks = [f for f in os.listdir(os.path.join(folder, "out_cp"))
                     if f.endswith("-restart-0.rd")]
            if not marks:
                raise FileNotFoundError("checkpoint")
            restart = os.path.join(folder, "out_cp", sorted(marks)[-1][:-len("-restart-0.rd")])
        except (OSError, ValueError, KeyError) as err:
            raise ThermalSolveError(f"{self.name}: MOOSE left no complete result ({err}). "
                                    f"End of its log:\n{self._log_tail(log)}") from err
        reached = float(scalars["time"][-1])
        if abs(reached - end_time) > 1e-9 * max(abs(end_time), 1e-300):
            raise ThermalSolveError(f"{self.name}: MOOSE stopped at t = {reached:g} s of "
                                    f"{end_time:g} s. End of its log:\n{self._log_tail(log)}")
        try:
            order = np.lexsort((flow["z"], np.rint(flow["x"])))
            fields = {k: flow[k][order].reshape(n, mesh.n_elements)
                      for k in ("T", "p", "rho", "e", "rhoA", "rhouA", "Hw_aux")}
            order = np.argsort(np.rint(inlet["x"]), kind="stable")
            stub = {k: inlet[k][order].reshape(n) for k in ("p", "rho", "e", "rhoA", "rhouA")}
            solids = []
            for table, count in ((fuel, self.fuel_elements + 1), (clad, self.clad_elements + 1)):
                order = np.lexsort((table["z"], table["y"], np.rint(table["x"])))
                solids.append(table["T_solid"][order].reshape(n, count, mesh.n_nodes))
                z = table["z"][order].reshape(n, count, mesh.n_nodes)
                if not np.allclose(z, mesh.nodes, rtol=0.0, atol=1e-3 * mesh.smallest):
                    raise ValueError("node heights")
        except ValueError as err:
            raise ThermalSolveError(f"{self.name}: MOOSE's result files do not have the "
                                    f"deck's mesh ({err})") from err
        post = {k: np.array([scalars[f"{k}{i}"][-1] for i in range(n)])
                for k in ("mi", "mo", "ei", "eo", "qw", "pin")}
        with open(log, errors="replace") as f:
            text = _ANSI.sub("", f.read())
        seconds = {m.group(1): float(m.group(2)) for m in _SECONDS.finditer(text)}
        return dict(flow=fields, stub=stub, fuel=solids[0], clad=solids[1], post=post,
                    restart=restart,
                    moose_setup=seconds.get("Performing Initial Setup", 0.0),
                    moose_execute=seconds.get("Executing", float("nan")),
                    failed_steps=text.count("Solve Did NOT Converge"),
                    newton_iterations=len(re.findall(r"^\s*[1-9]\d* Nonlinear \|R\|", text,
                                                     re.M)),
                    time_steps=len(re.findall(r"^Time Step \d+, time = ", text, re.M)) - 1)

    @staticmethod
    def _combine(raws: list) -> dict:
        """The raw results of the groups, in group order, as one set over all
        channels."""
        return dict(
            flow={k: np.concatenate([r["flow"][k] for r in raws]) for k in raws[0]["flow"]},
            stub={k: np.concatenate([r["stub"][k] for r in raws]) for k in raws[0]["stub"]},
            fuel=np.concatenate([r["fuel"] for r in raws]),
            clad=np.concatenate([r["clad"] for r in raws]),
            post={k: np.concatenate([r["post"][k] for r in raws]) for k in raws[0]["post"]},
            failed_steps=sum(r["failed_steps"] for r in raws),
            newton_iterations=max(r["newton_iterations"] for r in raws),
            time_steps=max(r["time_steps"] for r in raws),
            process=[r["process"] for r in raws],
            moose_setup=[r["moose_setup"] for r in raws],
            moose_execute=[r["moose_execute"] for r in raws])

    # ---- from THM's fields to the contract's outputs ------------------------------------
    def _ring_means(self, t: np.ndarray) -> np.ndarray:
        """Mean temperature of each pellet ring from the nodal temperatures
        ``t`` (channels, radii, heights): with the conductivity integral
        linear in r^2 across the ring, which it is in a steady state with a
        uniform source, the mean is ``int T k dT / int k dT`` between the two
        nodal temperatures. For a constant conductivity that is their mean."""
        law = self.problem.rod.fuel.conductivity
        inner, outer = t[:, :-1], t[:, 1:]
        if is_constant(law):
            return 0.5 * (inner + outer)
        x, w = np.polynomial.legendre.leggauss(4)
        tq = (0.5 * (inner + outer))[..., None] + (0.5 * (inner - outer))[..., None] * x
        kq = evaluate(law, tq) * w
        return np.sum(kq * tq, axis=-1) / np.sum(kq, axis=-1)

    def _outputs_of(self, raw: dict, inputs: dict) -> tuple:
        """The contract's outputs (module docstring) and the diagnostics."""
        p, rod, mesh = self.problem, self.problem.rod, self.mesh
        flow, post = raw["flow"], raw["post"]
        if np.any(post["mo"] <= 0.0) or np.any(post["mi"] <= 0.0):
            raise ThermalSolveError(f"{self.name}: the flow reversed at a boundary (mass flow "
                                    f"per rod in {post['mi']}, out {post['mo']} kg/s)")
        # coolant: IF97 at THM's density and internal energy, element by element
        v, e = 1.0 / flow["rho"], flow["e"]
        with np.errstate(all="ignore"):
            p_el, t_el, residual = _newton_ve(
                v, e, flow["p"].copy(), flow["T"].copy(),
                (0.5 * self.tables["p_min"], 2.0 * self.tables["p_max"]),
                (water.T_MIN, water.T_MAX + 60.0), 12)
        table_t = np.abs(flow["T"] - t_el)
        table_p = np.abs(flow["p"] - p_el)
        if not (np.all(residual < 1e-11) and np.all(table_t < 1e-3) and np.all(table_p < 5e3)):
            raise ThermalSolveError(
                f"{self.name}: THM's coolant state is not one the water tables hold: its "
                f"temperature and pressure differ from IF97 at its density and energy by up "
                f"to {float(np.nanmax(table_t)):.2e} K and {float(np.nanmax(table_p)):.2e} Pa "
                f"(pressure {float(flow['p'].min()):.4g} to {float(flow['p'].max()):.4g} Pa, "
                f"temperature {float(flow['T'].min()):.2f} to {float(flow['T'].max()):.2f} K)")
        t_limit = np.minimum(water.saturation_temperature(np.minimum(p_el, 22.0e6)),
                             water.T_MAX)
        if np.any(t_el >= t_limit):
            c, j = np.unravel_index(int(np.argmax(t_el - t_limit)), t_el.shape)
            raise ThermalSolveError(
                f"{self.name}: the coolant of channel {c} reaches {t_el[c, j]:.2f} K at "
                f"z = {0.5 * (mesh.nodes[j] + mesh.nodes[j + 1]):.3f} m, the end of the liquid "
                f"range ({t_limit[c, j]:.2f} K): outside the single-phase model")
        # the problem's enthalpy is THM's total enthalpy H = e + p v + u^2 / 2 (the energy a
        # unit of mass carries), counted from that of the unheated inlet element (the inlet
        # state as THM's own water tables give it), at the problem's pressure
        p0 = float(p.pressure)
        t_in = inputs["inlet_temperature"]
        h_in = water.enthalpy(p0, t_in)
        total_in = post["ei"] / post["mi"]                   # H at the inlet boundary
        stub = raw["stub"]
        total_stub = (stub["e"] + stub["p"] / stub["rho"]
                      + 0.5 * (stub["rhouA"] / stub["rhoA"]) ** 2)
        total = e + flow["p"] * v + 0.5 * (flow["rhouA"] / flow["rhoA"]) ** 2
        h = h_in[:, None] + (total - total_stub[:, None]) @ mesh.element_mean.T
        t_cool = water.temperature_ph(p0, h)
        pressure = p_el @ mesh.element_mean.T
        out = {
            "coolant_temperature": t_cool,
            "coolant_density": water.density(p0, t_cool),
            "heat_transfer_coefficient": flow["Hw_aux"] @ mesh.plateau_mean.T,
        }
        # rod: cell means of the nodal temperatures
        fuel = raw["fuel"] @ mesh.node_mean.T                       # (channels, radii, cells)
        clad = raw["clad"] @ mesh.node_mean.T
        area = np.diff(np.linspace(0.0, 1.0, self.fuel_elements + 1) ** 2)
        a = float(rod.doppler_weight)
        out["fuel_temperature_centre"] = fuel[:, 0]
        out["fuel_temperature_surface"] = fuel[:, -1]
        out["fuel_temperature_average"] = np.einsum(
            "r,crk->ck", area, self._ring_means(raw["fuel"])) @ mesh.node_mean.T
        out["fuel_temperature"] = (1.0 - a) * fuel[:, 0] + a * fuel[:, -1]
        out["clad_temperature_inner"] = clad[:, 0]
        out["clad_temperature_outer"] = clad[:, -1]
        # boundaries: total enthalpy, energy flux over mass flux
        rise = post["eo"] / post["mo"] - total_in
        out["outlet_enthalpy_rise"] = rise
        out["outlet_temperature"] = water.temperature_ph(p0, h_in + rise)
        # THM's own static state, for the diagnostics
        static = (e + p_el * v) @ mesh.element_mean.T
        kinetic_rise = 0.5 * (post["mo"] / (flow["rho"][:, -1] * self._area)) ** 2 \
            - 0.5 * (post["mi"] / (flow["rho"][:, 0] * self._area)) ** 2
        # what else the run says
        t_sat = float(water.saturation_temperature(p0)) if p0 < water.P_CRITICAL else math.inf
        wall = raw["clad"][:, -1, :]
        own = flow["rho"] @ mesh.element_mean.T
        heat, mass = self._steady_gap(raw, inputs, range(p.n_channels))
        info = dict(
            mass_flow_in=post["mi"] * p.n_rods, mass_flow_out=post["mo"] * p.n_rods,
            wall_heat=post["qw"] * p.n_rods, pressure_inlet=post["pin"].copy(),
            pressure_cells=pressure,
            wall_above_saturation=int(np.count_nonzero(wall > t_sat)),
            wall_superheat=float(np.max(wall) - t_sat),
            table_temperature=float(table_t.max()), table_pressure=float(table_p.max()),
            native_temperature_gap=float(np.max(np.abs(flow["T"] @ mesh.element_mean.T
                                                       - t_cool))),
            native_density_gap=float(np.max(np.abs(own - out["coolant_density"]))),
            static_temperature_gap=float(np.max(np.abs(
                water.temperature_ph(pressure, static) - t_cool))),
            kinetic_rise=kinetic_rise, inlet_flux_gap=total_in - total_stub,
            heat_imbalance=heat, mass_imbalance=mass,
            failed_steps=raw["failed_steps"], time_steps=raw["time_steps"],
            newton_iterations=raw["newton_iterations"])
        return out, info

    # ---- the contract ---------------------------------------------------------------------
    def _steady_times(self) -> list:
        times, t, dt = [], 0.0, self.steady_first_step
        while dt < self.steady_last_step:
            t += dt
            times.append(t)
            dt *= self.steady_growth
        for _ in range(2):
            t += self.steady_last_step
            times.append(t)
        return times

    def _steady_gap(self, raw: dict, inputs: dict, channels) -> tuple:
        """How far a result of ``channels`` is from steady: the heat passed to
        the coolant against the pellet power, and the mass flow out against
        in, each the largest over the channels."""
        p, post = self.problem, raw["post"]
        ch = list(channels)
        pellet = (1.0 - float(p.rod.direct_fraction)) * inputs["power"][ch].sum(axis=1) \
            / p.n_rods[ch]
        scale = float(np.max(pellet))
        heat = float(np.max(np.abs(post["qw"] - pellet))) / scale if scale > 0.0 else 0.0
        return heat, float(np.max(np.abs(post["mo"] / post["mi"] - 1.0)))

    def _begin(self) -> None:
        self._seconds = dict(write=0.0, run=0.0, read=0.0, processes=0, jobs=0)

    def _finish(self, folder: str, raws: list, inputs: dict, **info):
        """State, outputs and diagnostics of an advance whose groups' raw
        results are ``raws``."""
        raw = self._combine(raws)
        t0 = time.perf_counter()
        outputs, diagnostics = self._outputs_of(raw, inputs)
        seconds = dict(self._seconds, read=self._seconds["read"] + time.perf_counter() - t0,
                       process=float(np.sum(raw["process"])),
                       moose_setup=float(np.sum(raw["moose_setup"])),
                       moose_solve=float(np.sum(np.subtract(raw["moose_execute"],
                                                            raw["moose_setup"]))))
        diagnostics.update(info, seconds=seconds)
        state = RunFolder(folder, [r["restart"] for r in raws], keep=self.keep_runs)
        return state, outputs, diagnostics

    def _solve_steady(self, inputs: dict):
        self._check_inputs(inputs)
        self._begin()
        start = self._state if isinstance(self._state, RunFolder) else None
        if start is not None and not start.exists():
            raise ThermalSolveError(f"{self.name}: the state's folder {start.path} is gone")
        plans = [(None, self._steady_times())]
        if start is not None:                    # near the answer: a few long steps suffice
            plans = [(start, [self.steady_last_step * (j + 1)
                              for j in range(self.steady_restart_steps)]),
                     (start, self._steady_times())] + plans
        folder = self._new_folder("run")
        try:
            pending, done, errors = list(range(len(self.groups))), {}, {}
            for count, (begin, times) in enumerate(plans, 1):
                results = self._run(inputs, times, begin, pending, folder, f"a{count}")
                left = []
                for g in pending:
                    result = results[g]
                    if not isinstance(result, ThermalSolveError):
                        heat, mass = self._steady_gap(result, inputs, self.groups[g])
                        if max(heat, mass) > self.steady_tolerance:
                            result = ThermalSolveError(
                                f"{self.name}: channels {list(self.groups[g])}: no steady "
                                f"state after {times[-1]:g} s of pseudo-time: the heat passed "
                                f"to the coolant differs from the power by {heat:.2e} and the "
                                f"mass flow out from in by {mass:.2e} (allowed "
                                f"{self.steady_tolerance:g})")
                    if isinstance(result, ThermalSolveError):
                        errors[g] = result
                        left.append(g)
                    else:
                        done[g] = (result, count)
                pending = left
                if not pending:
                    break
            if pending:
                raise errors[pending[0]]
            state, outputs, info = self._finish(
                folder, [done[g][0] for g in range(len(self.groups))], inputs,
                attempts=max(c for _, c in done.values()), restarted=start is not None)
        except BaseException:
            if not self.keep_runs:
                shutil.rmtree(folder, ignore_errors=True)
            raise
        self.last_run = info
        return state, outputs

    def _step(self, state, inputs: dict, dt: float):
        if not isinstance(state, RunFolder):
            raise ThermalSolveError(f"{self.name}: no state to step from")
        if not state.exists():
            raise ThermalSolveError(f"{self.name}: the state's folder {state.path} is gone")
        self._check_inputs(inputs)
        self._begin()
        n = 1 if self.max_time_step is None else max(
            1, int(math.ceil(dt / self.max_time_step - 1e-9)))
        folder = self._new_folder("run")
        try:
            results = self._run(inputs, [dt * (j + 1) / n for j in range(n)], state,
                                list(range(len(self.groups))), folder, "a1")
            for g in range(len(self.groups)):
                if isinstance(results[g], ThermalSolveError):
                    raise results[g]
            new, outputs, info = self._finish(folder, [results[g] for g in
                                                       range(len(self.groups))], inputs,
                                              attempts=1, restarted=True)
        except BaseException:
            if not self.keep_runs:
                shutil.rmtree(folder, ignore_errors=True)
            raise
        self.last_run = info
        return new, outputs

    # ---- the state as bytes -----------------------------------------------------------------
    def state_to_bytes(self, snapshot: dict | None = None) -> bytes:
        """The checkpoint as bytes: the snapshot with the files of the state's
        checkpoint folder in place of its handle."""
        snap = dict(self.save_state() if snapshot is None else snapshot)
        if isinstance(snap.get("_state"), RunFolder):
            snap["_state"] = snap["_state"].pack()
        return checkpoint_to_bytes(snap, self.checkpoint_fingerprint())

    def state_from_bytes(self, data: bytes) -> dict:
        """A snapshot from :meth:`state_to_bytes`; the checkpoints' files are
        written into a new folder of this participant."""
        snap = checkpoint_from_bytes(data, self.checkpoint_fingerprint(), np)
        packed = snap.get("_state")
        if isinstance(packed, dict) and packed.get("kind") == "moose-thm-checkpoint":
            folder = self._new_folder("state")
            for name, content in packed["files"].items():
                path = os.path.join(folder, *name.split("/"))
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    f.write(content)
            snap["_state"] = RunFolder(folder, [os.path.join(folder, *b.split("/"))
                                                for b in packed["bases"]], keep=self.keep_runs)
        return snap


#: Where the adapter departs from the thermal problem whatever its options
#: (sizes: vv/verification/th-coupling/moose-thm.md).
_LIMITATIONS = (
    "coolant: THM solves the compressible one-dimensional equations of mass, momentum and "
    "total energy (finite volumes, HLLC fluxes, second-order slope reconstruction); the "
    "thermal problem has one pressure and no momentum. The outputs are taken at the "
    "problem's pressure, with the problem's enthalpy taken as THM's total enthalpy counted "
    "from that of the unheated inlet element; THM's own static temperature at its local "
    "pressure differs from coolant_temperature by the kinetic energy (u^2/2 rises by 2.8 J/kg "
    "in the reference problem, 0.6 mK) and the pressure (2 kPa of acceleration pressure "
    "drop, 0.3 mK); diagnostics native_temperature_gap",
    "coolant, axially: a cell's value is the mean of THM's element values, which differ from "
    "the exact profile at second order in the element length: 3.5e-3 K against IF97 at the "
    "cell's mean enthalpy with 4 elements a cell (axial_refinement=4, the default), "
    "1.2e-2 K with 1; the outlet enthalpy rise is THM's energy flux at the boundaries and "
    "balances the power to 1e-10",
    "coolant, upstream: the compressible finite-volume solution is not upwind only (the "
    "fluxes depend on both neighbours and the pressure level, acoustic information, "
    "travels upstream): power added in a cell changes the steady coolant below it by "
    "1.5e-5 K with 4 elements a cell, 1.2e-4 K with 1 (causality row)",
    "film: Dittus-Boelter with bulk properties is applied element by element at THM's own "
    "fluid state (its water tables, its local pressure, the element's static temperature), "
    "with the channel's mass flux in the Reynolds number; the problem evaluates it at the "
    "cell's mean enthalpy. The mean of the elements' fluid temperatures is below T(mean "
    "enthalpy) by the curvature of T(h), 1.7 to 3.1 mK of a 17 K film: T_clad,out - "
    "T_coolant differs from q'/(2 pi r_co h) by up to 2.0e-4 (rod: film row)",
    "water tables: TabulatedBicubicFluidProperties on tables written from garnet.th.water "
    "(IF97 region 1, IAPWS 2008 viscosity, IAPWS 2011 conductivity): THM's temperature is "
    "within 5e-6 K of IF97 at its own (v, e) (diagnostics table_temperature); the outputs "
    "are garnet.th.water evaluated directly",
    "rod: two HeatStructureCylindrical (r-z linear finite elements), pellet and cladding, "
    "joined by the gap conductance on the pellet surface. Axial conduction acts inside a "
    "cell; between cells it is cut by a plug element (1e-3 of a cell) of zero conductivity "
    "and heat capacity, so no heat passes from cell to cell through the rod. Per-ring "
    "factors on the conductivity make linear elements exact for constant conductivities "
    "(rod row 2e-10); with temperature-dependent laws the conductivity-integral balances "
    "hold to 7e-7 (10 fuel rings)",
    "power: a cell's power is released in its plateau (the cell less the plugs), with "
    "conductivities, heat capacities, gap conductance and film coefficient of the plateau "
    "scaled by cell height over plateau length so that each cell keeps its totals",
    "fuel_temperature_average: rings averaged with the conductivity integral as weight "
    "(exact for a steady uniform source in a ring), then by area",
    "transient: THM's implicit Euler, Newton to 1e-11 of a rod's energy flow: first order in "
    "the time step; the coolant's expansion is followed (the mass flow differs along a "
    "channel during a transient), unlike the problem, while the film uses the input mass "
    "flux",
    "inlet: the mass flow and temperature are set by THM's weak inlet condition on a "
    "one-element unheated channel ahead of the heated one (0.1 of the first cell long); "
    "the mass flow reaches the heated channel within 1e-12",
    "steady state: a pseudo-transient (implicit Euler, steps growing from 0.1 s to 1e7 s), "
    "from the last state when there is one; accepted when the heat passed to the coolant "
    "equals the pellet power and the outlet mass flow the inlet's within 1e-8",
    "single-phase liquid only: a coolant that reaches the end of the liquid range, or an "
    "inlet outside the water tables, is refused with ThermalSolveError; a cladding surface "
    "above saturation keeps the single-phase film (no subcooled boiling)",
    "processes: one MOOSE process per channel (channels_per_run=1), at most `parallel` at "
    "once, all in one job of the runner, so channels are bit-independent; with several "
    "channels in one run they share Newton's stopping test (2.5e-11 K of cross-talk)",
)
