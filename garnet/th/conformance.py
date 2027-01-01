"""Conformance tests of the thermal-hydraulic participants.

docs/th_coupling.md, section 7. Every adapter is run through the same tests.
A test is a plain function ``check_<test>(make, problem=None)``: ``make`` is a
factory ``make(problem) -> ThermalParticipant`` (a new participant at each
call), ``problem`` defaults to :func:`reference_problem`. A test returns its
rows ``(test, measured, allowed, passed, unit, detail)`` and raises
:class:`ConformanceFailure` (an ``AssertionError`` with the numbers in its
message) if a row fails. :func:`run_all` runs them all and returns the table
without raising; :func:`format_table` prints it.

The allowed values are the adapter's own: ``balance_tolerance`` and its
``conformance`` dictionary (``garnet.th.participant``). Four more keys are
read if an adapter defines them (:data:`EXTRA_KEYS`): ``film``, ``average``,
``integral`` and ``water``. A row marked [judged if declared] below is
measured for every adapter and judged only for one that states the key; for
the others it says "measured".

The tests
---------
shapes        outputs have the documented names, shapes and finite values;
              ``output()`` hands out copies.
zero power    with no power every temperature is the inlet temperature of
              its channel (the channels are given different ones).
balance       steady: ``mass_flow * outlet_enthalpy_rise = sum(power)`` in
              every channel, also with the mass flow changed by input.
causality     steady: more power in cell k changes no coolant value below k
              (and changes the coolant from k upward).
independence  more power in one channel changes nothing in another.
rod           constant conductivities, power uniform along the rod. With
              ``q'`` the linear power of one rod released in the pellet,
              ``q' = (1 - direct_fraction) P / (n_rods dz)``:

                  pellet     T_centre - T_surface   = q' / (4 pi k_fuel)
                  gap        T_surface - T_clad,in  = q' / (2 pi r_fuel h_gap)
                  cladding   T_clad,in - T_clad,out = q' ln(r_co / r_ci) / (2 pi k_clad)
                  film       T_clad,out - T_coolant = q' / (2 pi r_co h)
                  Doppler    T_fuel = (1 - a) T_centre + a T_surface
                  average    T_average - T_surface  = q' / (8 pi k_fuel)

              (a uniform source in a solid cylinder; the conductance
              ``h_gap`` on the pellet surface; a cylindrical shell; the film
              on the cladding outer surface.) ``h`` is Dittus-Boelter,
              ``0.023 Re^0.8 Pr^0.4 k / D_h``, with IAPWS-IF97 properties at
              the adapter's coolant temperature from :mod:`garnet.th.water`;
              without that module, the adapter's own
              ``heat_transfer_coefficient``. Pellet, gap, cladding and
              Doppler are judged by ``rod``; the film by ``film`` (an adapter
              whose water is not IF97 evaluated directly states the
              difference there), else by ``rod``; the average of the pellet
              [judged if declared: ``average``].
              With the temperature-dependent laws of the reference problem
              the same balances hold in the conductivity integral, whatever
              the law [judged if declared: ``integral``]:

                  int_{T_surface}^{T_centre} k_fuel dT   = q' / (4 pi)
                  int_{T_clad,out}^{T_clad,in} k_clad dT = q' ln(r_co / r_ci) / (2 pi)

              The four transient tests below start from the steady state of
              :func:`transient_start`: channels with different power per rod
              and different inlet temperatures, power tilted towards the
              inlet, so that a state handed to the wrong channel or stored
              upside down is not a steady state of its channel.
fixed point   after ``start_transient()`` steps with unchanged inputs change
              nothing. Row "fixed point: independence": the first of these
              steps repeated from the same snapshot with +10 % power in
              channel 0 changes no output of another channel (allowed:
              ``independence``; one solver step more; no row with one
              channel).
relaxation    after a step of the power (+0 % at the inlet growing linearly to
              +20 % at the outlet, so the shape changes) a first short step covers
              less than half of the way (the rod has inertia), and the
              transient ends at the steady state of the new power
              (``steps`` steps of ``dt``, default 40 of 5 s; through
              :func:`run_all`, ``options={"relaxation": dict(steps=, dt=)}``).
rollback      save; steps with other inputs; restore; step: equal to the
              step without the detour. The same snapshot is restored twice.
bytes         ``state_from_bytes(state_to_bytes())`` restores the state, in
              the same participant and in a new one.
water         [judged if declared: ``water``; skipped without
              :mod:`garnet.th.water`] IF97 evaluated directly against the
              outputs: coolant temperature and density at the cell's mean
              enthalpy ``h(T_in) + (power below + half the cell's power) /
              mass_flow``, and the outlet enthalpy rise against
              ``h(T_outlet) - h(T_in)``.

A difference between two solutions is expressed in kelvins: other units are
divided by :data:`UNITS_PER_KELVIN`. Where the allowed value is 0 the two
must be bit-equal.

The reference problem (:func:`reference_problem`, :func:`reference_power`)
is one assembly of a pressurised-water reactor per channel (NEACRP-like):
pellet radius 4.1195 mm, gap 0.068 mm, cladding 0.571 mm, pitch 12.655 mm,
264 rods, 82.12 kg/s, 15.5 MPa, inlet 559.15 K, heated height 3.673 m, gap
conductance 1e4 W/(m^2 K), 1.9 % of the power released in the coolant,
17.7 MW in a chopped cosine. The flow area is 264 unit cells,
``264 (pitch^2 - pi r_co^2)``, and the hydraulic diameter that of the unit
cell. With two or more channels the last one is a half assembly (132 rods,
half the area, the flow and the power). The outlet is 20.6 K below
saturation (617.9 K); the largest power any test asks for, 1.3 times the
reference, would bring a steady state to 11.0 K below it. Solid laws:
conductivity of the fuel ``1.05 + 2150 / (T - 73.15)`` W/(m K), of the
cladding ``7.51 + 2.09e-2 T - 1.45e-5 T^2 + 7.67e-9 T^3``; heat capacities
fuel ``10412 kg/m^3 * (162.3 + 0.3038 T - 2.391e-4 T^2 + 6.404e-8 T^3)`` and
cladding ``6600 kg/m^3 * (252.54 + 0.11474 T)`` J/(m^3 K), all as tables of
1025 points. (The four laws, the densities and the geometry are those
``garnet.benchmarks.neacrp`` takes from the KOMODO code for the NEACRP
benchmark, compared by reading on 2026-12-25; not checked against the
benchmark's own document.) ``constant_solids=True`` gives 3 and 16 W/(m K),
3.3e6 and 2.2e6 J/(m^3 K).
"""

from __future__ import annotations

import math
from collections import namedtuple

import numpy as np

from .participant import FEEDBACK_FIELDS, OUTPUTS, REQUIRED_OUTPUTS, ThermalParticipant
from .problem import Rod, Solid, Table, ThermalProblem, is_constant

#: One row of the conformance table. ``passed`` is True, False, or None for a
#: row that was not judged: measured but with no allowed value stated by the
#: adapter (``allowed`` is nan), or not measured at all (``measured`` is nan).
Row = namedtuple("Row", "test measured allowed passed unit detail")

#: a difference in another unit counts as one kelvin when it is this large:
#: about what one kelvin of coolant or fuel temperature does to the quantity
#: at the reference conditions
UNITS_PER_KELVIN = {"K": 1.0, "kg/m^3": 2.0, "J/kg": 5.0e3, "W/(m^2 K)": 50.0}

#: keys of ``conformance`` that the base class's dictionary does not have,
#: and what they allow
EXTRA_KEYS = dict(
    film="relative: film difference against Dittus-Boelter with IF97 (default: rod)",
    average="relative: T_average - T_surface against q' / (8 pi k_fuel)",
    integral="relative: conductivity-integral balances, temperature-dependent laws",
    water="K: coolant temperature, density and outlet enthalpy against IF97",
)

CHANNEL_POWER = 17.7e6            # W in a full channel of the reference problem
EXTRAPOLATION = 0.40              # m added to the height for the cosine's half wave


class ConformanceFailure(AssertionError):
    """A conformance test failed; ``row`` holds the numbers."""

    def __init__(self, row: Row):
        self.row = row
        super().__init__(f"{row.test}: measured {row.measured:.6g} {row.unit}, allowed "
                         f"{row.allowed:.6g} {row.unit}. {row.detail}")


# ---- the reference problem ------------------------------------------------------------
def fuel_conductivity(t):
    return 1.05 + 2150.0 / (t - 73.15)


def clad_conductivity(t):
    return 7.51 + 2.09e-2 * t - 1.45e-5 * t ** 2 + 7.67e-9 * t ** 3


def fuel_heat_capacity(t):
    return 10412.0 * (162.3 + 0.3038 * t - 2.391e-4 * t ** 2 + 6.404e-8 * t ** 3)


def clad_heat_capacity(t):
    return 6600.0 * (252.54 + 0.11474 * t)


def reference_problem(constant_solids: bool = False, n_channels: int = 2, n_cells: int = 12,
                      direct_fraction: float = 0.019, fuel_rings: int = 10,
                      clad_rings: int = 2) -> ThermalProblem:
    """The reference problem of the module docstring."""
    r_fuel, gap, clad, pitch = 4.1195e-3, 0.068e-3, 0.571e-3, 12.655e-3
    r_co = r_fuel + gap + clad
    cell_area = pitch ** 2 - math.pi * r_co ** 2
    if constant_solids:
        fuel, cladding = Solid(3.0, 3.3e6), Solid(16.0, 2.2e6)
    else:
        fuel = Solid(Table.from_function(fuel_conductivity, 250.0, 3100.0),
                     Table.from_function(fuel_heat_capacity, 250.0, 3100.0))
        cladding = Solid(Table.from_function(clad_conductivity, 250.0, 1800.0),
                         Table.from_function(clad_heat_capacity, 250.0, 1800.0))
    rod = Rod(fuel_radius=r_fuel, gap_width=gap, clad_thickness=clad, fuel=fuel, clad=cladding,
              gap_conductance=1.0e4, doppler_weight=0.7, direct_fraction=direct_fraction,
              fuel_rings=fuel_rings, clad_rings=clad_rings)
    size = np.ones(int(n_channels))
    if n_channels > 1:
        size[-1] = 0.5
    return ThermalProblem(
        z_faces=np.linspace(0.0, 3.673, int(n_cells) + 1), n_rods=264.0 * size,
        flow_area=264.0 * cell_area * size,
        hydraulic_diameter=np.full(int(n_channels), 4.0 * cell_area / (2.0 * math.pi * r_co)),
        mass_flow=82.12 * size, inlet_temperature=np.full(int(n_channels), 559.15),
        pressure=15.5e6, rod=rod)


def reference_power(problem: ThermalProblem, channel_power: float = CHANNEL_POWER,
                    shape: str = "cosine", factors=None, tilt: float = 0.0) -> np.ndarray:
    """W in each cell: ``channel_power`` for 264 rods (in proportion for
    another number), times ``factors`` (one for each channel). ``shape``:
    ``"cosine"``, the exact cell integrals of ``cos(pi (z - H/2) / (H +
    0.4 m))``, or ``"uniform"``, the same linear power at every height.
    ``tilt``: each cell's share times ``1 + tilt (2 z_c / H - 1)`` (``z_c``
    its centre above the inlet), the channel's total kept: negative tilts
    the power towards the inlet."""
    z = problem.z_faces - problem.z_faces[0]
    height = float(z[-1])
    if shape == "cosine":
        s = np.sin(math.pi * (z - 0.5 * height) / (height + EXTRAPOLATION))
        weights = np.diff(s) / (s[-1] - s[0])
    elif shape == "uniform":
        weights = np.diff(z) / height
    else:
        raise ValueError("shape must be 'cosine' or 'uniform'")
    if tilt:
        if not abs(float(tilt)) < 1.0:
            raise ValueError("tilt must lie in (-1, 1)")
        weights = weights * (1.0 + float(tilt) * ((z[1:] + z[:-1]) / height - 1.0))
        weights = weights / weights.sum()
    factors = np.ones(problem.n_channels) if factors is None else np.asarray(factors, float)
    return (channel_power * factors * problem.n_rods / 264.0)[:, None] * weights[None, :]


#: the transient tests start from a steady state in which no two channels are
#: alike and no channel is symmetric about mid-height: the power of channel c
#: per rod is ``1 - 0.4 c / (n - 1)`` times the reference (1.0, 0.6 with two
#: channels; 1.0, 0.8, 0.6 with three), tilted by TRANSIENT_TILT towards the
#: inlet, and its inlet is ``TRANSIENT_INLET_STEP c`` below the problem's. A
#: state taken from another channel, channels swapped in a state, or a state
#: stored upside down then moves the fixed point.
TRANSIENT_TILT = -0.3
TRANSIENT_INLET_STEP = 2.0          # K


def transient_start(problem: ThermalProblem) -> tuple:
    """``(power, inlet_temperature)`` of the steady state from which the
    transient tests (fixed point, relaxation, rollback, bytes) start."""
    n = problem.n_channels
    factors = 1.0 - 0.4 * np.arange(n) / max(n - 1, 1)
    power = reference_power(problem, factors=factors, tilt=TRANSIENT_TILT)
    inlet = np.asarray(problem.inlet_temperature, dtype=float) - TRANSIENT_INLET_STEP * np.arange(n)
    return power, inlet


# ---- helpers -----------------------------------------------------------------------------
def _row(test, measured, allowed, unit, detail="") -> Row:
    """A judged row; ``allowed`` None: measured, the adapter states no value."""
    measured = float(measured)
    if allowed is None:
        return Row(test, measured, float("nan"), None, unit, detail)
    return Row(test, measured, float(allowed), bool(measured <= float(allowed)), unit, detail)


def _not_checked(test, unit, why) -> Row:
    return Row(test, float("nan"), float("nan"), None, unit, "not checked: " + why)


def _require(rows: list) -> list:
    for row in rows:
        if row.passed is False:
            raise ConformanceFailure(row)
    return rows


def _outputs(participant) -> dict:
    return {name: participant.output(name) for name in participant.fields}


def _steady(make, problem, power, **inputs):
    participant = make(problem)
    for name, values in inputs.items():
        participant.set_input(name, values)
    participant.set_input("power", power)
    participant.advance(1.0)
    return participant


def kelvin_difference(a: dict, b: dict, names=None, where=None) -> tuple:
    """The largest difference between two sets of outputs in kelvins
    (:data:`UNITS_PER_KELVIN`), and the name of the output that has it.
    ``where``: a boolean array selecting cells, for the cell outputs."""
    if names is None:
        if set(a) != set(b):
            return float("inf"), "outputs " + ", ".join(sorted(set(a) ^ set(b)))
        names = sorted(a)
    worst, worst_name = 0.0, ""
    for name in names:
        x, y = np.asarray(a[name]), np.asarray(b[name])
        if x.shape != y.shape:
            return float("inf"), name
        gap = np.abs(x - y)
        if where is not None and OUTPUTS[name][0] == "cells":
            gap = gap[where]
        if gap.size == 0:
            continue
        value = float(np.max(gap)) / UNITS_PER_KELVIN[OUTPUTS[name][1]]
        if not value <= worst:                   # also catches nan
            worst, worst_name = value, name
    return worst, worst_name


def _worst(gaps: list) -> tuple:
    return max(gaps, key=lambda gap: gap[0] if np.isfinite(gap[0]) else np.inf)


def _water(problem) -> tuple:
    """``(water, "")``: IF97 evaluated directly at the problem's pressure
    (``garnet.th.water.LiquidWater``); or ``(None, why)`` where that module is
    not there or does not cover the problem."""
    try:
        from .water import LiquidWater
    except ImportError:
        return None, "garnet.th.water is not there"
    try:
        return LiquidWater(float(problem.pressure)), ""
    except Exception as exc:
        return None, f"garnet.th.water does not cover this problem ({exc})"


def dittus_boelter(water, problem: ThermalProblem, coolant_temperature, mass_flow=None):
    """W/(m^2 K) and the Reynolds number: ``0.023 Re^0.8 Pr^0.4 k / D_h`` with
    the properties of ``water`` at ``coolant_temperature`` (cells)."""
    flow = problem.mass_flow if mass_flow is None else np.asarray(mass_flow, dtype=float)
    state = water.state(coolant_temperature)
    d_h = problem.hydraulic_diameter[:, None]
    reynolds = (flow / problem.flow_area)[:, None] * d_h / state.viscosity
    return 0.023 * reynolds ** 0.8 * state.prandtl ** 0.4 * state.conductivity / d_h, reynolds


def law_integral(law, t) -> np.ndarray:
    """``int k dT`` of a material law from the first point of its table (0 K
    for a constant) to ``t``, exactly: a parabola in each interval of the
    table, the law held constant outside it."""
    t = np.asarray(t, dtype=float)
    if is_constant(law):
        return float(law) * t
    x, y = law.x, law.y
    total = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])
    i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, x.size - 2)
    d = np.clip(t, x[0], x[-1]) - x[i]
    slope = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
    inside = total[i] + y[i] * d + 0.5 * slope * d * d
    return inside + y[0] * np.minimum(t - x[0], 0.0) + y[-1] * np.maximum(t - x[-1], 0.0)


def rod_formulas(problem: ThermalProblem, power: np.ndarray) -> dict:
    """The closed forms of the module docstring. ``linear_power`` is q';
    ``fuel_integral`` and ``clad_integral`` (W/m) hold for any conductivity
    law, ``gap`` (K) too; ``pellet``, ``average`` and ``cladding`` (K) are
    there if the conductivities are constants; ``film_times_h`` is
    ``q' / (2 pi r_co)``."""
    rod = problem.rod
    q = (1.0 - rod.direct_fraction) * power / (problem.n_rods[:, None] * problem.dz[None, :])
    out = dict(
        linear_power=q,
        fuel_integral=q / (4.0 * math.pi),
        clad_integral=q * math.log(rod.clad_outer_radius / rod.clad_inner_radius)
        / (2.0 * math.pi),
        gap=q / (2.0 * math.pi * rod.fuel_radius * rod.gap_conductance),
        film_times_h=q / (2.0 * math.pi * rod.clad_outer_radius),
    )
    if is_constant(rod.fuel.conductivity):
        out["pellet"] = out["fuel_integral"] / float(rod.fuel.conductivity)
        out["average"] = 0.5 * out["pellet"]
    if is_constant(rod.clad.conductivity):
        out["cladding"] = out["clad_integral"] / float(rod.clad.conductivity)
    return out


# ---- the tests: each returns its rows ---------------------------------------------------
def _shapes(make, problem=None) -> list:
    problem = reference_problem() if problem is None else problem
    participant = make(problem)
    wrong = []
    if not isinstance(participant, ThermalParticipant):
        wrong.append("not a ThermalParticipant")
    for attribute in ("name", "limitations", "balance_tolerance", "conformance"):
        if not hasattr(participant, attribute):
            wrong.append(f"no attribute {attribute}")
    participant.set_input("power", reference_power(problem))
    t0 = participant.time
    info = participant.advance(2.0)
    if not abs(participant.time - t0 - 2.0) <= 1e-12 or info.mode != "steady":
        wrong.append("advance(2.0) in steady mode did not move the clock by 2")

    def look(stage):
        names = set(participant.fields)
        for name in REQUIRED_OUTPUTS:
            if name not in names:
                wrong.append(f"{stage}: required output {name} is missing")
        for name in sorted(names):
            if name not in OUTPUTS:
                wrong.append(f"{stage}: unknown output {name}")
                continue
            a = participant.output(name)
            shape = problem.shape if OUTPUTS[name][0] == "cells" else (problem.n_channels,)
            if a.shape != shape:
                wrong.append(f"{stage}: {name} has shape {a.shape}, not {shape}")
            elif not np.all(np.isfinite(a)):
                wrong.append(f"{stage}: {name} is not finite")
            elif OUTPUTS[name][1] in ("K", "kg/m^3", "W/(m^2 K)") and not np.all(a > 0.0):
                wrong.append(f"{stage}: {name} is not positive")
            else:
                a[...] = -1.0                    # a copy: the participant keeps its own
                if np.any(participant.output(name) == -1.0):
                    wrong.append(f"{stage}: output({name!r}) is not a copy")
        if set(participant.feedback()) != set(FEEDBACK_FIELDS):
            wrong.append(f"{stage}: feedback() does not give the three fields")

    look("steady")
    participant.start_transient()
    info = participant.advance(0.5)
    if info.mode != "transient" or not abs(participant.time - t0 - 2.5) <= 1e-12:
        wrong.append("advance(0.5) in transient mode did not move the clock by 0.5")
    look("transient")
    return [_row("shapes", len(wrong), 0, "violations", "; ".join(wrong))]


def _zero_power(make, problem=None) -> list:
    problem = reference_problem() if problem is None else problem
    inlet = problem.inlet_temperature - 10.0 * np.arange(problem.n_channels)
    participant = _steady(make, problem, np.zeros(problem.shape), inlet_temperature=inlet)
    worst, worst_name = 0.0, ""
    for name, values in _outputs(participant).items():
        kind, unit = OUTPUTS[name]
        if unit == "K":
            target = inlet[:, None] if kind == "cells" else inlet
            gap = float(np.max(np.abs(values - target)))
        elif name == "outlet_enthalpy_rise":
            gap = float(np.max(np.abs(values))) / UNITS_PER_KELVIN[unit]
        else:
            continue
        if not gap <= worst:
            worst, worst_name = gap, name
    return [_row("zero power", worst, participant.conformance["zero_power"], "K",
                 f"largest in {worst_name or 'none'}; inlet temperatures {inlet.tolist()} K")]


def _balance(make, problem=None) -> list:
    problem = reference_problem() if problem is None else problem
    factors = 1.0 - 0.1 * np.arange(problem.n_channels) / max(problem.n_channels - 1, 1)
    power = reference_power(problem, factors=factors)
    worst, detail = 0.0, ""
    for flow_factor in (1.0, 0.9):
        flow = flow_factor * problem.mass_flow
        participant = _steady(make, problem, power, mass_flow=flow)
        channels = (flow * participant.output("outlet_enthalpy_rise")
                    - power.sum(axis=1)) / power.sum(axis=1)
        gap = max(float(np.max(np.abs(channels))), abs(participant.balance()))
        if not detail or not gap <= worst:
            worst = max(worst, gap) if gap == gap else gap
            detail = (f"mass flow x {flow_factor:g}: channels "
                      f"{[float(f'{v:.3e}') for v in channels]}, balance() "
                      f"{participant.balance():.3e}")
    return [_row("balance", worst, participant.balance_tolerance, "relative", detail)]


def _causality(make, problem=None) -> list:
    problem = reference_problem() if problem is None else problem
    power = reference_power(problem)
    k = problem.n_cells // 2
    more = power.copy()
    more[0, k] *= 1.2
    base = _outputs(_steady(make, problem, power))
    participant = _steady(make, problem, more)
    changed = _outputs(participant)
    names = ("coolant_temperature", "coolant_density")
    below = np.zeros(problem.shape, dtype=bool)
    below[0, :k] = True
    gap, name = kelvin_difference(base, changed, names, where=below)
    effect, _ = kelvin_difference(base, changed, names, where=~below)
    rows = [_row("causality", gap, participant.conformance["causality"], "K",
                 f"coolant below cell {k} of channel 0 after +20 % power in that cell "
                 f"(largest in {name or 'none'}); from the cell upward it changed by "
                 f"{effect:.3g} K")]
    if not effect > 1e-3:
        rows.append(Row("causality: effect", effect, 1e-3, False, "K",
                        "the added power changed nothing downstream"))
    return rows


def _independence(make, problem=None) -> list:
    problem = reference_problem() if problem is None else problem
    if problem.n_channels < 2:
        return [_not_checked("independence", "K", "the problem has one channel")]
    power = reference_power(problem)
    base = _outputs(_steady(make, problem, power))
    worst, detail, effect = 0.0, "", float("inf")
    for c in (0, problem.n_channels - 1):
        more = power.copy()
        more[c] *= 1.1
        participant = _steady(make, problem, more)
        changed = _outputs(participant)
        for other in range(problem.n_channels):
            gap, name = kelvin_difference({n: v[other:other + 1] for n, v in base.items()},
                                          {n: v[other:other + 1] for n, v in changed.items()})
            if other == c:
                effect = min(effect, gap)
            elif not gap <= worst:
                worst, detail = gap, f"channel {other} when channel {c} has +10 % ({name})"
    rows = [_row("independence", worst, participant.conformance["independence"], "K",
                 detail or f"no other channel changed; the channel itself by {effect:.3g} K")]
    if not effect > 1e-3:
        rows.append(Row("independence: effect", effect, 1e-3, False, "K",
                        "the added power changed nothing in its own channel"))
    return rows


def _film_row(participant, problem, out, exact, others) -> Row:
    """The film difference against ``q' / (2 pi r_co h)``. ``others``: the sum
    of the closed-form differences between the Doppler temperature and the
    cladding surface, for an adapter that does not give that surface."""
    table = participant.conformance
    allowed = table.get("film", table["rod"])
    t_bulk = out["coolant_temperature"]
    if "clad_temperature_outer" in out:
        film, what = out["clad_temperature_outer"] - t_bulk, "T_clad,out - T_coolant"
    else:
        film = out["fuel_temperature"] - t_bulk - others
        what = "T_fuel - T_coolant less the pellet, gap and cladding formulas"
    water, why = _water(problem)
    own = out.get("heat_transfer_coefficient")
    if water is not None:
        h, reynolds = dittus_boelter(water, problem, t_bulk, participant.inputs["mass_flow"])
        detail = (f"{what}, {float(film.min()):.3f} to {float(film.max()):.3f} K, against "
                  f"Dittus-Boelter with IF97 at the adapter's coolant temperature (Re "
                  f"{float(reynolds.min()):.3g} to {float(reynolds.max()):.3g}, h "
                  f"{float(h.min()):.0f} to {float(h.max()):.0f} W/(m^2 K))")
        if own is not None:
            detail += (f"; the adapter's own coefficient differs from that by "
                       f"{float(np.max(np.abs(own / h - 1.0))):.2e}, and from its own film "
                       f"difference by "
                       f"{float(np.max(np.abs(film * own / exact['film_times_h'] - 1.0))):.2e}")
    elif own is not None:
        h = own
        detail = (f"{what} against the adapter's own heat_transfer_coefficient: {why}, "
                  f"so the correlation itself is not checked")
    else:
        return _not_checked("rod: film", "relative", f"{why}, and the adapter gives no "
                            f"heat_transfer_coefficient")
    return _row("rod: film", np.max(np.abs(film * h / exact["film_times_h"] - 1.0)), allowed,
                "relative", detail)


def _rod(make, problem=None, variable_problem=None) -> list:
    """``problem``: constant conductivities; ``variable_problem``:
    temperature-dependent ones, for the conductivity-integral row (default
    the reference problem; False leaves the row out)."""
    problem = reference_problem(constant_solids=True) if problem is None else problem
    rod = problem.rod
    if not (is_constant(rod.fuel.conductivity) and is_constant(rod.clad.conductivity)):
        raise ValueError("the rod test needs a problem with constant conductivities")
    power = reference_power(problem, shape="uniform")
    participant = _steady(make, problem, power)
    table = participant.conformance
    out = _outputs(participant)
    exact = rod_formulas(problem, power)
    a = float(rod.doppler_weight)

    def have(*names):
        return all(name in out for name in names)

    parts = {}                                   # name -> largest relative error
    if have("fuel_temperature_centre", "fuel_temperature_surface"):
        pellet = out["fuel_temperature_centre"] - out["fuel_temperature_surface"]
        parts["pellet"] = np.max(np.abs(pellet / exact["pellet"] - 1.0))
        doppler = ((1.0 - a) * out["fuel_temperature_centre"]
                   + a * out["fuel_temperature_surface"])
        parts["Doppler"] = np.max(np.abs(out["fuel_temperature"] - doppler) / exact["pellet"])
    if have("fuel_temperature_surface", "clad_temperature_inner"):
        gap = out["fuel_temperature_surface"] - out["clad_temperature_inner"]
        parts["gap"] = np.max(np.abs(gap / exact["gap"] - 1.0))
    if have("clad_temperature_inner", "clad_temperature_outer"):
        clad = out["clad_temperature_inner"] - out["clad_temperature_outer"]
        parts["cladding"] = np.max(np.abs(clad / exact["cladding"] - 1.0))
    rows = []
    if parts:
        worst = max(parts.values(), key=lambda v: v if np.isfinite(v) else np.inf)
        rows.append(_row("rod: pellet, gap, cladding", worst, table["rod"], "relative",
                         "; ".join(f"{name} {float(value):.2e}"
                                   for name, value in parts.items())
                         + f"; q' = {float(exact['linear_power'].max()):.1f} W/m, pellet "
                         f"{float(exact['pellet'].max()):.2f} K, gap "
                         f"{float(exact['gap'].max()):.2f} K, cladding "
                         f"{float(exact['cladding'].max()):.2f} K"))
    else:
        rows.append(_not_checked("rod: pellet, gap, cladding", "relative",
                                 "the adapter gives none of the rod temperatures"))
    others = (1.0 - a) * exact["pellet"] + exact["gap"] + exact["cladding"]
    rows.append(_film_row(participant, problem, out, exact, others))
    if have("fuel_temperature_average", "fuel_temperature_surface"):
        average = out["fuel_temperature_average"] - out["fuel_temperature_surface"]
        rows.append(_row("rod: average", np.max(np.abs(average / exact["average"] - 1.0)),
                         table.get("average"), "relative",
                         f"T_average - T_surface against q' / (8 pi k_fuel) = "
                         f"{float(exact['average'].max()):.2f} K; largest difference "
                         f"{float(np.max(np.abs(average - exact['average']))):.3g} K"))
    else:
        rows.append(_not_checked("rod: average", "relative",
                                 "the adapter does not give fuel_temperature_average"))

    if variable_problem is False:
        return rows
    variable = reference_problem() if variable_problem is None else variable_problem
    power = reference_power(variable)
    participant = _steady(make, variable, power)
    out = _outputs(participant)
    exact = rod_formulas(variable, power)
    fuel, cladding = variable.rod.fuel.conductivity, variable.rod.clad.conductivity
    parts = {}
    if have("fuel_temperature_centre", "fuel_temperature_surface"):
        balance = (law_integral(fuel, out["fuel_temperature_centre"])
                   - law_integral(fuel, out["fuel_temperature_surface"]))
        parts["pellet"] = np.max(np.abs(balance / exact["fuel_integral"] - 1.0))
    if have("clad_temperature_inner", "clad_temperature_outer"):
        balance = (law_integral(cladding, out["clad_temperature_inner"])
                   - law_integral(cladding, out["clad_temperature_outer"]))
        parts["cladding"] = np.max(np.abs(balance / exact["clad_integral"] - 1.0))
    if have("fuel_temperature_surface", "clad_temperature_inner"):
        gap = out["fuel_temperature_surface"] - out["clad_temperature_inner"]
        parts["gap"] = np.max(np.abs(gap / exact["gap"] - 1.0))
    if parts:
        worst = max(parts.values(), key=lambda v: v if np.isfinite(v) else np.inf)
        rows.append(_row("rod: conductivity integral", worst,
                         participant.conformance.get("integral"), "relative",
                         "; ".join(f"{name} {float(value):.2e}"
                                   for name, value in parts.items())
                         + f"; cosine power, the problem's laws; centre up to "
                         f"{float(out.get('fuel_temperature_centre', np.zeros(1)).max()):.1f} K"))
    else:
        rows.append(_not_checked("rod: conductivity integral", "relative",
                                 "the adapter gives none of the rod temperatures"))
    return rows


def _channel(outputs: dict, c: int) -> dict:
    return {name: values[c:c + 1] for name, values in outputs.items()}


def _fixed_point(make, problem=None, steps=(0.01, 1.0, 100.0)) -> list:
    """The fixed point, and the independence of the channels in a transient
    step: from the snapshot taken at ``start_transient()``, the first step
    (unchanged inputs, ``steps[0]``) is repeated with the power of channel 0
    raised by 10 %; the other channels must not see it (``independence``).
    One more solver step than the fixed point alone."""
    problem = reference_problem() if problem is None else problem
    power, inlet = transient_start(problem)
    participant = _steady(make, problem, power, inlet_temperature=inlet)
    steady = _outputs(participant)
    participant.start_transient()
    snapshot = participant.save_state()
    worst, detail, first = 0.0, "", None
    for dt in steps:
        participant.advance(dt)
        out = _outputs(participant)
        first = out if first is None else first
        gap, name = kelvin_difference(steady, out)
        if not gap <= worst:
            worst, detail = gap, f"after a step of {dt:g} s, in {name}"
    rows = [_row("fixed point", worst, participant.conformance["fixed_point"], "K",
                 detail or f"steps of {list(steps)} s changed nothing")]
    if problem.n_channels < 2:                   # no row (the steady row says "not checked")
        return rows
    participant.restore_state(snapshot)
    more = power.copy()
    more[0] *= 1.1
    participant.set_input("power", more)
    participant.advance(steps[0])
    raised = _outputs(participant)
    worst, detail = 0.0, ""
    for other in range(1, problem.n_channels):
        gap, name = kelvin_difference(_channel(first, other), _channel(raised, other))
        if not gap <= worst:
            worst, detail = gap, f"channel {other} ({name})"
    effect, _ = kelvin_difference(_channel(first, 0), _channel(raised, 0))
    rows.append(_row("fixed point: independence", worst,
                     participant.conformance["independence"], "K",
                     f"a transient step of {steps[0]:g} s from the steady state with +10 % "
                     f"power in channel 0 against the same step with unchanged inputs: "
                     + (f"largest in {detail}" if detail else "no other channel changed")
                     + f"; channel 0 itself changed by {effect:.3g} K"))
    if not effect > 1e-3:
        rows.append(Row("fixed point: independence: effect", effect, 1e-3, False, "K",
                        "the added power changed nothing in its own channel"))
    return rows


def _relaxation(make, problem=None, steps: int = 40, dt: float = 5.0,
                short: float = 0.01) -> list:
    """``steps`` steps of ``dt`` s (default 40 of 5 s; ``run_all(options=
    {"relaxation": dict(steps=..., dt=...)})``) after a first one of
    ``short`` s."""
    problem = reference_problem() if problem is None else problem
    power, inlet = transient_start(problem)
    participant = _steady(make, problem, power, inlet_temperature=inlet)
    old = _outputs(participant)
    # +10 % on the whole, from +0 % at the inlet to +20 % at the outlet: the axial shape
    # changes too, so a transient that keeps the shape of its steady state ends elsewhere
    z = problem.z_centres - problem.z_faces[0]
    more = power * (1.0 + 0.2 * z / float(problem.z_faces[-1] - problem.z_faces[0]))[None, :]
    new = _outputs(_steady(make, problem, more, inlet_temperature=inlet))
    participant.start_transient()
    participant.set_input("power", more)
    participant.advance(short)
    way = np.max(np.abs(new["fuel_temperature"] - old["fuel_temperature"]))
    covered = np.max(np.abs(participant.output("fuel_temperature")
                            - old["fuel_temperature"])) / way
    for _ in range(int(steps)):
        participant.advance(dt)
    gap, name = kelvin_difference(new, _outputs(participant))
    return [
        _row("relaxation: inertia", covered, 0.5, "fraction",
             f"of the fuel temperature's way ({float(way):.2f} K) covered by a first step "
             f"of {short:g} s after the power step (+0 % at the inlet to +20 % at the "
             f"outlet)"),
        _row("relaxation", gap, participant.conformance["relaxation"], "K",
             f"against the steady state of the new power after {int(steps)} steps of "
             f"{dt:g} s (largest in {name or 'none'})"),
    ]


def _rollback(make, problem=None, dt: float = 0.5) -> list:
    problem = reference_problem() if problem is None else problem
    power, inlet = transient_start(problem)
    first, second, other = 1.05 * power, 0.97 * power, 1.3 * power
    straight = _steady(make, problem, power, inlet_temperature=inlet)
    straight.start_transient()
    straight.set_input("power", first)
    straight.advance(dt)
    after_first = _outputs(straight)
    straight.set_input("power", second)
    straight.advance(dt)
    after_second = _outputs(straight)

    participant = _steady(make, problem, power, inlet_temperature=inlet)
    participant.start_transient()
    t0 = participant.time
    snapshot = participant.save_state()
    gaps, clock = [], []
    for detour in (1, 3):                        # the same snapshot serves twice
        participant.set_input("power", other)
        participant.set_input("inlet_temperature", inlet - 5.0)
        for _ in range(detour):
            participant.advance(0.7 * dt)
        participant.restore_state(snapshot)
        clock.append(abs(participant.time - t0))
        participant.set_input("power", first)
        participant.advance(dt)
        gaps.append(kelvin_difference(after_first, _outputs(participant)))
    participant.set_input("power", second)
    participant.advance(dt)
    gaps.append(kelvin_difference(after_second, _outputs(participant)))
    worst = _worst(gaps)
    rows = [_row("rollback", worst[0], participant.conformance["rollback"], "K",
                 f"after the first restore {gaps[0][0]:.3g} K, after the second "
                 f"{gaps[1][0]:.3g} K, one step later {gaps[2][0]:.3g} K"
                 + (f" (largest in {worst[1]})" if worst[1] else ""))]
    if max(clock) > 1e-12:
        rows.append(Row("rollback: clock", max(clock), 1e-12, False, "s",
                        "restore_state did not bring the clock back"))
    return rows


def _bytes(make, problem=None, dt: float = 0.5) -> list:
    problem = reference_problem() if problem is None else problem
    power, inlet = transient_start(problem)
    participant = _steady(make, problem, power, inlet_temperature=inlet)
    participant.start_transient()
    participant.set_input("power", 1.05 * power)
    participant.advance(dt)
    kept = _outputs(participant)
    t_kept = participant.time
    data = participant.state_to_bytes()
    if not isinstance(data, (bytes, bytearray)):
        return [Row("bytes", float("inf"), 0.0, False, "K",
                    f"state_to_bytes() gave a {type(data).__name__}")]
    participant.set_input("power", 0.97 * power)
    participant.advance(dt)
    onward = _outputs(participant)

    gaps = []
    # the same participant, after a detour
    participant.set_input("power", 1.3 * power)
    participant.advance(dt)
    participant.restore_state(participant.state_from_bytes(data))
    gaps.append(kelvin_difference(kept, _outputs(participant)))
    participant.set_input("power", 0.97 * power)
    participant.advance(dt)
    gaps.append(kelvin_difference(onward, _outputs(participant)))
    # a participant that has never been advanced
    fresh = make(problem)
    fresh.restore_state(fresh.state_from_bytes(data))
    gaps.append(kelvin_difference(kept, _outputs(fresh)))
    clock, mode = abs(fresh.time - t_kept), fresh.mode
    fresh.set_input("power", 0.97 * power)
    fresh.advance(dt)
    gaps.append(kelvin_difference(onward, _outputs(fresh)))
    worst = _worst(gaps)
    rows = [_row("bytes", worst[0], participant.conformance["bytes"], "K",
                 f"{len(data)} bytes; the same participant {gaps[0][0]:.3g} K and one step "
                 f"later {gaps[1][0]:.3g} K; a new participant {gaps[2][0]:.3g} K and one "
                 f"step later {gaps[3][0]:.3g} K"
                 + (f" (largest in {worst[1]})" if worst[1] else ""))]
    if clock > 1e-12 or mode != "transient":
        rows.append(Row("bytes: clock and mode", clock, 1e-12, False, "s",
                        f"the restored participant is at {fresh.time!r} s in mode {mode!r}"))
    return rows


def _water_rows(make, problem=None) -> list:
    problem = reference_problem() if problem is None else problem
    names = ("water: coolant temperature", "water: coolant density",
             "water: outlet enthalpy rise")
    water, why = _water(problem)
    if water is None:
        return [_not_checked(name, "K", why) for name in names]
    power = reference_power(problem)
    participant = _steady(make, problem, power)
    out = _outputs(participant)
    allowed = participant.conformance.get("water")
    h_in = np.asarray(water.enthalpy(problem.inlet_temperature), dtype=float)
    below = np.cumsum(power, axis=1) - power
    h_mean = h_in[:, None] + (below + 0.5 * power) / problem.mass_flow[:, None]
    t_ref = np.asarray(water.temperature(h_mean), dtype=float)
    rho_ref = np.asarray(water.density(t_ref), dtype=float)
    slope = np.abs(np.asarray(water.density(t_ref + 0.5), dtype=float)
                   - np.asarray(water.density(t_ref - 0.5), dtype=float))      # per kelvin
    gap_t = np.abs(out["coolant_temperature"] - t_ref)
    gap_rho = np.abs(out["coolant_density"] - rho_ref)
    rows = [
        _row(names[0], gap_t.max(), allowed, "K",
             f"against IF97 at the cell's mean enthalpy; coolant {float(t_ref.min()):.2f} "
             f"to {float(t_ref.max()):.2f} K"),
        _row(names[1], (gap_rho / slope).max(), allowed, "K",
             f"largest density difference {float(gap_rho.max()):.3g} kg/m^3, divided by "
             f"|d rho / dT|"),
    ]
    if "outlet_temperature" in out:
        t_out = out["outlet_temperature"]
        rise = np.asarray(water.enthalpy(t_out), dtype=float) - h_in
        cp = np.asarray(water.state(t_out).heat_capacity, dtype=float)
        gap = np.abs(out["outlet_enthalpy_rise"] - rise)
        rows.append(_row(names[2], (gap / cp).max(), allowed, "K",
                         f"against h(T_outlet) - h(T_inlet); largest {float(gap.max()):.3g} "
                         f"J/kg of {float(rise.min()):.6g} J/kg, divided by c_p"))
    else:
        rows.append(_not_checked(names[2], "K", "the adapter does not give "
                                 "outlet_temperature"))
    return rows


#: the tests in the order of the specification's table, and the water test
TESTS = (
    ("shapes", _shapes),
    ("zero power", _zero_power),
    ("balance", _balance),
    ("causality", _causality),
    ("independence", _independence),
    ("rod", _rod),
    ("fixed point", _fixed_point),
    ("relaxation", _relaxation),
    ("rollback", _rollback),
    ("bytes", _bytes),
    ("water", _water_rows),
)


def _checker(name: str, rows_of):
    def check(make, problem=None, **options) -> list:
        return _require(rows_of(make, problem, **options))
    check.__name__ = "check_" + name.replace(" ", "_")
    check.__doc__ = (f"The {name!r} test (module docstring): its rows, or "
                     f"ConformanceFailure for the first that fails.")
    return check


check_shapes = _checker("shapes", _shapes)
check_zero_power = _checker("zero power", _zero_power)
check_balance = _checker("balance", _balance)
check_causality = _checker("causality", _causality)
check_independence = _checker("independence", _independence)
check_rod = _checker("rod", _rod)
check_fixed_point = _checker("fixed point", _fixed_point)
check_relaxation = _checker("relaxation", _relaxation)
check_rollback = _checker("rollback", _rollback)
check_bytes = _checker("bytes", _bytes)
check_water = _checker("water", _water_rows)


def run_all(make, problem=None, constant_problem=None, skip=(), options=None) -> list:
    """Every test on the participants ``make`` builds; returns the rows of
    all of them and raises nothing: a test that raised gives a failed row
    with the exception in its detail.

    problem : for all tests but the rod test (default
        :func:`reference_problem`); also the rod test's
        temperature-dependent part.
    constant_problem : constant conductivities, for the rod test (default
        ``reference_problem(constant_solids=True)``).
    skip : names of tests to leave out (see :data:`TESTS`).
    options : test name -> keyword arguments of its function, for example
        ``{"relaxation": dict(steps=10, dt=20.0)}``.
    """
    options = dict(options or {})
    rows = []
    for name, rows_of in TESTS:
        if name in skip:
            continue
        kw = dict(options.get(name, {}))
        target = problem
        if name == "rod":
            target = constant_problem
            kw.setdefault("variable_problem", problem)
        try:
            rows.extend(rows_of(make, target, **kw))
        except Exception as exc:                     # a test that could not run has failed
            rows.append(Row(name, float("nan"), float("nan"), False, "",
                            f"the test raised {type(exc).__name__}: {exc}"))
    return rows


def failed(rows) -> list:
    """The rows that failed."""
    return [row for row in rows if row.passed is False]


def format_table(rows, detail: bool = False) -> str:
    """The rows as a text table: test, measured, allowed, unit, verdict."""
    def verdict(row):
        if row.passed is None:
            return "measured" if np.isfinite(row.measured) else "not checked"
        return "pass" if row.passed else "FAIL"

    lines = [f"{'test':30s} {'measured':>11s} {'allowed':>11s}  {'unit':10s} result",
             "-" * 76]
    for row in rows:
        lines.append(f"{row.test:30s} {row.measured:11.3e} {row.allowed:11.3e}  "
                     f"{row.unit:10s} {verdict(row)}")
        if detail and row.detail:
            lines.append(f"    {row.detail}")
    return "\n".join(lines)
