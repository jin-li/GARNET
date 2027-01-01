"""GARNET's own thermal-hydraulic solver of a water-cooled core: closed
channels, one representative fuel rod for each.

The model is that of the thermal problem (docs/th_coupling.md, section 2), in
the discrete form of the Rattle thermal engine's specification (its ``SPEC.md``,
sections 3 to 6, without mixing), so that the two solvers
can be compared term by term. This module is an independent implementation of
those equations; where it evaluates them differently, it says so below.

**Coolant.** Single-phase liquid at the problem's pressure, one mass flow for
each channel, axial conduction neglected. The unknowns are the enthalpies at
the cell faces. The cell quantities (bulk temperature, density, viscosity,
conductivity, Prandtl number, and so the Dittus-Boelter film coefficient
``Nu = 0.023 Re^0.8 Pr^0.4`` on the cladding outer surface) are taken at
``h_c = h_k + omega (h_{k+1} - h_k)``. Water properties come from
:mod:`garnet.th.water` as functions, not from tables.

**Rod.** Radial conduction in pellet, gap and cladding of each cell, in the
conductivity-integral variable ``theta = int k dT`` (Kirchhoff), in which
steady conduction is linear whatever ``k(T)`` is. Fuel nodes at ``nf + 1``
equally spaced radii from the axis to the pellet surface (``nf`` is the
problem's ``fuel_rings``), faces midway, face conductance ``2 pi r_f / dr``;
cladding nodes at ``nc + 1`` equally spaced radii with the logarithmic
conductance ``2 pi / ln(r_{j+1} / r_j)``; the gap conductance acts on the
pellet surface, ``2 pi R h_gap`` per metre of rod. A material law is a
constant or a piecewise-linear table (:class:`~garnet.th.problem.Table`); its
integral is then piecewise quadratic and is inverted in closed form
(:class:`Law`), so ``T(theta)`` and ``theta(T)`` are exact for the law as the
problem defines it.

**Steady state.** No iteration. The face enthalpies are the running sums of
the cell powers over the mass flow, so the energy balance holds to rounding.
In each cell the rod is marched from the coolant inward: film, cladding (exact
in ``theta``), gap, pellet. With the power released uniformly over the pellet
the nodal ``theta`` values are exact for any number of rings: the centre
temperature satisfies ``int_{T_surface}^{T_centre} k dT = q' / (4 pi)``. The
average fuel temperature is the trapezoidal rule in ``r^2`` over the nodes:
exact for a constant conductivity, second order in the ring width otherwise
(1.0 K too high at 8 rings, 0.6 K at 10, for 30.6 kW/m and
``k = 1.05 + 2150 / (T - 73.15)``).

**Transient.** Implicit Euler in the increments of the state over one step,
with the coefficients of the old state (conductivities, heat capacities, film
coefficient with the new mass flow) and the relations ``T(theta)`` and
``T(h)`` linearised about it: one Newton linearisation per step, so a steady
state is a fixed point, the residual a step leaves in the implicit Euler
equations is of second order in the step's increments, and the scheme is
first order in the time step. The
coolant stores ``M (h_s' - h_s)`` with ``h_s = h_k + omega_t (h_{k+1} - h_k)``
and the density at ``h_s``. Defaults ``omega = 1/2`` (second order in the cell
height in steady state) and ``omega_t = 1`` (the storage term is upwind: no
overshoot at any time step, first order in the cell height in a transient).
Thermal expansion of the coolant during a step is neglected (one mass flow at
every height), so the energy the scheme conserves, to first order in the time
step, is :meth:`ChannelSolver.stored_energy` with the coolant's
``U(h) = int rho dh``.

Each cell gives one tridiagonal system in the increments of the fuel nodes,
the cladding nodes and the upper face enthalpy. Two things are done
differently from the specification's reference:

* Every column of the matrix is ``capacity + a + b`` on the diagonal with
  ``-a`` above and ``-b`` below it (after the coolant row is divided by the
  heated rods' length). The elimination is carried in the quantity
  ``s = pivot - b``, for which ``s_j = capacity_j + a_j s_{j-1} / pivot_{j-1}``
  is a sum of positive terms: no subtraction, so pivots stay positive and
  accurate also when the capacities are tiny against the conductances (a
  large time step, a very large conductivity).
* The increment of the lower face enters each cell's right-hand side
  linearly. Every cell is therefore solved once for two right-hand sides,
  all cells of a block of levels together, and the increments are then
  passed up the channel by a two-term recurrence. The loop over axial levels
  holds two array operations; everything else is vectorised over channels
  and levels.

**Outside the model.** A face enthalpy at or above the end of the liquid range
(saturation; 623.15 K above 16.529 MPa), or below 273.15 K, raises
:class:`~garnet.th.participant.ThermalSolveError` naming the channel and the
cell. A cladding surface above saturation is allowed (the single-phase film
is used as it stands; there is no subcooled-boiling model); the cells are
counted and the largest superheat is reported in the state's
``"diagnostics"``, with the smallest Reynolds number.

**Arrays.** Public arrays are ``(n_channels, n_cells)`` as in the contract.
Inside, the channel index is last and the state is ``enthalpy``
``(n_cells + 1, n_channels)``, ``theta_fuel`` ``(nf + 1, n_cells,
n_channels)``, ``theta_clad`` ``(nc + 1, n_cells, n_channels)``, so that a
block of levels of one node is contiguous. Levels are processed in blocks of
about ``block_cells`` cells (all levels at once for a few hundred channels,
one level at a time for tens of thousands). The code is written against an
array module ``xp``; it has been run with NumPy only.

**Cost.** One core, NumPy, measured on 2026-12-25 with the timing tests of
``tests/verification/test_th_channel.py`` (the best of 20 calls, of 3 for
the large case; eight and four runs on a 32-core machine at load averages of
4 to 5). 193 channels of 32 cells: 1.1 to 1.4 ms for a steady state and 2.6
to 3.9 ms for a transient step with constant solid properties, 1.6 to 2.3 ms
and 4.4 to 7.2 ms with tabulated ones. 50 000 channels of 32 cells: 0.31 to
0.37 s and 0.82 to 0.97 s; 0.48 to 0.56 s and 1.39 to 1.59 s. At a load
average of 10 the same tests took up to twice as long. With constant solid
properties half of a step is the water properties, which are evaluated twice
for each cell; with tabulated ones they are about 30 % and the look-ups in
the solids' tables 40 %.
"""

from __future__ import annotations

import math

import numpy as np

from .participant import ThermalSolveError
from .problem import Table, ThermalProblem
from .water import P_CRITICAL, LiquidWater, saturation_temperature

#: names and kinds of the fields a solve returns (the contract's outputs)
CELL_FIELDS = ("fuel_temperature", "coolant_temperature", "coolant_density",
               "fuel_temperature_average", "fuel_temperature_centre",
               "fuel_temperature_surface", "clad_temperature_inner",
               "clad_temperature_outer", "heat_transfer_coefficient")
CHANNEL_FIELDS = ("outlet_enthalpy_rise", "outlet_temperature")


#: largest number of buckets of an :class:`_Intervals` look-up before it falls
#: back on a binary search
BUCKET_LIMIT = 1 << 18


class _Intervals:
    """The interval of ascending ``knots`` that holds a value, without a
    search: a uniform grid of buckets no wider than the narrowest interval,
    the interval at each bucket's lower edge, and one comparison with that
    interval's upper knot. Values outside the knots get the first or the last
    interval. A value within rounding of a knot may get either neighbour,
    which is harmless for a continuous function. A table too uneven for
    ``BUCKET_LIMIT`` buckets is searched (``searchsorted``)."""

    def __init__(self, knots: np.ndarray, xp):
        self.xp = xp
        self.last = knots.size - 2
        self.knots = xp.asarray(knots)
        self.upper = xp.asarray(knots[1:])
        span = float(knots[-1] - knots[0])
        buckets = int(math.ceil(span / float(np.min(np.diff(knots)))))
        self.table = None
        if buckets <= BUCKET_LIMIT:
            self.first, self.per_unit, self.top = float(knots[0]), buckets / span, buckets - 1
            edges = knots[0] + np.arange(buckets) * (span / buckets)
            self.table = xp.asarray(np.clip(np.searchsorted(knots, edges, side="right") - 1,
                                            0, self.last))

    def __call__(self, values):
        xp = self.xp
        if self.table is None:
            return xp.clip(xp.searchsorted(self.knots, values, side="right") - 1, 0, self.last)
        bucket = ((values - self.first) * self.per_unit).astype(np.intp)
        i = self.table[xp.clip(bucket, 0, self.top)]
        return xp.minimum(i + (values >= self.upper[i]), self.last)


class Law:
    """A material law of the thermal problem (a constant, or a piecewise-linear
    table held constant outside its range) on the array module ``xp``:
    its value, its integral over temperature and the inverse of the integral.

    The integral of a piecewise-linear law is piecewise quadratic. In the
    interval that starts at ``(x, y)`` with slope ``s``, and with ``d`` the
    integral from ``x``, the law's value at the end point is
    ``k = sqrt(y^2 + 2 s d)`` and the temperature is ``x + 2 d / (y + k)``: a
    closed form with no cancellation that also covers ``s = 0``.
    """

    def __init__(self, law, xp=np):
        self.xp = xp
        self.constant = None
        if not isinstance(law, Table):
            self.constant = float(law)
            return
        # one interval of zero slope is added on each side (as wide as its
        # neighbour); with the interval number clipped to them the formulas
        # hold for every temperature
        x = np.concatenate(([2.0 * law.x[0] - law.x[1]], law.x, [2.0 * law.x[-1] - law.x[-2]]))
        y = np.concatenate(([law.y[0]], law.y, [law.y[-1]]))
        dx = np.diff(x)
        area = np.concatenate(([0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * dx)))
        self.x, self.y, self.area = xp.asarray(x), xp.asarray(y), xp.asarray(area)
        self.slope = xp.asarray(np.diff(y) / dx)
        self._by_temperature = _Intervals(x, xp)
        self._by_integral = _Intervals(area, xp)

    def value(self, t):
        """The law at temperature ``t``."""
        if self.constant is not None:
            return self.constant
        i = self._by_temperature(t)
        return self.y[i] + self.slope[i] * (t - self.x[i])

    def integral(self, t):
        """The integral of the law over temperature up to ``t`` (from 0 K for
        a constant, from one interval below the first point of a table)."""
        if self.constant is not None:
            return self.constant * t
        i = self._by_temperature(t)
        d = t - self.x[i]
        return self.area[i] + d * (self.y[i] + 0.5 * self.slope[i] * d)

    def inverse(self, theta):
        """``(t, value)``: the temperature at which the integral is ``theta``,
        and the law's value there."""
        if self.constant is not None:
            return theta / self.constant, self.constant
        xp = self.xp
        i = self._by_integral(theta)
        d = theta - self.area[i]
        y = self.y[i]
        k = xp.sqrt(y * y + 2.0 * self.slope[i] * d)
        return self.x[i] + 2.0 * d / (y + k), k


def _node(values, i):
    """Row ``i`` of a per-node array; a constant law gives one number."""
    return values if isinstance(values, float) else values[i]


class ChannelSolver:
    """Steady states and implicit-Euler steps of a
    :class:`~garnet.th.problem.ThermalProblem`. See the module docstring.

    ``omega``: where in a cell the coolant's properties and bulk temperature
    are taken, in (0, 1]. ``omega_t``: where the enthalpy whose change the
    cell stores is taken, in (0, 1]; it has no effect on a steady state.

    A state is a dict of arrays that no later call changes: ``enthalpy``,
    ``theta_fuel``, ``theta_clad`` (module docstring) and ``diagnostics``.
    :meth:`steady` and :meth:`step` return ``(state, fields)``; ``fields``
    maps the contract's output names to arrays ``(n_channels, n_cells)`` or
    ``(n_channels,)``.
    """

    def __init__(self, problem: ThermalProblem, *, omega: float = 0.5,
                 omega_t: float = 1.0, xp=np, block_cells: int = 32768):
        if not isinstance(problem, ThermalProblem):
            raise TypeError("problem must be a garnet.th.ThermalProblem")
        for name, value in (("omega", omega), ("omega_t", omega_t)):
            if not 0.0 < float(value) <= 1.0:
                raise ValueError(f"{name} must lie in (0, 1]")
        if problem.heat_transfer != "dittus-boelter" or problem.water != "if97":
            raise ValueError("the solver has the Dittus-Boelter film and IF97 water only, not "
                             f"{problem.heat_transfer!r} with {problem.water!r}")
        self.problem = problem
        self.xp = xp
        self.omega, self.omega_t = float(omega), float(omega_t)
        self.water = LiquidWater(problem.pressure, xp)
        p = float(problem.pressure)
        self.t_sat = float(saturation_temperature(p)) if p < P_CRITICAL else math.inf

        rod = problem.rod
        nf, nc = int(rod.fuel_rings), int(rod.clad_rings)
        self.nf, self.nc = nf, nc
        radius, r_in, r_out = float(rod.fuel_radius), rod.clad_inner_radius, rod.clad_outer_radius
        # pellet: nodes, faces midway, node volumes between the faces (per metre)
        r = radius * np.arange(nf + 1) / nf
        r_face = 0.5 * (r[1:] + r[:-1])
        edges = np.concatenate(([0.0], r_face, [radius]))
        self.fuel_radii = r
        self.gf = 2.0 * np.pi * r_face / np.diff(r)
        self.vf = np.pi * np.diff(edges ** 2)
        self.pnode = self.vf / (np.pi * radius ** 2)       # share of the rod's power
        pcum = np.cumsum(self.pnode)                       # share released inside face i
        # cladding: nodes, logarithmic conductances, node volumes between mid-radii
        rc = r_in + (r_out - r_in) * np.arange(nc + 1) / nc
        c_edges = np.concatenate(([r_in], 0.5 * (rc[1:] + rc[:-1]), [r_out]))
        self.clad_radii = rc
        self.gc = 2.0 * np.pi / np.log(rc[1:] / rc[:-1])
        self.vc = np.pi * np.diff(c_edges ** 2)
        self.ggap = 2.0 * np.pi * radius * float(rod.gap_conductance)
        self.p_rod = 2.0 * np.pi * r_out                   # heated perimeter of one rod
        # steady march: theta(node) - theta(outer node) for one W/m
        w_fuel = np.concatenate((np.cumsum((pcum[:-1] / self.gf)[::-1])[::-1], [0.0]))
        u_clad = np.concatenate((np.cumsum((1.0 / self.gc)[::-1])[::-1], [0.0]))

        self.fuel_k = Law(rod.fuel.conductivity, xp)
        self.fuel_c = Law(rod.fuel.volumetric_heat_capacity, xp)
        self.clad_k = Law(rod.clad.conductivity, xp)
        self.clad_c = Law(rod.clad.volumetric_heat_capacity, xp)
        self.doppler_weight = float(rod.doppler_weight)
        self.direct_fraction = float(rod.direct_fraction)

        node = (slice(None), None, None)
        self._gf, self._gc = xp.asarray(self.gf)[node], xp.asarray(self.gc)[node]
        self._vf, self._vc = xp.asarray(self.vf)[node], xp.asarray(self.vc)[node]
        self._pnode = xp.asarray(self.pnode)[node]
        # volume average of the pellet: the trapezoidal rule in r^2 between the nodes
        r2 = np.concatenate(([0.0], (r / radius) ** 2, [1.0]))
        self.wavg = 0.5 * (r2[2:] - r2[:-2])
        self._wavg = xp.asarray(self.wavg)
        self._w_fuel, self._u_clad = xp.asarray(w_fuel)[node], xp.asarray(u_clad)[node]
        dz = xp.asarray(problem.dz)[:, None]
        n_rods = xp.asarray(problem.n_rods)[None, :]
        area = xp.asarray(problem.flow_area)
        self._dh = xp.asarray(problem.hydraulic_diameter)
        self._dh_over_area = self._dh / area
        self._rod_scale = 1.0 / (dz * n_rods)              # 1 / (heated rods' length)
        self._rod_share = (1.0 - self.direct_fraction) * self._rod_scale
        self._volume = dz * area[None, :]                  # coolant volume of a cell
        self._dz_rods = dz * n_rods
        nz, nch = problem.n_cells, problem.n_channels
        nb = max(1, min(nz, int(block_cells) // nch))
        self._blocks = [(k, min(k + nb, nz)) for k in range(0, nz, nb)]

    # ---- inputs -----------------------------------------------------------------------
    def _label(self, c: int) -> str:
        names = self.problem.names
        return f"channel {c} ({names[c]!r})" if names else f"channel {c}"

    def _per_channel(self, values, default, name):
        xp = self.xp
        a = xp.asarray(default if values is None else values, dtype=float)
        if a.shape != (self.problem.n_channels,):
            raise ValueError(f"{name} has shape {a.shape}, expected "
                             f"{(self.problem.n_channels,)}")
        if not bool(xp.all(xp.isfinite(a) & (a > 0.0))):
            raise ValueError(f"{name} must be finite and positive")
        return a

    def _inputs(self, power, mass_flow, inlet_temperature):
        """``(power (n_cells, n_channels), mass flow, inlet enthalpy)``."""
        xp = self.xp
        power = xp.asarray(power, dtype=float)
        if power.shape != self.problem.shape:
            raise ValueError(f"power has shape {power.shape}, expected {self.problem.shape}")
        if not bool(xp.all(xp.isfinite(power))):
            raise ValueError("power is not finite")
        mdot = self._per_channel(mass_flow, self.problem.mass_flow, "mass_flow")
        t_in = self._per_channel(inlet_temperature, self.problem.inlet_temperature,
                                 "inlet_temperature")
        water = self.water
        bad = (t_in < water.t_min) | (t_in >= water.t_max)
        if bool(xp.any(bad)):
            c = int(xp.argmax(bad))
            raise ThermalSolveError(
                f"{self._label(c)}: inlet temperature {float(t_in[c]):.3f} K is outside the "
                f"liquid range {water.t_min:.2f} K to {water.t_max:.3f} K at "
                f"{water.pressure:.6g} Pa")
        return xp.ascontiguousarray(power.T), mdot, water.enthalpy(t_in)

    def _check_liquid(self, faces, first_cell: int) -> None:
        """Refuse face enthalpies outside the liquid range; ``faces[m]`` is the
        upper face of cell ``first_cell + m``."""
        xp, water = self.xp, self.water
        bad = ~water.inside(faces)
        if not bool(xp.any(bad)):
            return
        m, c = (int(v) for v in np.unravel_index(int(xp.argmax(bad)), bad.shape))
        h = float(faces[m, c])
        if h < water.h_min:
            what = (f"is below the liquid range ({water.h_min:.6g} J/kg at "
                    f"{water.t_min:.2f} K)")
        elif water.saturated:
            what = (f"reaches saturation ({water.h_max:.6g} J/kg at {water.t_max:.3f} K); "
                    f"the solver is single-phase")
        else:
            what = (f"reaches the end of IF97 region 1 ({water.h_max:.6g} J/kg at "
                    f"{water.t_max:.2f} K)")
        raise ThermalSolveError(
            f"{self._label(c)}, cell {first_cell + m}: the coolant enthalpy {h:.6g} J/kg at "
            f"the cell's upper face {what} at {water.pressure:.6g} Pa")

    # ---- cell quantities and outputs --------------------------------------------------
    def _coolant(self, h_lo, h_hi, mdot):
        """Cell quantities of the coolant from the face enthalpies of a block:
        bulk temperature, heat capacity, density, film coefficient, Reynolds
        number."""
        w = self.water.state_at_enthalpy(h_lo + self.omega * (h_hi - h_lo))
        re = mdot * self._dh_over_area / w.viscosity
        htc = 0.023 * re ** 0.8 * w.prandtl ** 0.4 * w.conductivity / self._dh
        return w.temperature, w.heat_capacity, w.density, htc, re

    def _new_fields(self):
        xp, (nch, nz) = self.xp, self.problem.shape
        fields = {name: xp.empty((nz, nch)) for name in CELL_FIELDS}
        return fields, dict(wall_above_saturation=0, wall_superheat=-math.inf,
                            reynolds_min=math.inf)

    def _fill(self, out, k0, k1, tb, rho, htc, re, tf, tci, tco):
        """Outputs of the cells of a block from the coolant quantities and
        the rod temperatures (``tf``: all fuel nodes)."""
        xp = self.xp
        fields, diag = out
        centre, surface = tf[0], tf[self.nf]
        fields["coolant_temperature"][k0:k1] = tb
        fields["coolant_density"][k0:k1] = rho
        fields["heat_transfer_coefficient"][k0:k1] = htc
        fields["clad_temperature_outer"][k0:k1] = tco
        fields["clad_temperature_inner"][k0:k1] = tci
        fields["fuel_temperature_surface"][k0:k1] = surface
        fields["fuel_temperature_centre"][k0:k1] = centre
        fields["fuel_temperature_average"][k0:k1] = xp.tensordot(self._wavg, tf, axes=1)
        fields["fuel_temperature"][k0:k1] = centre + self.doppler_weight * (surface - centre)
        superheat = tco - self.t_sat
        diag["wall_above_saturation"] += int(xp.count_nonzero(superheat > 0.0))
        diag["wall_superheat"] = max(diag["wall_superheat"], float(xp.max(superheat)))
        diag["reynolds_min"] = min(diag["reynolds_min"], float(xp.min(re)))

    def _finish(self, hf, thf, thc, out, rise):
        xp = self.xp
        fields, diag = out
        fields = {name: xp.ascontiguousarray(a.T) for name, a in fields.items()}
        fields["outlet_enthalpy_rise"] = rise
        fields["outlet_temperature"] = self.water.temperature(hf[-1])
        state = dict(enthalpy=hf, theta_fuel=thf, theta_clad=thc, diagnostics=diag)
        return state, fields

    # ---- steady state -----------------------------------------------------------------
    def steady(self, power, mass_flow=None, inlet_temperature=None):
        """The steady state of ``power`` (W in each cell, ``(n_channels,
        n_cells)``) with the given mass flows (kg/s) and inlet temperatures
        (K) of the channels (default: the problem's). Returns ``(state,
        fields)``."""
        xp = self.xp
        power, mdot, h_in = self._inputs(power, mass_flow, inlet_temperature)
        nz, nch = power.shape
        rise = xp.cumsum(power / mdot, axis=0)
        hf = xp.empty((nz + 1, nch))
        hf[0] = h_in
        hf[1:] = h_in + rise
        self._check_liquid(hf[1:], 0)
        thf = xp.empty((self.nf + 1, nz, nch))
        thc = xp.empty((self.nc + 1, nz, nch))
        out = self._new_fields()
        for k0, k1 in self._blocks:
            tb, _, rho, htc, re = self._coolant(hf[k0:k1], hf[k0 + 1:k1 + 1], mdot)
            q = power[k0:k1] * self._rod_share[k0:k1]      # W/m in the pellet of one rod
            tco = tb + q / (htc * self.p_rod)
            thc[:, k0:k1] = self.clad_k.integral(tco) + q * self._u_clad
            tci = self.clad_k.inverse(thc[0, k0:k1])[0]
            tfs = tci + q / self.ggap
            thf[:, k0:k1] = self.fuel_k.integral(tfs) + q * self._w_fuel
            tf = self.fuel_k.inverse(thf[:, k0:k1])[0]
            tf[self.nf] = tfs
            self._fill(out, k0, k1, tb, rho, htc, re, tf, tci, tco)
        return self._finish(hf, thf, thc, out, rise[-1].copy())

    # ---- transient step ---------------------------------------------------------------
    def step(self, state, power, dt, mass_flow=None, inlet_temperature=None):
        """One implicit-Euler step of size ``dt`` (s) from ``state`` with the
        power, mass flows and inlet temperatures of the end of the step.
        Returns ``(state, fields)``; ``state`` is not changed."""
        xp = self.xp
        dt = float(dt)
        if not dt > 0.0:
            raise ValueError("dt must be positive")
        power, mdot, h_in = self._inputs(power, mass_flow, inlet_temperature)
        nz, nch = power.shape
        nf, nc = self.nf, self.nc
        n = nf + nc + 3                                   # fuel, cladding, upper face
        w, wt = self.omega, self.omega_t
        hf0, thf0, thc0 = state["enthalpy"], state["theta_fuel"], state["theta_clad"]
        if hf0.shape != (nz + 1, nch) or thf0.shape != (nf + 1, nz, nch) \
                or thc0.shape != (nc + 1, nz, nch):
            raise ValueError("the state does not belong to this problem")
        hf = xp.empty_like(hf0)
        thf, thc = xp.empty_like(thf0), xp.empty_like(thc0)
        hf[0] = h_in
        din = h_in - hf0[0]                               # increment of the lower face
        out = self._new_fields()
        for k0, k1 in self._blocks:
            nb = k1 - k0
            # ---- the old state: lagged coefficients and fluxes
            h_lo, h_hi = hf0[k0:k1], hf0[k0 + 1:k1 + 1]
            tb, cp, rho, htc, _ = self._coolant(h_lo, h_hi, mdot)
            if wt != w:
                rho = self.water.density_at_enthalpy(h_lo + wt * (h_hi - h_lo))
            th_f, th_c = thf0[:, k0:k1], thc0[:, k0:k1]
            tf, kf = self.fuel_k.inverse(th_f)
            tc, kc = self.clad_k.inverse(th_c)
            gfilm = htc * self.p_rod
            scale = self._rod_scale[k0:k1]
            storage = rho * self._volume[k0:k1] / dt       # M = rho A dz / dt
            flux_f = self._gf * (th_f[:-1] - th_f[1:])     # through the fuel faces, W/m
            flux_gap = self.ggap * (tf[nf] - tc[0])
            flux_c = self._gc * (th_c[:-1] - th_c[1:])
            flux_film = gfilm * (tc[nc] - tb)
            # ---- columns: capacity + a + b on the diagonal, -a above, -b below
            cap = list((self._vf / dt) * self.fuel_c.value(tf) / kf)
            cap += list((self._vc / dt) * self.clad_c.value(tc) / kc)
            cap.append((storage * wt + mdot) * scale)
            a, b = [0.0] * n, [0.0] * n
            for i in range(nf):
                b[i] = a[i + 1] = float(self.gf[i])
            b[nf] = self.ggap / _node(kf, nf)
            a[nf + 1] = self.ggap / _node(kc, 0)
            for j in range(nc):
                b[nf + 1 + j] = a[nf + 2 + j] = float(self.gc[j])
            b[n - 2] = gfilm / _node(kc, nc)
            a[n - 1] = gfilm * (w / cp)
            # ---- right-hand sides: r0, and r1 for one unit of the lower face's increment
            q = power[k0:k1] * self._rod_share[k0:k1]
            r0 = xp.empty((n, nb, nch))
            r0[0] = q * self._pnode[0] - flux_f[0]
            r0[1:nf] = flux_f[:-1] - flux_f[1:] + q * self._pnode[1:nf]
            r0[nf] = flux_f[nf - 1] - flux_gap + q * self._pnode[nf]
            r0[nf + 1] = flux_gap - flux_c[0]
            r0[nf + 2:n - 2] = flux_c[:-1] - flux_c[1:]
            r0[n - 2] = flux_c[nc - 1] - flux_film
            r0[n - 1] = flux_film + (self.direct_fraction * power[k0:k1]
                                     - mdot * (h_hi - h_lo)) * scale
            r1_clad = gfilm * ((1.0 - w) / cp)
            r1_face = (mdot - storage * (1.0 - wt)) * scale - r1_clad
            # ---- elimination in s = pivot - b (sums of positive terms only)
            pivot = xp.empty((n, nb, nch))
            s = cap[0]
            pivot[0] = s + b[0]
            for j in range(1, n):
                ratio = 1.0 / pivot[j - 1]
                s = cap[j] + a[j] * (s * ratio)
                pivot[j] = s + b[j]
                r0[j] += (b[j - 1] * ratio) * r0[j - 1]
            r1_face = r1_face + (b[n - 2] * ratio) * r1_clad
            x1 = xp.empty((n, nb, nch))
            r0[n - 1] /= pivot[n - 1]
            x1[n - 1] = r1_face / pivot[n - 1]
            r0[n - 2] = (r0[n - 2] + a[n - 1] * r0[n - 1]) / pivot[n - 2]
            x1[n - 2] = (r1_clad + a[n - 1] * x1[n - 1]) / pivot[n - 2]
            for j in range(n - 3, -1, -1):
                r0[j] = (r0[j] + a[j + 1] * r0[j + 1]) / pivot[j]
                x1[j] = a[j + 1] * x1[j + 1] / pivot[j]
            # ---- the increments pass up the channel
            dins = xp.empty((nb, nch))
            for m in range(nb):
                dins[m] = din
                din = r0[n - 1, m] + x1[n - 1, m] * din
            x1 *= dins
            r0 += x1                                       # the increments of the block
            thf[:, k0:k1] = th_f + r0[:nf + 1]
            thc[:, k0:k1] = th_c + r0[nf + 1:n - 1]
            hf[k0 + 1:k1 + 1] = h_hi + r0[n - 1]
            # ---- the new state: range and outputs
            self._check_liquid(hf[k0 + 1:k1 + 1], k0)
            tb, _, rho, htc, re = self._coolant(hf[k0:k1], hf[k0 + 1:k1 + 1], mdot)
            self._fill(out, k0, k1, tb, rho, htc, re,
                       self.fuel_k.inverse(thf[:, k0:k1])[0],
                       self.clad_k.inverse(thc[0, k0:k1])[0],
                       self.clad_k.inverse(thc[nc, k0:k1])[0])
        return self._finish(hf, thf, thc, out, hf[-1] - hf[0])

    # ---- views of a state -------------------------------------------------------------
    def node_temperatures(self, state):
        """``(fuel, cladding)`` node temperatures of a state, K, as arrays
        ``(n_channels, n_cells, nodes)`` from the axis (inner surface) to the
        pellet surface (outer surface)."""
        xp = self.xp
        tf = self.fuel_k.inverse(state["theta_fuel"])[0]
        tc = self.clad_k.inverse(state["theta_clad"])[0]
        return (xp.ascontiguousarray(tf.transpose(2, 1, 0)),
                xp.ascontiguousarray(tc.transpose(2, 1, 0)))

    def stored_energy(self, state):
        """J in each channel, above an arbitrary reference: the heat content
        of the rods (the integrals of the volumetric heat capacities over the
        node volumes) and of the coolant (``U(h_s)`` of
        :meth:`garnet.th.water.LiquidWater.stored_energy` over the cell
        volumes). A transient changes it by the energy generated minus the
        energy carried away, to first order in the time step."""
        xp = self.xp
        hf = state["enthalpy"]
        total = xp.zeros(hf.shape[1])
        for k0, k1 in self._blocks:
            tf = self.fuel_k.inverse(state["theta_fuel"][:, k0:k1])[0]
            tc = self.clad_k.inverse(state["theta_clad"][:, k0:k1])[0]
            rod = xp.sum(self._vf * self.fuel_c.integral(tf), axis=0) \
                + xp.sum(self._vc * self.clad_c.integral(tc), axis=0)
            h_lo, h_hi = hf[k0:k1], hf[k0 + 1:k1 + 1]
            coolant = self.water.stored_energy(h_lo + self.omega_t * (h_hi - h_lo))
            total += xp.sum(self._dz_rods[k0:k1] * rod + self._volume[k0:k1] * coolant,
                            axis=0)
        return total
