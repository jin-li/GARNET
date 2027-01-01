"""GeN-Foam behind the thermal-hydraulic participant contract (experimental).

docs/th_coupling.md. GeN-Foam (https://gitlab.com/foam-for-nuclear/GeN-Foam,
tag ``GeN-Foam-final`` on OpenFOAM v2506) is used for its coarse-mesh
porous-medium thermal-hydraulics (region solver ``onePhase``) with the
sub-scale fuel-pin model ``nuclearFuelPin``. The adapter writes a GeN-Foam
case from a :class:`~garnet.th.problem.ThermalProblem`, runs the executable
through a runner (:mod:`garnet.th.runner`), and reads the result files; all
of it in plain Python (no OpenFOAM tools, no blockMesh). What the model
cannot do, with measured sizes, is in ``GeNFoamParticipant.limitations`` and
in vv/verification/th-coupling/genfoam.md.

How the thermal problem becomes a GeN-Foam case
-----------------------------------------------
Mesh. One region, ``fluidRegion``. Every channel is its own column of
hexahedra with no point or face in common with any other column, written
directly as a polyMesh: cross-section ``flow_area + n_rods pi r_co^2`` (a
square), the problem's axial cells each cut into ``axial_refinement`` equal
parts, the outlet at z = 0. One cellZone for each channel (``ch0``, ``ch1``,
...), and before them ``guard``, a column of one cell without power that is
not part of the problem (see ``guard_cell``).

Porous medium (``constant/fluidRegion/phaseProperties``), for each channel:
``volumeFraction = n_rods pi r_co^2 / cross-section``, so that the fluid
fraction times the cross-section is ``flow_area``; ``Dh`` the problem's
hydraulic diameter; the heat-transfer area per unit volume is set by
``nuclearFuelPin`` itself to ``2 volumeFraction / r_co``, which times the
cross-section is the heated perimeter ``n_rods 2 pi r_co``. A fractional
rod count needs nothing more: the rod count enters only through these
ratios. Wall heat transfer ``NusseltReynoldsPrandtlPower`` with ``Nu = 0.023
Re^0.8 Pr^0.4``; wall friction ``ReynoldsPower`` with the Darcy factor
``0.184 Re^-0.2`` (the thermal problem has no momentum equation; GeN-Foam
does).

Rod. ``nuclearFuelPin`` with the problem's radii and gap conductance (which
GeN-Foam also refers to the pellet surface), ``fuel_nodes`` equally spaced
pellet nodes from the centre to the surface and two cladding nodes (its
inner and outer surface). Solid properties are constants: a
temperature-dependent law is replaced by its value at
``solid_reference_temperature``, and a problem with such a law is refused
without that argument.

Water (``thermophysicalProperties``). ``heRhoThermo`` with ``icoTabulated``
density, ``hTabulated`` heat capacity and ``tabulated`` transport, energy
variable ``sensibleInternalEnergy`` (which for this equation of state is the
integral of c_p, the enthalpy at the problem's pressure). The tables are
those of :mod:`garnet.th.water` (IAPWS-IF97 region 1 with the IAPWS 2008
viscosity and the IAPWS 2011 conductivity) at the problem's pressure, taken
every ``water_table_step`` kelvin and interpolated linearly by GeN-Foam. No
other package is needed.

Boundary conditions. Inlet (one face for each channel): temperature and
velocity ``mass_flow / (rho(T_in) flow_area)`` fixed; outlet: pressure
fixed; sides: slip, adiabatic. The water properties are tables in
temperature at the problem's pressure and do not read GeN-Foam's pressure
field, so that field is given the level 1e5 Pa at the outlet in place of the
problem's pressure: the rounding errors of its gradient are then about 150
times smaller (measured: the noise of a steady solution falls from 3e-11 K
to 1e-12 K), and nothing else changes (the pressure drop is the same to its
last printed digit).

Power. ``power[c, k]`` (W) is spread evenly over the sub-cells of cell
``k``. With ``f`` the problem's ``direct_fraction``:

* ``powerDensityNeutronics = (1 - f) power / (n_rods pi r_f^2 dz)``, in W per
  m^3 of pellet: the source of the pin model, uniform over the pellet;
* ``powerDensityNeutronicsToLiquid = f power / (flow_area dz)``, in W per
  m^3 of coolant: the source in GeN-Foam's energy equation (which multiplies
  it by the fluid fraction).

Outputs
-------
``j`` runs over the GeN-Foam cells (sub-cells) of a cell of the problem; a
mean is the arithmetic mean over them. Every sub-cell field is also kept as
read, in ``participant.last["fields"]``.

``fuel_temperature``            ``(1 - a) Tfi + a Tfo``, ``a`` the problem's
                                ``doppler_weight`` (means of the two fields)
``fuel_temperature_centre``     mean of ``Tfi.nuclearFuelPin`` (node at r = 0)
``fuel_temperature_surface``    mean of ``Tfo.nuclearFuelPin`` (node at r_f)
``fuel_temperature_average``    mean of the pellet's average formed here from
                                the node temperatures ``Trad.nuclearFuelPin``
                                with the trapezoidal rule in r^2 (exact for a
                                parabola). Not GeN-Foam's own average of the
                                pellet
``clad_temperature_inner``      mean of ``Tci.nuclearFuelPin``
``clad_temperature_outer``      mean of ``Tco.nuclearFuelPin``
``heat_transfer_coefficient``   harmonic mean of ``htc`` (the coefficient that
                                gives the mean film difference of sub-cells
                                with the same heat flux)
``coolant_temperature``         from ``T``. GeN-Foam's convection is first-order
                                upwind, so the value of a GeN-Foam cell is the
                                temperature of the water leaving it. With
                                ``coolant="mean"`` (default) each sub-cell gets
                                the mean of the enthalpies entering and leaving
                                it (entering the first one: the enthalpy of the
                                inlet temperature), and the output is the
                                temperature at the mean of these over the
                                sub-cells: the contract's bulk temperature at
                                the cell's mean enthalpy. With ``coolant="cell"``
                                it is the temperature at the mean of GeN-Foam's
                                own cell enthalpies: what its rod exchanges heat
                                with
``coolant_density``             the tabulated density at ``coolant_temperature``
``outlet_temperature``          ``T`` in the last GeN-Foam cell of the channel
``outlet_enthalpy_rise``        enthalpy (the integral of the tabulated c_p, as
                                GeN-Foam integrates it) at ``outlet_temperature``
                                minus that at the inlet temperature

Steady and transient mode, state
--------------------------------
Steady: implicit pseudo-time steps of ``steady_time_step`` (1e4 s, far longer
than any time constant of a rod or a channel), ``steady_steps`` in a GeN-Foam
run with ``steady_outer`` outer iterations each, from the participant's last
state (or from the inlet temperature everywhere). The solve has ended when no
coolant, cladding or fuel temperature changes by more than
``steady_tolerance`` (1e-9 K) over the last step of a run; otherwise another
run continues from the end of that one, up to ``steady_max_runs``. Why this
criterion: one outer iteration solves the rod against the coolant
temperature of the iteration before, which contracts the error by 0.55 to
0.65 (measured), so a pseudo-time step of 10 iterations contracts it by about
3e-3 and the change over a step bounds the remaining error from above; the
changes stop falling at 1e-12 K (rounding), three orders below the tolerance.

Transient: one GeN-Foam run for each ``advance(dt)``, started from the
participant's state, with ``ceil(dt / max_time_step)`` equal implicit Euler
steps of ``transient_outer`` outer iterations and the inputs held constant.

The state is a folder with the fields GeN-Foam continues from (``T``, ``U``,
``p``, ``p_rgh``, the fluxes, and the pin model's radial temperatures and
surface values), written once and never changed; the participant holds a
:class:`GeNFoamState` handle to it. ``state_to_bytes`` packs the files of
the folder, ``state_from_bytes`` unpacks them into a new folder. A folder is
removed when no handle refers to it any more. Two things make a continued
run the same as an uninterrupted one (to 1e-12 K, measured): the flux
GeN-Foam continues from, which it does not write itself, is written by a
function object and converted here; and the guard cell takes the place of
the cell whose first time step GeN-Foam's pin model gets wrong in every run.

Earlier work this adapter reuses (same GeN-Foam build): the one-channel
pin-cell case generator of the comparison of the Rattle thermal engine with
GeN-Foam, which was made outside GARNET and is not part of this repository:
its dictionaries, schemes and solver settings are kept, and its case is
reproduced through the adapter in tests/benchmarks/test_th_genfoam.py.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import shutil
import tempfile
import time
import weakref
import zlib

import numpy as np

from ...rollback import checkpoint_from_bytes, checkpoint_to_bytes
from ..participant import ThermalParticipant, ThermalSolveError
from ..problem import ThermalProblem, evaluate, is_constant
from ..runner import RunnerError
from ..water import LiquidWater

__all__ = ["GeNFoamParticipant", "GeNFoamState", "WaterTable"]


# =====================================================================================
# Water as GeN-Foam reads it: tables against temperature at one pressure
# =====================================================================================
class WaterTable:
    """Liquid water at one pressure as GeN-Foam reads it: density, heat
    capacity, viscosity and conductivity tabulated against temperature and
    interpolated linearly; the enthalpy is the integral of the piecewise
    linear heat capacity (OpenFOAM's ``integratedNonUniformTable``). The
    values are those of :class:`garnet.th.water.LiquidWater`.

    Knots ``t_low + i step``. The liquid range ends at ``t_high``
    (saturation, or 623.15 K where IF97 region 1 ends); the knots go on for
    ``guard`` kelvin beyond it with the metastable liquid of region 1, and
    one far knot at each end (1 K and 5000 K) holds the end values, so that
    no intermediate iterate of the solver reads outside the table (OpenFOAM
    does not check). A solution is valid only inside ``[t_low, t_high]``."""

    def __init__(self, pressure: float, t_low: float, step: float = 0.25, guard: float = 5.0):
        liquid = LiquidWater(pressure)
        self.pressure = float(pressure)
        self.step = float(step)
        if not self.step > 0.0:
            raise ValueError("water table step must be positive")
        self.t_high = float(liquid.t_max)
        #: True where the liquid range ends at saturation (not at 623.15 K)
        self.saturated = bool(liquid.saturated)
        self.t_low = float(t_low)
        if not liquid.t_min <= self.t_low < self.t_high - 2.0 * self.step:
            raise ValueError(f"water table: lower end {self.t_low} K outside the liquid range "
                             f"{liquid.t_min} K .. {self.t_high:.2f} K at {self.pressure:g} Pa")
        n = int(math.ceil((self.t_high + guard - self.t_low) / self.step))
        knots = self.t_low + self.step * np.arange(n + 1)
        w = liquid.state(knots)
        far = lambda v: np.concatenate([[v[0]], v, [v[-1]]])      # noqa: E731
        self.t = np.concatenate([[1.0], knots, [5000.0]])
        self.rho, self.cp = far(w.density), far(w.heat_capacity)
        self.mu, self.k = far(w.viscosity), far(w.conductivity)
        dt = np.diff(self.t)
        self._h = np.concatenate([[0.0], np.cumsum(0.5 * (self.cp[1:] + self.cp[:-1]) * dt)])
        self._slope = np.diff(self.cp) / dt
        self.n_knots = int(knots.size)
        self._liquid = liquid

    # ---- the functions GeN-Foam evaluates -----------------------------------------------
    def density(self, t):
        return np.interp(t, self.t, self.rho)

    def enthalpy(self, t):
        """Integral of the tabulated heat capacity from the first knot (J/kg)."""
        t = np.asarray(t, dtype=float)
        i = np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, self.t.size - 2)
        x = t - self.t[i]
        return self._h[i] + (self.cp[i] + 0.5 * self._slope[i] * x) * x

    def temperature(self, h):
        """Inverse of :meth:`enthalpy`."""
        h = np.asarray(h, dtype=float)
        i = np.clip(np.searchsorted(self._h, h, side="right") - 1, 0, self.t.size - 2)
        d, c, s = h - self._h[i], self.cp[i], self._slope[i]
        return self.t[i] + 2.0 * d / (c + np.sqrt(c * c + 2.0 * s * d))

    def valid(self, t) -> bool:
        """True if every temperature lies in the liquid range of the table
        (to 1e-6 K: a temperature that is an end of the range but for
        rounding is inside)."""
        t = np.asarray(t, dtype=float)
        return bool(np.all(t >= self.t_low - 1e-6) and np.all(t <= self.t_high + 1e-6))

    def interpolation_error(self, t_min: float | None = None, t_max: float | None = None) -> dict:
        """The table against :mod:`garnet.th.water` at the mid-points of the
        knots in ``[t_min, t_max]`` (default: the liquid range): the largest
        relative difference of ``rho``, ``cp``, ``mu`` and ``k``; ``h``
        (J/kg), the largest error of an enthalpy difference between two
        temperatures of the range; and the two in kelvins, ``h_kelvin`` (that
        error over the smallest heat capacity) and ``rho_kelvin`` (the largest
        density error over the local slope of the density)."""
        lo = self.t_low if t_min is None else max(float(t_min), self.t_low)
        hi = self.t_high if t_max is None else min(float(t_max), self.t_high)
        inside = (self.t >= lo - 1e-9) & (self.t <= hi + 1e-9)
        knots = self.t[inside]
        mid = 0.5 * (knots[1:] + knots[:-1])
        ref = self._liquid.state(mid)
        out = {}
        for name, table, exact in (("rho", self.rho, ref.density), ("cp", self.cp, ref.heat_capacity),
                                   ("mu", self.mu, ref.viscosity), ("k", self.k, ref.conductivity)):
            out[name] = float(np.max(np.abs(np.interp(mid, self.t, table) / exact - 1.0)))
        both = np.concatenate([knots, mid])
        dh = self.enthalpy(both) - self._liquid.enthalpy(both)
        out["h"] = float(np.max(dh) - np.min(dh))
        out["h_kelvin"] = out["h"] / float(np.min(self.cp[inside]))
        slope = np.abs(np.diff(self.rho[inside]) / np.diff(knots))
        out["rho_kelvin"] = float(np.max(np.abs(np.interp(mid, self.t, self.rho) - ref.density)
                                         / slope))
        return out

    def openfoam(self, name: str) -> str:
        """The table ``name`` (rho, cp, mu, k) as OpenFOAM ``(T value)`` pairs."""
        values = getattr(self, name)
        return "\n".join("            (%s %s)" % (_num(a), _num(b)) for a, b in zip(self.t, values))


# =====================================================================================
# OpenFOAM files, plain Python
# =====================================================================================
REGION = "fluidRegion"
_PIN = "nuclearFuelPin"
#: The files of a time folder that make a state: what GeN-Foam reads when it
#: continues (the fields it solves for, the fluxes it carries from one outer
#: iteration to the next, the radial temperatures of the pin model and its
#: surface values), and ``phi``, the solver's flux written by the function
#: object of the controlDict. Everything else in a time folder is derived.
_STATE_FILES = ("T", "U", "p", "p_rgh", "phi", "alphaPhi", "alphaRhoPhi", "alphaRhoMagU", "dgdt",
                "Trad." + _PIN, "Tfi." + _PIN, "Tfo." + _PIN, "Tci." + _PIN, "Tco." + _PIN)
_HEADER = """/*--------------------------------*- C++ -*----------------------------------*\\
  Written by garnet.th.adapters.genfoam
\\*---------------------------------------------------------------------------*/
FoamFile
{
    version     2.0;
    format      ascii;
    class       %s;
    location    "%s";
    object      %s;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

"""
_PATCHES = ("inlet", "outlet", "walls")


def _num(x) -> str:
    """A float with the digits that read back as the same float."""
    return repr(float(x))


def _write(path: str, cls: str, body: str, location: str = "") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(_HEADER % (cls, location, os.path.basename(path)))
        f.write(body)
        f.write("\n// ************************************************************************* //\n")


def _scalars(values) -> str:
    v = np.asarray(values, dtype=float).ravel()
    return "nonuniform List<scalar> %d\n(\n%s\n)" % (v.size, "\n".join(map(_num, v)))


def _vectors_z(values) -> str:
    v = np.asarray(values, dtype=float).ravel()
    return "nonuniform List<vector> %d\n(\n%s\n)" % (
        v.size, "\n".join("(0 0 %s)" % _num(x) for x in v))


def _field(dimensions: str, internal: str, patches: dict, flux: bool = False) -> str:
    body = "dimensions      %s;\n\n%sinternalField   %s;\n\nboundaryField\n{\n" % (
        dimensions, "oriented        oriented;\n\n" if flux else "", internal)
    for patch in _PATCHES:
        body += "    %s\n    {\n%s    }\n" % (
            patch, "".join("        %s\n" % line for line in patches[patch]))
    return body + "}\n"


class _FoamFormatError(ValueError):
    pass


_INTERNAL = re.compile(r"\ninternalField\s+(?:uniform\s+([^;]+);|"
                       r"nonuniform\s+List<(\w+)>\s*(\d+)\s*([({]))")
_VECTOR = re.compile(r"\(([^()]*)\)")
_REPEATED = re.compile(r"(\d+)\s*\{([^{}]*)\}")


def _uniform(text: str, n: int, path: str) -> np.ndarray:
    """``n`` copies of one value written as ``v`` or ``(x y z)``."""
    try:
        value = np.array(text.replace("(", " ").replace(")", " ").split(), dtype=float)
    except ValueError as err:
        raise _FoamFormatError(f"{path}: cannot read the value {text.strip()!r}") from err
    if value.size == 1:
        return np.full(n, value[0])
    if value.size == 3:
        return np.tile(value, (n, 1))
    raise _FoamFormatError(f"{path}: a value of {value.size} components")


def _list_body(text: str, start: int, path: str) -> tuple:
    """The list that opens at ``text[start - 1]`` (``(`` or ``{``) and the
    index after its closing bracket."""
    if text[start - 1] == "{":
        end = text.find("}", start)
    else:
        depth, end = 1, start
        while depth and end < len(text):
            c = text[end]
            depth += (c == "(") - (c == ")")
            end += 1
        end = end - 1 if depth == 0 else -1
    if end < 0:
        raise _FoamFormatError(f"{path}: a list that does not end")
    return text[start:end], end + 1


def _read_list(text: str, kind: str, count: int, bracket_end: int, n: int, path: str):
    """A list ``count(...)`` or ``count{v}`` of scalars or vectors."""
    if count != n:
        raise _FoamFormatError(f"{path}: {count} values, expected {n}")
    body, _ = _list_body(text, bracket_end, path)
    if text[bracket_end - 1] == "{":
        return _uniform(body, n, path)
    try:
        if kind == "scalar":
            data = np.array(body.split(), dtype=float)
        else:
            data = np.array([found.group(1).split() for found in _VECTOR.finditer(body)],
                            dtype=float)
    except ValueError as err:
        raise _FoamFormatError(f"{path}: a list that is not numbers ({err})") from err
    if data.shape[0] != n or (kind != "scalar" and data.ndim != 2):
        raise _FoamFormatError(f"{path}: a list of {data.shape[0]} values, expected {n}")
    return data


def _read_internal(path: str, n: int) -> np.ndarray:
    """The internal field of a volScalarField (n,) or volVectorField (n, 3).
    OpenFOAM writes ``uniform v``; or ``nonuniform List<T> N`` followed by a
    list on one line (10 values or fewer), one value on each line, or, for
    equal values, ``N{v}``."""
    with open(path) as f:
        text = f.read()
    m = _INTERNAL.search(text)
    if m is None:
        raise _FoamFormatError(f"{path}: no internalField")
    if m.group(1) is not None:
        return _uniform(m.group(1), n, path)
    return _read_list(text, m.group(2), int(m.group(3)), m.end(), n, path)


def _patch_block(text: str, patch: str, path: str):
    m = re.search(r"\n    %s\n    \{\n(.*?)\n    \}\n" % re.escape(patch), text, re.S)
    if m is None:
        raise _FoamFormatError(f"{path}: no patch {patch!r}")
    return m


def _read_patch(path: str, patch: str, n: int) -> np.ndarray:
    """``value`` of a scalar patch field with ``n`` faces."""
    with open(path) as f:
        text = f.read()
    block = _patch_block(text, patch, path).group(1)
    m = re.search(r"\bvalue\s+uniform\s+([^;]+);", block)
    if m is not None:
        value = _uniform(m.group(1), n, path)
        if value.ndim != 1:
            raise _FoamFormatError(f"{path}: patch {patch!r} is not a scalar field")
        return value
    m = re.search(r"\bvalue\s+nonuniform\s+List<scalar>\s*(\d+)\s*([({])", block)
    if m is None:
        raise _FoamFormatError(f"{path}: patch {patch!r} has no value")
    return _read_list(block, "scalar", int(m.group(1)), m.end(), n, f"{path}, patch {patch!r}")


def _replace_patch(text: str, patch: str, lines, path: str) -> str:
    """``text`` with the entries of ``patch`` replaced (the rest verbatim)."""
    m = _patch_block(text, patch, path)
    new = "\n".join("        %s" % line for line in lines)
    return text[:m.start(1)] + new + text[m.end(1):]


def _read_field_field(path: str, n: int) -> np.ndarray:
    """A scalarFieldField with ``n`` equally long lists, as an (n, m) array."""
    with open(path) as f:
        text = f.read()
    text = text[text.index("}", text.index("FoamFile")) + 1:]
    text = re.sub(r"//[^\n]*", " ", text)
    # a list of equal values is written as N{value}
    text = _REPEATED.sub(lambda q: "%s ( %s )" % (q.group(1), (q.group(2) + " ") * int(q.group(1))),
                         text)
    v = np.array(text.replace("(", " ").replace(")", " ").split(), dtype=float)
    if v.size < 2 or int(v[0]) != n:
        raise _FoamFormatError(f"{path}: not a list of {n} lists")
    m = int(v[1])
    if v.size != 1 + n * (m + 1):
        raise _FoamFormatError(f"{path}: lists of unequal length")
    return v[1:].reshape(n, m + 1)[:, 1:]


def _write_mesh(folder: str, columns) -> None:
    """A polyMesh of disconnected columns of hexahedra. ``columns`` is a list
    of ``(side, z_levels, zone)``: a square cross-section ``side**2``, the cell
    faces ``z_levels`` (ascending) and the name of the column's cellZone.
    Cells are numbered column by column, upward. Patches: ``inlet`` and
    ``outlet`` with one face per column in column order, ``walls``."""
    points, internal, inlet, outlet, walls = [], [], [], [], []
    owner_internal, neighbour, owner_inlet, owner_outlet, owner_walls, zones = [], [], [], [], [], []
    x0, cell0 = 0.0, 0
    for side, z_levels, zone in columns:
        nz, base = len(z_levels) - 1, len(points)
        for z in z_levels:
            points += [(x0, 0.0, z), (x0 + side, 0.0, z), (x0 + side, side, z), (x0, side, z)]
        level = lambda j: [base + 4 * j + q for q in range(4)]          # noqa: E731
        for j in range(1, nz):
            internal.append(level(j))
            owner_internal.append(cell0 + j - 1)
            neighbour.append(cell0 + j)
        a = level(0)
        inlet.append([a[0], a[3], a[2], a[1]])
        owner_inlet.append(cell0)
        outlet.append(level(nz))
        owner_outlet.append(cell0 + nz - 1)
        for j in range(nz):
            a, b = level(j), level(j + 1)
            for q in range(4):
                r = (q + 1) % 4
                walls.append([a[q], a[r], b[r], b[q]])
                owner_walls.append(cell0 + j)
        zones.append((zone, cell0, nz))
        x0 += 2.0 * side                              # a gap as wide as the column
        cell0 += nz
    owner = owner_internal + owner_inlet + owner_outlet + owner_walls
    nc = len(columns)
    faces = internal + inlet + outlet + walls
    loc = "constant/%s/polyMesh" % REGION
    _write(os.path.join(folder, "points"), "vectorField", "%d\n(\n%s\n)\n" % (
        len(points), "\n".join("(%s %s %s)" % tuple(map(_num, p)) for p in points)), loc)
    _write(os.path.join(folder, "faces"), "faceList", "%d\n(\n%s\n)\n" % (
        len(faces), "\n".join("4(%d %d %d %d)" % tuple(f) for f in faces)), loc)
    note = 'note        "nPoints:%d  nCells:%d  nFaces:%d  nInternalFaces:%d";\n' % (
        len(points), cell0, len(faces), len(internal))
    for name, labels in (("owner", owner), ("neighbour", neighbour)):
        path = os.path.join(folder, name)
        _write(path, "labelList", "%d\n(\n%s\n)\n" % (len(labels), "\n".join(map(str, labels))), loc)
        with open(path) as f:
            text = f.read()
        with open(path, "w") as f:
            f.write(text.replace("    class       labelList;\n",
                                 "    class       labelList;\n    " + note, 1))
    n_int = len(internal)
    _write(os.path.join(folder, "boundary"), "polyBoundaryMesh", """3
(
    inlet
    {
        type            patch;
        nFaces          %d;
        startFace       %d;
    }
    outlet
    {
        type            patch;
        nFaces          %d;
        startFace       %d;
    }
    walls
    {
        type            wall;
        inGroups        1(wall);
        nFaces          %d;
        startFace       %d;
    }
)
""" % (nc, n_int, nc, n_int + nc, len(walls), n_int + 2 * nc), loc)
    _write(os.path.join(folder, "cellZones"), "regIOobject", "%d\n(\n%s\n)\n" % (nc, "\n".join(
        "%s\n{\n    type            cellZone;\n    cellLabels      List<label> %d\n(\n%s\n)\n;\n}"
        % (zone, nz, "\n".join(str(first + j) for j in range(nz)))
        for zone, first, nz in zones)), loc)


_FV_SCHEMES = """ddtSchemes      { default Euler; }
gradSchemes     { default Gauss linear; }
divSchemes
{
    default                                 none;
    "div(alphaRhoPhi,U)"                    Gauss upwind;
    "div(alphaRhoPhiNu,U)"                  Gauss linear;
    "div(alphaRhoPhi,K)"                    Gauss upwind;
    // first-order upwind: the value of a cell is the enthalpy leaving it
    "div\\(alphaRhoPhi.*,(h|e).*\\)"          Gauss upwind;
}
laplacianSchemes     { default Gauss linear uncorrected; }
interpolationSchemes { default linear; }
snGradSchemes        { default uncorrected; }
"""

_FV_SOLUTION = """solvers
{
    // OpenFOAM matches regular expressions last-first: the catch-all first
    ".*"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       %(tolerance)s;
        relTol          0;
    }
    "(h|e).*"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       %(tolerance)s;
        relTol          0;
        minIter         1;
    }
    "p_rgh.*"
    {
        solver          PCG;
        preconditioner  DIC;
        tolerance       %(tolerance)s;
        relTol          0;
        minIter         1;
    }
}

PIMPLE
{
    solveFluidMechanics                 true;
    solveEnergy                         true;
    nOuterCorrectors                    %(outer)d;
    nCorrectors                         3;
    nNonOrthogonalCorrectors            0;
    momentumMode                        faceCentered;
    continuityErrorCompensationMode     Su;
    continuityErrorScaleFactor          0.9;
    // no residualControl: with it GeN-Foam's PIMPLE control declares time
    // steps converged without solving them; a fixed number of outer
    // iterations is used instead
}

relaxationFactors
{
    equations { ".*" 1; }
    fields { }
}
"""

_CONTROL_DICT = """application     GeN-Foam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         %(end)s;
deltaT          %(dt)s;
writeControl    timeStep;
writeInterval   %(write)d;
purgeWrite      %(purge)d;
writeFormat     ascii;
writePrecision  17;
writeCompression off;
timeFormat      general;
timePrecision   12;
runTimeModifiable false;

regionSolvers
{
    %(region)s     onePhase;
}
removeBaffles
{
    %(region)s     0;
}
liquidFuel          false;
adjustTimeStep      false;
writeRestartFields  true;
writeContinuityErrors false;
// the thermal problem has no kinetic energy in its energy balance
includeKineticEnergy false;

functions
{
    // GeN-Foam does not write the volumetric flux it continues from (its
    // fluid's flux has the name of the solver's own, which is not written):
    // without it a restart starts from a flux interpolated from the cell
    // velocities. This writes the solver's flux, fluid fraction times the
    // fluid's.
    restartFlux
    {
        type            writeObjects;
        libs            (utilityFunctionObjects);
        region          %(region)s;
        objects         (phi);
        writeControl    writeTime;
        writeOption     anyWrite;
    }
}
"""


# =====================================================================================
# The state: a folder that is never changed
# =====================================================================================
class GeNFoamState:
    """Handle to a folder with the fields of one time: what GeN-Foam needs to
    continue. The folder is written once; the handle is immutable, so copies
    of it are the handle itself, and the folder is removed when the last
    reference to the handle is gone (unless ``keep``)."""

    __slots__ = ("path", "kind", "__weakref__")

    def __init__(self, path: str, kind: str, keep: bool = False):
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "kind", kind)          # "steady" or "transient"
        if not keep:
            weakref.finalize(self, _remove_state, path)

    def __setattr__(self, name, value):
        raise AttributeError("a GeNFoamState is immutable")

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        raise TypeError("a GeNFoamState is a handle to a folder: serialize the participant's "
                        "state with state_to_bytes(), which packs the folder")

    def __repr__(self):
        return f"GeNFoamState({self.path!r}, {self.kind!r})"

    def files(self) -> list:
        return sorted(os.listdir(self.path))


def _remove_state(path: str) -> None:
    shutil.rmtree(path, ignore_errors=True)
    try:
        os.rmdir(os.path.dirname(path))               # the participant's folder, once empty
    except OSError:
        pass


def _mark(run: str, message: str) -> None:
    try:
        with open(os.path.join(run, "FAILED"), "w") as f:
            f.write(message + "\n")
    except OSError:
        pass


def _remove_work(root: str, keep_failed: bool) -> None:
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        if name == "const" or (name.startswith("run-") and not
                               (keep_failed and os.path.exists(os.path.join(root, name, "FAILED")))):
            shutil.rmtree(os.path.join(root, name), ignore_errors=True)
    try:
        os.rmdir(root)
    except OSError:
        pass


# =====================================================================================
# The participant
# =====================================================================================
class GeNFoamParticipant(ThermalParticipant):
    """GeN-Foam's porous-medium channels with its sub-scale fuel pin as a
    thermal participant. See the module docstring for what is written and
    read.

    Parameters
    ----------
    problem
        The thermal problem.
    runner
        An object with ``run(argv, cwd, log, timeout) -> exit code``
        (:class:`garnet.th.runner.LocalRunner` where GeN-Foam is installed,
        :class:`~garnet.th.runner.SpoolRunner` for a worker in its container).
    work_dir
        Folder for the case folders, visible to the runner under the same
        path. The participant makes its own sub-folder there.
    axial_refinement
        Number of GeN-Foam cells in each axial cell of the problem.
    solid_reference_temperature
        ``dict(fuel=..., clad=...)`` in K (or a pair): where a
        temperature-dependent solid law is evaluated, because the pin model
        takes constants. Required for each solid that has such a law.
    max_time_step
        Upper bound (s) of GeN-Foam's own time step in transient mode.
    fuel_nodes
        Radial nodes of the pellet, centre and surface included (default: the
        problem's ``fuel_rings + 1``). The cladding always has two.
    gravity
        m/s^2. The thermal problem has none (default 0). With gravity
        GeN-Foam's energy equation includes its work, ``- m g L`` per channel.
    axial_conduction
        Keep GeN-Foam's molecular conduction along the coolant (default
        False: the problem neglects it; it is removed with a zero tortuosity).
    effective_cladding
        Give GeN-Foam the cladding conductivity and heat capacity that make
        its two-node cladding have the problem's conductance ``2 pi k /
        ln(r_co / r_ci)`` and total heat capacity (default True). False gives
        it the problem's values unchanged; see ``limitations`` for the sizes.
    coolant
        ``"mean"`` or ``"cell"``: see the module docstring, outputs.
    guard_cell
        Put a column of one cell without power in front of the channels
        (default True). In the first time step of a run GeN-Foam's pin model
        takes the old-time temperatures of the first cell of its list from
        the result of the first outer iteration, so that this cell's
        temperature change over the step is counted twice; with one run for
        each ``advance`` that would be once in every ``advance``. The guard
        cell is that first cell. It is not part of the outputs.
    pressure_level
        Pa: the value of GeN-Foam's pressure field at the outlet (default
        1e5; None: the problem's pressure). The water properties are those
        of the problem's pressure whatever this is; see the module docstring,
        boundary conditions.
    water_table_step, water_table_low
        Knot spacing (K) of the water tables and their lower end (default: 60 K
        below the lowest inlet temperature of the problem).
    steady_time_step, steady_steps, steady_tolerance, steady_max_runs
        Steady mode: pseudo-time step (s), steps in one GeN-Foam run, the
        largest allowed change of any temperature over the last step (K), and
        how many runs may follow one another before the solve is given up.
    steady_outer, transient_outer
        Outer (PIMPLE) iterations in each time step.
    solver_tolerance
        Absolute tolerance of GeN-Foam's linear solvers.
    command, timeout
        The executable (argv) and the time allowed for one run (s).
    keep_runs, keep_states
        Keep the run folders (default: only those of failed runs) and the
        state folders (default: removed when no longer referred to).

    Attributes
    ----------
    limitations, conformance, balance_tolerance
        Set for the instance: they depend on its options and on its problem.
    water : WaterTable
        The water tables GeN-Foam reads.
    root : str
        The participant's folder in ``work_dir``: ``const`` (mesh and
        properties, written once), ``run-*`` (one for each GeN-Foam run;
        removed after it unless it failed, in which case it holds the case,
        the log and a file ``FAILED`` with the reason) and ``state-*``.
    last : dict
        About the last solve, beyond the contract. ``seconds_files`` and
        ``seconds_run``: wall time in the adapter's writing and reading of
        files and in the runner; ``seconds_execution``: GeN-Foam's own
        execution time; ``runs`` and ``steps``: GeN-Foam runs and time
        steps; ``steady_changes``: for each run of a steady solve the
        largest temperature changes (K) over its last two steps.
        ``fields``: GeN-Foam's fields as read, arrays over (channel, GeN-Foam
        cell): ``T``, ``Tfi``, ``Tfo``, ``Tci``, ``Tco`` (K), ``htc``
        (W/(m^2 K)), ``p`` (Pa), and ``Trad`` (K) over (channel, cell, radial
        node: the pellet's, then the cladding's two). ``pressure_drop`` (Pa,
        inlet minus outlet), ``mass_flow_inlet`` and ``mass_flow_outlet``
        (kg/s) for each channel; ``wall_superheat``: the hottest cladding
        surface minus the saturation temperature (K; nan where the liquid
        range of the tables ends at 623.15 K and not at saturation).
    """

    name = "genfoam"
    #: Equal states and inputs gave bit-equal outputs in every repetition that was
    #: measured (one machine, one GeN-Foam build, one process on one core)
    deterministic = True

    def __init__(self, problem: ThermalProblem, runner, work_dir: str, *,
                 axial_refinement: int = 1, solid_reference_temperature=None,
                 max_time_step: float = 0.01, fuel_nodes: int | None = None,
                 gravity: float = 0.0, axial_conduction: bool = False,
                 effective_cladding: bool = True, coolant: str = "mean",
                 guard_cell: bool = True, pressure_level: float | None = 1.0e5,
                 water_table_step: float = 0.25, water_table_low: float | None = None,
                 steady_time_step: float = 1.0e4, steady_steps: int = 8,
                 steady_tolerance: float = 1.0e-9, steady_max_runs: int = 8,
                 steady_outer: int = 10, transient_outer: int = 8,
                 solver_tolerance: float = 1.0e-13,
                 command=("GeN-Foam",), timeout: float = 600.0,
                 keep_runs: bool = False, keep_states: bool = False):
        super().__init__(problem)
        if not hasattr(runner, "run"):
            raise TypeError("runner must have run(argv, cwd, log, timeout)")
        if problem.heat_transfer != "dittus-boelter" or problem.water != "if97":
            raise ValueError("the GeN-Foam adapter writes the Dittus-Boelter correlation and "
                             "IAPWS-IF97 water tables; this problem asks for "
                             f"{problem.heat_transfer!r} and {problem.water!r}")
        self.runner = runner
        self.refinement = int(axial_refinement)
        if self.refinement < 1:
            raise ValueError("axial_refinement must be 1 or more")
        self.max_time_step = float(max_time_step)
        if not self.max_time_step > 0.0:
            raise ValueError("max_time_step must be positive")
        if coolant not in ("mean", "cell"):
            raise ValueError("coolant must be 'mean' or 'cell'")
        self.coolant = coolant
        self.gravity = float(gravity)
        self.axial_conduction = bool(axial_conduction)
        self.effective_cladding = bool(effective_cladding)
        self.guard_cell = bool(guard_cell)
        self.pressure_level = float(problem.pressure if pressure_level is None
                                    else pressure_level)
        if not self.pressure_level >= 2.0e4:
            raise ValueError("pressure_level must be 2e4 Pa or more (GeN-Foam's pMin is 1e4 Pa)")
        self.steady_time_step = float(steady_time_step)
        self.steady_steps = int(steady_steps)
        self.steady_tolerance = float(steady_tolerance)
        self.steady_max_runs = int(steady_max_runs)
        self.steady_outer, self.transient_outer = int(steady_outer), int(transient_outer)
        self.solver_tolerance = float(solver_tolerance)
        if self.steady_steps < 3 or self.steady_max_runs < 1:
            raise ValueError("steady mode needs three or more steps in a run and one or more runs")
        self.command = tuple(command)
        self.timeout = float(timeout)
        self.keep_runs, self.keep_states = bool(keep_runs), bool(keep_states)

        rod = problem.rod
        self.fuel_nodes = int(rod.fuel_rings) + 1 if fuel_nodes is None else int(fuel_nodes)
        if self.fuel_nodes < 2:
            raise ValueError("fuel_nodes must be 2 or more")
        self._solids = self._constant_solids(solid_reference_temperature)

        # ---- geometry: one column for each channel -------------------------------------
        r_f, r_ci, r_co = rod.fuel_radius, rod.clad_inner_radius, rod.clad_outer_radius
        self._r = (float(r_f), float(r_ci), float(r_co))
        rods_area = problem.n_rods * math.pi * r_co ** 2
        self._cross_section = problem.flow_area + rods_area          # m^2, of the column
        self._solid_fraction = rods_area / self._cross_section
        nz = problem.n_cells * self.refinement
        self._nz = nz
        self._n_fine = problem.n_channels * nz
        z = problem.z_faces
        fine = np.concatenate([z[k] + (z[k + 1] - z[k]) * np.arange(self.refinement) / self.refinement
                               for k in range(problem.n_cells)] + [z[-1:]])
        self._z_fine = fine - z[-1]                                    # outlet at z = 0
        #: the columns of the GeN-Foam mesh: (cellZone, channel whose description it has)
        self._columns = [("ch%d" % c, c) for c in range(problem.n_channels)]
        #: leading cells (and columns) that are not part of the problem
        self._skip = 1 if self.guard_cell else 0
        if self.guard_cell:
            self._columns.insert(0, ("guard", 0))
        # the node areas of nuclearFuelPin (what its heat capacities multiply)
        self._node_area = self._pin_node_areas()

        # ---- water --------------------------------------------------------------------
        low = (float(np.min(problem.inlet_temperature)) - 60.0 if water_table_low is None
               else float(water_table_low))
        low = max(273.16, math.floor(low))
        self.water = WaterTable(problem.pressure, low, water_table_step)
        self._check_inlet(np.asarray(problem.inlet_temperature, dtype=float), ValueError)

        # ---- folders ------------------------------------------------------------------
        os.makedirs(work_dir, exist_ok=True)
        self.root = tempfile.mkdtemp(prefix="genfoam-", dir=os.path.abspath(work_dir))
        os.chmod(self.root, 0o755)
        self._serial = 0
        self._write_constant()
        if not self.keep_runs:
            weakref.finalize(self, _remove_work, self.root, True)

        #: about the last solve: wall seconds in file handling and in the runner, the
        #: solver's own execution time, steps, runs; pressure drop and mass flows
        self.last: dict = {}
        self._set_limitations()

    # ---- translation of the problem ---------------------------------------------------
    def _constant_solids(self, reference) -> dict:
        rod = self.problem.rod
        if reference is None:
            ref = {}
        elif isinstance(reference, dict):
            ref = {k: float(v) for k, v in reference.items()}
            if set(ref) - {"fuel", "clad"}:
                raise ValueError("solid_reference_temperature has the keys 'fuel' and 'clad'")
        else:
            fuel, clad = reference
            ref = dict(fuel=float(fuel), clad=float(clad))
        out = dict(reference=ref, replaced=[])
        for part, solid in (("fuel", rod.fuel), ("clad", rod.clad)):
            for law_name, key in (("conductivity", "k"), ("volumetric_heat_capacity", "rhocp")):
                law = getattr(solid, law_name)
                if is_constant(law):
                    out[f"{part}_{key}"] = float(law)
                    continue
                if part not in ref:
                    raise ValueError(
                        f"GeN-Foam's pin model takes constant solid properties, and the {part} "
                        f"{law_name} of this problem depends on temperature: give "
                        f"solid_reference_temperature=dict({part}=<K>, ...) to replace the law "
                        f"by its value there")
                value = float(evaluate(law, ref[part]))
                out[f"{part}_{key}"] = value
                out["replaced"].append((part, law_name, ref[part], value,
                                        float(np.min(law.y)), float(np.max(law.y))))
        return out

    def _pin_node_areas(self) -> dict:
        """Areas (m^2) that nuclearFuelPin multiplies its heat capacities with
        (nuclearFuelPin.C, "Calc dA"), and what the cladding's should be."""
        r_f, r_ci, r_co = self._r
        nf = self.fuel_nodes
        drf, drc = r_f / (nf - 1), r_co - r_ci
        r = drf * np.arange(nf)
        fuel = np.empty(nf)
        fuel[0] = math.pi * (0.5 * drf) ** 2
        fuel[1:-1] = math.pi * ((r[1:-1] + 0.5 * drf) ** 2 - (r[1:-1] - 0.5 * drf) ** 2)
        fuel[-1] = math.pi * (r_f ** 2 - (r_f - 0.5 * drf) ** 2)
        # the inner node gets the pellet's spacing drf where the cladding's drc belongs
        clad = np.array([math.pi * ((r_ci + 0.5 * drf) ** 2 - r_ci ** 2),
                         math.pi * (r_co ** 2 - (r_co - 0.5 * drc) ** 2)])
        clad_exact = np.array([math.pi * ((r_ci + 0.5 * drc) ** 2 - r_ci ** 2), clad[1]])
        # trapezoidal rule in r^2 for the mean over the pellet: exact for a parabola
        r2 = (r / r_f) ** 2
        mean = np.empty(nf)
        mean[0], mean[-1] = 0.5 * (r2[1] - r2[0]), 0.5 * (r2[-1] - r2[-2])
        mean[1:-1] = 0.5 * (r2[2:] - r2[:-2])
        return dict(fuel=fuel, clad=clad, clad_exact=clad_exact, mean=mean)

    def _cladding_inputs(self) -> tuple:
        """(cladK, cladRhoCp) given to GeN-Foam, and the two ratios
        GeN-Foam / problem for the conductance and the total heat capacity
        that the problem's own values would give."""
        _, r_ci, r_co = self._r
        k, rhocp = self._solids["clad_k"], self._solids["clad_rhocp"]
        # two nodes: conductance 2 pi k r_mid / dr instead of 2 pi k / ln(r_co / r_ci)
        conductance = 0.5 * (r_co + r_ci) / (r_co - r_ci) * math.log(r_co / r_ci)
        capacity = float(np.sum(self._node_area["clad"]) / (math.pi * (r_co ** 2 - r_ci ** 2)))
        if self.effective_cladding:
            return k / conductance, rhocp / capacity, conductance, capacity
        return k, rhocp, conductance, capacity

    def _check_inlet(self, t_in, error=ThermalSolveError) -> None:
        if not self.water.valid(t_in):
            raise error(
                f"{self.name}: inlet temperature {float(np.min(t_in)):.2f} .. "
                f"{float(np.max(t_in)):.2f} K outside the liquid water table "
                f"{self.water.t_low:.2f} .. {self.water.t_high:.2f} K at "
                f"{self.problem.pressure:g} Pa")

    # ---- what the participant states about itself --------------------------------------
    def _half_transfer_units(self) -> float:
        """``h P_h dz / (2 m c_p (1 - f))`` for one GeN-Foam cell, the largest
        over the channels and over the liquid range above the lowest inlet
        temperature, at the problem's mass flows: half the number of transfer
        units of a cell. It is the coolant temperature rise over half a cell
        divided by the film difference, whatever the power."""
        problem, w = self.problem, self.water
        keep = (w.t >= float(np.min(problem.inlet_temperature)) - w.step) & (w.t <= w.t_high + 1e-9)
        cp, mu, k = w.cp[keep], w.mu[keep], w.k[keep]
        dz = float(np.max(problem.dz)) / self.refinement
        worst = 0.0
        for c in range(problem.n_channels):
            d_h, flow = float(problem.hydraulic_diameter[c]), float(problem.mass_flow[c])
            reynolds = flow / float(problem.flow_area[c]) * d_h / mu
            h = 0.023 * reynolds ** 0.8 * (cp * mu / k) ** 0.4 * k / d_h
            worst = max(worst, float(np.max(h / cp)) * float(problem.heated_perimeter[c]) * dz
                        / (2.0 * flow))
        return worst / max(1.0 - float(self.problem.rod.direct_fraction), 1e-12)

    def _set_limitations(self) -> None:
        """``limitations``, ``conformance`` and ``balance_tolerance`` of this
        participant. They depend on its options and on its problem, so they
        are set for the instance. The measured values named here are those
        of tests/benchmarks/test_th_genfoam.py, recorded in
        vv/verification/th-coupling/genfoam.md."""
        problem, rod, water = self.problem, self.problem.rod, self.water
        r_f, r_ci, r_co = self._r
        tol = self.steady_tolerance
        # A steady state is iterated until no temperature changes by more than
        # steady_tolerance over a pseudo-time step. A step contracts the error by 3e-3
        # (measured; anything below 0.09 will do), so what remains is below a tenth of
        # the tolerance. The measured changes at the end of a solve are 1e-12 K
        # (rounding), and 1e-10 K leaves two orders of room for it.
        floor = 1e-10 if tol <= 1e-9 else 0.1 * tol
        _, _, conductance, capacity = self._cladding_inputs()
        half_ntu = self._half_transfer_units()
        table = water.interpolation_error()
        conformance = dict(
            ThermalParticipant.conformance,
            # K. With no power every temperature of a channel is its inlet temperature.
            # Measured 3e-13 to 1.3e-12 K (channels with inlets 10 K apart)
            zero_power=floor,
            # K. Coolant below a cell that was given more power: upwind convection takes
            # nothing from downstream. Measured 0 to 1.1e-13 K. (The rod below does feel
            # it, through the film coefficient: see limitations.)
            causality=floor,
            # K. The contract's default is 0 (bit-equal), which one linear system for all
            # columns cannot promise: see limitations. Measured 2e-12 to 5e-12 K with 2 or
            # 3 channels and 7e-12 K with 50 channels of 16 cells in a steady state, 0 in
            # a transient step
            independence=floor,
            # relative. Pellet, gap and cladding differences with constant conductivities:
            # the pin model's nodes are exact for a uniform source, and the cladding has
            # the logarithmic conductance by effective_cladding. Measured 2e-15 to 8e-15.
            # Without effective_cladding the cladding difference is that of GeN-Foam's two
            # nodes: measured 1.3595e-3 low where this value is 1.3608e-3
            rod=(floor if self.effective_cladding
                 else abs(1.0 / conductance - 1.0) * 1.001 + floor),
            # relative. The film difference between the cladding surface and the coolant
            # output against Dittus-Boelter with IF97 at that output and the channel's
            # mass flux. coolant="mean": the rod exchanges heat with the water leaving its
            # cell, half a cell's temperature rise above the output, which adds half the
            # number of transfer units of a GeN-Foam cell (computed for this problem as
            # the largest over the liquid range), and the correlation is evaluated up to
            # 1 % apart at the two temperatures. Measured against this value: 0.098 of
            # 0.112 (12 cells), 0.144 of 0.160 (8 cells), 0.168 of 0.185 (7 cells), 0.047
            # of 0.060 and 0.049 of 0.061 (24 GeN-Foam cells). coolant="cell": what is left
            # is GeN-Foam's Reynolds number, which lowers the coefficient by 0.2 times the
            # relative density change over the first and the last GeN-Foam cell of a
            # channel (limitations); 0.06 / N allows for a density change of 30 % along a
            # channel of N cells of equal rise, where 17.7 MW per assembly gives 11 %.
            # Measured 2.3e-3 of 5.1e-3 (12 cells)
            film=(half_ntu * 1.02 + 1e-2 if self.coolant == "mean"
                  else 0.06 / (problem.n_cells * self.refinement) + 1e-4),
            # relative. T_average - T_surface: the trapezoidal rule in r^2 over the pin
            # model's nodes is exact for a parabola. Measured 9e-16 to 3e-15
            average=floor,
            # relative. The conductivity-integral balances. With constant solids the pin
            # model's nodes are exact (as the rod row). With a law replaced by a constant
            # (solid_reference_temperature) the balance is off by the mean of the law over
            # the solved pellet range against the constant, which no setting removes: 0.28
            # is what was measured on the conformance reference problem with the laws at
            # 900 K and 600 K (0.268 with 2 channels of 12 cells and with 1 channel, 0.268
            # with two GeN-Foam cells to a cell, 0.215 with 3 channels of 7 cells), with 5 %
            # room. It holds for that problem and those temperatures only: see limitations,
            # solids
            integral=0.28 if self._solids["replaced"] else floor,
            # K. A transient step from a steady state with unchanged inputs. Measured
            # 2e-12 K in the temperatures and 6e-12 K as the heat-transfer coefficient is
            # counted (3e-10 W/(m^2 K)), over steps of 0.01, 1 and 100 s
            fixed_point=floor,
            # K. The end of the transient after a power step against the steady state of
            # the new power. The slowest time constant of the rod is 4.2 s (measured), so
            # nothing of the step is left after 100 s; the approach stalls where the change
            # of a time step falls below its rounding, at about (time constant / time step)
            # x 2e-13 K. Measured 9e-11 K with steps of 0.01 s (200 s) and 9e-12 K with
            # 0.1 s (150 s). Stated two orders above the first
            relaxation=max(1e-8, floor),
            # K. Bit-equal (measured): a state folder is never written to again, and the
            # same files and inputs give the same GeN-Foam run
            rollback=0.0,
            # K. Bit-equal (measured): the checkpoint holds the files of the state folder
            bytes=0.0,
        )
        if self.coolant == "mean":
            # K. Coolant temperature, density and outlet enthalpy rise against IF97
            # evaluated directly at the cell's mean enthalpy: what linear interpolation
            # in this participant's tables can differ by over their whole range (twice
            # the sum of the enthalpy and density errors in kelvins). Measured 3e-5 K,
            # 9e-5 K and 3e-5 K on the reference problem. Not stated with
            # coolant="cell", whose coolant outputs are half a cell further up
            conformance["water"] = 2.0 * (table["h_kelvin"] + table["rho_kelvin"]) + floor
        self.conformance = conformance
        # Relative steady energy balance. GeN-Foam's energy equation is conservative and
        # the outlet enthalpy rise is formed with its own integral of c_p, so only the
        # steady iteration's remainder is left: below 0.1 steady_tolerance in the outlet
        # temperature, of a heat-up of 1 K or more. Measured 2e-15 to 1.5e-14. With
        # conduction along the coolant the balance has the heat conducted out at the ends
        # (measured -8e-9), with gravity the work -m g L (measured -1.7e-4), which is no
        # error of the solve: no tolerance is stated then
        if self.gravity != 0.0:
            self.balance_tolerance = math.inf
        elif self.axial_conduction:
            self.balance_tolerance = 1e-6
        else:
            self.balance_tolerance = floor

        # The sizes below are measured by tests/benchmarks/test_th_genfoam.py on its test
        # problem unless another is named: two channels (264 and 132 rods of a 17 x 17 PWR
        # assembly, 82.12 kg/s for 264 rods, 15.5 MPa, inlet 559.15 K, 3.673 m) of 8 cells,
        # 17.7 MW per 264 rods with a cosine shape, constant solids, 11 pellet nodes.
        notes = []
        replaced = self._solids["replaced"]
        text = ("solids: GeN-Foam's pin model takes one constant conductivity and one constant "
                "volumetric heat capacity each for the fuel and the cladding. ")
        if replaced:
            names = dict(conductivity="conductivity", volumetric_heat_capacity="heat capacity")
            text += "Replaced in this participant: " + "; ".join(
                f"{part} {names[law]} by {value:.6g}, its value at {t:.6g} K (the law spans "
                f"{lo:.4g} to {hi:.4g})" for part, law, t, value, lo, hi in replaced) + ". "
        else:
            text += "This problem's are constants, so nothing is replaced. "
        text += ("Measured with the laws of the conformance reference problem (12 cells, 17.7 MW "
                 "per assembly) against GARNET's own solver with the laws and the same "
                 "convection scheme: with the values at 900 K (fuel) and 600 K (cladding) the "
                 "pellet centre is off by -48 to +37 K along the rod, the Doppler temperature by "
                 "-14 to +11 K, the pellet average by -2 to +23 K, the pellet surface and the "
                 "cladding by at most 0.5 K; with those at 1100 K and 620 K the centre by +41 to "
                 "+82 K and the Doppler temperature by +12 to +24 K. The conformance row "
                 "'conductivity integral' measures the same (0.268 in the pellet, 0.02 in the "
                 "cladding) and is stated as 0.28 where a law is replaced: a value measured on "
                 "the reference problem with those two temperatures, not a bound for another "
                 "problem or other temperatures")
        notes.append(text)

        bias = ("measured against GARNET's own solver with omega = 1/2: +0.97 to +3.22 K with 8 "
                "cells, up to +1.61 K with axial_refinement = 2, up to +0.80 K with 4; half a "
                "cell's rise is up to 3.39 K, of which GeN-Foam's film coefficient at the higher "
                "temperature takes back up to 0.18 K, and 3e-5 K is left")
        if self.coolant == "mean":
            text = ("coolant: first-order upwind convection, so a GeN-Foam cell holds the state of "
                    "the water leaving it. The coolant outputs are taken at the mean of the "
                    "enthalpies entering and leaving a cell (coolant='mean'), which in a steady "
                    "state is the cell's mean enthalpy (against GARNET's own solver with omega = "
                    "1/2: 3e-5 K, 2e-4 kg/m^3); the rod, however, exchanges heat with the water "
                    "leaving its GeN-Foam cell, so every rod temperature is too high by half the "
                    f"coolant temperature rise of a GeN-Foam cell ({bias})")
        else:
            text = ("coolant: first-order upwind convection, so a GeN-Foam cell holds the state of "
                    "the water leaving it. The coolant outputs are GeN-Foam's cell values "
                    "(coolant='cell'): above the bulk temperature at the cell's mean enthalpy, "
                    "which the contract asks for, by half the coolant temperature rise of a "
                    "GeN-Foam cell (up to +3.39 K and -7.6 kg/m^3 with 8 cells; the conformance "
                    "water rows measure it and are not stated), and so is every rod temperature "
                    f"({bias})")
        text += (". The conformance film row compares the cladding surface with the coolant "
                 "output; with coolant='mean' it therefore measures half the number of transfer "
                 f"units of a GeN-Foam cell, h P_h dz / (2 m c_p (1 - f)), at most {half_ntu:.3f} "
                 "for this problem and refinement (measured 0.144 where 0.147 is the most, 8 "
                 "cells). In a transient a temperature front is spread over the cells it has "
                 "passed (numerical diffusion)")
        notes.append(text)

        notes.append(
            "film coefficient: Dittus-Boelter with the tabulated properties at the temperature "
            "of the water leaving the cell, and with the Reynolds number of GeN-Foam's "
            "cell-centre velocity: the mean of the velocities at the cell's two faces, each with "
            "the density interpolated to the face. Against the correlation with the channel's "
            "mass flux at the same temperature the coefficient is therefore low by 0.2 times the "
            "relative density change over the cell in the last cell of a channel (and about as "
            "much in the first), and off by a second difference of the density in between. "
            "Measured with uniform power: -3.5e-3 (last cell), -2.4e-3 (first), +1e-4 to +2e-4 "
            "(between), and -1.2e-3 in the last cell with three GeN-Foam cells to a cell; this "
            "account of it leaves 1e-6. With the cosine power, against GARNET's own solver with "
            "the same convection scheme: 61 W/(m^2 K) (1.6e-3) and 0.02 K in the rod "
            "temperatures. Through that velocity, power added in a cell changes the coefficient "
            "of the cell below (+50 % power in a cell: +2.1e-3 there, 0.05 K in its rod "
            "temperatures): causality holds for the coolant, not for the rod")

        notes.append(
            "flow: GeN-Foam solves continuity and momentum, which the problem does not have. "
            "The inlet mass flow is the input; along the channel the mass flow is the same in a "
            "steady state (measured to 2e-15) and differs while the water expands or contracts, "
            "and the film coefficient follows the local mass flow. Measured at the outlet: +0.31 "
            "% after a power step of +20 %; +2.4 % while an inlet temperature step of +10 K "
            "passes (film coefficient +1.9 %); up to +21 % in 0.1 s at 30 times the power with "
            "1.9 % of it released in the coolant. Against GARNET's own solver, which has one "
            "mass flow along a channel, with the same convection scheme, time step and rings: "
            "up to 0.06 K in the 2 s after a power step of +50 %; up to 0.30 K in the coolant "
            "and 0.47 K in the cladding surface while the inlet step passes (0.31 K and 0.47 K "
            "with a quarter of the time step, 0.48 K against 40 and 32 rings), 0.05 K at 2 s. "
            "Friction "
            "(Darcy factor 0.184 Re^-0.2) and acceleration give a pressure drop "
            "(last['pressure_drop']; 37.7 kPa here, 63.2 kPa with gravity) that no property "
            "reads: the water is that of the problem's pressure everywhere. No form losses, no "
            "exchange between channels")

        notes.append(
            f"water: tables against temperature from garnet.th.water at {problem.pressure:g} Pa, "
            f"{water.n_knots} knots every {water.step:g} K from {water.t_low:.2f} K to beyond "
            f"{water.t_high:.2f} K ("
            + ("saturation" if water.saturated else "where IF97 region 1 ends")
            + f"), linear between knots: over the liquid range at most {table['rho']:.1e} "
            f"(density), {table['cp']:.1e} (heat capacity), {table['mu']:.1e} (viscosity) and "
            f"{table['k']:.1e} (conductivity) relative from the module, {table['h']:.2g} J/kg in "
            f"an enthalpy difference ({table['h_kelvin']:.1e} K). Single-phase liquid only: an "
            "inlet or coolant temperature outside the liquid range ends the solve with "
            "ThermalSolveError, and a cladding surface above saturation keeps the single-phase "
            "film (no subcooled boiling; last['wall_superheat'] is its excess)")

        inner_gf = float(self._node_area["clad"][0] / np.sum(self._node_area["clad"]))
        inner_exact = float(self._node_area["clad_exact"][0] / np.sum(self._node_area["clad_exact"]))
        text = (f"cladding: two nodes (its two surfaces) whatever the problem's clad_rings "
                f"({int(rod.clad_rings)}). Their conductance 2 pi k r_mid / dr is "
                f"{100.0 * (conductance - 1.0):.3f} % above the logarithmic one; and GeN-Foam "
                f"gives the inner node the pellet's node spacing in its heat capacity, so that "
                f"the cladding stores {100.0 * (1.0 - capacity):.1f} % less heat than the "
                f"problem's with this participant's {self.fuel_nodes} pellet nodes (the more "
                f"nodes, the less). ")
        size = ("measured with 11 pellet nodes: the difference across the cladding 0.136 % low "
                "(0.03 K of 23 K), the rod's heat capacity 206.37 instead of 211.24 J/(m K) (the "
                "missing part is 13.8 % of the cladding's), and temperatures up to 0.07 K apart "
                "in the 2 s after a power step of +50 %, up to 0.18 K after an inlet temperature "
                "step of +10 K")
        if self.effective_cladding:
            text += (f"Compensated (effective_cladding): cladK is the problem's conductivity "
                     f"divided by {conductance:.6f} and cladRhoCp its heat capacity divided by "
                     f"{capacity:.4f}, which gives the cladding the problem's conductance and "
                     f"total heat capacity (measured: the difference across the cladding to "
                     f"8e-15, the rod's heat capacity 211.240 J/(m K) as the problem's); the "
                     f"inner node still holds {100.0 * inner_gf:.0f} % of the capacity where half "
                     f"the thickness would give {100.0 * inner_exact:.0f} %, and less with more "
                     f"pellet nodes: 14 % with 41, and the largest difference from a fine radial "
                     f"mesh 0.1 s after a power step of +50 % is then at the cladding's inner "
                     f"surface, 0.18 K. Without the compensation, {size}")
        else:
            text += f"Not compensated in this participant (effective_cladding is off): {size}"
        notes.append(text)

        notes.append(
            f"pellet: {self.fuel_nodes} equally spaced nodes, the centre and the surface among "
            f"them (the problem: {int(rod.fuel_rings)} rings); power uniform over the pellet; "
            "constant gap conductance on the pellet surface. fuel_temperature_average is formed "
            "by the adapter from the node temperatures (trapezoidal rule in r^2). In a steady "
            "state with constant conductivity the nodes are exact (measured to 8e-15). In a "
            "transient 11 nodes are as far from a fine radial mesh (GARNET's own solver with 40 "
            "and 32 rings) as that solver with 10 rings is: 0.38 K in the pellet surface 0.1 s "
            "after a power step of +50 % (0.38 K), 0.27 K at 1 s (0.29 K)")

        notes.append(
            f"transient: implicit Euler in equal steps of at most max_time_step = "
            f"{self.max_time_step:g} s, first order (measured after a power step of +50 %: "
            "halving a step of 0.01 s changes the temperatures by 0.02 K at 0.2 s, 0.04 K at 1 s "
            "and 0.10 K at 5 s, and twice that for every doubling of the step). Rod and coolant "
            f"are coupled by transient_outer = {self.transient_outer} outer iterations a step, "
            "the rod solved against the coolant temperature of the iteration before (against 30 "
            "iterations, 1 s after that power step in steps of 0.01 s: 3e-3 K with 4, 5e-6 K "
            "with 8, 8e-12 K with 16; 2 s after it in steps of 0.1 s: 1e-2 K, 2e-4 K, 4e-8 K); "
            "longer steps need more iterations. The inputs are constant over an advance(): an "
            "input that changes in time needs an advance() for each of its values")

        notes.append(
            f"steady: reached by pseudo-time steps and accepted when no temperature changes by "
            f"more than steady_tolerance = {tol:g} K over a step. A steady solution depends on "
            f"where its iteration started at the level of rounding (1e-12 K measured), so zero "
            f"power, causality, independence, the rod differences and the fixed point are "
            f"stated to {floor:g} (K or relative), and independence is not the contract's 0: the "
            "columns share no face and no model term, but one linear system holds them all and "
            "the steady criterion is one for all, so the rounding in a channel depends on the "
            "others (measured: +10 % power in one channel changes the others by up to 5e-12 K "
            "with 2 or 3 channels and by 7e-12 K with 50 channels of 16 cells, counting 50 "
            "W/(m^2 K) of the film coefficient as a kelvin; in a transient step by nothing)")

        text = ("not in the problem and switched off by default: gravity (with 9.81 m/s^2 the "
                "energy balance is off by the work -m g L, measured -1.6711e-4 of the power "
                "where -m g L / P is -1.6717e-4, and balance_tolerance is not stated), kinetic "
                "energy, and conduction along the coolant (zero tortuosity; kept with "
                "axial_conduction, it leaves -8e-9 of the power in the balance)")
        if self.gravity != 0.0 or self.axial_conduction:
            text += ("; in this participant: gravity %g m/s^2, conduction along the coolant %s"
                     % (self.gravity, "kept" if self.axial_conduction else "removed"))
        notes.append(text)

        text = ("GeN-Foam's pin model in the first time step of a run: the cell that comes first "
                "in its list takes its old-time temperatures from the result of the first outer "
                "iteration, which counts that cell's temperature change over the step twice "
                "(measured without the guard cell: after +20 % power the pellet centre of the "
                "first cell of channel 0 moves 0.19252 K in a first step of 0.01 s where 0.09626 "
                "K is right, every other cell agreeing to 7e-13 K; over 20 advances of one step "
                "the error adds up to 1.93 K). ")
        text += ("guard_cell (on) puts an extra cell without power in that place: 20 advances "
                 "of one step and one advance of 20 steps then end 3e-12 K apart, and a ramp "
                 "of 5 s followed in 2000 advances reproduces the one run of the earlier work "
                 "to the 0.01 K it prints"
                 if self.guard_cell else
                 "guard_cell is off: the first cell of channel 0 has that error in every "
                 "advance() of a transient")
        notes.append(text)

        notes.append(
            "cost: every advance() is one GeN-Foam process and a set of files (a steady solve "
            "may take more runs, up to steady_max_runs; one was enough in every solve "
            "measured). Measured through the spool runner, 50 channels of 16 cells: a steady "
            "solve 0.60 s (files 0.09 s, start-up of the run 0.08 s, 8 pseudo-time steps "
            "0.43 s), an advance() of one time step 0.155 s (files 0.03 s, start-up 0.08 s, "
            "the step 0.04 s), and 43 ms for each further time step in the same advance(); 4 "
            "channels: 0.15 s and 0.076 s, 6.7 ms a time step; 1 channel: 0.115 s and 0.065 s, "
            "5.7 ms a time step. The start-up (the spool 0.01 to 0.02 s, the start of the "
            "GeN-Foam process 0.04 s, its reading of the case) is paid for every advance(), so "
            "an input that changes every time step costs it every step")
        self.limitations = tuple(notes)

    # ---- the constant part of the case ------------------------------------------------
    def _write_constant(self) -> None:
        problem, rod = self.problem, self.problem.rod
        const = os.path.join(self.root, "const")
        region = os.path.join(const, REGION)
        columns = [(math.sqrt(self._cross_section[c]),
                    self._z_fine if zone != "guard" else self._z_fine[-2:], zone)
                   for zone, c in self._columns]
        _write_mesh(os.path.join(region, "polyMesh"), columns)
        loc = "constant/" + REGION
        _write(os.path.join(region, "g"), "uniformDimensionedVectorField",
               "dimensions      [0 1 -2 0 0 0 0];\nvalue           (0 0 %s);\n"
               % _num(-self.gravity), loc)
        _write(os.path.join(region, "turbulenceProperties"), "dictionary",
               "simulationType  laminar;\n", loc)
        _write(os.path.join(const, "multiRegionCouplingDict"), "dictionary",
               "mappings\n{\n    %s\n    {\n    }\n}\n" % REGION, "constant")
        w = self.water
        _write(os.path.join(region, "thermophysicalProperties"), "dictionary", """// Liquid water at %s Pa: IAPWS-IF97 region 1, IAPWS 2008 viscosity, IAPWS 2011
// conductivity, every %s K from %s K to %s K (then %d guard knots of the
// metastable liquid and one far knot at each end). Linear interpolation in T.
thermoType
{
    type            heRhoThermo;
    mixture         pureMixture;
    transport       tabulated;
    thermo          hTabulated;
    equationOfState icoTabulated;
    specie          specie;
    // For icoTabulated OpenFOAM's enthalpy is int Cp dT + p/rho(T); with the
    // isobaric Cp of IF97 that counts the expansion work twice. The internal
    // energy of this equation of state is int Cp dT, and GeN-Foam's energy
    // equation has no pressure work, so the transported quantity is the
    // enthalpy at the tabulated pressure.
    energy          sensibleInternalEnergy;
}

dpdt            no;

pRef            %s;

mixture
{
    specie
    {
        molWeight       18.015268;
    }
    equationOfState
    {
        rho
        (
%s
        );
    }
    thermodynamics
    {
        Hf              0;
        Sf              0;
        Cp
        (
%s
        );
    }
    transport
    {
        mu
        (
%s
        );
        kappa
        (
%s
        );
    }
}
""" % (_num(w.pressure), _num(w.step), _num(w.t_low), _num(w.t_high),
       int(np.sum(w.t[1:-1] > w.t_high + 1e-9)), _num(w.pressure),
       w.openfoam("rho"), w.openfoam("cp"), w.openfoam("mu"), w.openfoam("k")), loc)

        clad_k, clad_rhocp, _, _ = self._cladding_inputs()
        r_f, r_ci, r_co = self._r
        zones = []
        for zone, c in self._columns:
            zones.append("""    "%s"
    {
        // %s rods, flow area %s m2, heated perimeter %s m
        volumeFraction  %s;
        Dh              %s;
%s        powerModel
        {
            type                nuclearFuelPin;
            fuelInnerRadius     0;
            fuelOuterRadius     %s;
            cladInnerRadius     %s;
            cladOuterRadius     %s;
            fuelMeshSize        %d;
            cladMeshSize        2;
            fuelRhoCp           %s;
            cladRhoCp           %s;
            gapH                %s;
            fuelK               %s;
            cladK               %s;
            fuelT               %s;
            cladT               %s;
        }
    }
""" % (zone, _num(problem.n_rods[c]), _num(problem.flow_area[c]),
       _num(problem.heated_perimeter[c]), _num(self._solid_fraction[c]),
       _num(problem.hydraulic_diameter[c]),
       "" if self.axial_conduction else "        localTortuosity (0 0 0);\n",
       _num(r_f), _num(r_ci), _num(r_co), self.fuel_nodes,
       _num(self._solids["fuel_rhocp"]), _num(clad_rhocp), _num(rod.gap_conductance),
       _num(self._solids["fuel_k"]), _num(clad_k),
       _num(problem.inlet_temperature[c]), _num(problem.inlet_temperature[c])))
        every = ":".join(zone for zone, _ in self._columns)
        _write(os.path.join(region, "phaseProperties"), "dictionary", """// One column of cells for each channel. volumeFraction is the part of the
// column's cross-section taken by the rods; nuclearFuelPin sets the wetted
// area per unit volume to 2 volumeFraction / cladOuterRadius.
structureProperties
{
%s}

regimeMapModels
{
}

physicsModels
{
    dragModels
    {
        // Kd = 0.5 f alpha rho |U| / Dh, f = 0.184 Re^-0.2 (Darcy)
        "%s"
        {
            type    ReynoldsPower;
            coeff   0.184;
            exp     -0.2;
        }
    }
    heatTransferModels
    {
        // htc = k / Dh (0 + 0.023 Re^0.8 Pr^0.4)
        "%s"
        {
            type    NusseltReynoldsPrandtlPower;
            const   0;
            coeff   0.023;
            expRe   0.8;
            expPr   0.4;
        }
    }
}

pMin            10000;
pRefCell        0;
pRefValue       %s;
""" % ("".join(zones), every, every, _num(self.pressure_level)), loc)

    # ---- one GeN-Foam run -----------------------------------------------------------------
    def _inlet_velocity(self, inputs: dict) -> np.ndarray:
        return inputs["mass_flow"] / (self.water.density(inputs["inlet_temperature"])
                                      * self.problem.flow_area)

    def _lead(self, per_channel) -> np.ndarray:
        """Values for the channels as values for the columns: the guard
        column has those of the first channel."""
        a = np.asarray(per_channel, dtype=float)
        return np.concatenate([a[:1]] * self._skip + [a])

    def _fine(self, per_channel) -> np.ndarray:
        """A value for each channel on every GeN-Foam cell (cell order)."""
        a = np.asarray(per_channel, dtype=float)
        return np.concatenate([a[:1]] * self._skip + [np.repeat(a, self._nz)])

    def _power_fields(self, power) -> tuple:
        problem, rod = self.problem, self.problem.rod
        per_length = np.repeat(power / problem.dz[None, :], self.refinement, axis=1)   # W/m
        f = float(rod.direct_fraction)
        pin = (1.0 - f) * per_length / (problem.n_rods[:, None] * math.pi * rod.fuel_radius ** 2)
        liquid = f * per_length / problem.flow_area[:, None]
        guard = np.zeros(self._skip)                     # no power in the guard cell
        return np.concatenate([guard, pin.ravel()]), np.concatenate([guard, liquid.ravel()])

    def _write_start(self, run: str, state, inputs: dict) -> None:
        """The start time folder ``0/fluidRegion`` of a run: the fields of
        ``state`` (or a uniform start) with the inputs written into them."""
        folder = os.path.join(run, "0", REGION)
        loc = "0/" + REGION
        t_in, u_in = inputs["inlet_temperature"], self._inlet_velocity(inputs)
        t_bc = ["type            fixedValue;", "value           %s;" % _scalars(self._lead(t_in))]
        u_bc = ["type            fixedValue;",
                "value           %s;" % _vectors_z(self._lead(u_in))]
        zero = {p: ["type            zeroGradient;"] for p in _PATCHES}
        if state is None:
            pressure = _num(self.pressure_level)
            calc = ["type            calculated;", "value           uniform %s;" % pressure]
            flux = ["type            fixedFluxPressure;", "value           uniform %s;" % pressure]
            _write(os.path.join(folder, "T"), "volScalarField", _field(
                "[0 0 0 1 0 0 0]", _scalars(self._fine(t_in)),
                dict(zero, inlet=t_bc)), loc)
            _write(os.path.join(folder, "U"), "volVectorField", _field(
                "[0 1 -1 0 0 0 0]", _vectors_z(self._fine(u_in)),
                dict(inlet=u_bc, outlet=["type            zeroGradient;"],
                     walls=["type            slip;"])), loc)
            _write(os.path.join(folder, "p"), "volScalarField", _field(
                "[1 -1 -2 0 0 0 0]", "uniform " + pressure, {p: calc for p in _PATCHES}), loc)
            _write(os.path.join(folder, "p_rgh"), "volScalarField", _field(
                "[1 -1 -2 0 0 0 0]", "uniform " + pressure,
                dict(inlet=flux, walls=flux,
                     outlet=["type            fixedValue;",
                             "value           uniform %s;" % pressure])), loc)
        else:
            os.makedirs(folder)
            for name in _STATE_FILES:
                src = os.path.join(state.path, name)
                try:
                    if name in ("T", "U"):
                        with open(src) as f:
                            text = f.read()
                        with open(os.path.join(folder, name), "w") as f:
                            f.write(_replace_patch(text, "inlet", t_bc if name == "T" else u_bc,
                                                   src))
                    elif name == "phi":
                        self._write_flux(src, os.path.join(folder, name), loc)
                    else:
                        shutil.copyfile(src, os.path.join(folder, name))
                except (OSError, ValueError) as err:
                    raise ThermalSolveError(
                        f"{self.name}: the state {state.path} cannot be read ({err})") from err
        pin, liquid = self._power_fields(inputs["power"])
        for name, values in (("powerDensityNeutronics", pin),
                             ("powerDensityNeutronicsToLiquid", liquid)):
            _write(os.path.join(folder, name), "volScalarField",
                   _field("[1 -1 -3 0 0 0 0]", _scalars(values), zero), loc)

    def _write_flux(self, src: str, dst: str, loc: str) -> None:
        """The fluid's volumetric flux ``phi`` (m^3/s through each face, of the
        velocity in the coolant) for a restart: the solver's flux in the state
        folder divided by the fluid fraction, as GeN-Foam itself forms it, with
        the patch types GeN-Foam gives the field when it calculates it."""
        nc, nz = self.problem.n_channels, self._nz
        fluid = 1.0 - self._solid_fraction               # as GeN-Foam: 1 - alpha.structure
        columns = self._lead(fluid)
        # the guard column has one cell and no internal face
        internal = _read_internal(src, nc * (nz - 1)) if nz > 1 else np.zeros(0)
        inlet = _read_patch(src, "inlet", columns.size)
        outlet = _read_patch(src, "outlet", columns.size)
        internal = internal / np.repeat(fluid, nz - 1)
        _write(dst, "surfaceScalarField", _field(
            "[0 3 -1 0 0 0 0]", _scalars(internal),
            dict(inlet=["type            fixedValue;",
                        "value           %s;" % _scalars(inlet / columns)],
                 outlet=["type            calculated;",
                         "value           %s;" % _scalars(outlet / columns)],
                 walls=["type            fixedValue;", "value           uniform 0;"]),
            flux=True), loc)

    def _new_folder(self, prefix: str) -> str:
        self._serial += 1
        path = os.path.join(self.root, "%s-%06d" % (prefix, self._serial))
        os.mkdir(path)
        return path

    def _run(self, state, inputs: dict, *, dt: float, steps: int, outer: int, keep_last: int):
        """Run GeN-Foam for ``steps`` steps of ``dt`` from ``state``. Returns
        the run folder and the names of the last ``keep_last`` written times."""
        t0 = time.perf_counter()
        run = self._new_folder("run")
        os.symlink(os.path.join("..", "const"), os.path.join(run, "constant"))
        sysdir = os.path.join(run, "system")
        _write(os.path.join(sysdir, "controlDict"), "dictionary", _CONTROL_DICT % dict(
            end=_num(dt * steps), dt=_num(dt), write=1 if keep_last > 1 else steps,
            purge=keep_last if keep_last > 1 else 0, region=REGION), "system")
        _write(os.path.join(sysdir, REGION, "fvSchemes"), "dictionary", _FV_SCHEMES,
               "system/" + REGION)
        _write(os.path.join(sysdir, REGION, "fvSolution"), "dictionary", _FV_SOLUTION % dict(
            outer=outer, tolerance=_num(self.solver_tolerance)), "system/" + REGION)
        self._write_start(run, state, inputs)
        t1 = time.perf_counter()
        log = os.path.join(run, "log.GeN-Foam")
        try:
            code = self.runner.run(list(self.command), cwd=run, log=log, timeout=self.timeout)
        except RunnerError as err:
            self._failed(run, f"GeN-Foam could not be run: {err}", log, cause=err)
        t2 = time.perf_counter()
        self.last["seconds_files"] = self.last.get("seconds_files", 0.0) + (t1 - t0)
        self.last["seconds_run"] = self.last.get("seconds_run", 0.0) + (t2 - t1)
        self.last["runs"] = self.last.get("runs", 0) + 1
        self.last["steps"] = self.last.get("steps", 0) + steps
        if code != 0:
            self._failed(run, f"GeN-Foam ended with exit code {code}", log)
        times = []
        for name in os.listdir(run):
            try:
                value = float(name)
            except ValueError:
                continue
            if value > 0.0 and os.path.isdir(os.path.join(run, name, REGION)):
                times.append((value, name))
        times = [name for _, name in sorted(times)][-keep_last:]
        if len(times) < keep_last:
            self._failed(run, "GeN-Foam wrote no result (%d of %d time folders)"
                         % (len(times), keep_last), log)
        try:
            with open(log, "rb") as f:
                f.seek(max(0, os.path.getsize(log) - 4000))
                tail = f.read().decode(errors="replace")
            found = re.findall(r"ExecutionTime = ([0-9.eE+-]+) s", tail)
            self.last["seconds_execution"] = (self.last.get("seconds_execution", 0.0)
                                              + float(found[-1]))
        except (OSError, IndexError, ValueError):
            pass
        return run, times

    @contextlib.contextmanager
    def _marking(self, run: str):
        """Mark the run folder as failed (it is then kept) if reading its
        result raises."""
        try:
            yield
        except ThermalSolveError as err:
            _mark(run, str(err))
            raise

    def _failed(self, run: str, message: str, log: str, cause=None):
        tail = ""
        try:
            with open(log, "rb") as f:
                f.seek(max(0, os.path.getsize(log) - 3000))
                tail = f.read().decode(errors="replace")
        except OSError:
            pass
        _mark(run, message)
        text = f"{self.name}: {message} (case {run})"
        if tail:
            text += "\n--- end of " + log + " ---\n" + tail
        raise ThermalSolveError(text) from cause

    def _finish(self, run: str, time_name: str, kind: str) -> GeNFoamState:
        """Make a state of the time folder of a finished run and drop the run."""
        folder = os.path.join(run, time_name, REGION)
        missing = [name for name in _STATE_FILES if not os.path.isfile(os.path.join(folder, name))]
        if missing:
            self._failed(run, f"GeN-Foam did not write {missing} at time {time_name}",
                         os.path.join(run, "log.GeN-Foam"))
        path = self._new_folder("state")
        for name in _STATE_FILES:
            os.rename(os.path.join(folder, name), os.path.join(path, name))
        if not self.keep_runs:
            shutil.rmtree(run, ignore_errors=True)
        return GeNFoamState(path, kind, keep=self.keep_states)

    # ---- reading a time folder --------------------------------------------------------------
    def _read(self, folder: str) -> dict:
        """The fields of a time folder as arrays over (channel, GeN-Foam cell);
        ``Trad`` over (channel, cell, radial node); the mass flows and the
        pressures at the two ends of each channel. Pressures are those of
        the problem (the level of GeN-Foam's field is taken out)."""
        nc, nz, skip = self.problem.n_channels, self._nz, self._skip
        n = self._n_fine + skip
        raw = {}
        try:
            for key, name in (("T", "T"), ("Tfi", "Tfi." + _PIN), ("Tfo", "Tfo." + _PIN),
                              ("Tci", "Tci." + _PIN), ("Tco", "Tco." + _PIN), ("htc", "htc"),
                              ("p", "p")):
                raw[key] = _read_internal(os.path.join(folder, name), n)
            raw["Trad"] = _read_field_field(os.path.join(folder, "Trad." + _PIN), n)
            for patch in ("inlet", "outlet"):
                raw["flow_" + patch] = _read_patch(os.path.join(folder, "alphaRhoPhi"), patch,
                                                   nc + skip)
                raw["p_" + patch] = _read_patch(os.path.join(folder, "p"), patch, nc + skip)
        except (OSError, ValueError) as err:
            raise ThermalSolveError(f"{self.name}: cannot read GeN-Foam's fields in {folder}: "
                                    f"{err}") from err
        out = {}
        for key, value in raw.items():
            if not np.all(np.isfinite(value)):             # the guard cell included
                raise ThermalSolveError(f"{self.name}: GeN-Foam's field {key} is not finite "
                                        f"in {folder}")
            if key == "Trad":
                if value.shape[1] != self.fuel_nodes + 2:
                    raise ThermalSolveError(
                        f"{self.name}: GeN-Foam's Trad has {value.shape[1]} radial nodes, "
                        f"expected {self.fuel_nodes + 2}")
                out[key] = value[skip:].reshape(nc, nz, self.fuel_nodes + 2)
            elif value.size == n:
                out[key] = value[skip:].reshape(nc, nz)
            else:
                out[key] = value[skip:]
        for key in ("p", "p_inlet", "p_outlet"):
            out[key] = out[key] + (self.problem.pressure - self.pressure_level)
        return out

    def _cells(self, fine) -> np.ndarray:
        """Mean over the sub-cells of each cell of the problem."""
        nc, k = self.problem.n_channels, self.problem.n_cells
        return fine.reshape(nc, k, self.refinement).mean(axis=2)

    def _derive(self, fields: dict, inputs: dict) -> dict:
        water, rod = self.water, self.problem.rod
        t = fields["T"]
        if not water.valid(t):
            raise ThermalSolveError(
                f"{self.name}: coolant temperature {float(np.min(t)):.2f} .. "
                f"{float(np.max(t)):.2f} K leaves the liquid water table "
                f"{water.t_low:.2f} .. {water.t_high:.2f} K ("
                f"{'saturation' if water.saturated else 'the end of IF97 region 1'} at "
                f"{self.problem.pressure:g} Pa): outside the single-phase problem")
        h = water.enthalpy(t)
        h_in = water.enthalpy(inputs["inlet_temperature"])
        if self.coolant == "mean":
            faces = np.concatenate([h_in[:, None], h], axis=1)
            h_cell = self._cells(0.5 * (faces[:, :-1] + faces[:, 1:]))
        else:
            h_cell = self._cells(h)
        t_cell = water.temperature(h_cell)
        a = float(rod.doppler_weight)
        centre, surface = self._cells(fields["Tfi"]), self._cells(fields["Tfo"])
        average = fields["Trad"][:, :, :self.fuel_nodes] @ self._node_area["mean"]
        self.last["fields"] = fields
        self.last["pressure_drop"] = fields["p_inlet"] - fields["p_outlet"]
        self.last["mass_flow_inlet"] = -fields["flow_inlet"]
        self.last["mass_flow_outlet"] = fields["flow_outlet"]
        self.last["wall_superheat"] = (float(np.max(fields["Tco"])) - water.t_high
                                       if water.saturated else float("nan"))
        return dict(
            fuel_temperature=(1.0 - a) * centre + a * surface,
            coolant_temperature=t_cell,
            coolant_density=water.density(t_cell),
            outlet_enthalpy_rise=h[:, -1] - h_in,
            fuel_temperature_average=self._cells(average),
            fuel_temperature_centre=centre,
            fuel_temperature_surface=surface,
            clad_temperature_inner=self._cells(fields["Tci"]),
            clad_temperature_outer=self._cells(fields["Tco"]),
            heat_transfer_coefficient=1.0 / self._cells(1.0 / fields["htc"]),
            outlet_temperature=t[:, -1].copy(),
        )

    # ---- what the contract asks for -----------------------------------------------------
    def _check_inputs(self, inputs: dict) -> None:
        self._check_inlet(inputs["inlet_temperature"])

    def _solve_steady(self, inputs: dict):
        self._check_inputs(inputs)
        self.last = {}
        state, history = self._state, []
        for _ in range(self.steady_max_runs):
            run, times = self._run(state, inputs, dt=self.steady_time_step,
                                   steps=self.steady_steps, outer=self.steady_outer, keep_last=3)
            t0 = time.perf_counter()
            with self._marking(run):
                levels = [self._read(os.path.join(run, name, REGION)) for name in times]
                changes = [max(float(np.max(np.abs(b[k] - a[k]))) for k in ("T", "Trad"))
                           for a, b in zip(levels[:-1], levels[1:])]
                history.append(changes)
                done = changes[-1] <= self.steady_tolerance
                outputs = self._derive(levels[-1], inputs) if done else None
            state = self._finish(run, times[-1], "steady")
            self.last["seconds_files"] += time.perf_counter() - t0
            self.last["steady_changes"] = history
            if done:
                return state, outputs
        raise ThermalSolveError(
            f"{self.name}: no steady state in {self.steady_max_runs} runs of "
            f"{self.steady_steps} pseudo-time steps with {self.steady_outer} outer iterations: "
            f"the largest temperature changes over the last two steps of each run were "
            f"{history} K (tolerance {self.steady_tolerance} K)")

    def _step(self, state, inputs: dict, dt: float):
        if state is None:
            raise ThermalSolveError(f"{self.name}: no state to continue from")
        self._check_inputs(inputs)
        self.last = {}
        steps = max(1, int(math.ceil(dt / self.max_time_step * (1.0 - 1e-12))))
        run, times = self._run(state, inputs, dt=dt / steps, steps=steps,
                               outer=self.transient_outer, keep_last=1)
        t0 = time.perf_counter()
        with self._marking(run):
            outputs = self._derive(self._read(os.path.join(run, times[0], REGION)), inputs)
        new = self._finish(run, times[0], "transient")
        self.last["seconds_files"] += time.perf_counter() - t0
        return new, outputs

    # ---- checkpoint as bytes --------------------------------------------------------------
    def checkpoint_fingerprint(self) -> dict:
        return dict(super().checkpoint_fingerprint(), axial_refinement=self.refinement,
                    fuel_nodes=self.fuel_nodes, guard_cell=self.guard_cell,
                    pressure_level=self.pressure_level)

    def state_to_bytes(self, snapshot: dict | None = None) -> bytes:
        """The checkpoint with the files of the state folder packed into it."""
        snap = dict(self.save_state() if snapshot is None else snapshot)
        state = snap.get("_state")
        if state is not None:
            files = {}
            for name in state.files():
                with open(os.path.join(state.path, name), "rb") as f:
                    files[name] = zlib.compress(f.read(), 1)
            snap["_state"] = dict(genfoam_state=1, kind=state.kind, files=files)
        return checkpoint_to_bytes(snap, self.checkpoint_fingerprint())

    def state_from_bytes(self, data: bytes) -> dict:
        """The checkpoint of :meth:`state_to_bytes`, its files unpacked into a
        new state folder of this participant."""
        snap = checkpoint_from_bytes(data, self.checkpoint_fingerprint(), np)
        packed = snap.get("_state")
        if packed is not None:
            if not isinstance(packed, dict) or packed.get("genfoam_state") != 1:
                raise ValueError("not a checkpoint of a GeN-Foam participant")
            path = self._new_folder("state")
            for name, blob in packed["files"].items():
                if os.path.basename(name) != name:
                    raise ValueError(f"checkpoint with a file name {name!r}")
                with open(os.path.join(path, name), "wb") as f:
                    f.write(zlib.decompress(blob))
            snap["_state"] = GeNFoamState(path, packed["kind"], keep=self.keep_states)
        return snap

    def describe(self) -> dict:
        return dict(super().describe(), axial_refinement=self.refinement,
                    fuel_nodes=self.fuel_nodes, coolant=self.coolant, gravity=self.gravity,
                    effective_cladding=self.effective_cladding,
                    axial_conduction=self.axial_conduction, guard_cell=self.guard_cell,
                    pressure_level=self.pressure_level, max_time_step=self.max_time_step,
                    transient_outer=self.transient_outer, steady_tolerance=self.steady_tolerance,
                    solid_constants={k: v for k, v in self._solids.items()
                                     if k not in ("reference", "replaced")},
                    solid_reference_temperature=dict(self._solids["reference"]),
                    water_table=dict(step=self.water.step, low=self.water.t_low,
                                     high=self.water.t_high, knots=self.water.n_knots))
