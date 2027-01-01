"""NEACRP 3-D PWR rod-ejection benchmark (cases A1, A2, B1, B2, C1, C2).

H. Finnemann and A. Galati, "NEACRP 3-D LWR core transient benchmark, final
specifications", NEACRP-L-335 (Revision 1), 1992: a 157-assembly PWR at hot
zero power (A1, B1, C1) or full power (A2, B2, C2), two neutron groups, six
delayed families, cross sections that depend on boron, fuel temperature,
moderator temperature and coolant density, and one control rod ejected in
0.1 s. This module is the neutronics side: the data, the core model on
GARNET's uniform Cartesian grid, the cross sections as a function of the
thermal fields, and the hooks a coupled calculation needs (power edit, channel
layout, thermal problem, critical boron search, transient set-up).

Data. Every number comes from ``data/neacrp_pwr.json``, which
``tools/neacrp_from_komodo.py`` writes from the sample inputs of the nodal
code KOMODO (https://github.com/imronuke/KOMODO, MIT licence, tree dec8c463).
The report itself was not available: KOMODO's inputs are its author's
transcription, and the rules below are the ones KOMODO's source applies
(``mod_xsec.f90``). vv/verification/th-coupling/neacrp-neutronics.md lists
what could be compared with public documents.

Cross sections of a composition c (1/cm; kappa*Sigma_f in J/cm)::

    X = base_c + dB_c (B - 1200.2 ppm) + dTf_c (sqrt(Tf) - sqrt(891.45 K))
        + dTm_c (Tm - 579.75 K) + drho_c (rho - 0.7125 g/cm^3)
        + rodded fraction * rod_c

for the transport cross section, absorption, nu*fission, kappa*fission and
the scattering matrix; then, in a column that holds a control rod, negative
absorption, fission and scattering values are set to zero (this only acts on
the fission entries of the axial reflector); then D = 1/(3 Sigma_tr).

Geometry. Assemblies of 21.606 cm; 18 axial layers (30 cm reflector, fuel
layers of 7.7, 11, 15, ten of 30, 12.8, 12.8 and 8 cm, 30 cm reflector), in
total 427.3 cm; fuel from 30 to 397.3 cm. The lowest fuel layer has its own
composition map. A rod at s steps has its tip at 37.7 + 1.5942237 s cm above
the model bottom, and every part of its column above the tip is rodded,
including the top reflector (at 228 steps the tip is at 401.18 cm).

Model on the uniform grid, and the choices made here:

- Radial cells: ``refine`` per 10.803 cm (half an assembly). Axial cells:
  ``nz`` equal cells over 427.3 cm. The grid is uniform, so the planes at 30,
  37.7 and 397.3 cm and the rod tips fall inside cells. Such a cell gets the
  volume average of the cross sections of its parts (each part with its own
  composition, rod increment and zero clipping; Sigma_tr is averaged and D
  formed from the average), which is KOMODO's rule for the node that holds a
  rod tip. With nz = 57 m (7.4965/m cm) the planes at 30 and 397.3 cm are
  0.014 cm from a cell face and the one at 37.7 cm 0.22 cm: those meshes are
  nearly conforming and are the recommended ones.
- Mesh error (case A1, nz = 57, against the limit of the radial refinement):
  critical boron +35, +12 and +3.5 ppm and static rod worth -8.7, -3.0 and
  -1.0 % for refine = 2, 4 and 8. The cells have to be small against the
  thermal diffusion length (2.2 to 2.5 cm), which a nodal method does not
  need: refine = 4 is the affordable mesh, refine = 8 the one for results that
  depend on the margin to prompt criticality.
- One material for each (assembly, axial cell): fields given on the grid are
  averaged over the radial cells of an assembly.
- Quarter core for series A and B (the ejected rods keep the symmetry), half
  core for series C (one peripheral rod on a symmetry axis). The core centre
  is at the grid origin; grid x is KOMODO's x (west to east), grid y runs from
  KOMODO's north row southward, i.e. the model is KOMODO's mirrored in y.
- Boundaries, as KOMODO's inputs give them (codes 0 and 2): reflective on the
  symmetry planes, zero flux on the outer surface of the reflector (radially on
  its staircase, and at the bottom and top). GARNET's "zero-flux" puts the
  zero on the cell face, as a nodal code does. The positions outside the
  staircase are excised (``active``), with ``mask_bc="zero-flux"``.
- Thermal state without fields: zero-power cases use the inlet temperature
  for fuel and moderator and the coolant density at the inlet, by default the
  value of KOMODO's water table (753.43 kg/m^3 at 559.15 K); full-power cases
  use the reference values of the cross-section formula.
- Axial reflector: its cross sections depend on the coolant density. KOMODO
  gives the bottom reflector the inlet density and the top reflector the
  outlet density of its channel. Here a reflector cell that receives no value
  (not finite, or not positive) takes the value of the nearest cell of its
  column that has one, which is the same at zero power.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..backend import asnumpy
from ..diffusion_stepper import DiffusionTransientStepper
from ..grid import Grid
from ..materials import Kinetics, Material
from ..power import power_density
from ..solver import DiffusionEigenSolver
from ..steady_steppers import EigenStepper, SteadyStepInfo

DATA_FILE = Path(__file__).parent / "data" / "neacrp_pwr.json"
CASES = ("A1", "A2", "B1", "B2", "C1", "C2")
FIELDS = ("fuel_temperature", "coolant_temperature", "coolant_density")
#: default eigenvalue tolerances of the model's own solves
EIGEN_KWARGS = dict(tol_k=1e-8, tol_source=1e-6)
#: default options of the transient stepper (see ``transient_stepper``)
TRANSIENT_KWARGS = dict(step_solver="monolithic", tol_step=1e-8)
#: tolerances of the steady state a transient starts from: what is left of the
#: eigenvalue iteration shows as a drift of the power (1.2e-6 in 0.2 s with
#: tol_source 1e-6, 1.5e-7 with 1e-8, case A1 without rod motion)
TRANSIENT_STEADY_KWARGS = dict(tol_k=1e-10, tol_source=1e-8)

#: Published results, each with the document it was read in. The reference
#: solution was first taken second-hand (the 2022 table named below); on
#: 2026-12-31 the results report itself, NEA/NSC/DOC(93)25, was read on a scan,
#: by two readers independently: it prints every value below except
#: 'k_at_567.7_ppm_vacuum' with the same digits. The comparison is in
#: vv/verification/th-coupling/neacrp-neutronics.md. "Final" values are at 5 s.
REFERENCES: dict = {
    "sources": {
        "reference_solution": (
            "H. Finnemann, H. Bauer, A. Galati and R. Martinelli, 'Results of LWR "
            "Core Transient Benchmarks', NEA/NSC/DOC(93)25, October 1993: the "
            "reference solution (PANTHER, 4 radial nodes per assembly, 16 axial), "
            "Tables 3.1 and 3.2 and the rows 'REF.SOL.' of Tables 5.1 to 5.11: "
            "https://www.oecd-nea.org/science/docs/1993/nsc-doc93-25.pdf. "
            "'rod_worth_pcm' and 'time_of_max_power_s' are those of Table 3.1 and "
            "Table 3.2; until 2026-12-31 they held the rounded rows of Tables 5.4 and 5.5 "
            "(822, 90, 831, 99, 958, 78 pcm for A1, A2, B1, B2, C1, C2; 0.52 s for B1 "
            "and 0.27 s for C1). First taken from NuScale Power, response to NRC "
            "RAI 9936 on TR-0716-50350 'Rod Ejection Accident Methodology', 2022, "
            "Table A-1, column 'NEACRP', which has the same values, these two entries "
            "in their rounded form: "
            "https://www.nrc.gov/docs/ML2225/ML22257A188.pdf"),
        "peaking_factor": (
            "F_Q of Table 3.1 of NEA/NSC/DOC(93)25, which Table 5.2 calls the "
            "nodal power peaking factor. First taken from T. M. Sembiring, "
            "S. Pinem and P. H. Liem, J. Tek. Reaktor Nukl. Tri Dasa Mega 17(3), "
            "2015, 141-148, Table 2, reference column, which has the same values: "
            "https://ejournal.brin.go.id/tridam/article/view/2331"),
        "k_at_567.7_ppm_vacuum": (
            "UNCONFIRMED: attributed to K. M. Kim and Y. S. Jung, arXiv:2610.36716, "
            "Table 5: case A1 at 567.7 ppm with a vacuum outer boundary, "
            "highest-order diffusion solution: https://arxiv.org/abs/2610.36716. No "
            "copy of this document was available to check the citation or the value; "
            "no test uses it"),
        "komodo_critical_boron": (
            "KOMODO's own critical boron, fixed in its transient inputs (%BCON); "
            "data/neacrp_pwr.json, cases[case]['komodo_boron']"),
    },
    "critical_boron_ppm": dict(A1=567.7, A2=1160.6, B1=1254.6, B2=1189.4, C1=1135.3, C2=1160.6),
    "rod_worth_pcm": dict(A1=821.8, A2=89.5, B1=831.0, B2=99.1, C1=958.0, C2=78.1),
    "max_power_percent": dict(A1=117.9, A2=108.0, B1=244.1, B2=106.3, C1=477.3, C2=107.1),
    "time_of_max_power_s": dict(A1=0.56, A2=0.10, B1=0.517, B2=0.12, C1=0.268, C2=0.10),
    "final_power_percent": dict(A1=19.6, A2=103.5, B1=32.0, B2=103.8, C1=14.6, C2=103.0),
    "final_doppler_temperature_C": dict(A1=324.3, A2=554.6, B1=349.9, B2=552.0,
                                        C1=315.9, C2=553.5),
    "final_centreline_temperature_C": dict(A1=673.3, A2=1691.8, B1=559.8, B2=1588.1,
                                           C1=676.1, C2=1733.5),
    "final_outlet_temperature_C": dict(A1=293.1, A2=324.6, B1=297.6, B2=324.7,
                                       C1=291.5, C2=324.5),
    # "nodal power peaking factor" of the initial state (F_Q of the report's
    # Table 3.1, which has it for all six cases; the report does not define
    # it further). Compared here with ``peaking()["nodal"]``: the largest
    # (assembly, axial layer) power density over the core mean.
    "peaking_factor": dict(C1=2.187, C2=2.221),
    "k_at_567.7_ppm_vacuum": dict(A1=0.999291),
}


@lru_cache(maxsize=1)
def load_data() -> dict:
    """The benchmark data file as a dictionary (read once)."""
    with open(DATA_FILE, encoding="utf-8") as f:
        return json.load(f)


def _pack(table, groups, has_chi=False):
    """(compositions, 4 G + G^2): Sigma_tr, Sigma_a, nu Sigma_f, kappa Sigma_f
    and the scattering matrix row by row (from, to)."""
    t = np.asarray(table, dtype=float)
    first = 5 if has_chi else 4
    return np.concatenate([t[:, :, 0].reshape(len(t), -1), t[:, :, 1].reshape(len(t), -1),
                           t[:, :, 2].reshape(len(t), -1), t[:, :, 3].reshape(len(t), -1),
                           t[:, :, first:first + groups].reshape(len(t), -1)], axis=1)


def _overlap(lo, hi, a, b):
    """Length of [lo, hi] inside [a, b] (arrays broadcast)."""
    return np.clip(np.minimum(hi, b) - np.maximum(lo, a), 0.0, None)


class NEACRPProblem:
    """One case of the benchmark on a uniform grid.

    case     : "A1" ... "C2".
    refine   : radial cells per 10.803 cm (half an assembly).
    nz       : axial cells over the 427.3 cm of the model.
    boron    : ppm; default the value KOMODO's transient input fixes (its own
               critical boron), to be replaced by a search on this mesh.
    bank_steps : steps of each bank; default the case's initial positions.
    geometry : "quarter" or "half"; default "quarter" for series A and B and
               "half" for series C (which has no quarter symmetry). Series A
               and B can be built on the half core, where bank 8 then follows
               bank 3, whose position it is in the symmetric core.
    inlet_density : kg/m^3, the coolant density of the zero-power state;
               default KOMODO's water table at the inlet temperature.
    outer_bc : the law on the outer surface of the reflector; default the
               benchmark's "zero-flux". "vacuum" (zero incoming current) is
               there to compare with solutions computed that way.
    position : (row, column) of one fuel assembly in the map of ``geometry``
               (row 0 is the symmetry row, column 0 the symmetry column of the
               quarter core). The model is then that assembly alone, whole,
               with its axial reflectors and its rod, reflective on its four
               sides, at the rated power of one assembly (the core's divided
               by its 157 fuel assemblies). See :func:`build_neacrp_assembly`.

    Attributes: ``grid``, ``bc``, ``active``, ``mask_bc`` (for the solvers);
    ``boron``, ``bank_steps`` (the state ``problem_at`` uses, both may be
    assigned); ``power`` (W, the model's share at the case's power level);
    ``column`` (nx, ny) index of the (assembly) column of each radial cell,
    -1 outside the model; ``channel`` (nx, ny) channel number, -1 outside the
    fuel; ``channel_fraction`` (n_channels,) the part of each assembly inside
    the model; ``heated_bottom``, ``heated_top`` (cm).

    th_split : thermal channels per assembly side (default 1, one channel for
               each assembly). With ``th_split`` = s > 1 the thermal problem
               has s x s channels for each assembly (``th_channel``,
               ``th_n_channels``, ``th_channel_fraction``, ``th_assembly_channel``);
               the cross sections stay one per (assembly, axial cell), from
               the fields averaged over the assembly's cells, and the power
               edits (``layer_power``, ``peaking``) stay per assembly. With
               s = 1 the ``th_`` arrays are the assembly ones.
    """

    def __init__(self, case: str = "A1", refine: int = 2, nz: int = 57, *,
                 boron: float | None = None, bank_steps=None,
                 geometry: str | None = None, inlet_density: float | None = None,
                 outer_bc: str | None = None, position=None, th_split: int = 1):
        data = load_data()
        if case not in data["cases"]:
            raise ValueError(f"case must be one of {CASES}, got {case!r}")
        spec = data["cases"][case]
        geometry = spec["geometry"] if geometry is None else geometry
        if geometry not in ("quarter", "half"):
            raise ValueError("geometry must be 'quarter' or 'half'")
        if geometry == "quarter" and spec["geometry"] == "half":
            raise ValueError(f"case {case} has no quarter-core symmetry")
        if int(refine) < 1 or int(nz) < 4:
            raise ValueError("refine must be at least 1 and nz at least 4")
        self.case, self.geometry = case, geometry
        self.refine, self.nz = int(refine), int(nz)
        self.data, self.spec = data, spec
        geom = data["geometry"][geometry]
        self.groups = G = int(data["groups"])

        # ---- cross-section tables, one row per composition -------------------
        xs = data["xs"]
        self._base = _pack(xs["base"], G, has_chi=True)
        self._rod = _pack(xs["rod"]["table"], G)
        self._d_boron = _pack(xs["boron"]["table"], G)
        self._d_tf = _pack(xs["fuel_temperature"]["table"], G)
        self._d_tm = _pack(xs["moderator_temperature"]["table"], G)
        self._d_rho = _pack(xs["coolant_density"]["table"], G)
        self.boron_reference = float(xs["boron"]["reference"])
        self.tf_reference = float(xs["fuel_temperature"]["reference"])
        self.tm_reference = float(xs["moderator_temperature"]["reference"])
        self.rho_reference = 1000.0 * float(xs["coolant_density"]["reference"])   # kg/m^3
        chi = np.asarray(xs["base"], dtype=float)[:, :, 4]
        if not np.all(chi == chi[0]):
            raise ValueError("the model assumes one fission spectrum for all compositions")
        self.chi = chi[0].copy()
        fissile = self._base[:, 2 * G:3 * G].sum(axis=1) > 0.0

        # ---- one assembly alone, if asked ----------------------------------------
        self.position = None
        if position is not None:
            row, col = (int(v) for v in position)
            full = np.asarray(geom["planar"], dtype=int)
            if not (0 <= row < full.shape[1] and 0 <= col < full.shape[2]):
                raise ValueError(f"position {position} is outside the {geometry}-core map")
            pitch = max(max(geom["x_size"]), max(geom["y_size"]))
            fuel = np.any([(p > 0) & fissile[np.maximum(p, 1) - 1] for p in full], axis=0)
            if not fuel[row, col]:
                raise ValueError(f"position {position} holds no fuel")
            # fuel assemblies of the whole map, counting the cut ones by their part
            share = np.outer(np.asarray(geom["y_size"])[::-1], geom["x_size"]) / pitch**2
            assemblies_in_map = float((share * fuel).sum())
            geom = dict(geom, x_size=[pitch], y_size=[pitch],
                        planar=full[:, row:row + 1, col:col + 1].tolist(),
                        bank_map=[[geom["bank_map"][row][col]]],
                        boundary=dict(geom["boundary"], west=2, east=2, north=2, south=2))
            self.position = (row, col)

        # ---- radial layout -----------------------------------------------------
        # KOMODO lists the y sizes from south to north but the map rows from the
        # north row down; grid y follows the map rows, hence the reversal.
        x_size, y_size = np.asarray(geom["x_size"]), np.asarray(geom["y_size"])[::-1]
        self.pitch = float(max(x_size.max(), y_size.max()))
        self.node = 0.5 * self.pitch
        planar = np.asarray(geom["planar"], dtype=int)          # (maps, rows, columns)
        inside = planar[0] != 0
        if any(np.any((p != 0) != inside) for p in planar):
            raise ValueError("the planar maps do not share one outline")
        rows, cols = np.nonzero(inside)                         # row-major numbering
        self.n_columns = int(inside.sum())
        self.column_row, self.column_col = rows, cols
        col_of = -np.ones(inside.shape, dtype=int)
        col_of[inside] = np.arange(self.n_columns)
        nx = int(round(x_size.sum() / self.node)) * self.refine
        ny = int(round(y_size.sum() / self.node)) * self.refine
        self.grid = Grid((nx, ny, self.nz),
                         (float(x_size.sum()), float(y_size.sum()), float(sum(geom["z_size"]))))
        dx, dy, dz = self.grid.spacing
        ax = np.searchsorted(np.cumsum(x_size), (np.arange(nx) + 0.5) * dx)
        ay = np.searchsorted(np.cumsum(y_size), (np.arange(ny) + 0.5) * dy)
        self.column = col_of[ay[None, :], ax[:, None]]          # (nx, ny)
        self.active = np.broadcast_to((self.column >= 0)[:, :, None], self.grid.shape).copy()
        b = geom["boundary"]
        law = {0: "zero-flux", 1: "vacuum", 2: "reflective"}
        if outer_bc is not None:
            if outer_bc not in ("zero-flux", "vacuum"):
                raise ValueError("outer_bc must be 'zero-flux' or 'vacuum'")
            law[0] = law[1] = outer_bc
        # grid y runs from KOMODO's north row southward: y_lo is its north face
        self.bc = ((law[b["west"]], law[b["east"]]), (law[b["north"]], law[b["south"]]),
                   (law[b["bottom"]], law[b["top"]]))
        #: the law on the staircase faces of the excised positions
        self.mask_bc = law[0]

        # ---- axial zones: runs of layers that share a planar map ---------------
        z_edges = np.concatenate([[0.0], np.cumsum(geom["z_size"])])
        self.layer_edges = z_edges
        zones, start = [], 0
        layer_map = geom["planar_of_layer"]
        for k in range(1, len(layer_map) + 1):
            if k == len(layer_map) or layer_map[k] != layer_map[start]:
                zones.append((z_edges[start], z_edges[k], layer_map[start] - 1))
                start = k
        self.zones = zones
        self._zone_comp = [planar[p][inside] - 1 for _, _, p in zones]   # 0-based
        zone_fuel = np.array([fissile[c] for c in self._zone_comp])      # (zones, columns)
        is_fuel = zone_fuel.any(axis=0)
        heated = [z for z, f in zip(zones, zone_fuel) if f.any()]
        self.heated_bottom, self.heated_top = float(heated[0][0]), float(heated[-1][1])
        fuel_layers = (z_edges[:-1] >= self.heated_bottom - 1e-9) & \
                      (z_edges[1:] <= self.heated_top + 1e-9)
        #: faces (cm) of the benchmark's fuel layers, 17 values
        self.fuel_layer_edges = np.concatenate([z_edges[:-1][fuel_layers],
                                                [self.heated_top]])
        self.z_faces = np.arange(self.nz + 1) * dz
        self._parts = self._axial_parts(self.z_faces)

        # ---- channels: one for each fuel assembly position ---------------------
        chan_of_col = -np.ones(self.n_columns, dtype=int)
        chan_of_col[is_fuel] = np.arange(int(is_fuel.sum()))
        self.channel_of_column = chan_of_col
        self.fuel_columns = np.nonzero(is_fuel)[0]
        self.n_channels = int(is_fuel.sum())
        self.channel = np.where(self.column >= 0, chan_of_col[np.maximum(self.column, 0)], -1)
        frac = (x_size[cols] / self.pitch) * (y_size[rows] / self.pitch)
        self.channel_fraction = frac[is_fuel]
        self.assembly_shape = inside.shape
        self._th_channels(int(th_split), x_size, y_size, ax, ay)

        # ---- rods -----------------------------------------------------------------
        rods = data["rods"]
        self.zero_step_position, self.step = float(rods["zero_step_position"]), float(rods["step"])
        self.max_steps = float(rods["max_steps"])
        self.n_banks = int(geom["n_banks"])
        self.bank_of_column = np.asarray(geom["bank_map"], dtype=int)[inside]   # 0: none
        self.initial_bank_steps = self._bank_vector(spec["bank_steps"])
        self.bank_steps = (self.initial_bank_steps.copy() if bank_steps is None
                           else self._bank_vector(bank_steps))
        self.ejected_bank = int(spec["ejected_bank"])            # 1-based
        self.ejection = dict(spec["ejection"])

        # ---- state and constants ---------------------------------------------------
        self.boron = float(spec["komodo_boron"] if boron is None else boron)
        # the card's power belongs to the case's own geometry (quarter or half core)
        self.rated_power = float(spec["model_power"]) * (
            2.0 if geometry == "half" and spec["geometry"] == "quarter" else 1.0)
        if self.position is not None:
            self.rated_power /= assemblies_in_map
        self.percent_power = float(spec["percent_power"])
        self.power = self.rated_power * self.percent_power / 100.0
        self.zero_power = self.percent_power < 1.0
        card = data["thermal"]["card"]
        self.inlet_temperature = float(card["inlet_temperature"])
        self.inlet_density = (self._komodo_density(self.inlet_temperature)
                              if inlet_density is None else float(inlet_density))
        kin = data["kinetics"]
        self.kinetics = Kinetics(velocities=kin["velocity"], beta=kin["beta"],
                                 decay=kin["decay"])
        self._column_flat = self.column.reshape(-1)
        self._cache = None

    # ------------------------------------------------------------------ helpers
    def _th_channels(self, split, x_size, y_size, ax, ay):
        """The thermal channels: ``split`` x ``split`` for each fuel assembly
        (default 1: the assembly channels themselves, the same arrays).

        A thermal channel of a split assembly covers a square of side
        ``pitch / split`` of the full assembly's lattice; the part of an
        assembly cut by a symmetry plane holds the squares on its side of it.
        Each square must hold whole grid cells (``2 refine`` divisible by
        ``split``). Channels are numbered assembly by assembly (in the order of
        ``channel``), inside an assembly row by row of the squares; a square
        outside the model has no channel. ``th_channel_fraction`` is the part
        of a full assembly a channel covers (its cells' area over the
        assembly's), so rods, flow area and mass flow are divided evenly."""
        if split < 1:
            raise ValueError("th_split must be at least 1")
        self.th_split = split
        self.th_assembly_channel = np.arange(self.n_channels)
        if split == 1:
            self.th_channel = self.channel
            self.th_n_channels = self.n_channels
            self.th_channel_fraction = self.channel_fraction
            self.th_sub = [(0, 0)] * self.n_channels
            return
        if (2 * self.refine) % split:
            raise ValueError(f"th_split {split} must divide 2 refine = {2 * self.refine}")
        dx, dy = self.grid.spacing[:2]
        nx, ny = self.grid.shape[:2]
        side = self.pitch / split
        cells = []
        for size, n, d, a in ((x_size, nx, dx, ax), (y_size, ny, dy, ay)):
            hi = np.cumsum(size)
            if np.any(size[1:] < self.pitch - 1e-9):
                raise ValueError("th_split > 1 needs every cut assembly in the first row "
                                 "and column (on the symmetry planes)")
            # offset of the cell centre from the lower edge of its full assembly
            local = (np.arange(n) + 0.5) * d - (hi[a] - self.pitch)
            cells.append(np.floor(local / side + 1e-9).astype(int))
        sx, sy = cells
        sub = np.where(self.channel >= 0, sx[:, None] * split + sy[None, :], -1)   # (nx, ny)
        key = np.where(self.channel >= 0, self.channel * split * split + sub, -1)
        used = np.unique(key[key >= 0])
        number = -np.ones(self.n_channels * split * split, dtype=int)
        number[used] = np.arange(used.size)
        self.th_channel = np.where(key >= 0, number[np.maximum(key, 0)], -1)
        self.th_n_channels = int(used.size)
        self.th_assembly_channel = used // (split * split)
        counts = np.bincount(self.th_channel[self.th_channel >= 0], minlength=used.size)
        self.th_channel_fraction = counts * (dx * dy) / self.pitch ** 2
        self.th_sub = [(int(s // split), int(s % split)) for s in used % (split * split)]

    def _axial_parts(self, z_faces):
        """For axial cells bounded by ``z_faces``: the lower end, upper end and
        length of the part of each cell in each zone, (zones, cells) each."""
        z = np.asarray(z_faces, dtype=float)
        lo = np.array([np.maximum(z[:-1], a) for a, _, _ in self.zones])
        hi = np.array([np.minimum(z[1:], b) for _, b, _ in self.zones])
        return lo, hi, np.clip(hi - lo, 0.0, None), np.diff(z)

    def _bank_vector(self, steps):
        steps = np.asarray(steps, dtype=float).reshape(-1)
        if steps.size == self.n_banks - 1 and self.geometry == "half":
            steps = np.append(steps, steps[2])       # bank 8 sits on a bank-3 position
        if steps.size != self.n_banks:
            raise ValueError(f"{self.n_banks} bank positions expected, got {steps.size}")
        if np.any(steps < 0.0) or np.any(steps > self.max_steps):
            raise ValueError(f"bank positions must lie in [0, {self.max_steps:g}] steps")
        return steps.copy()

    def _komodo_density(self, temperature):
        """kg/m^3 from KOMODO's water table (linear in temperature here; the
        table is tabulated every 10 K)."""
        rows = np.asarray(self.data["thermal"]["komodo_source"]["water_table"]["rows"])
        return 1000.0 * float(np.interp(temperature, rows[:, 0], rows[:, 1]))

    def rod_tip_height(self, steps):
        """Height (cm above the model bottom) of the tip of a rod at ``steps``."""
        return self.zero_step_position + np.asarray(steps, dtype=float) * self.step

    def reference_state(self) -> dict:
        """Uniform values used where no field is given: the inlet state for a
        zero-power case, the reference of the cross-section formula for a
        full-power case. K, K, kg/m^3."""
        if self.zero_power:
            return dict(fuel_temperature=self.inlet_temperature,
                        coolant_temperature=self.inlet_temperature,
                        coolant_density=self.inlet_density)
        return dict(fuel_temperature=self.tf_reference,
                    coolant_temperature=self.tm_reference,
                    coolant_density=self.rho_reference)

    def reference_fields(self) -> dict:
        """The reference state as fields on the grid (what a thermal solver
        would return if it reproduced it)."""
        return {k: np.full(self.grid.shape, v) for k, v in self.reference_state().items()}

    def column_fields(self, inputs=None) -> dict:
        """Each field as (columns, nz): the mean over the radial cells of an
        assembly; a cell without a value (missing field, not finite, or not
        positive) takes the nearest valid cell of its column, else the
        reference value."""
        ref = self.reference_state()
        nz = self.nz
        sel = self._column_flat >= 0
        cols = self._column_flat[sel]
        k = np.arange(nz)[None, :]
        out = {}
        for name in FIELDS:
            value = None if inputs is None else inputs.get(name)
            if value is None:
                out[name] = np.full((self.n_columns, nz), ref[name])
                continue
            a = np.asarray(asnumpy(value), dtype=float)
            if a.shape != self.grid.shape:
                raise ValueError(f"{name} has shape {a.shape}, the grid {self.grid.shape}")
            a = a.reshape(-1, nz)[sel]
            ok = np.isfinite(a) & (a > 0.0)
            num = np.zeros((self.n_columns, nz))
            den = np.zeros((self.n_columns, nz))
            np.add.at(num, cols, np.where(ok, a, 0.0))
            np.add.at(den, cols, ok.astype(float))
            valid = den > 0.0
            mean = np.where(valid, num / np.maximum(den, 1.0), ref[name])
            below = np.maximum.accumulate(np.where(valid, k, -1), axis=1)
            above = np.minimum.accumulate(np.where(valid, k, nz)[:, ::-1], axis=1)[:, ::-1]
            use_below = (below >= 0) & ((above >= nz) | (k - below <= above - k))
            pick = np.where(use_below, below, above)
            has = pick < nz
            filled = np.take_along_axis(mean, np.minimum(pick, nz - 1), axis=1)
            out[name] = np.where(valid, mean, np.where(has & (pick >= 0), filled, ref[name]))
        return out

    # ------------------------------------------------------------ cross sections
    def cross_sections(self, inputs=None, *, boron=None, bank_steps=None) -> np.ndarray:
        """(columns, nz, 4 G + G^2): Sigma_tr, Sigma_a, nu Sigma_f, kappa Sigma_f
        and the scattering matrix of every (assembly, axial cell)."""
        boron = self.boron if boron is None else float(boron)
        steps = self.bank_steps if bank_steps is None else self._bank_vector(bank_steps)
        f = self.column_fields(inputs)
        return self._cross_sections(f, boron, steps)

    def layer_cross_sections(self, z_faces=None, *, boron=None, bank_steps=None):
        """As :meth:`cross_sections`, on axial cells bounded by ``z_faces`` (cm;
        default the benchmark's 18 layers) at the uniform reference state: the
        data a nodal solver on the benchmark's own mesh needs."""
        z = self.layer_edges if z_faces is None else np.asarray(z_faces, dtype=float)
        boron = self.boron if boron is None else float(boron)
        steps = self.bank_steps if bank_steps is None else self._bank_vector(bank_steps)
        f = {k: np.full((self.n_columns, z.size - 1), v)
             for k, v in self.reference_state().items()}
        return self._cross_sections(f, boron, steps, self._axial_parts(z))

    def _cross_sections(self, f, boron, steps, parts=None):
        G = self.groups
        part_lo, part_hi, part_len, dz = self._parts if parts is None else parts
        d_tf = np.sqrt(f["fuel_temperature"]) - np.sqrt(self.tf_reference)
        d_tm = f["coolant_temperature"] - self.tm_reference
        d_rho = (f["coolant_density"] - self.rho_reference) / 1000.0     # g/cm^3
        d_b = boron - self.boron_reference
        rodded = self.bank_of_column > 0
        tip = np.where(rodded, self.rod_tip_height(steps[np.maximum(self.bank_of_column, 1) - 1]),
                       np.inf)
        out = np.zeros((self.n_columns, dz.size, self._base.shape[1]))
        clip = np.zeros(self._base.shape[1], dtype=bool)
        clip[G:] = True                               # everything but Sigma_tr
        clip = clip[None, None, :] & rodded[:, None, None]
        for s in range(len(self.zones)):
            ks = np.nonzero(part_len[s] > 0.0)[0]
            if ks.size == 0:
                continue
            c = self._zone_comp[s]
            x = (self._base[c][:, None, :] + self._d_boron[c][:, None, :] * d_b
                 + self._d_tf[c][:, None, :] * d_tf[:, ks, None]
                 + self._d_tm[c][:, None, :] * d_tm[:, ks, None]
                 + self._d_rho[c][:, None, :] * d_rho[:, ks, None])
            xr = x + self._rod[c][:, None, :]
            x = np.where(clip & (x < 0.0), 0.0, x)
            xr = np.where(clip & (xr < 0.0), 0.0, xr)
            lo, hi, length = part_lo[s][ks], part_hi[s][ks], part_len[s][ks]
            v = np.clip((hi[None, :] - np.maximum(lo[None, :], tip[:, None])) / length[None, :],
                        0.0, 1.0)
            out[:, ks, :] += (length / dz[ks])[None, :, None] * ((1.0 - v)[:, :, None] * x
                                                                 + v[:, :, None] * xr)
        return out

    def materials_at(self, inputs=None, *, boron=None, bank_steps=None):
        """``(materials, material_map)`` at the given fields, boron (ppm) and
        bank positions (steps); the model's own boron and positions where not
        given. Identical cross sections share one material. The same objects
        are returned while nothing changes."""
        boron = self.boron if boron is None else float(boron)
        steps = self.bank_steps if bank_steps is None else self._bank_vector(bank_steps)
        f = self.column_fields(inputs)
        key = (boron, steps.tobytes()) + tuple(f[name].tobytes() for name in FIELDS)
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        G = self.groups
        xs = self._cross_sections(f, boron, steps).reshape(-1, self._base.shape[1])
        uniq, inverse = np.unique(xs, axis=0, return_inverse=True)
        materials = [Material(diffusion=1.0 / (3.0 * row[:G]), sigma_a=row[G:2 * G],
                              nu_sigma_f=row[2 * G:3 * G], kappa_fission=row[3 * G:4 * G],
                              sigma_s=row[4 * G:].reshape(G, G), chi=self.chi)
                     for row in uniq]
        index = inverse.reshape(self.n_columns, self.nz)
        mmap = np.where(self.active, index[np.maximum(self.column, 0)], 0)
        self._cache = (key, (materials, mmap))
        return self._cache[1]

    def problem_at(self, inputs=None):
        """For :class:`~garnet.steady_steppers.EigenStepper`: the cross sections
        at ``inputs`` (cell fields ``fuel_temperature`` K, ``coolant_temperature``
        K, ``coolant_density`` kg/m^3 on the grid) with the model's boron and
        bank positions."""
        return self.materials_at(inputs)

    # ------------------------------------------------------------------- solvers
    def make_solver(self, materials, material_map):
        return DiffusionEigenSolver(self.grid, materials, material_map, bc=self.bc,
                                    device="cpu", active=self.active, mask_bc=self.mask_bc)

    def solve(self, inputs=None, *, boron=None, bank_steps=None, state0=None,
              adjoint=False, **eigen_kwargs):
        """One eigenvalue solve; returns ``(result, solver)``. ``state0``: a
        previous ``solver.state`` to start from."""
        solver = self.make_solver(*self.materials_at(inputs, boron=boron,
                                                      bank_steps=bank_steps))
        kw = {**EIGEN_KWARGS, **eigen_kwargs}
        if state0 is not None:
            kw["state0"] = state0
        result = solver.solve(adjoint=adjoint, **kw)
        if not result.converged:
            raise RuntimeError(f"NEACRP {self.case}: eigenvalue solve did not converge")
        return result, solver

    def eigen_stepper(self, *, eigen_kwargs=None, warm_start=True) -> EigenStepper:
        """The fixed-boron eigenvalue problem as a stepper with the three
        thermal fields as inputs and the power density (W/cm^3) as output."""
        return EigenStepper(self.problem_at, self.make_solver,
                            eigen_kwargs=dict(eigen_kwargs or EIGEN_KWARGS),
                            total_power=self.power, cell_volume=self.grid.cell_volume,
                            active=self.active, warm_start=warm_start)

    def critical_boron_stepper(self, **options) -> "CriticalBoronStepper":
        return CriticalBoronStepper(self, **options)

    def critical_boron(self, inputs=None, **options):
        """The boron (ppm) that makes k = 1 at the model's bank positions and
        the given fields; the model keeps it. Returns ``(boron, stepper)``."""
        stepper = CriticalBoronStepper(self, **options)
        for name, value in (inputs or {}).items():
            stepper.set_input(name, value)
        stepper.advance(1.0)
        return stepper.boron, stepper

    # --------------------------------------------------------------------- power
    def power_density(self, flux, materials=None, material_map=None, total_power=None):
        """W/cm^3 per cell from ``kappa Sigma_f . flux`` with the cross sections
        the flux was solved with (default: the model's current ones),
        integrating to ``total_power`` (default: the case's power)."""
        if materials is None:
            materials, material_map = self.materials_at()
        return power_density(flux, materials, material_map,
                             total_power=self.power if total_power is None else total_power,
                             cell_volume=self.grid.cell_volume, active=self.active)

    def layer_power(self, q, z_faces=None) -> np.ndarray:
        """(channels, layers) W: the power of each channel in the layers bounded
        by ``z_faces`` (cm above the model bottom; default the benchmark's 16
        fuel layers). A cell's power is placed in its part of the heated
        length, so the sum is the integral of ``q`` over the fuel columns."""
        z = self.fuel_layer_edges if z_faces is None else np.asarray(z_faces, dtype=float)
        q = np.asarray(asnumpy(q), dtype=float)
        sel = self.channel.reshape(-1) >= 0
        per_column = np.zeros((self.n_channels, self.nz))
        np.add.at(per_column, self.channel.reshape(-1)[sel], q.reshape(-1, self.nz)[sel])
        per_column *= self.grid.cell_volume                       # W per (channel, cell)
        lo = np.maximum(self.z_faces[:-1], self.heated_bottom)
        hi = np.minimum(self.z_faces[1:], self.heated_top)
        length = np.clip(hi - lo, 0.0, None)
        share = _overlap(lo[:, None], hi[:, None], z[None, :-1], z[None, 1:])
        share = share / np.where(length > 0.0, length, 1.0)[:, None]   # (nz, layers)
        return per_column @ share

    def assembly_power(self, q) -> np.ndarray:
        """Relative power of each fuel assembly (mean over the fuel 1), as the
        assembly map: rows from the symmetry row (KOMODO's north) southward,
        columns west to east; NaN where there is no fuel."""
        per_channel = self.layer_power(q, [self.heated_bottom, self.heated_top])[:, 0]
        rel = (per_channel / self.channel_fraction) / (per_channel.sum()
                                                       / self.channel_fraction.sum())
        out = np.full(self.assembly_shape, np.nan)
        out[self.column_row[self.fuel_columns], self.column_col[self.fuel_columns]] = rel
        return out

    def axial_power(self, q, z_faces=None) -> np.ndarray:
        """Relative axial power density of the core in the given layers (mean
        over the heated length 1)."""
        z = self.fuel_layer_edges if z_faces is None else np.asarray(z_faces, dtype=float)
        p = self.layer_power(q, z).sum(axis=0)
        return (p / np.diff(z)) / (p.sum() / (z[-1] - z[0]))

    def peaking(self, q, z_faces=None) -> dict:
        """Peaking factors: ``assembly`` (radial), ``axial``, and ``nodal``, the
        largest (assembly, layer) power density over the core mean, on the
        benchmark's fuel layers unless ``z_faces`` is given."""
        z = self.fuel_layer_edges if z_faces is None else np.asarray(z_faces, dtype=float)
        p = self.layer_power(q, z)
        dens = p / (self.channel_fraction[:, None] * np.diff(z)[None, :])
        mean = p.sum() / (self.channel_fraction.sum() * (z[-1] - z[0]))
        return dict(assembly=float(np.nanmax(self.assembly_power(q))),
                    axial=float(self.axial_power(q, z).max()),
                    nodal=float(dens.max() / mean))

    # ------------------------------------------------------------ thermal problem
    def thermal_problem(self, n_cells: int | None = None, z_faces=None, *,
                        fuel_rings: int = 10, clad_rings: int = 2):
        """The benchmark's thermal problem as a :class:`garnet.th.ThermalProblem`:
        one channel for each fuel assembly position, numbered as ``channel``,
        rods, flow area and mass flow scaled by ``channel_fraction`` (with
        ``th_split`` > 1: ``th_split``^2 channels for each assembly, numbered
        as ``th_channel`` and scaled by ``th_channel_fraction``; map them with
        ``ChannelMap.from_grid(grid, model.th_channel, ...)``).

        The axial mesh covers the heated length, from ``heated_bottom`` (30 cm
        above the model bottom, where its z = 0 is) to ``heated_top``: the
        benchmark's 16 fuel layers by default, ``n_cells`` equal cells, or
        ``z_faces`` (m, from 0).

        Where each number comes from (KOMODO: its %THER card or its source,
        see ``data/neacrp_pwr.json``, block ``thermal``): pellet radius, gap,
        cladding thickness, pin pitch, 264 fuel pins, assembly mass flow,
        inlet temperature and direct-heating fraction from the card; gap
        conductance 1e4 W/(m^2 K), Doppler weight 0.7, fuel and cladding
        conductivity and specific-heat laws and densities from ``mod_th.f90``;
        15.5 MPa from the name of its water table. Flow area per fuel pin
        ``pitch^2 - pi d^2 / 4`` and hydraulic diameter ``d ((4/pi)(pitch/d)^2
        - 1)`` as ``mod_io.f90`` defines them: the 25 guide-tube cells of an
        assembly carry no flow and no perimeter in this definition.
        """
        from ..th import Rod, Solid, Table, ThermalProblem
        th = self.data["thermal"]
        card, src = th["card"], th["komodo_source"]["constants"]
        if z_faces is not None:
            z = np.asarray(z_faces, dtype=float)
        elif n_cells is not None:
            z = np.linspace(0.0, (self.heated_top - self.heated_bottom) / 100.0, int(n_cells) + 1)
        else:
            z = (self.fuel_layer_edges - self.heated_bottom) / 100.0
        rf, gap, clad = card["fuel_radius"], card["gap_width"], card["clad_thickness"]
        pitch, d = card["pin_pitch"], 2.0 * (rf + gap + clad)
        rho_f, rho_c = src["fuel_density"]["value"], src["clad_density"]["value"]
        lo, hi = 273.15, 3273.15
        fuel = Solid(
            conductivity=Table.from_function(lambda t: 1.05 + 2150.0 / (t - 73.15), lo, hi),
            volumetric_heat_capacity=Table.from_function(
                lambda t: rho_f * (162.3 + 0.3038 * t - 2.391e-4 * t**2 + 6.404e-8 * t**3),
                lo, hi))
        cladding = Solid(
            conductivity=Table.from_function(
                lambda t: 7.51 + 2.09e-2 * t - 1.45e-5 * t**2 + 7.67e-9 * t**3, lo, hi),
            volumetric_heat_capacity=Table.from_function(
                lambda t: rho_c * (252.54 + 0.11474 * t), lo, hi))
        rod = Rod(fuel_radius=rf, gap_width=gap, clad_thickness=clad, fuel=fuel, clad=cladding,
                  gap_conductance=src["gap_conductance"]["value"],
                  doppler_weight=src["doppler_weight"]["value"],
                  direct_fraction=card["direct_fraction"],
                  fuel_rings=fuel_rings, clad_rings=clad_rings)
        n_rods = card["fuel_pins"] * self.th_channel_fraction
        r0, c0 = self.position or (0, 0)           # names count rows and columns of the core map
        names = tuple(f"r{r0 + r + 1}c{c0 + c + 1}"
                      for r, c in zip(self.column_row[self.fuel_columns],
                                      self.column_col[self.fuel_columns]))
        if self.th_split > 1:                      # x and y index of the square in its assembly
            names = tuple(f"{names[a]}s{i}{j}"
                          for a, (i, j) in zip(self.th_assembly_channel, self.th_sub))
        return ThermalProblem(
            z_faces=z, n_rods=n_rods,
            flow_area=n_rods * (pitch**2 - 0.25 * np.pi * d**2),
            hydraulic_diameter=np.full(self.th_n_channels,
                                       d * ((4.0 / np.pi) * (pitch / d)**2 - 1.0)),
            mass_flow=card["assembly_mass_flow"] * self.th_channel_fraction,
            inlet_temperature=np.full(self.th_n_channels, card["inlet_temperature"]),
            pressure=th["komodo_source"]["pressure"]["value"], rod=rod, names=names)

    # ------------------------------------------------------------------ transient
    def bank_steps_at(self, t: float) -> np.ndarray:
        """Bank positions at time ``t`` (s): the ejected bank moves at constant
        speed from its start time to its final position (KOMODO's %EJCT card;
        0.1 s for the full travel of each case), the others stay."""
        steps = self.initial_bank_steps.copy()
        i, e = self.ejected_bank - 1, self.ejection
        moved = e["speed"] * max(float(t) - e["start"], 0.0)
        steps[i] = min(e["final_steps"], steps[i] + moved) if e["final_steps"] >= steps[i] \
            else max(e["final_steps"], steps[i] - moved)
        return steps

    def ejected_bank_steps(self) -> np.ndarray:
        """Bank positions with the ejected rod at its final position."""
        return self.bank_steps_at(np.inf)

    def transient_problem_at(self, t: float, inputs=None):
        """For ``DiffusionTransientStepper.set_problem(fn, with_inputs=True)``:
        the cross sections at time ``t`` with the rod where the ejection puts
        it and the fields of ``inputs``."""
        return self.materials_at(inputs, bank_steps=self.bank_steps_at(t))

    def transient_stepper(self, *, steady_kwargs=None, **options) -> "NEACRPTransientStepper":
        """The rod ejection as a :class:`~garnet.diffusion_stepper.
        DiffusionTransientStepper` (six delayed families, the model's boron,
        thermal fields through ``set_input``). ``options``: the transient
        solve options (``time_scheme``, ``tol_step``, ...). Call
        ``initialize(dt)`` and then ``advance(dt)``; ``power_density()`` is
        the edit in W/cm^3.

        Defaults: ``step_solver="monolithic"`` and ``tol_step=1e-8``. The
        fixed-point step solver does not converge within its 200 sweeps once
        the rod worth approaches the delayed fraction (case A1, 5 ms steps,
        tol_step 1e-6 and 1e-7: stopped at t = 0.075 s and 0.06 s)."""
        from ..transient import TransientSolver
        solver = TransientSolver(self.grid, None, self.kinetics, bc=self.bc, device="cpu",
                                 active=self.active, mask_bc=self.mask_bc)
        options = {**TRANSIENT_KWARGS, **options}
        stepper = NEACRPTransientStepper(
            self, solver, steady_kwargs=dict(steady_kwargs or TRANSIENT_STEADY_KWARGS),
            **options)
        stepper.set_problem(self.transient_problem_at, with_inputs=True)
        return stepper


def build_neacrp(case: str = "A1", refine: int = 2, nz: int = 57, **kwargs) -> NEACRPProblem:
    """The model of one case; see :class:`NEACRPProblem`."""
    return NEACRPProblem(case, refine, nz, **kwargs)


def build_neacrp_assembly(case: str = "A2", position=(0, 1), refine: int = 1, nz: int = 57,
                          **kwargs) -> NEACRPProblem:
    """One fuel assembly of the core alone (``position``: row and column in
    the quarter-core map, the half-core map for series C), with its axial
    reflectors, reflective on its four sides, at the rated power of one
    assembly: the small problem a coupling is first tried on. The solution
    does not depend on the radial mesh. Everything else is as in
    :class:`NEACRPProblem` (one channel; the boron is the case's, so k is not
    1: search it with ``critical_boron`` if a critical state is wanted)."""
    return NEACRPProblem(case, refine, nz, position=position, **kwargs)


class CriticalBoronStepper(EigenStepper):
    """The eigenvalue problem with the boron adjusted to k = ``target_k``.

    An :class:`~garnet.steady_steppers.EigenStepper` (inputs: the three thermal
    fields; outputs ``k_eff``, ``flux``, ``power_density()`` in W/cm^3;
    checkpoints) whose ``advance`` repeats the eigenvalue solve, each started
    from the previous flux, with the boron moved by the secant rule until
    ``|k - target_k| <= tol_k``. ``boron`` (ppm) is part of the state and is
    written to the model, so that ``model.problem_at`` uses it afterwards.

    The first slope of a search is the one the previous search ended with (it
    is checkpointed); the very first is ``slope_guess`` (1/ppm).
    """

    _STATE_KEYS = EigenStepper._STATE_KEYS + ("boron", "boron_history", "_slope")

    def __init__(self, model: NEACRPProblem, *, boron: float | None = None,
                 target_k: float = 1.0, tol_k: float = 1e-7, max_solves: int = 12,
                 slope_guess: float = -1.0e-4, eigen_kwargs=None, warm_start: bool = True):
        super().__init__(model.problem_at, model.make_solver,
                         eigen_kwargs=dict(eigen_kwargs or EIGEN_KWARGS),
                         total_power=model.power, cell_volume=model.grid.cell_volume,
                         active=model.active, warm_start=warm_start)
        self.model = model
        self.boron = float(model.boron if boron is None else boron)
        self.target_k, self.tol_k, self.max_solves = float(target_k), float(tol_k), int(max_solves)
        self._slope = float(slope_guess)
        self.boron_history: list = []
        #: (boron, k) of every solve of the last search (not checkpointed)
        self.search_log: list = []

    @property
    def critical_boron(self) -> float:
        return self.boron

    def _solve(self, boron):
        mats, mmap = self.model.materials_at(self.inputs, boron=boron)
        solver = self.make_solver(mats, mmap)
        kw = dict(self.eigen_kwargs)
        if self.warm_start and self._guess is not None:
            kw[self._guess[0]] = self._guess[1]
        res = solver.solve(**kw)
        if not res.converged:
            raise RuntimeError(f"eigenvalue solve did not converge at {boron:g} ppm")
        if self.warm_start:
            self._guess = ("state0", [x.copy() for x in solver.state])
        self.solve_log.append(float(res.k_eff))
        return res, mats, mmap

    def advance(self, dt: float) -> SteadyStepInfo:
        import time
        t0 = time.perf_counter()
        b = self.boron
        res, mats, mmap = self._solve(b)
        points = [(b, float(res.k_eff))]
        outers = int(res.outer_iterations)
        while abs(points[-1][1] - self.target_k) > self.tol_k:
            if len(points) >= self.max_solves:
                raise RuntimeError(f"critical boron not found in {self.max_solves} solves: "
                                   f"{points}")
            if len(points) >= 2 and points[-1][0] != points[-2][0]:
                self._slope = ((points[-1][1] - points[-2][1])
                               / (points[-1][0] - points[-2][0]))
            b = max(0.0, b + float(np.clip((self.target_k - points[-1][1]) / self._slope,
                                           -400.0, 400.0)))
            res, mats, mmap = self._solve(b)
            points.append((b, float(res.k_eff)))
            outers += int(res.outer_iterations)
        self.search_log = points
        self.boron = self.model.boron = float(b)
        self._k, self._flux = float(res.k_eff), np.asarray(asnumpy(res.flux))
        self._materials, self._material_map = mats, mmap
        self._t += float(dt)
        self._n += 1
        self.k_history.append(self._k)
        self.boron_history.append(self.boron)
        self.outer_history.append(outers)
        return SteadyStepInfo(self._t, float(dt), self._k, outers, time.perf_counter() - t0)

    def restore_state(self, snapshot: dict) -> None:
        super().restore_state(snapshot)
        self.model.boron = float(self.boron)


class NEACRPTransientStepper(DiffusionTransientStepper):
    """:class:`~garnet.diffusion_stepper.DiffusionTransientStepper` with the
    benchmark's power edit: ``power_density()`` in W/cm^3 from ``kappa Sigma_f
    . flux`` with the cross sections of the current time and inputs, from the
    problem function given to ``set_problem`` (the one the flux solve uses),
    ``total_power`` in W. The scale is fixed by ``initialize`` (the case's
    power at t = 0) and travels with the checkpoints."""

    def __init__(self, model: NEACRPProblem, solver, **options):
        super().__init__(solver, **options)
        self.model = model
        self._power_scale = None

    def _raw_power_density(self):
        flux = np.stack([np.asarray(asnumpy(f)) for f in self.flux])
        # the function the flux solve uses (set_problem, with its inputs), whichever it is
        mats, mmap = self.solver.problem_at(self.time)
        return power_density(flux, mats, mmap, active=self.model.active)

    def initialize(self, dt: float) -> None:
        super().initialize(dt)
        raw = self._raw_power_density()
        self._power_scale = self.model.power / float(raw.sum() * self.model.grid.cell_volume)

    def power_density(self) -> np.ndarray:
        if self._power_scale is None:
            raise RuntimeError("call initialize() first")
        return self._power_scale * self._raw_power_density()

    @property
    def total_power(self) -> float:
        """W, the integral of ``power_density()`` over the model."""
        return float(self.power_density().sum() * self.model.grid.cell_volume)

    def save_state(self) -> dict:
        return dict(super().save_state(), power_scale=self._power_scale)

    def restore_state(self, snapshot: dict) -> None:
        super().restore_state(snapshot)
        self._power_scale = snapshot["power_scale"]
