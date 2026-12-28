"""GeN-Foam behind the thermal-hydraulic participant contract
(garnet.th.adapters.genfoam; docs/th_coupling.md), with GeN-Foam run for real.

A test that runs GeN-Foam is skipped without it. One of two environment
variables says how it is run:

* ``GARNET_GENFOAM_SPOOL``: a spool folder with a live worker
  (tools/th_spool_worker.sh, running where GeN-Foam is installed);
* ``GARNET_GENFOAM_CMD``: a command prefix that runs ``GeN-Foam`` on this
  machine in the folder it is started in (``env`` where GeN-Foam is on the
  PATH).

The case folders go to ``GARNET_GENFOAM_WORK``, which the solver must see
under the same path. Default: for a spool ``<base>/spool/<name>`` the folder
``<base>/<name>/pytest``, for any other spool its sub-folder ``cases``, and
with a local command pytest's temporary folder. ``GARNET_GENFOAM_KEEP=1``
keeps the case folders. The earlier validated case is compared field by
field if ``GARNET_GENFOAM_EARLIER`` names its result folder
(``.../cases/v1_const_nz32/150/fluidRegion``), and the Rattle engine is
compared if ``RATTLE_TH_KERNEL`` names its folder.

The test problem is two channels of 8 cells with constant solids: an assembly
of a pressurised-water reactor (pellet radius 4.1195 mm, gap 0.068 mm,
cladding 0.571 mm, pitch 12.655 mm, 264 rods, 82.12 kg/s, 15.5 MPa, inlet
559.15 K, 3.673 m, 17.7 MW in a chopped cosine) and half of one.

What is tested, each with the allowed value the adapter states for itself:

* the case as written: one column of cells for each channel with no face or
  point in common, the flow area, hydraulic diameter, heated perimeter and
  (fractional) rod count of each channel, and GeN-Foam's own mesh check;
* energy balance, zero power, causality, independence of the channels, the
  analytic rod differences, steady state as a fixed point of the transient,
  relaxation to the steady state of a new power, rollback, the bytes round
  trip, and the conformance tests every adapter runs (garnet.th.conformance);
* a continued run against an uninterrupted one, and the size of what the
  guard cell keeps out;
* temperature-dependent solids refused without reference temperatures;
* failed runs (exit code, time-out, missing or broken result files, a coolant
  that leaves the liquid range, a steady iteration that does not end) raise
  ThermalSolveError and leave the participant where it was;
* the sizes of the limitations the adapter lists: time step, outer
  iterations, constant solids, the first-order convection, the film
  coefficient, the mass flow along the channel, the cladding's nodes and
  heat capacity;
* the earlier validated one-channel case (the comparison of the Rattle
  thermal engine with GeN-Foam, made outside GARNET; its results are not
  part of this repository), its steady state and its three transients
  (power step, inlet temperature ramp, flow ramp), reproduced through the
  adapter;
* GARNET's own solver and the Rattle engine on the same problem;
* the cost of a steady solve and of a transient step, for 1, 4 and 50
  channels of 16 cells.

The tests of the files the adapter writes and reads (the OpenFOAM list forms,
the mesh, the dictionaries, the water tables, the state handle and its bytes,
a failed run) need no solver and run everywhere.

About 12 minutes in all with one GeN-Foam worker; no GeN-Foam run takes more
than 10 s.

Every test prints what it measured (``pytest -s`` or ``-rP``); the numbers
are recorded in vv/verification/th-coupling/genfoam.md.
"""

import gc
import hashlib
import math
import os
import pickle
import re
import shlex
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

from garnet.th import OUTPUTS, Rod, Solid, Table, ThermalProblem, ThermalSolveError, evaluate
from garnet.th.adapters.genfoam import GeNFoamParticipant, GeNFoamState
from garnet.th.runner import LocalRunner, RunnerError, SpoolRunner
from garnet.th.water import LiquidWater

SPOOL = os.environ.get("GARNET_GENFOAM_SPOOL", "").strip()
COMMAND = os.environ.get("GARNET_GENFOAM_CMD", "").strip()


def _runner():
    if SPOOL:
        runner = SpoolRunner(SPOOL)
        if runner.worker_alive():
            return runner, ""
        return None, f"no live worker in the spool folder {SPOOL} (GARNET_GENFOAM_SPOOL)"
    if COMMAND:
        return LocalRunner(prefix=shlex.split(COMMAND)), ""
    return None, ("GeN-Foam is not available: set GARNET_GENFOAM_SPOOL (a spool folder with "
                  "a live worker) or GARNET_GENFOAM_CMD (a local command prefix)")


RUNNER, WHY_NOT = _runner()


def _work_folder():
    given = os.environ.get("GARNET_GENFOAM_WORK", "").strip()
    if given:
        return given
    if SPOOL:
        spool = os.path.abspath(SPOOL)
        parent = os.path.dirname(spool)
        if os.path.basename(parent) == "spool":
            return os.path.join(os.path.dirname(parent), os.path.basename(spool), "pytest")
        return os.path.join(spool, "cases")
    return ""


@pytest.fixture(scope="session")
def work(tmp_path_factory):
    folder = _work_folder() or str(tmp_path_factory.mktemp("genfoam"))
    os.makedirs(folder, exist_ok=True)
    return folder


@pytest.fixture
def genfoam(work):
    """``genfoam(problem, **options)``: a participant of this test. Its
    folders are removed after the test (a participant removes its own when
    it is no longer referred to, but keeps the case of a failed run). A test
    that asks for it is skipped where GeN-Foam is not available."""
    if RUNNER is None:
        pytest.skip(WHY_NOT)
    roots = []

    def make(problem, **options):
        participant = GeNFoamParticipant(problem, options.pop("runner", RUNNER), work, **options)
        roots.append(participant.root)
        return participant

    yield make
    gc.collect()
    if not os.environ.get("GARNET_GENFOAM_KEEP"):
        for root in roots:
            shutil.rmtree(root, ignore_errors=True)


def measured(text):
    print("  measured: " + text)


# ---- the test problem -------------------------------------------------------------------
R_FUEL, GAP, CLAD, PITCH = 4.1195e-3, 0.068e-3, 0.571e-3, 12.655e-3
R_CI = R_FUEL + GAP
R_CO = R_CI + CLAD
HEIGHT, EXTRAPOLATION = 3.673, 0.40
RODS, FLOW, POWER, T_IN, PRESSURE = 264.0, 82.12, 17.7e6, 559.15, 15.5e6
K_FUEL, K_CLAD, C_FUEL, C_CLAD, H_GAP = 3.0, 16.0, 3.3e6, 2.2e6, 1.0e4
CELL_AREA = PITCH ** 2 - math.pi * R_CO ** 2
D_H = 4.0 * CELL_AREA / (2.0 * math.pi * R_CO)
GRAVITY = 9.81


def pwr_problem(n_cells=8, rods=(RODS, RODS / 2.0), fuel=None, clad=None, **rod_options):
    """Channels of ``rods`` rods each with the flow area and the mass flow of
    as many unit cells of the lattice."""
    rods = np.array(rods, dtype=float)
    rod = Rod(fuel_radius=R_FUEL, gap_width=GAP, clad_thickness=CLAD,
              fuel=Solid(K_FUEL, C_FUEL) if fuel is None else fuel,
              clad=Solid(K_CLAD, C_CLAD) if clad is None else clad,
              gap_conductance=H_GAP, **rod_options)
    return ThermalProblem(
        z_faces=np.linspace(0.0, HEIGHT, int(n_cells) + 1), n_rods=rods,
        flow_area=rods * CELL_AREA, hydraulic_diameter=np.full(rods.size, D_H),
        mass_flow=FLOW * rods / RODS, inlet_temperature=np.full(rods.size, T_IN),
        pressure=PRESSURE, rod=rod)


def cosine(problem, per_assembly=POWER):
    """W in each cell: the exact cell integrals of a cosine that vanishes
    0.2 m beyond each end, ``per_assembly`` for 264 rods."""
    z = problem.z_faces - problem.z_faces[0]
    s = np.sin(math.pi * (z - 0.5 * z[-1]) / (z[-1] + EXTRAPOLATION))
    return per_assembly * problem.n_rods[:, None] / RODS * (np.diff(s) / (s[-1] - s[0]))[None, :]


def uniform(problem, per_assembly=POWER):
    return (per_assembly * problem.n_rods[:, None] / RODS
            * (problem.dz / (problem.z_faces[-1] - problem.z_faces[0]))[None, :])


def fuel_laws():
    """The laws of the conformance reference problem (garnet.th.conformance)."""
    return Solid(Table.from_function(lambda t: 1.05 + 2150.0 / (t - 73.15), 250.0, 3100.0),
                 Table.from_function(lambda t: 10412.0 * (162.3 + 0.3038 * t - 2.391e-4 * t ** 2
                                                         + 6.404e-8 * t ** 3), 250.0, 3100.0))


def clad_laws():
    return Solid(Table.from_function(lambda t: 7.51 + 2.09e-2 * t - 1.45e-5 * t ** 2
                                     + 7.67e-9 * t ** 3, 250.0, 1800.0),
                 Table.from_function(lambda t: 6600.0 * (252.54 + 0.11474 * t), 250.0, 1800.0))


REFERENCE = dict(fuel=900.0, clad=600.0)       # K: where the laws are evaluated for GeN-Foam

# a difference in another unit counts as one kelvin when it is this large (as in
# garnet.th.conformance)
PER_KELVIN = {"K": 1.0, "kg/m^3": 2.0, "J/kg": 5.0e3, "W/(m^2 K)": 50.0}
TEMPERATURES = tuple(name for name, (_, unit) in OUTPUTS.items() if unit == "K")
ROD_TEMPERATURES = ("fuel_temperature", "fuel_temperature_average", "fuel_temperature_centre",
                    "fuel_temperature_surface", "clad_temperature_inner",
                    "clad_temperature_outer")


def outputs(participant):
    return {name: participant.output(name) for name in participant.fields}


def kelvins(a, b, channels=slice(None)):
    """The largest difference between two sets of outputs in kelvins, and the
    output that has it."""
    assert set(a) == set(b)
    worst, where = 0.0, ""
    for name in sorted(a):
        gap = float(np.max(np.abs(a[name][channels] - b[name][channels])))
        gap /= PER_KELVIN[OUTPUTS[name][1]]
        if not gap <= worst:
            worst, where = gap, name
    return worst, where


def bit_equal(a, b):
    return set(a) == set(b) and all(np.array_equal(a[name], b[name]) for name in a)


def steady(make, problem, power, inputs=None, **options):
    participant = make(problem, **options)
    participant.set_input("power", power)
    for name, values in (inputs or {}).items():
        participant.set_input(name, values)
    participant.advance(1.0)
    return participant


def rod_formulas(problem, power):
    """Steady differences across a rod with constant conductivities for the
    linear power ``q`` released in the pellet of one rod (K, and W/m^2 for the
    heat flux on the cladding surface)."""
    rod = problem.rod
    q = (1.0 - rod.direct_fraction) * power / (problem.n_rods[:, None] * problem.dz[None, :])
    k_fuel, k_clad = float(rod.fuel.conductivity), float(rod.clad.conductivity)
    return dict(q=q, pellet=q / (4.0 * math.pi * k_fuel), average=q / (8.0 * math.pi * k_fuel),
                gap=q / (2.0 * math.pi * rod.fuel_radius * rod.gap_conductance),
                cladding=q * math.log(rod.clad_outer_radius / rod.clad_inner_radius)
                / (2.0 * math.pi * k_clad),
                flux=q / (2.0 * math.pi * rod.clad_outer_radius))


def dittus_boelter(problem, temperature, mass_flow):
    """W/(m^2 K): 0.023 Re^0.8 Pr^0.4 k / D_h with IAPWS-IF97 evaluated
    directly (garnet.th.water) and the channel's mass flux."""
    state = LiquidWater(float(problem.pressure)).state(temperature)
    d_h = problem.hydraulic_diameter[:, None]
    reynolds = (mass_flow / problem.flow_area)[:, None] * d_h / state.viscosity
    return 0.023 * reynolds ** 0.8 * state.prandtl ** 0.4 * state.conductivity / d_h


def reynolds_effect(participant):
    """What GeN-Foam's Reynolds number does to its film coefficient, relative,
    for every GeN-Foam cell: the velocity at a cell centre is the mean of the
    velocities at its two faces, each the mass flux over the density
    interpolated to the face (the inlet's density at the inlet, the cell's
    own at the outlet), and the correlation has Re^0.8."""
    table, temperature = participant.water, participant.last["fields"]["T"]
    rho = np.interp(temperature, table.t, table.rho)
    inlet = np.interp(participant.inputs["inlet_temperature"], table.t, table.rho)
    lower = np.concatenate((inlet[:, None], 0.5 * (rho[:, :-1] + rho[:, 1:])), axis=1)
    upper = np.concatenate((0.5 * (rho[:, :-1] + rho[:, 1:]), rho[:, -1:]), axis=1)
    return 0.8 * (0.5 * (rho / lower + rho / upper) - 1.0)


def folder_digest(path):
    digest = hashlib.sha256()
    for name in sorted(os.listdir(path)):
        with open(os.path.join(path, name), "rb") as f:
            digest.update(name.encode() + b"\0" + f.read())
    return digest.hexdigest()


# ---- the module and the skip rule -------------------------------------------------------
def test_the_adapter_imports_with_numpy_and_scipy_only():
    """Importing the adapter brings in nothing outside the standard library
    but numpy and (through garnet) scipy (``cython_runtime`` is a name their
    compiled modules register). ``numpy.testing`` is imported first: from
    NumPy 2.6 on it imports pytest where that is installed, and SciPy imports
    it, so those modules are not the adapter's."""
    code = ("import sys\n"
            "import numpy.testing\n"
            "before = set(sys.modules)\n"
            "import garnet.th.adapters.genfoam\n"
            "others = sorted({m.split('.')[0] for m in set(sys.modules) - before}"
            " - set(sys.stdlib_module_names)"
            " - {'numpy', 'scipy', 'garnet', '__main__', 'cython_runtime'})\n"
            "others = [m for m in others if not m.startswith('_')]\n"
            "print(others)\n"
            "sys.exit(1 if others else 0)\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def _needs_genfoam(name):
    import inspect
    return "genfoam" in inspect.signature(globals()[name]).parameters


@pytest.mark.skipif(bool(os.environ.get("GARNET_GENFOAM_INNER")),
                    reason="the inner run of test_without_genfoam_only_the_solver_tests_skip")
def test_without_genfoam_only_the_solver_tests_skip():
    """Without GeN-Foam every test that runs it is skipped with the reason,
    and every other test (files, readers, water tables, state handling)
    runs and passes."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("GARNET_GENFOAM_SPOOL", "GARNET_GENFOAM_CMD")}
    env["GARNET_GENFOAM_INNER"] = "1"
    done = subprocess.run([sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider",
                           "-rs", os.path.abspath(__file__)], capture_output=True, text=True,
                          env=env, cwd=os.path.dirname(os.path.dirname(os.path.dirname(
                              os.path.abspath(__file__)))))
    last = done.stdout.strip().splitlines()[-1]
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]
    assert "failed" not in last and "error" not in last, last
    outcomes = re.findall(r"::(test_\w+)(?:\[[^\]]*\])? (PASSED|SKIPPED)", done.stdout)
    assert outcomes, done.stdout[-2000:]
    for name, outcome in outcomes:
        if name == "test_without_genfoam_only_the_solver_tests_skip":
            continue
        assert outcome == ("SKIPPED" if _needs_genfoam(name) else "PASSED"), (name, outcome)
    assert "GeN-Foam is not available" in done.stdout
    solver = sum(1 for name, _ in outcomes if _needs_genfoam(name))
    measured(f"without GeN-Foam: {len(outcomes) - solver - 1} tests pass, {solver} skip")


# ---- files and readers, no solver needed ------------------------------------------------
class _NoRunner:
    """A runner that must not be called."""

    def run(self, argv, cwd, log, timeout=None):
        raise AssertionError("GeN-Foam was run")


class _ExitRunner:
    """A runner whose command fails at once with an exit code."""

    def __init__(self, code=1):
        self.code, self.calls = code, 0

    def run(self, argv, cwd, log, timeout=None):
        self.calls += 1
        with open(log, "w") as f:
            f.write("--> FOAM FATAL ERROR: written by the test\n")
        return self.code


def _foam_file(path, cls, body):
    with open(path, "w") as f:
        f.write("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class %s;\n"
                "    object %s;\n}\n\n%s\n" % (cls, os.path.basename(path), body))
    return path


def _patches(entries):
    return "boundaryField\n{\n%s}\n" % "".join(
        "    %s\n    {\n%s\n    }\n" % (name, "\n".join("        " + e for e in lines))
        for name, lines in entries.items())


# the forms of OpenFOAM v2506's ascii output (Field::writeEntry, List's writer)
INTERNAL_FORMS = {
    "uniform scalar": ("internalField   uniform 559.14999999999998;", [559.15] * 3),
    "uniform vector": ("internalField   uniform (0 0 1.5);", [[0, 0, 1.5]] * 3),
    "short list on one line": ("internalField   nonuniform List<scalar> 3(1 -2.5e-3 3);",
                               [1, -2.5e-3, 3]),
    "count on its own line": ("internalField   nonuniform List<scalar> \n3\n(\n1\n2\n3\n)\n;",
                              [1, 2, 3]),
    "equal values": ("internalField   nonuniform List<scalar> 3{7.25};", [7.25] * 3),
    "vectors, one per line": ("internalField   nonuniform List<vector> \n3\n(\n(0 0 1)\n"
                              "(0 0 2)\n(0 0 3.5)\n)\n;", [[0, 0, 1], [0, 0, 2], [0, 0, 3.5]]),
    "vectors on one line": ("internalField   nonuniform List<vector> 3((0 0 1) (0 0 2) (1 1 1));",
                            [[0, 0, 1], [0, 0, 2], [1, 1, 1]]),
    "equal vectors": ("internalField   nonuniform List<vector> 3{(0 0 -4)};", [[0, 0, -4]] * 3),
}


@pytest.mark.parametrize("form", sorted(INTERNAL_FORMS))
def test_internal_field_reader(form, tmp_path):
    module = pytest.importorskip("garnet.th.adapters.genfoam")
    text, expected = INTERNAL_FORMS[form]
    path = _foam_file(str(tmp_path / "T"), "volScalarField",
                      "dimensions [0 0 0 1 0 0 0];\n\n%s\n\n%s" % (text, _patches(
                          {"inlet": ["type fixedValue;", "value uniform 1;"]})))
    values = module._read_internal(path, 3)
    assert np.array_equal(values, np.array(expected, dtype=float))
    if "nonuniform" in text:                     # a list of another length is refused
        with pytest.raises(module._FoamFormatError):
            module._read_internal(path, 4)


def test_internal_field_reader_refuses_what_it_cannot_read(tmp_path):
    module = pytest.importorskip("garnet.th.adapters.genfoam")
    bad = {
        "no internalField": "dimensions [0 0 0 1 0 0 0];\n",
        "too short": "internalField   nonuniform List<scalar> 3(1 2);",
        "not ended": "internalField   nonuniform List<scalar> 3(1 2 3",
        "not numbers": "internalField   nonuniform List<scalar> 3(1 x 3);",
    }
    for what, text in bad.items():
        path = _foam_file(str(tmp_path / "T"), "volScalarField", text)
        with pytest.raises(module._FoamFormatError):
            module._read_internal(path, 3)


def test_patch_reader(tmp_path):
    module = pytest.importorskip("garnet.th.adapters.genfoam")
    body = "internalField uniform 0;\n\n" + _patches({
        "inlet": ["type            calculated;",
                  "value           nonuniform List<scalar> 3(-82.11 -82.12 -41.06);"],
        "outlet": ["type            calculated;",
                   "value           nonuniform List<scalar> \n3\n(\n1.5\n2.5\n3.5\n)\n;"],
        "walls": ["type            calculated;", "value           uniform 0;"],
        "other": ["type            calculated;", "value           nonuniform List<scalar> 3{2};"],
    })
    path = _foam_file(str(tmp_path / "alphaRhoPhi"), "surfaceScalarField", body)
    assert np.array_equal(module._read_patch(path, "inlet", 3), [-82.11, -82.12, -41.06])
    assert np.array_equal(module._read_patch(path, "outlet", 3), [1.5, 2.5, 3.5])
    assert np.array_equal(module._read_patch(path, "walls", 3), [0.0, 0.0, 0.0])
    assert np.array_equal(module._read_patch(path, "other", 3), [2.0, 2.0, 2.0])
    for patch, n in (("inlet", 2), ("absent", 3)):
        with pytest.raises(module._FoamFormatError):
            module._read_patch(path, patch, n)


def test_list_of_lists_reader(tmp_path):
    """Trad.nuclearFuelPin: a list of lists, short ones on one line, equal
    values as N{v}."""
    module = pytest.importorskip("garnet.th.adapters.genfoam")
    body = "// radial temperatures\n3\n(\n4\n(\n900\n800.5\n700\n600\n)\n4{559.15}\n4(1 2 3 4)\n)\n"
    path = _foam_file(str(tmp_path / "Trad"), "scalarFieldField", body)
    values = module._read_field_field(path, 3)
    assert np.array_equal(values, [[900, 800.5, 700, 600], [559.15] * 4, [1, 2, 3, 4]])
    with pytest.raises(module._FoamFormatError):
        module._read_field_field(path, 2)
    path = _foam_file(str(tmp_path / "Trad"), "scalarFieldField", "2\n(\n3(1 2 3)\n2(1 2)\n)\n")
    with pytest.raises(module._FoamFormatError):
        module._read_field_field(path, 2)


def test_written_fields_read_back_bit_equal(tmp_path):
    """The adapter's writers and readers: values written with _scalars,
    _vectors_z and _field come back bit-equal, patches included, and
    _replace_patch changes one patch only."""
    module = pytest.importorskip("garnet.th.adapters.genfoam")
    rng = np.random.default_rng(3)
    for n in (1, 3, 11, 200):
        s = 559.15 + rng.standard_normal(n) * 1e-3 ** rng.integers(0, 4, n)
        v = rng.standard_normal(n)
        path = str(tmp_path / f"T{n}")
        patches = dict(inlet=["type            fixedValue;", "value           %s;"
                              % module._scalars(s[:2])],
                       outlet=["type            zeroGradient;"],
                       walls=["type            calculated;", "value           uniform 0;"])
        module._write(path, "volScalarField", module._field("[0 0 0 1 0 0 0]",
                                                            module._scalars(s), patches))
        assert np.array_equal(module._read_internal(path, n), s)
        assert np.array_equal(module._read_patch(path, "inlet", min(n, 2)), s[:2])
        path_u = str(tmp_path / f"U{n}")
        module._write(path_u, "volVectorField", module._field("[0 1 -1 0 0 0 0]",
                                                              module._vectors_z(v), patches))
        u = module._read_internal(path_u, n)
        assert np.array_equal(u[:, 2], v) and not np.any(u[:, :2])
        with open(path) as f:
            text = f.read()
        changed = module._replace_patch(text, "outlet", ["type            fixedValue;",
                                                         "value           uniform 3;"], path)
        assert changed.replace("fixedValue;\n        value           uniform 3;",
                               "zeroGradient;") == text
        with open(path, "w") as f:
            f.write(changed)
        assert np.array_equal(module._read_patch(path, "outlet", 4), [3.0] * 4)


def _mesh(folder):
    """points, faces, owner, neighbour, boundary and zones of a polyMesh as
    written by the adapter."""
    points = np.array(re.findall(r"^\((\S+) (\S+) (\S+)\)$", _body(folder, "points"), re.M),
                      dtype=float)
    faces = np.array(re.findall(r"^4\((\d+) (\d+) (\d+) (\d+)\)$", _body(folder, "faces"), re.M),
                     dtype=int)
    owner, neighbour = _labels(folder, "owner"), _labels(folder, "neighbour")
    patches = {name: (int(n), int(start)) for name, n, start in re.findall(
        r"(\w+)\n\s*\{[^}]*?nFaces\s+(\d+);\s*startFace\s+(\d+);", _body(folder, "boundary"))}
    return points, faces, owner, neighbour, patches


def test_the_mesh_as_written(tmp_path):
    """The polyMesh of three channels (fractional rod count, unequal cells,
    two sub-cells each), no solver: every cell is a closed hexahedron of the
    column's cross-section times its height; internal faces point from the
    owner to the next cell up (owner < neighbour, upper-triangular order),
    the inlet down and the outlet up; the patches cover the boundary faces in
    order; no point is shared between columns; the cell zones list each
    column upward."""
    problem = pwr_problem(rods=(264.0, 132.0, 66.25)).with_(
        z_faces=np.array([0.0, 0.3, 1.0, 1.9, 2.6, 3.0, 3.3, 3.5, 3.673]))
    participant = GeNFoamParticipant(problem, _NoRunner(), str(tmp_path), axial_refinement=2)
    folder = os.path.join(participant.root, "const", "fluidRegion", "polyMesh")
    points, faces, owner, neighbour, patches = _mesh(folder)
    n_cells = owner.max() + 1
    assert n_cells == 1 + 3 * 2 * problem.n_cells
    assert list(patches) == ["inlet", "outlet", "walls"]
    assert patches["inlet"] == (4, neighbour.size) and patches["outlet"] == (4, neighbour.size + 4)
    assert patches["walls"] == (faces.shape[0] - neighbour.size - 8, neighbour.size + 8)
    assert np.all(owner[:neighbour.size] < neighbour)
    assert np.all(np.diff(owner[:neighbour.size]) >= 0)
    # face normals (Newell) and the divergence theorem for every cell
    p = points[faces]
    normal = 0.5 * np.cross(p - p.mean(axis=1, keepdims=True),
                            np.roll(p, -1, axis=1) - p.mean(axis=1, keepdims=True)).sum(axis=1)
    centre = p.mean(axis=1)
    closure = np.zeros((n_cells, 3))
    volume = np.zeros(n_cells)
    np.add.at(closure, owner, normal)
    np.add.at(closure, neighbour, -normal[:neighbour.size])
    np.add.at(volume, owner, np.sum(normal * centre, axis=1) / 3.0)
    np.add.at(volume, neighbour, -np.sum(normal * centre, axis=1)[:neighbour.size] / 3.0)
    assert np.max(np.abs(closure)) < 1e-15
    assert np.all(normal[:neighbour.size, 2] > 0.0)
    inlet = slice(neighbour.size, neighbour.size + 4)
    outlet = slice(neighbour.size + 4, neighbour.size + 8)
    assert np.all(normal[inlet, 2] < 0.0) and np.all(normal[outlet, 2] > 0.0)
    fine = np.repeat(problem.dz / 2.0, 2)
    sides = participant._cross_section
    expected = np.concatenate([[sides[0] * fine[-1]]] + [s * fine for s in sides])
    assert np.allclose(volume, expected, rtol=1e-12, atol=0.0)
    # the outlet at z = 0, the inlet at -H, every level of the problem present
    levels = np.unique(points[:, 2])
    assert levels[0] == pytest.approx(-problem.z_faces[-1], abs=1e-15) and levels[-1] == 0.0
    for z in problem.z_faces - problem.z_faces[-1]:
        assert np.min(np.abs(levels - z)) < 1e-15
    # columns share no point
    cells_of_point = {}
    for f, cell in zip(faces, owner):
        for q in f:
            cells_of_point.setdefault(int(q), set()).add(int(cell))
    column = np.concatenate([[0]] + [np.full(2 * problem.n_cells, c + 1) for c in range(3)])
    assert all(len({column[c] for c in cells}) == 1 for cells in cells_of_point.values())
    zones = re.findall(r"^(\w+)\n\{\n\s+type\s+cellZone;\n\s+cellLabels\s+List<label> (\d+)\n"
                       r"\(\n(.*?)\n\)", _body(folder, "cellZones"), re.S | re.M)
    assert [z[0] for z in zones] == ["guard", "ch0", "ch1", "ch2"]
    for i, (_, count, labels) in enumerate(zones):
        cells = np.array(labels.split(), dtype=int)
        assert np.array_equal(cells, np.flatnonzero(column == i))


def test_the_case_dictionaries_as_written(tmp_path):
    """phaseProperties (fraction, hydraulic diameter, pin geometry, the
    cladding compensation), the power fields of a run and the water tables,
    no solver: each column's power integrates to the problem's power."""
    problem = pwr_problem(rods=(264.0, 66.25), direct_fraction=0.019)
    participant = GeNFoamParticipant(problem, _NoRunner(), str(tmp_path), axial_refinement=3)
    module = pytest.importorskip("garnet.th.adapters.genfoam")
    text = _body(os.path.join(participant.root, "const", "fluidRegion"), "phaseProperties")
    rod = problem.rod
    k_eff, rhocp_eff, conductance, capacity = participant._cladding_inputs()
    for c in range(problem.n_channels):
        block = re.search(r'"ch%d"\s*\{(.*?)\n    \}\n' % c, text, re.S).group(1)
        get = lambda key: float(re.search(r"\b%s\s+(\S+);" % key, block).group(1))  # noqa: E731
        area = participant._cross_section[c]
        assert (1.0 - get("volumeFraction")) * area == pytest.approx(problem.flow_area[c],
                                                                     rel=1e-14)
        assert get("Dh") == problem.hydraulic_diameter[c]
        assert get("fuelOuterRadius") == rod.fuel_radius
        assert get("cladInnerRadius") == rod.clad_inner_radius
        assert get("cladOuterRadius") == rod.clad_outer_radius
        assert get("fuelMeshSize") == rod.fuel_rings + 1 and get("cladMeshSize") == 2
        assert get("fuelK") == K_FUEL and get("gapH") == H_GAP and get("fuelRhoCp") == C_FUEL
        # two nodes: 2 pi k_eff r_mid / dr = 2 pi k / ln(r_co / r_ci)
        r_ci, r_co = rod.clad_inner_radius, rod.clad_outer_radius
        assert (get("cladK") * 0.5 * (r_ci + r_co) / (r_co - r_ci)
                == pytest.approx(K_CLAD / math.log(r_co / r_ci), rel=1e-14))
        stored = get("cladRhoCp") * float(np.sum(participant._node_area["clad"]))
        assert stored == pytest.approx(C_CLAD * math.pi * (r_co ** 2 - r_ci ** 2), rel=1e-14)
        assert "localTortuosity (0 0 0);" in block
    power = cosine(problem)
    run = str(tmp_path / "run")
    participant._write_start(run, None, dict(power=power, mass_flow=problem.mass_flow,
                                             inlet_temperature=problem.inlet_temperature))
    n = 1 + problem.n_channels * problem.n_cells * 3
    pin = module._read_internal(os.path.join(run, "0", "fluidRegion", "powerDensityNeutronics"), n)
    liquid = module._read_internal(os.path.join(run, "0", "fluidRegion",
                                                "powerDensityNeutronicsToLiquid"), n)
    assert pin[0] == 0.0 and liquid[0] == 0.0                    # the guard cell
    dz = np.repeat(problem.dz / 3.0, 3)
    pellets = problem.n_rods[:, None] * math.pi * rod.fuel_radius ** 2
    to_rod = (pin[1:].reshape(2, -1) * pellets * dz).reshape(2, problem.n_cells, 3).sum(axis=2)
    to_water = (liquid[1:].reshape(2, -1) * problem.flow_area[:, None] * dz).reshape(
        2, problem.n_cells, 3).sum(axis=2)
    assert np.allclose(to_rod, 0.981 * power, rtol=1e-13, atol=0.0)
    assert np.allclose(to_water, 0.019 * power, rtol=1e-13, atol=0.0)
    t = module._read_internal(os.path.join(run, "0", "fluidRegion", "T"), n)
    assert np.all(t == T_IN)
    u = module._read_patch(os.path.join(run, "0", "fluidRegion", "T"), "inlet", 3)
    assert np.all(u == T_IN)
    # the water tables as written are the tables of the participant, to the last digit
    thermo = _body(os.path.join(participant.root, "const", "fluidRegion"),
                   "thermophysicalProperties")
    for key, table in (("rho", participant.water.rho), ("Cp", participant.water.cp),
                       ("mu", participant.water.mu), ("kappa", participant.water.k)):
        pairs = re.search(r"\n\s*%s\n\s*\(\n(.*?)\n\s*\);" % key, thermo, re.S).group(1)
        values = np.array(re.findall(r"\((\S+) (\S+)\)", pairs), dtype=float)
        assert np.array_equal(values[:, 0], participant.water.t)
        assert np.array_equal(values[:, 1], table)


def _unequal_channels(tmp_path):
    """Three channels that differ in rods, flow area, mass flow and inlet
    temperature (no two share any of them), and the inputs a run is given,
    different again from the problem's own."""
    rods = np.array([264.0, 100.0, 40.0])
    base = pwr_problem(rods=rods)
    problem = ThermalProblem(
        z_faces=base.z_faces, n_rods=rods, flow_area=rods * CELL_AREA * np.array([1.0, 0.9, 1.2]),
        hydraulic_diameter=np.array([D_H, 0.9 * D_H, 1.1 * D_H]),
        mass_flow=np.array([82.12, 29.0, 16.5]), inlet_temperature=np.array([559.15, 541.0, 578.0]),
        pressure=PRESSURE, rod=base.rod)
    participant = GeNFoamParticipant(problem, _NoRunner(), str(tmp_path))
    inputs = dict(power=cosine(problem), mass_flow=np.array([70.0, 33.0, 12.5]),
                  inlet_temperature=np.array([552.0, 565.5, 531.0]))
    return problem, participant, inputs


def _inlet_vector_patch(path):
    """The z components of the ``value`` of the inlet patch of a volVectorField."""
    with open(path) as f:
        text = f.read()
    block = re.search(r"\n    inlet\n    \{\n(.*?)\n    \}\n", text, re.S).group(1)
    return np.array(re.findall(r"\(0 0 (\S+)\)", block), dtype=float)


def _check_start_fields(problem, participant, inputs, folder):
    """The start fields and boundary values in ``folder`` against the numbers
    computed here from the inputs: the inlet temperature of each channel in
    the internal field of T (all cells of the channel) and in its inlet patch,
    and the inlet velocity, mass flow over the density of IF97 water at the
    inlet temperature over the flow area, in the inlet patch of U and in its
    internal field. Column 0 is the guard cell, which has the first
    channel's values."""
    module = pytest.importorskip("garnet.th.adapters.genfoam")
    nc, nz = problem.n_channels, participant._nz
    columns = nc + 1
    cells = 1 + nc * nz
    t_in = np.asarray(inputs["inlet_temperature"], dtype=float)
    water = LiquidWater(float(problem.pressure))
    rho = np.array([float(water.state(t).density) for t in t_in])
    u_in = np.asarray(inputs["mass_flow"]) / (rho * problem.flow_area)
    t_path, u_path = (os.path.join(folder, name) for name in ("T", "U"))
    # temperature: inlet patch, one value per column (guard first)
    patch = module._read_patch(t_path, "inlet", columns)
    assert np.array_equal(patch, np.concatenate([t_in[:1], t_in]))
    internal = module._read_internal(t_path, cells)
    for c in range(nc):
        assert np.array_equal(internal[1 + c * nz:1 + (c + 1) * nz], np.full(nz, t_in[c])), c
    assert internal[0] == t_in[0]
    # velocity: the table's density interpolates linearly between 0.25 K knots, hence 2e-5
    patch = _inlet_vector_patch(u_path)
    assert patch.size == columns
    assert np.allclose(patch[1:], u_in, rtol=2e-5, atol=0.0), (patch[1:], u_in)
    assert patch[0] == patch[1]
    inside = module._read_internal(u_path, cells)
    for c in range(nc):
        assert np.allclose(inside[1 + c * nz:1 + (c + 1) * nz, 2], u_in[c], rtol=2e-5, atol=0.0), c
    assert np.allclose(inside[1:, :2], 0.0, atol=0.0)
    return t_in, u_in


def test_start_fields_and_boundary_values_per_channel(tmp_path):
    """No solver: the fields of the start folder ``0/fluidRegion`` of a cold
    start, three channels with different inlet temperature, mass flow, flow
    area and rod count, each against its own inlet temperature and its inlet
    velocity m / (rho(T_in) A) computed here with IF97 (garnet.th.water)."""
    problem, participant, inputs = _unequal_channels(tmp_path)
    assert len(set(problem.flow_area)) == 3 and len(set(inputs["inlet_temperature"])) == 3
    run = str(tmp_path / "run")
    participant._write_start(run, None, inputs)
    t_in, u_in = _check_start_fields(problem, participant, inputs,
                                     os.path.join(run, "0", "fluidRegion"))
    assert len(set(np.round(u_in, 6))) == 3                        # the three really differ


def test_start_from_a_state_rewrites_the_inlet_of_each_channel(tmp_path):
    """No solver: a start from a state keeps the fields of the state and
    replaces the inlet patch of T and U with the values of each channel (the
    internal fields are the state's, byte for byte)."""
    module = pytest.importorskip("garnet.th.adapters.genfoam")
    problem, participant, inputs = _unequal_channels(tmp_path)
    nc, nz = problem.n_channels, participant._nz
    cold = dict(inputs, inlet_temperature=np.full(nc, 500.0), mass_flow=np.full(nc, 1.0))
    first = str(tmp_path / "first")
    participant._write_start(first, None, cold)
    source = os.path.join(first, "0", "fluidRegion")
    folder = str(tmp_path / "state-1")
    os.mkdir(folder)
    for name in module._STATE_FILES:
        path = os.path.join(source, name)
        if os.path.exists(path):
            shutil.copyfile(path, os.path.join(folder, name))
    for name in ("alphaPhi", "alphaRhoPhi", "alphaRhoMagU", "dgdt"):
        shutil.copyfile(os.path.join(source, "p"), os.path.join(folder, name))
    for name in module._STATE_FILES:
        if name.endswith(module._PIN):
            shutil.copyfile(os.path.join(source, "p"), os.path.join(folder, name))
    fluid = 1.0 - participant._solid_fraction
    module._write(os.path.join(folder, "phi"), "surfaceScalarField", module._field(
        "[0 3 -1 0 0 0 0]", module._scalars(np.ones(nc * (nz - 1))),
        dict(inlet=["type            fixedValue;",
                    "value           %s;" % module._scalars(np.ones(participant._lead(fluid).size))],
             outlet=["type            calculated;",
                     "value           %s;" % module._scalars(np.ones(participant._lead(fluid).size))],
             walls=["type            fixedValue;", "value           uniform 0;"]), flux=True), "")
    state = GeNFoamState(folder, "steady", keep=True)
    run = str(tmp_path / "second")
    participant._write_start(run, state, inputs)
    written = os.path.join(run, "0", "fluidRegion")
    t_in = np.asarray(inputs["inlet_temperature"], dtype=float)
    water = LiquidWater(float(problem.pressure))
    rho = np.array([float(water.state(t).density) for t in t_in])
    u_in = np.asarray(inputs["mass_flow"]) / (rho * problem.flow_area)
    patch = module._read_patch(os.path.join(written, "T"), "inlet", nc + 1)
    assert np.array_equal(patch, np.concatenate([t_in[:1], t_in]))
    patch = _inlet_vector_patch(os.path.join(written, "U"))
    assert np.allclose(patch[1:], u_in, rtol=2e-5, atol=0.0) and patch[0] == patch[1]
    for name in ("T", "U"):                         # the internal field is the state's
        a, b = (open(os.path.join(d, name)).read() for d in (folder, written))
        cut = lambda text: text[:text.index("boundaryField")]  # noqa: E731
        assert cut(a) == cut(b)


def test_water_tables_against_garnets_water():
    """The tables GeN-Foam reads against garnet.th.water: what linear
    interpolation leaves, the enthalpy as the exact integral of the table's
    heat capacity and its inverse."""
    from garnet.th.adapters.genfoam import WaterTable
    table = WaterTable(PRESSURE, 499.0)
    error = table.interpolation_error()
    measured("water tables every 0.25 K at 15.5 MPa: " + ", ".join(
        f"{k} {v:.2e}" for k, v in error.items()))
    assert error["rho"] < 1e-5 and error["cp"] < 1e-4 and error["mu"] < 1e-5 and error["k"] < 1e-5
    assert error["h_kelvin"] < 1e-3 and error["rho_kelvin"] < 1e-3
    # linear interpolation: the errors fall as the square of the knot spacing
    finer = WaterTable(PRESSURE, 499.0, step=0.125).interpolation_error()
    for key in ("rho", "cp", "mu", "h_kelvin", "rho_kelvin"):
        assert 3.0 < error[key] / finer[key] < 5.0, (key, error[key], finer[key])
    t = np.linspace(500.0, table.t_high, 2001)
    assert np.max(np.abs(table.temperature(table.enthalpy(t)) - t)) < 1e-9
    # the enthalpy is the integral of the piecewise-linear heat capacity
    fine = np.linspace(560.0, 600.0, 400001)
    cp = np.interp(fine, table.t, table.cp)
    integral = float(np.sum(0.5 * (cp[1:] + cp[:-1]) * np.diff(fine)))
    assert table.enthalpy(600.0) - table.enthalpy(560.0) == pytest.approx(integral, rel=1e-9)
    assert table.valid([table.t_low, table.t_high]) and not table.valid([table.t_high + 0.01])
    with pytest.raises(ValueError):
        WaterTable(PRESSURE, 700.0)


def test_the_state_handle(tmp_path):
    """A GeNFoamState is immutable, a copy of it is itself, it refuses to be
    pickled (state_to_bytes packs the folder instead), and its folder goes
    when the last reference does (unless kept)."""
    folder = tmp_path / "p" / "state-1"
    folder.mkdir(parents=True)
    (folder / "T").write_text("x")
    state = GeNFoamState(str(folder), "steady")
    import copy
    assert copy.copy(state) is state and copy.deepcopy({"s": state})["s"] is state
    with pytest.raises(AttributeError):
        state.path = "elsewhere"
    with pytest.raises(TypeError):
        pickle.dumps(state)
    assert state.files() == ["T"]
    del state
    gc.collect()
    assert not folder.exists() and not (tmp_path / "p").exists()
    kept = tmp_path / "kept"
    kept.mkdir()
    state = GeNFoamState(str(kept), "transient", keep=True)
    del state
    gc.collect()
    assert kept.exists()


def test_checkpoint_bytes_without_the_solver(tmp_path):
    """The bytes of a checkpoint carry the files of the state folder: they
    come back byte for byte in a new folder, in the same participant and in
    a new one, and a checkpoint of another problem is refused."""
    problem = pwr_problem()
    participant = GeNFoamParticipant(problem, _NoRunner(), str(tmp_path))
    folder = participant._new_folder("state")
    rng = np.random.default_rng(5)
    contents = {name: rng.bytes(64 + 7 * i) for i, name in enumerate(
        ("T", "U", "p", "Trad.nuclearFuelPin"))}
    for name, blob in contents.items():
        with open(os.path.join(folder, name), "wb") as f:
            f.write(blob)
    participant._state = GeNFoamState(folder, "transient")
    participant._outputs = {"fuel_temperature": np.ones(problem.shape)}
    participant.mode, participant._t = "transient", 12.5
    data = participant.state_to_bytes()
    for target in (participant, GeNFoamParticipant(problem, _NoRunner(), str(tmp_path))):
        snapshot = target.state_from_bytes(data)
        restored = snapshot["_state"]
        assert restored.path != folder and restored.kind == "transient"
        for name, blob in contents.items():
            with open(os.path.join(restored.path, name), "rb") as f:
                assert f.read() == blob
        target.restore_state(snapshot)
        assert target.time == 12.5 and target.mode == "transient"
        assert target._state is restored
    other = GeNFoamParticipant(pwr_problem(n_cells=9), _NoRunner(), str(tmp_path))
    with pytest.raises(Exception):
        other.state_from_bytes(data)


def test_a_failed_run_changes_nothing_without_the_solver(tmp_path):
    """A runner that reports an exit code: ThermalSolveError with the log's
    end in its message, the run folder kept with the reason, the
    participant's inputs, outputs, clock and state as they were."""
    problem = pwr_problem()
    runner = _ExitRunner(3)
    participant = GeNFoamParticipant(problem, runner, str(tmp_path))
    participant.set_input("power", cosine(problem))
    before = (participant.time, participant.step_count, participant._state, participant.fields)
    with pytest.raises(ThermalSolveError, match="exit code 3") as err:
        participant.advance(1.0)
    assert "FOAM FATAL ERROR: written by the test" in str(err.value)
    assert runner.calls == 1
    assert (participant.time, participant.step_count, participant._state,
            participant.fields) == before
    runs = [name for name in os.listdir(participant.root) if name.startswith("run-")]
    assert len(runs) == 1
    with open(os.path.join(participant.root, runs[0], "FAILED")) as f:
        assert "exit code 3" in f.read()
    # an inlet outside the water tables is refused before anything is run
    participant.set_input("inlet_temperature", np.full(2, 700.0))
    with pytest.raises(ThermalSolveError, match="outside the liquid water table"):
        participant.advance(1.0)
    assert runner.calls == 1


# ---- the case as written ----------------------------------------------------------------
def _body(folder, name):
    with open(os.path.join(folder, name)) as f:
        text = f.read()
    return text[text.index("}", text.index("FoamFile")) + 1:]


def _labels(folder, name):
    return np.array(re.findall(r"^(\d+)$", _body(folder, name), re.M)[1:], dtype=int)


def test_the_case_gives_every_channel_its_own_column(genfoam):
    """The mesh and the porous-medium dictionary as written, for channels of
    264, 132 and 66.25 rods with two GeN-Foam cells to a cell: no face joins
    two columns and no point belongs to two; each column has the channel's
    flow area, heated perimeter, rod count and hydraulic diameter; GeN-Foam's
    checkMesh finds as many unconnected regions as there are columns."""
    problem = pwr_problem(rods=(264.0, 132.0, 66.25))
    participant = genfoam(problem, axial_refinement=2, keep_runs=True)
    region = os.path.join(participant.root, "const", "fluidRegion")
    mesh = os.path.join(region, "polyMesh")
    owner, neighbour = _labels(mesh, "owner"), _labels(mesh, "neighbour")
    faces = np.array(re.findall(r"^4\((\d+) (\d+) (\d+) (\d+)\)$", _body(mesh, "faces"), re.M),
                     dtype=int)
    points = np.array(re.findall(r"^\((\S+) (\S+) (\S+)\)$", _body(mesh, "points"), re.M),
                      dtype=float)
    zones = re.findall(r"^(\w+)\n\{\n\s+type\s+cellZone;\n\s+cellLabels\s+List<label> (\d+)\n"
                       r"\(\n(.*?)\n\)", _body(mesh, "cellZones"), re.S | re.M)
    assert [zone[0] for zone in zones] == ["guard", "ch0", "ch1", "ch2"]
    assert faces.shape[0] == owner.size and points.shape[1] == 3
    column = np.full(owner.max() + 1, -1)
    for i, (_, count, labels) in enumerate(zones):
        cells = np.array(labels.split(), dtype=int)
        assert cells.size == int(count) == (1 if i == 0 else 2 * problem.n_cells)
        assert np.array_equal(cells, cells[0] + np.arange(cells.size))
        column[cells] = i
    assert np.all(column >= 0)
    # an internal face joins a cell and the next one of the same column
    assert neighbour.size == 3 * (2 * problem.n_cells - 1)
    assert np.array_equal(column[owner[:neighbour.size]], column[neighbour])
    assert np.array_equal(neighbour, owner[:neighbour.size] + 1)
    used = [set(faces[column[owner] == i].ravel().tolist()) for i in range(4)]
    assert all(not (used[i] & used[j]) for i in range(4) for j in range(i))

    r_co = problem.rod.clad_outer_radius
    text = _body(region, "phaseProperties")
    levels = -HEIGHT + HEIGHT * np.arange(2 * problem.n_cells + 1) / (2 * problem.n_cells)
    for c in range(problem.n_channels):
        xyz = points[sorted(used[c + 1])]
        extent = xyz.max(axis=0) - xyz.min(axis=0)
        area = extent[0] * extent[1]
        assert np.allclose(np.unique(xyz[:, 2]), levels, rtol=0.0, atol=1e-12)
        block = re.search(r'"ch%d"\s*\{(.*?)powerModel' % c, text, re.S).group(1)
        fraction = float(re.search(r"volumeFraction\s+(\S+);", block).group(1))
        d_h = float(re.search(r"Dh\s+(\S+);", block).group(1))
        assert (1.0 - fraction) * area == pytest.approx(problem.flow_area[c], rel=1e-13)
        assert fraction * area / (math.pi * r_co ** 2) == pytest.approx(problem.n_rods[c],
                                                                        rel=1e-13)
        # nuclearFuelPin's heat-transfer area per unit volume is 2 volumeFraction / r_co
        assert 2.0 * fraction / r_co * area == pytest.approx(problem.heated_perimeter[c],
                                                            rel=1e-13)
        assert d_h == problem.hydraulic_diameter[c]

    participant.set_input("power", cosine(problem))
    participant.advance(1.0)
    run = os.path.join(participant.root, sorted(
        name for name in os.listdir(participant.root) if name.startswith("run-"))[0])
    log = os.path.join(run, "log.checkMesh")
    code = RUNNER.run(["checkMesh", "-region", "fluidRegion", "-constant"], cwd=run, log=log,
                      timeout=120.0)
    with open(log) as f:
        report = f.read()
    assert code == 0 and "Mesh OK." in report, report[-1500:]
    regions = int(re.search(r"Number of regions: (\d+)", report).group(1))
    measured(f"checkMesh: Mesh OK, {regions} regions not connected by any face "
             f"(3 channels and the guard cell), {owner.max() + 1} cells")
    assert regions == 4 and "not connected by any face" in report


# ---- energy balance ---------------------------------------------------------------------
BALANCE_CASES = {
    "two channels": dict(),
    "direct heating, three sub-cells": dict(problem=dict(direct_fraction=0.026),
                                            options=dict(axial_refinement=3)),
    "fractional rods, other flows and inlets": dict(
        problem=dict(rods=(264.0, 131.75, 66.25)), flow=(1.0, 0.9, 1.15), inlet=(0.0, -8.0, 5.0)),
    "sixteen cells of unequal height": dict(heights=True),
}


@pytest.mark.parametrize("case", sorted(BALANCE_CASES))
def test_energy_balance(case, genfoam):
    """Steady state: in every channel the mass flow times the outlet enthalpy
    rise is the channel's power, within the tolerance the adapter states."""
    spec = BALANCE_CASES[case]
    problem = pwr_problem(**spec.get("problem", {}))
    if spec.get("heights"):
        z = HEIGHT * np.linspace(0.0, 1.0, 17) ** 1.3
        problem = problem.with_(z_faces=z)
    power = cosine(problem)
    participant = genfoam(problem, **spec.get("options", {}))
    participant.set_input("power", power)
    if "flow" in spec:
        participant.set_input("mass_flow", problem.mass_flow * np.array(spec["flow"]))
        participant.set_input("inlet_temperature",
                              problem.inlet_temperature + np.array(spec["inlet"]))
    info = participant.advance(1.0)
    flow, inlet = participant.inputs["mass_flow"], participant.inputs["inlet_temperature"]
    rise = participant.output("outlet_enthalpy_rise")
    channels = flow * rise / power.sum(axis=1) - 1.0
    ends = [float(np.max(np.abs(participant.last["mass_flow_" + end] / flow - 1.0)))
            for end in ("inlet", "outlet")]
    exact = LiquidWater(PRESSURE)
    table = float(np.max(np.abs(exact.enthalpy(participant.output("outlet_temperature"))
                                - exact.enthalpy(inlet) - rise)))
    measured(f"{case}: balance by channel {np.array2string(channels, precision=2)}, "
             f"balance() {info.balance:.2e} (allowed {participant.balance_tolerance:g}); "
             f"GeN-Foam's mass flow against the input: inlet {ends[0]:.1e}, outlet {ends[1]:.1e}; "
             f"enthalpy rise against IF97 between the two temperatures {table:.3f} J/kg")
    assert participant.balance_tolerance <= 1e-10
    assert np.max(np.abs(channels)) <= participant.balance_tolerance
    assert abs(info.balance) <= participant.balance_tolerance
    assert ends[0] <= 1e-12 and ends[1] <= 1e-10
    assert table <= 1.5                     # J/kg: linear interpolation of c_p in the table


def test_gravity_and_conduction_along_the_coolant_are_options(genfoam):
    """What the two options that the problem does not have do to the balance:
    gravity takes the work m g L, conduction lets heat out through the inlet
    face; the adapter then states no balance (gravity) or a looser one."""
    problem = pwr_problem()
    power = cosine(problem)
    plain = steady(genfoam, problem, power)
    heavy = steady(genfoam, problem, power, gravity=GRAVITY)
    work = (problem.mass_flow * heavy.output("outlet_enthalpy_rise") - power.sum(axis=1)) \
        / (-problem.mass_flow * GRAVITY * HEIGHT)
    drop = heavy.last["pressure_drop"] - plain.last["pressure_drop"]
    column = float(np.mean(heavy.water.density(heavy.last["fields"]["T"][0]))) * GRAVITY * HEIGHT
    conducting = steady(genfoam, problem, power, axial_conduction=True)
    measured(f"gravity: balance {heavy.balance():.4e} (-m g L / P = "
             f"{-FLOW * GRAVITY * HEIGHT / POWER:.4e}), missing heat over m g L "
             f"{np.array2string(work, precision=5)}; pressure drop {plain.last['pressure_drop'][0]:.1f}"
             f" Pa without and {heavy.last['pressure_drop'][0]:.1f} Pa with gravity "
             f"(difference {drop[0]:.1f}, mean density of GeN-Foam's cells x g x L = "
             f"{column:.1f}); "
             f"conduction along the coolant: balance {conducting.balance():.2e}")
    assert heavy.balance_tolerance == math.inf and conducting.balance_tolerance == 1e-6
    assert np.all(np.abs(work - 1.0) < 5e-3)
    assert abs(drop[0] / column - 1.0) < 2e-3
    assert -1e-6 < conducting.balance() < -1e-10
    assert abs(plain.balance()) <= plain.balance_tolerance


@pytest.mark.parametrize("pressure, inlet, per_assembly",
                         ((7.0e6, 500.0, 12.0e6), (17.5e6, 559.15, 17.7e6)))
def test_other_pressures(pressure, inlet, per_assembly, genfoam):
    """The water tables are those of the problem's pressure: 7 MPa, where the
    liquid range ends at saturation (558.98 K), and 17.5 MPa, where it ends
    with IF97 region 1 (623.15 K). Energy balance; the coolant outputs
    against IF97 evaluated directly at the cell's mean enthalpy; the film
    coefficient against the correlation with IF97 evaluated directly."""
    problem = pwr_problem().with_(pressure=pressure, inlet_temperature=np.full(2, inlet))
    power = cosine(problem, per_assembly)
    participant = steady(genfoam, problem, power)
    out, exact, table = outputs(participant), LiquidWater(pressure), participant.water
    assert table.saturated == (pressure < 16.5e6)
    assert table.t_high == pytest.approx(558.98 if table.saturated else 623.15, abs=0.01)
    rise = np.cumsum(power, axis=1) / problem.mass_flow[:, None]
    h_mean = exact.enthalpy(problem.inlet_temperature)[:, None] + rise \
        - 0.5 * power / problem.mass_flow[:, None]
    t_mean = exact.temperature(h_mean)
    slope = np.abs(exact.density(t_mean + 0.5) - exact.density(t_mean - 0.5))
    gaps = dict(
        temperature=float(np.max(np.abs(out["coolant_temperature"] - t_mean))),
        density=float(np.max(np.abs(out["coolant_density"] - exact.density(t_mean)) / slope)),
        rise=float(np.max(np.abs(out["outlet_enthalpy_rise"] - rise[:, -1])
                          / exact.state(out["outlet_temperature"]).heat_capacity)))
    fields = participant.last["fields"]
    film = float(np.max(np.abs(
        fields["htc"] / dittus_boelter(problem, fields["T"], problem.mass_flow) - 1.0
        - reynolds_effect(participant))))
    superheat = participant.last["wall_superheat"]
    measured(f"{pressure / 1e6:g} MPa, inlet {inlet:g} K, {per_assembly / 1e6:g} MW per assembly: "
             f"liquid table to {table.t_high:.2f} K ("
             f"{'saturation' if table.saturated else 'the end of IF97 region 1'}), coolant "
             f"{out['coolant_temperature'].min():.2f} to {out['outlet_temperature'].max():.2f} K; "
             f"balance {participant.balance():.1e} (allowed {participant.balance_tolerance:g}); "
             f"against IF97 at the cell's mean enthalpy: temperature {gaps['temperature']:.1e} K, "
             f"density {gaps['density']:.1e} K, outlet enthalpy rise {gaps['rise']:.1e} K "
             f"(allowed {participant.conformance['water']:.1e} K); film coefficient against the "
             f"correlation with IF97, less the effect of its Reynolds number, {film:.1e}; "
             f"cladding surface {superheat:+.2f} K from saturation")
    assert abs(participant.balance()) <= participant.balance_tolerance
    assert max(gaps.values()) <= participant.conformance["water"]
    assert film <= 1e-5
    assert math.isnan(superheat) != table.saturated


# ---- zero power, causality, independence -----------------------------------------------
def test_zero_power(genfoam):
    """With no power every temperature of a channel is its inlet temperature
    (the channels are given different ones), also coming from a state with
    power."""
    problem = pwr_problem()
    inlet = np.array([T_IN, T_IN - 10.0])
    participant = genfoam(problem)
    participant.set_input("inlet_temperature", inlet)

    def distance():
        participant.set_input("power", np.zeros(problem.shape))
        info = participant.advance(1.0)
        out = outputs(participant)
        assert math.isnan(info.balance)
        gap = max(float(np.max(np.abs(out[name] - (inlet[:, None] if out[name].ndim == 2
                                                   else inlet)))) for name in TEMPERATURES)
        density = float(np.max(np.abs(out["coolant_density"]
                                      - participant.water.density(inlet)[:, None])))
        return gap, density, float(np.max(np.abs(out["outlet_enthalpy_rise"])))

    cold = distance()
    participant.set_input("power", cosine(problem))
    participant.advance(1.0)
    assert participant.output("fuel_temperature_centre").max() > 1200.0
    after = distance()
    allowed = participant.conformance["zero_power"]
    measured(f"zero power: temperatures within {cold[0]:.2e} K of the inlet's (after a state "
             f"with power {after[0]:.2e} K; allowed {allowed:g}), density {cold[1]:.1e} kg/m^3, "
             f"outlet enthalpy rise {cold[2]:.1e} J/kg")
    assert allowed <= 1e-9
    for gap, density, rise in (cold, after):
        assert gap <= allowed and density <= 2.0 * allowed and rise <= 5.0e3 * allowed


def test_causality(genfoam):
    """More power in a cell changes no coolant value below it. The rod below
    does change, through the velocity GeN-Foam evaluates the film coefficient
    with: a limitation, measured here."""
    problem = pwr_problem()
    power = cosine(problem)
    k = 5
    more = power.copy()
    more[0, k] *= 1.5
    a = outputs(steady(genfoam, problem, power))
    participant = steady(genfoam, problem, more)
    b = outputs(participant)
    below = max(float(np.max(np.abs(b["coolant_temperature"][0, :k]
                                    - a["coolant_temperature"][0, :k]))),
                float(np.max(np.abs(b["coolant_density"][0, :k] - a["coolant_density"][0, :k])))
                / PER_KELVIN["kg/m^3"])
    above = float(np.min(np.abs(b["coolant_temperature"][0, k:] - a["coolant_temperature"][0, k:])))
    film = b["heat_transfer_coefficient"][0, k - 1] / a["heat_transfer_coefficient"][0, k - 1] - 1.0
    rod = max(float(np.max(np.abs(b[name][0, :k] - a[name][0, :k]))) for name in ROD_TEMPERATURES)
    allowed = participant.conformance["causality"]
    measured(f"causality: +50 % power in cell {k}: coolant below changed by {below:.2e} K "
             f"(allowed {allowed:g}), from the cell upward by {above:.2f} K or more; the film "
             f"coefficient of the cell below by {film:+.2e} and the rod temperatures below by "
             f"up to {rod:.3f} K")
    assert allowed <= 1e-9 and below <= allowed and above > 0.5
    assert 1e-4 < abs(film) < 5e-3 and 1e-3 < rod < 0.2


def test_the_channels_are_independent(genfoam):
    """Other power, flow and inlet temperature in one channel change nothing
    in the other, in a steady state and in a transient step."""
    problem = pwr_problem()
    power = cosine(problem)
    other = dict(mass_flow=problem.mass_flow * np.array([1.0, 0.8]),
                 inlet_temperature=problem.inlet_temperature + np.array([0.0, -7.0]))
    power_other = power * np.array([[1.0], [1.3]])
    base = steady(genfoam, problem, power)
    changed = steady(genfoam, problem, power_other, inputs=other)
    a, b = outputs(base), outputs(changed)
    gap = kelvins(a, b, channels=0)
    moved = float(np.max(np.abs(a["fuel_temperature"][1] - b["fuel_temperature"][1])))
    # a transient step from one steady state, with and without the changes
    twin = genfoam(problem)
    twin.restore_state(base.save_state())
    for participant in (base, twin):
        participant.start_transient()
    twin.set_input("power", power_other)
    for name, values in other.items():
        twin.set_input(name, values)
    base.advance(0.1)
    twin.advance(0.1)
    step = kelvins(outputs(base), outputs(twin), channels=0)
    allowed = base.conformance["independence"]
    measured(f"independence: channel 0 changed by {gap[0]:.2e} K ({gap[1] or 'bit-equal'}) in "
             f"a steady state and by {step[0]:.2e} K ({step[1] or 'bit-equal'}) in a step of "
             f"0.1 s when channel 1 was given +30 % power, 80 % flow and an inlet 7 K colder "
             f"(its fuel temperature moved by {moved:.1f} K); allowed {allowed:g}")
    assert allowed <= 1e-9 and gap[0] <= allowed and step[0] <= allowed and moved > 20.0


# ---- the rod -----------------------------------------------------------------------------
ROD_CASES = {
    "two channels": dict(),
    "three sub-cells": dict(options=dict(axial_refinement=3)),
    "fractional rods": dict(problem=dict(rods=(264.0, 131.75, 66.25))),
    "direct heating, 21 nodes": dict(problem=dict(direct_fraction=0.026, fuel_rings=20)),
}


@pytest.mark.parametrize("case", sorted(ROD_CASES))
def test_rod_differences(case, genfoam):
    """Constant conductivities, power uniform along the rod: the differences
    across pellet, gap and cladding and the pellet's average equal their
    closed forms; the film difference to the water GeN-Foam's rod exchanges
    heat with is the heat flux over GeN-Foam's coefficient; that coefficient
    is Dittus-Boelter but for GeN-Foam's Reynolds number, whose effect
    follows from the density along the channel; and against the coolant
    output the film difference is larger by half the transfer units of a
    GeN-Foam cell, as the adapter states."""
    spec = ROD_CASES[case]
    problem = pwr_problem(**spec.get("problem", {}))
    power = uniform(problem)
    participant = steady(genfoam, problem, power, **spec.get("options", {}))
    out, exact, table = outputs(participant), rod_formulas(problem, power), participant.conformance
    a = problem.rod.doppler_weight
    parts = dict(
        pellet=(out["fuel_temperature_centre"] - out["fuel_temperature_surface"]) / exact["pellet"],
        gap=(out["fuel_temperature_surface"] - out["clad_temperature_inner"]) / exact["gap"],
        cladding=(out["clad_temperature_inner"] - out["clad_temperature_outer"])
        / exact["cladding"],
        average=(out["fuel_temperature_average"] - out["fuel_temperature_surface"])
        / exact["average"])
    error = {name: float(np.max(np.abs(value - 1.0))) for name, value in parts.items()}
    doppler = float(np.max(np.abs(out["fuel_temperature"] - (1.0 - a) * out["fuel_temperature_centre"]
                                  - a * out["fuel_temperature_surface"]) / exact["pellet"]))
    # GeN-Foam's own cells: the rod against the water leaving the cell
    fields, r = participant.last["fields"], participant.refinement
    flux = np.repeat(exact["flux"], r, axis=1)
    own = float(np.max(np.abs((fields["Tco"] - fields["T"]) * fields["htc"] / flux - 1.0)))
    correlation = fields["htc"] / dittus_boelter(problem, fields["T"], problem.mass_flow) - 1.0
    predicted = reynolds_effect(participant)
    density = np.interp(fields["T"], participant.water.t, participant.water.rho)
    last = density[:, -1] / density[:, -2] - 1.0
    # the film difference as the conformance test forms it
    row = float(np.max(np.abs((out["clad_temperature_outer"] - out["coolant_temperature"])
                              * dittus_boelter(problem, out["coolant_temperature"],
                                               problem.mass_flow) / exact["flux"] - 1.0)))
    measured(f"rod, {case}: " + ", ".join(f"{n} {v:.1e}" for n, v in error.items())
             + f", Doppler {doppler:.1e} (allowed {table['rod']:g}); film against GeN-Foam's own "
             f"cell temperature and coefficient {own:.1e}; that coefficient against "
             f"Dittus-Boelter with IF97 and the channel's mass flux {correlation.min():+.2e} to "
             f"{correlation.max():+.2e} (first cell {correlation[0, 0]:+.2e}, last "
             f"{correlation[0, -1]:+.2e}, between {correlation[0, 1:-1].min():+.2e} to "
             f"{correlation[0, 1:-1].max():+.2e}; the density changes by {last[0]:+.2e} over the "
             f"last cell), and less what its Reynolds number explains "
             f"{np.max(np.abs(correlation - predicted)):.1e}; film against the coolant output "
             f"{row:.4f} (allowed {table['film']:.4f}); q' = {exact['q'].max():.0f} W/m")
    assert table["rod"] <= 1e-6 and table["average"] <= 1e-6
    assert max(error["pellet"], error["gap"], error["cladding"], doppler) <= table["rod"]
    assert error["average"] <= table["average"]
    assert own <= 1e-9
    assert np.max(np.abs(correlation)) <= 6e-3
    assert np.max(np.abs(correlation - predicted)) <= 1e-5
    assert np.all(np.abs(correlation[:, -1] / (0.2 * last) - 1.0) < 0.02)
    assert 0.6 * table["film"] <= row <= table["film"]


def test_cladding_without_the_compensation(genfoam):
    """effective_cladding=False gives GeN-Foam the problem's cladding
    conductivity: its two nodes then have the conductance 2 pi k r_mid / dr,
    and the difference across the cladding is off by exactly that."""
    problem = pwr_problem()
    power = uniform(problem)
    participant = steady(genfoam, problem, power, effective_cladding=False)
    out, exact = outputs(participant), rod_formulas(problem, power)
    cladding = (out["clad_temperature_inner"] - out["clad_temperature_outer"]) / exact["cladding"]
    two_nodes = (R_CO - R_CI) / (0.5 * (R_CO + R_CI)) / math.log(R_CO / R_CI)
    pellet = (out["fuel_temperature_centre"] - out["fuel_temperature_surface"]) / exact["pellet"]
    measured(f"cladding, not compensated: difference across it {cladding.min() - 1.0:+.4e} "
             f"(two nodes: {two_nodes - 1.0:+.4e}), "
             f"{float(np.max(np.abs(cladding - 1.0) * exact['cladding'])):.4f} K of "
             f"{exact['cladding'].max():.2f} K; allowed {participant.conformance['rod']:.4e}")
    assert np.max(np.abs(cladding - two_nodes)) <= 1e-10
    assert np.max(np.abs(cladding - 1.0)) <= participant.conformance["rod"] < 2e-3
    assert np.max(np.abs(pellet - 1.0)) <= 1e-10
    assert "effective_cladding is off" in " ".join(participant.limitations)


def test_the_rod_stores_the_heat_the_problem_says(genfoam):
    """The heat capacity of the rod as GeN-Foam uses it, measured by an
    energy balance: without power, the inlet temperature is raised by 20 K
    and the transient followed to its end; what the water brought in and did
    not take out, less what the water itself keeps, went into the rods. With
    effective_cladding it is the problem's heat capacity; without, the
    cladding's part is short by what GeN-Foam's node areas say."""
    problem = pwr_problem(n_cells=4, rods=(RODS,))
    t0, t1, dt, steps = T_IN, T_IN + 20.0, 1.0, 100
    # GeN-Foam's two cladding nodes: the inner one with the pellet's node spacing
    spacing = R_FUEL / problem.rod.fuel_rings
    share = ((R_CI + 0.5 * spacing) ** 2 - R_CI ** 2 + R_CO ** 2
             - (R_CO - 0.5 * (R_CO - R_CI)) ** 2) / (R_CO ** 2 - R_CI ** 2)
    exact_fuel = math.pi * R_FUEL ** 2 * C_FUEL
    exact_clad = math.pi * (R_CO ** 2 - R_CI ** 2) * C_CLAD
    stored = {}
    for effective in (True, False):
        participant = genfoam(problem, effective_cladding=effective, max_time_step=dt,
                              transient_outer=40)
        participant.set_input("power", np.zeros(problem.shape))
        participant.advance(1.0)
        water = participant.water
        participant.start_transient()
        participant.set_input("inlet_temperature", np.array([t1]))
        h_in, brought = float(water.enthalpy(t1)), 0.0
        for _ in range(steps):
            participant.advance(dt)
            h_out = float(water.enthalpy(participant.output("outlet_temperature")[0]))
            brought += dt * (FLOW * h_in - participant.last["mass_flow_outlet"][0] * h_out)
        end = participant.output("clad_temperature_inner")
        assert np.max(np.abs(end - t1)) < 1e-6          # the transient is over
        volume = problem.flow_area[0] * HEIGHT
        kept = volume * float(water.density(t1) * water.enthalpy(t1)
                              - water.density(t0) * water.enthalpy(t0))
        stored[effective] = (brought - kept) / (t1 - t0) / (RODS * HEIGHT)      # J/(m K), a rod
    measured(f"heat capacity of a rod by energy balance: {stored[True]:.3f} J/(m K) with "
             f"effective_cladding (the problem's: {exact_fuel + exact_clad:.3f}), "
             f"{stored[False]:.3f} without, {stored[True] - stored[False]:.3f} less, which is "
             f"{100.0 * (stored[True] - stored[False]) / exact_clad:.2f} % of the cladding's "
             f"{exact_clad:.3f} (GeN-Foam's node areas: {100.0 * (1.0 - share):.2f} %)")
    assert stored[True] == pytest.approx(exact_fuel + exact_clad, rel=2e-4)
    assert stored[True] - stored[False] == pytest.approx((1.0 - share) * exact_clad, rel=5e-3)
    assert 0.10 < 1.0 - share < 0.20


# ---- steady state and transient ---------------------------------------------------------
def test_a_steady_state_is_a_fixed_point_of_the_transient(genfoam):
    problem = pwr_problem()
    participant = steady(genfoam, problem, cosine(problem))
    before = outputs(participant)
    participant.start_transient()
    worst = (0.0, "")
    for dt in (0.01, 0.1, 1.0, 10.0):
        info = participant.advance(dt)
        assert info.mode == "transient"
        gap = kelvins(before, outputs(participant))
        worst = max(worst, gap)
        temperature = max(float(np.max(np.abs(before[name] - participant.output(name))))
                          for name in TEMPERATURES)
        measured(f"fixed point: after a step of {dt:g} s ({participant.last['steps']} GeN-Foam "
                 f"steps) the outputs moved by {gap[0]:.2e} K ({gap[1]}), the temperatures by "
                 f"{temperature:.2e} K")
    allowed = participant.conformance["fixed_point"]
    assert participant.time == pytest.approx(1.0 + 11.11) and allowed <= 1e-9
    assert worst[0] <= allowed, worst


def test_relaxation_to_the_steady_state_of_a_new_power(genfoam):
    """After a step of the power by +20 % the rod responds with its inertia,
    the transient ends at the steady state of the new power, and a steady
    solve from the transient's state gives that state too."""
    problem = pwr_problem()
    power = cosine(problem)
    target = outputs(steady(genfoam, problem, 1.2 * power))
    participant = steady(genfoam, problem, power, max_time_step=0.1)
    start = outputs(participant)
    way = float(np.max(np.abs(target["fuel_temperature"] - start["fuel_temperature"])))
    participant.start_transient()
    participant.set_input("power", 1.2 * power)
    participant.advance(0.01)
    first = float(np.max(np.abs(participant.output("fuel_temperature")
                                - start["fuel_temperature"]))) / way
    history = []
    for _ in range(30):
        participant.advance(5.0)
        history.append(kelvins(target, outputs(participant))[0])
    allowed = participant.conformance["relaxation"]
    measured(f"relaxation after +20 % power: a first step of 0.01 s covers {first:.4f} of the "
             f"fuel temperature's way ({way:.1f} K); distance from the new steady state "
             + ", ".join(f"{history[i]:.1e} K at {5 * (i + 1)} s" for i in (0, 4, 9, 14, 19, 29))
             + f" (allowed at the end {allowed:g})")
    assert 0.0 < first < 0.05
    assert all(b < a for a, b in zip(history[:14], history[1:15]))      # monotone while resolved
    assert allowed <= 1e-3 and history[-1] <= allowed
    # back to steady mode from the transient's state
    participant.mode = "steady"
    participant.advance(1.0)
    again = kelvins(target, outputs(participant))
    measured(f"a steady solve from the transient's end state: {again[0]:.2e} K ({again[1]}) from "
             f"the steady state found from a uniform start")
    assert again[0] <= participant.conformance["fixed_point"]


def test_a_steady_solve_continues_from_the_previous_one(genfoam):
    problem = pwr_problem()
    power = cosine(problem)
    participant = steady(genfoam, problem, power)
    cold_runs = participant.last["runs"]
    participant.set_input("power", 1.05 * power)
    participant.set_input("mass_flow", 0.97 * problem.mass_flow)
    participant.advance(1.0)
    assert participant.time == 2.0 and participant.step_count == 2
    fresh = steady(genfoam, problem, 1.05 * power, inputs=dict(mass_flow=0.97 * problem.mass_flow))
    gap = kelvins(outputs(participant), outputs(fresh))
    measured(f"steady from the previous solution: {gap[0]:.2e} K ({gap[1]}) from the solution "
             f"found from a uniform start; {participant.last['runs']} GeN-Foam run(s), "
             f"{cold_runs} from the uniform start; last changes of a temperature over a "
             f"pseudo-time step {participant.last['steady_changes'][-1]} K")
    assert gap[0] <= participant.conformance["fixed_point"]


# ---- state: rollback, bytes, continued runs ---------------------------------------------
def test_rollback(genfoam):
    """Save, steps with other inputs, restore, step: bit-equal to the step
    without the detour, any number of times; and a state folder is not
    written to again."""
    problem = pwr_problem()
    power = cosine(problem)
    participant = steady(genfoam, problem, power)
    participant.start_transient()
    participant.set_input("power", 1.1 * power)
    participant.advance(0.05)
    snapshot = participant.save_state()
    state = snapshot["_state"]
    assert isinstance(state, GeNFoamState) and participant._state is state
    digest = folder_digest(state.path)
    participant.advance(0.05)
    direct, clock = outputs(participant), participant.time
    for attempt in range(2):
        participant.set_input("power", 1.3 * power)
        participant.set_input("inlet_temperature", problem.inlet_temperature - 5.0)
        participant.advance(0.02)
        participant.advance(0.3)
        assert not bit_equal(direct, outputs(participant))
        participant.restore_state(snapshot)
        assert participant.inputs["power"][0, 0] == 1.1 * power[0, 0]
        participant.advance(0.05)
        assert bit_equal(direct, outputs(participant)), kelvins(direct, outputs(participant))
        assert participant.time == clock
    assert folder_digest(state.path) == digest
    assert sorted(os.listdir(state.path)) == state.files()
    measured(f"rollback: the step after a restore is bit-equal to the step without the detour "
             f"(twice from one snapshot); the state folder ({len(state.files())} files) is "
             f"unchanged")
    assert participant.conformance["rollback"] == 0.0


def test_state_folders_live_as_long_as_they_are_referred_to(genfoam):
    problem = pwr_problem()
    participant = steady(genfoam, problem, cosine(problem))
    root = participant.root

    def folders(prefix):
        return sorted(name for name in os.listdir(root) if name.startswith(prefix))

    participant.start_transient()
    snapshot = participant.save_state()
    kept = snapshot["_state"].path
    for _ in range(3):
        participant.advance(0.01)
    gc.collect()
    assert folders("run-") == []                       # the run folders are gone
    assert len(folders("state-")) == 2 and os.path.isdir(kept)
    del participant
    gc.collect()
    assert os.path.isdir(kept) and folders("state-") == [os.path.basename(kept)]
    assert "const" not in os.listdir(root)
    with pytest.raises(TypeError, match="state_to_bytes"):
        pickle.dumps(snapshot)                         # a handle is not a state
    del snapshot
    gc.collect()
    assert not os.path.exists(root)


def test_bytes_round_trip(genfoam):
    """state_from_bytes(state_to_bytes()) restores the state in the same
    participant and in a new one, which then continues bit-equal; a
    checkpoint of another discretization is refused."""
    problem = pwr_problem()
    power = cosine(problem)
    participant = steady(genfoam, problem, power)
    participant.start_transient()
    participant.set_input("power", 1.2 * power)
    participant.advance(0.05)
    data = participant.state_to_bytes()
    here = outputs(participant)
    participant.advance(0.05)
    direct = outputs(participant)

    participant.advance(0.2)
    participant.restore_state(participant.state_from_bytes(data))
    assert bit_equal(here, outputs(participant))
    participant.advance(0.05)
    assert bit_equal(direct, outputs(participant))

    fresh = genfoam(problem)
    snapshot = fresh.state_from_bytes(data)
    assert os.path.dirname(snapshot["_state"].path) == fresh.root
    fresh.restore_state(snapshot)
    assert fresh.mode == "transient" and fresh.time == pytest.approx(1.05)
    assert bit_equal(here, outputs(fresh))
    fresh.advance(0.05)
    assert bit_equal(direct, outputs(fresh)), kelvins(direct, outputs(fresh))
    for other in (dict(axial_refinement=2), dict(fuel_nodes=9), dict(guard_cell=False),
                  dict(pressure_level=None)):
        with pytest.raises(ValueError, match="checkpoint of another problem"):
            genfoam(problem, **other).state_from_bytes(data)
    measured(f"bytes: a checkpoint of {len(data)} bytes (2 channels of 8 cells) restores "
             f"bit-equal in the same participant and in a new one, and both continue bit-equal")
    assert participant.conformance["bytes"] == 0.0


def test_a_continued_run_is_the_uninterrupted_one(genfoam):
    """Twenty steps in one GeN-Foam run against twenty runs of one step, and
    against runs of unequal length, after a power step."""
    problem = pwr_problem()
    power = cosine(problem)

    def after(pieces, **options):
        participant = steady(genfoam, problem, power, **options)
        participant.start_transient()
        participant.set_input("power", 1.2 * power)
        for dt in pieces:
            participant.advance(dt)
        assert participant.time == pytest.approx(1.2)
        return outputs(participant)

    one = after([0.2])
    many = after([0.01] * 20)
    mixed = after([0.03, 0.01, 0.11, 0.05])
    gaps = kelvins(one, many), kelvins(one, mixed)
    measured(f"continued runs: 20 runs of one step against one run of 20 steps "
             f"{gaps[0][0]:.2e} K ({gaps[0][1]}); runs of 3, 1, 11 and 5 steps {gaps[1][0]:.2e} K")
    assert gaps[0][0] <= 1e-9 and gaps[1][0] <= 1e-9


def test_what_the_guard_cell_keeps_out(genfoam):
    """Without the guard cell the first cell of channel 0 moves twice as far
    as it should in the first time step of every GeN-Foam run (its old-time
    temperatures are taken after the first outer iteration); no other cell
    is touched. With the guard cell the solution is the same in all others
    and right in that one."""
    problem = pwr_problem()
    power = cosine(problem)
    result = {}
    for guard in (True, False):
        participant = steady(genfoam, problem, power, guard_cell=guard)
        start = outputs(participant)
        participant.start_transient()
        participant.set_input("power", 1.2 * power)
        participant.advance(0.01)
        one = outputs(participant)
        for _ in range(19):
            participant.advance(0.01)
        result[guard] = start, one, outputs(participant)
    name = "fuel_temperature_centre"
    assert kelvins(result[True][0], result[False][0])[0] <= 1e-10      # the same steady state
    step = result[True][1][name] - result[True][0][name]              # the right first step
    excess = result[False][1][name] - result[True][1][name]
    ratio = excess[0, 0] / step[0, 0]
    elsewhere = np.abs(excess)
    elsewhere[0, 0] = 0.0
    late = result[False][2][name] - result[True][2][name]
    measured(f"guard cell: without it the pellet centre of cell 0, channel 0 moves by "
             f"{step[0, 0] + excess[0, 0]:.5f} K in the first step of 0.01 s after +20 % power "
             f"where {step[0, 0]:.5f} K is right ({ratio:.3f} too many), every other cell is "
             f"within {elsewhere.max():.1e} K; after 20 runs of one step the cell is off by "
             f"{late[0, 0]:.4f} K")
    assert 0.9 < ratio < 1.1
    assert elsewhere.max() < 1e-4 and abs(late[0, 0]) > 5.0 * abs(excess[0, 0])
    assert "guard_cell is off" in " ".join(steady(genfoam, problem, power,
                                                  guard_cell=False).limitations)


# ---- solids that depend on temperature ---------------------------------------------------
def test_temperature_dependent_solids_need_reference_temperatures(genfoam):
    problem = pwr_problem(fuel=fuel_laws(), clad=clad_laws())
    with pytest.raises(ValueError, match="solid_reference_temperature") as refused:
        genfoam(problem)
    assert "fuel conductivity" in str(refused.value)
    with pytest.raises(ValueError, match="the clad conductivity"):
        genfoam(problem, solid_reference_temperature=dict(fuel=900.0))
    with pytest.raises(ValueError, match="the clad volumetric_heat_capacity"):
        genfoam(pwr_problem(clad=Solid(K_CLAD, clad_laws().volumetric_heat_capacity)))
    with pytest.raises(ValueError, match="'fuel' and 'clad'"):
        genfoam(problem, solid_reference_temperature=dict(fuel=900.0, cladding=600.0))
    # a constant needs no reference temperature
    genfoam(pwr_problem(clad=clad_laws()), solid_reference_temperature=dict(clad=600.0))

    participant = genfoam(problem, solid_reference_temperature=REFERENCE)
    fuel, clad = problem.rod.fuel, problem.rod.clad
    constants = dict(fuel_k=float(evaluate(fuel.conductivity, 900.0)),
                     fuel_rhocp=float(evaluate(fuel.volumetric_heat_capacity, 900.0)),
                     clad_k=float(evaluate(clad.conductivity, 600.0)),
                     clad_rhocp=float(evaluate(clad.volumetric_heat_capacity, 600.0)))
    assert participant.describe()["solid_constants"] == constants
    assert "Replaced in this participant: fuel conductivity by" in participant.limitations[0]
    power = cosine(problem)
    participant.set_input("power", power)
    participant.advance(1.0)
    # it is the solution of the problem with these constants
    same = steady(genfoam, pwr_problem(
        fuel=Solid(constants["fuel_k"], constants["fuel_rhocp"]),
        clad=Solid(constants["clad_k"], constants["clad_rhocp"])), power)
    assert bit_equal(outputs(participant), outputs(same))
    pellet = participant.output("fuel_temperature_centre") \
        - participant.output("fuel_temperature_surface")
    q = power / (problem.n_rods[:, None] * problem.dz[None, :])
    assert np.max(np.abs(pellet * 4.0 * math.pi * constants["fuel_k"] / q - 1.0)) <= 1e-10
    measured(f"temperature-dependent solids: refused without reference temperatures; with "
             f"900 K and 600 K the constants are {constants}, and the solution is bit-equal "
             f"to that of the problem with these constants")


# ---- failed runs -------------------------------------------------------------------------
class Meddler:
    """A runner that spoils the result of the job it ran, or does not run it."""

    def __init__(self, inner, spoil=None, error=None):
        self.inner, self.spoil, self.error = inner, spoil, error

    def run(self, argv, cwd, log, timeout=None):
        if self.error is not None:
            raise RunnerError(self.error)
        code = self.inner.run(argv, cwd, log, timeout)
        self.spoil(cwd)
        return code


def _times(run):
    """The time folders GeN-Foam wrote in a run folder (not its start)."""
    return [name for name in os.listdir(run) if re.fullmatch(r"[0-9.e+-]+", name)
            and name != "0" and os.path.isdir(os.path.join(run, name, "fluidRegion"))]


def _last_time(run):
    return os.path.join(run, max(_times(run), key=float), "fluidRegion")


def _remove(name):
    return lambda run: os.remove(os.path.join(_last_time(run), name))


def _not_a_number(run):
    path = os.path.join(_last_time(run), "T")
    with open(path) as f:
        text = f.read()
    start = text.index("(", text.index("internalField")) + 1
    value = text[start:].split(None, 1)[0]
    with open(path, "w") as f:
        f.write(text[:start] + text[start:].replace(value, "nan", 1))


def _no_results(run):
    for name in _times(run):
        shutil.rmtree(os.path.join(run, name))


FAILURES = {
    "exit code": (dict(command=("GeN-Foam", "-no-such-option")), "exit code 1"),
    "time-out": (dict(runner=Meddler(None, error="time-out after 600 s: GeN-Foam")),
                 "could not be run: time-out"),
    "no result": (dict(runner=Meddler(RUNNER, _no_results)), "wrote no result"),
    "a field is missing": (dict(runner=Meddler(RUNNER, _remove("Trad.nuclearFuelPin"))),
                           "cannot read GeN-Foam's fields"),
    "a restart field is missing": (dict(runner=Meddler(RUNNER, _remove("dgdt"))),
                                   r"did not write \['dgdt'\]"),
    "not a number": (dict(runner=Meddler(RUNNER, _not_a_number)), "field T is not finite"),
}


def test_a_failed_run_leaves_the_participant_where_it_was(genfoam):
    """Every way a run can fail raises ThermalSolveError, with the end of
    GeN-Foam's log where there is one, and changes neither the state nor the
    clock nor the outputs; the participant then continues as one that never
    failed."""
    problem = pwr_problem()
    power = cosine(problem)

    def at_start():
        participant = steady(genfoam, problem, power)
        participant.start_transient()
        participant.set_input("power", 1.2 * power)
        participant.advance(0.05)
        return participant

    participant, twin = at_start(), at_start()
    snapshot, here = participant.save_state(), outputs(participant)
    digest = folder_digest(snapshot["_state"].path)
    good = dict(command=participant.command, runner=participant.runner)

    def unchanged():
        now = participant.save_state()
        assert now["_state"] is snapshot["_state"] and folder_digest(now["_state"].path) == digest
        assert now["_t"] == snapshot["_t"] and now["_n"] == snapshot["_n"]
        assert now["mode"] == "transient" and bit_equal(here, outputs(participant))

    for what, (change, message) in FAILURES.items():
        for name, value in dict(good, **change).items():
            setattr(participant, name, value)
        for mode in ("transient", "steady"):
            participant.mode = mode
            with pytest.raises(ThermalSolveError, match=message) as failure:
                participant.advance(0.05)
            participant.mode = "transient"
            text = str(failure.value)
            assert text.startswith("genfoam: ")
            if what == "exit code":
                assert "end of " in text and "log.GeN-Foam" in text and "no-such-option" in text
            unchanged()
        measured(f"failed run ({what}): ThermalSolveError '{text.splitlines()[0][:110]}'")
    for name, value in good.items():
        setattr(participant, name, value)

    # inputs outside the model: refused before a run, or after it
    participant.set_input("inlet_temperature", np.array([640.0, T_IN]))
    with pytest.raises(ThermalSolveError, match="outside the liquid water table"):
        participant.advance(0.05)
    participant.set_input("inlet_temperature", problem.inlet_temperature)
    unchanged()
    participant.set_input("power", 3.0 * power)
    participant.mode = "steady"
    with pytest.raises(ThermalSolveError, match="leaves the liquid water table") as failure:
        participant.advance(1.0)
    measured("coolant beyond saturation: " + str(failure.value)[:150])
    participant.mode = "transient"
    participant.set_input("power", 1.2 * power)
    unchanged()

    participant.advance(0.05)
    twin.advance(0.05)
    assert bit_equal(outputs(participant), outputs(twin))
    # the cases of the failed runs are kept, marked, and no other run folder is
    failed = [name for name in os.listdir(participant.root) if name.startswith("run-")]
    assert len(failed) == 2 * len(FAILURES) + 1
    for name in failed:
        assert os.path.isfile(os.path.join(participant.root, name, "FAILED"))


def test_a_steady_iteration_that_does_not_end_is_an_error(genfoam):
    problem = pwr_problem()
    participant = genfoam(problem, steady_steps=3, steady_max_runs=2, steady_outer=2,
                          steady_tolerance=1e-13)
    participant.set_input("power", cosine(problem))
    with pytest.raises(ThermalSolveError, match="no steady state in 2 runs") as failure:
        participant.advance(1.0)
    assert participant.fields == () and participant.time == 0.0 and participant._state is None
    measured("steady iteration cut short: " + str(failure.value)[:230])
    # a first transient step needs a steady state
    with pytest.raises(RuntimeError, match="no steady state to start from"):
        participant.start_transient()


# ---- the sizes of the limitations --------------------------------------------------------
def _transient(make, problem, power, change, times, **options):
    """Outputs at ``times`` after ``change(participant)`` at t = 0, and the
    participant."""
    participant = steady(make, problem, power, **options)
    participant.start_transient()
    change(participant)
    out, t = {}, 0.0
    for end in times:
        participant.advance(end - t)
        t = end
        out[end] = outputs(participant)
    return out, participant


def test_time_step_and_outer_iterations(genfoam):
    """Implicit Euler is first order: halving the step halves the change.
    And what the default eight outer iterations leave undone."""
    problem = pwr_problem()
    power = cosine(problem)
    times = (0.2, 1.0, 5.0)

    def change(participant):
        participant.set_input("power", 1.5 * power)

    runs = {dt: _transient(genfoam, problem, power, change, times, max_time_step=dt,
                           transient_outer=16)[0] for dt in (0.04, 0.02, 0.01, 0.005)}
    halving = {dt: [max(float(np.max(np.abs(runs[dt][t][n] - runs[dt / 2][t][n])))
                        for n in TEMPERATURES) for t in times] for dt in (0.04, 0.02, 0.01)}
    for dt, gaps in halving.items():
        measured(f"time step {dt:g} s against {dt / 2:g} s after +50 % power: "
                 + ", ".join(f"{g:.4f} K at {t:g} s" for g, t in zip(gaps, times)))
    for coarse, fine in ((0.04, 0.02), (0.02, 0.01)):
        for a, b in zip(halving[coarse], halving[fine]):
            assert 1.8 < a / b < 2.2
    assert max(halving[0.01]) < 0.2

    converged = {}
    for dt, end in ((0.01, 1.0), (0.1, 2.0)):
        reference = _transient(genfoam, problem, power, change, (end,), max_time_step=dt,
                               transient_outer=30)[0][end]
        for outer in (4, 8, 16):
            out, participant = _transient(genfoam, problem, power, change, (end,),
                                          max_time_step=dt, transient_outer=outer)
            converged[dt, outer] = max(float(np.max(np.abs(out[end][n] - reference[n])))
                                       for n in TEMPERATURES)
        flow = participant.last["mass_flow_outlet"] / participant.last["mass_flow_inlet"] - 1.0
        measured(f"outer iterations against 30, steps of {dt:g} s to {end:g} s after +50 % "
                 f"power: " + ", ".join(f"{outer}: {converged[dt, outer]:.1e} K"
                                        for outer in (4, 8, 16))
                 + f"; mass flow at the outlet over the inlet's at the end {flow[0]:+.2e}")
    assert converged[0.01, 8] < 1e-4 and converged[0.1, 8] < 5e-3
    assert converged[0.01, 16] < converged[0.01, 8] < converged[0.01, 4]


def test_mass_flow_along_the_channel(genfoam):
    """GeN-Foam's continuity equation: the mass flow at the outlet is the
    inlet's in a steady state and not while the water expands."""
    problem = pwr_problem()
    power = cosine(problem)
    participant = steady(genfoam, problem, power, max_time_step=0.01)
    rest = float(np.max(np.abs(participant.last["mass_flow_outlet"] / problem.mass_flow - 1.0)))
    participant.start_transient()
    participant.set_input("power", 1.2 * power)
    peak = []
    for _ in range(10):
        participant.advance(0.1)
        peak.append(float(participant.last["mass_flow_outlet"][0] / problem.mass_flow[0] - 1.0))
    drop = participant.last["pressure_drop"][0]
    front, participant = [], steady(genfoam, problem, power, max_time_step=0.01)
    steady_drop = participant.last["pressure_drop"][0]
    participant.start_transient()
    participant.set_input("inlet_temperature", problem.inlet_temperature + 10.0)
    film = []
    for _ in range(20):
        participant.advance(0.1)
        front.append(float(participant.last["mass_flow_outlet"][0] / problem.mass_flow[0] - 1.0))
        fields = participant.last["fields"]
        # the film coefficient over the correlation's with the inlet's mass flow, less what
        # the Reynolds number does to it when the mass flow is the same along the channel
        film.append(float(np.max(fields["htc"] / dittus_boelter(problem, fields["T"],
                                                               problem.mass_flow)
                                 - 1.0 - reynolds_effect(participant))))
    measured(f"mass flow at the outlet over the inlet's: {rest:.1e} in a steady state; after "
             f"+20 % power " + ", ".join(f"{p:+.2e}" for p in peak[:3]) + f" at 0.1, 0.2, 0.3 s, "
             f"largest {max(peak):+.2e}, {peak[-1]:+.2e} at 1 s; while an inlet step of +10 K "
             f"passes {front[0]:+.2e} at 0.1 s, {front[4]:+.2e} at 0.5 s, {front[9]:+.2e} at 1 s, "
             f"{front[19]:+.2e} at 2 s, and the film coefficient is then above the "
             f"correlation's with the inlet's mass flow by up to {film[0]:+.2e}, {film[4]:+.2e}, "
             f"{film[9]:+.2e}, {film[19]:+.2e}; pressure drop {steady_drop:.0f} Pa in the steady "
             f"state, {drop:.0f} Pa 1 s after +20 % power")
    assert rest <= 1e-10 and 1e-4 < max(peak) < 2e-2 and 5e-3 < max(front) < 5e-2
    assert 0.6 * max(front) < max(film) < max(front)          # Re^0.8
    # a power pulse: 30 times the power for 0.1 s, 1.9 % of it released in the coolant
    heated = pwr_problem(direct_fraction=0.019)
    participant = steady(genfoam, heated, power, max_time_step=0.001)
    before = outputs(participant)
    participant.start_transient()
    participant.set_input("power", 30.0 * power)
    pulse = []
    for _ in range(10):
        participant.advance(0.01)
        pulse.append(float(participant.last["mass_flow_outlet"][0] / heated.mass_flow[0] - 1.0))
    after = outputs(participant)
    measured(f"30 times the power for 0.1 s (1.9 % in the coolant): mass flow at the outlet over "
             f"the inlet's up to {max(pulse):+.3f}; the coolant warms by up to "
             f"{np.max(after['coolant_temperature'] - before['coolant_temperature']):.2f} K, the "
             f"Doppler temperature by up to "
             f"{np.max(after['fuel_temperature'] - before['fuel_temperature']):.0f} K")
    assert 0.01 < max(pulse) < 0.5


# ---- the earlier validated case ------------------------------------------------------------
# The results of the comparison of the Rattle thermal engine with GeN-Foam (made outside
# GARNET, not part of this repository), "V1 steady state", 32
# cells: one rod of a PWR lattice with constant solids, GeN-Foam's settings of that work
# (gravity, conduction along the coolant, the cladding as GeN-Foam has it, tables every 0.5 K)
EARLIER = dict(
    outlet=599.9018,
    peaks=dict(clad_temperature_outer=(611.8645, 2.572), clad_temperature_inner=(641.6261, 2.229),
               fuel_temperature_surface=(814.9479, 1.886), fuel_temperature_centre=(1492.9977, 1.886)),
    fuel_average=1153.97, pressure_drop=67596.7, htc=(36545.0, 39753.0), density=(741.76, 661.41),
    imbalance=-11.67,
)
# Its transients, time step 0.0025 s: t, then bulk, cladding outer, cladding inner, pellet
# surface and centreline at the cell below mid-height (cell 15) and at the outlet cell (31)
EARLIER_TRANSIENTS = {
    "V2a, power x 1.5 at t = 0": np.array([
        [0.0, 583.42, 606.05, 638.51, 813.48, 1491.53, 599.90, 604.17, 610.59, 645.23, 779.46],
        [0.5, 584.44, 608.77, 643.93, 833.79, 1527.92, 600.76, 605.23, 612.12, 649.44, 786.67],
        [1.0, 585.52, 611.04, 647.97, 847.29, 1564.24, 602.74, 607.33, 614.46, 653.04, 793.86],
        [2.0, 586.99, 614.22, 653.73, 866.84, 1633.83, 605.49, 610.34, 617.92, 658.84, 807.70],
        [3.0, 588.03, 616.50, 657.89, 881.11, 1694.54, 607.35, 612.40, 620.34, 663.19, 820.10],
        [5.0, 589.45, 619.63, 663.63, 900.91, 1785.71, 609.80, 615.14, 623.62, 669.37, 839.79],
        [10.0, 591.11, 623.30, 670.43, 924.49, 1897.35, 612.59, 618.28, 627.48, 677.09, 866.57],
        [15.0, 591.65, 624.51, 672.68, 932.33, 1934.66, 613.50, 619.32, 628.79, 679.88, 876.79],
        [20.0, 591.83, 624.91, 673.43, 934.95, 1947.10, 613.80, 619.67, 629.25, 680.88, 880.60],
    ]),
    "V2b, inlet +10 K over 2 s": np.array([
        [0.0, 583.42, 606.05, 638.51, 813.48, 1491.53, 599.90, 604.17, 610.59, 645.23, 779.46],
        [0.5, 583.94, 606.37, 638.77, 813.55, 1491.53, 599.85, 604.11, 610.54, 645.21, 779.46],
        [1.0, 586.08, 608.27, 640.53, 814.56, 1491.53, 600.76, 604.87, 611.21, 645.48, 779.46],
        [2.0, 590.51, 612.31, 644.39, 817.45, 1491.59, 604.48, 608.38, 614.52, 647.74, 779.47],
        [3.0, 592.28, 614.17, 646.32, 819.66, 1492.04, 607.33, 611.24, 617.35, 650.29, 779.71],
        [5.0, 592.39, 614.37, 646.66, 820.71, 1494.21, 607.56, 611.57, 617.83, 651.56, 781.45],
        [10.0, 592.48, 614.53, 646.93, 821.60, 1498.06, 607.72, 611.80, 618.16, 652.50, 785.15],
    ]),
    "V2c, mass flux to 70 % over 5 s": np.array([
        [0.0, 583.42, 606.05, 638.51, 813.48, 1491.53, 599.90, 604.17, 610.59, 645.23, 779.46],
        [0.5, 583.74, 606.81, 639.19, 813.81, 1491.53, 600.15, 604.47, 610.86, 645.35, 779.46],
        [1.0, 584.26, 607.84, 640.16, 814.46, 1491.53, 600.93, 605.29, 611.62, 645.80, 779.46],
        [2.0, 585.42, 610.12, 642.35, 816.14, 1491.60, 602.82, 607.30, 613.53, 647.22, 779.50],
        [3.0, 586.74, 612.71, 644.85, 818.19, 1491.93, 604.94, 609.56, 615.72, 648.99, 779.73],
        [5.0, 589.96, 619.00, 650.96, 823.39, 1493.67, 609.92, 614.88, 620.89, 653.40, 781.12],
        [10.0, 590.65, 620.07, 652.39, 826.64, 1500.93, 611.92, 617.13, 623.42, 657.32, 787.76],
        [15.0, 590.71, 620.20, 652.62, 827.34, 1504.11, 612.06, 617.33, 623.71, 658.09, 790.98],
    ]),
}
EARLIER_OPTIONS = dict(gravity=GRAVITY, effective_cladding=False, axial_conduction=True,
                       water_table_step=0.5, water_table_low=540.0, coolant="cell")


def earlier_problem():
    d_rod, t_clad, d_pellet, pitch = 9.5e-3, 0.57e-3, 8.19e-3, 12.6e-3
    height, extrapolated, linear_power, mass_flux, n = 3.658, 3.658 + 0.40, 17.86e3, 3700.0, 32
    r_co, r_f = 0.5 * d_rod, 0.5 * d_pellet
    area = pitch ** 2 - math.pi * r_co ** 2
    z = np.linspace(0.0, height, n + 1)
    peak = linear_power / ((2.0 * extrapolated / (math.pi * height))
                           * math.sin(math.pi * height / (2.0 * extrapolated)))
    power = peak * extrapolated / math.pi * np.diff(
        np.sin(math.pi * (z - 0.5 * height) / extrapolated))
    rod = Rod(r_f, r_co - t_clad - r_f, t_clad, Solid(3.0, 10415.0 * 320.0),
              Solid(16.0, 6560.0 * 330.0), 5678.0, fuel_rings=20)
    problem = ThermalProblem(
        z_faces=z, n_rods=np.array([1.0]), flow_area=np.array([area]),
        hydraulic_diameter=np.array([4.0 * area / (math.pi * d_rod)]),
        mass_flow=np.array([mass_flux * area]), inlet_temperature=np.array([565.15]),
        pressure=15.5e6, rod=rod)
    return problem, power[None, :]


def test_the_earlier_validated_case_steady(genfoam):
    """The steady state of the earlier one-channel case to the digits its
    record prints, and field by field where its files are at hand."""
    problem, power = earlier_problem()
    assert power.sum() == pytest.approx(65331.88, abs=0.005)
    assert problem.mass_flow[0] == pytest.approx(0.3251479, abs=5e-8)
    participant = genfoam(problem, **EARLIER_OPTIONS)
    participant.set_input("power", power)
    info = participant.advance(1.0)
    out, z = outputs(participant), problem.z_centres
    table = [("outlet temperature (K)", out["outlet_temperature"][0], EARLIER["outlet"], 5e-5)]
    for name, (value, height) in EARLIER["peaks"].items():
        cell = int(np.argmax(out[name][0]))
        table.append((f"peak {name} (K)", out[name][0, cell], value, 5e-5))
        table.append((f"its height (m)", z[cell], height, 5e-4))
    table += [
        ("peak fuel average, parabolic (K)", out["fuel_temperature_average"].max(),
         EARLIER["fuel_average"], 5e-3),
        ("pressure drop (Pa)", participant.last["pressure_drop"][0], EARLIER["pressure_drop"],
         0.05),
        ("lowest film coefficient (W/(m^2 K))", out["heat_transfer_coefficient"].min(),
         EARLIER["htc"][0], 0.5),
        ("highest film coefficient", out["heat_transfer_coefficient"].max(), EARLIER["htc"][1],
         0.5),
        ("density, inlet cell (kg/m^3)", out["coolant_density"][0, 0], EARLIER["density"][0],
         5e-3),
        ("density, outlet cell", out["coolant_density"][0, -1], EARLIER["density"][1], 5e-3),
        ("imbalance (W)", info.balance * power.sum(), EARLIER["imbalance"], 5e-3),
    ]
    for what, here, there, digit in table:
        measured(f"earlier case, {what}: {here:.6f} here, {there} there, "
                 f"difference {here - there:+.1e}")
        assert abs(here - there) <= digit * 1.01, what
    reference = os.environ.get("GARNET_GENFOAM_EARLIER", "").strip()
    if not reference or not os.path.isdir(reference):
        measured("earlier case: its result files are not at hand (GARNET_GENFOAM_EARLIER); "
                 "the field-by-field comparison was not made")
        return
    from garnet.th.adapters import genfoam as module
    state, n, skip = participant._state.path, problem.n_cells, 1
    worst = {}
    for name in ("T", "Tco.nuclearFuelPin", "Tci.nuclearFuelPin", "Tfo.nuclearFuelPin",
                 "Tfi.nuclearFuelPin", "U", "p"):
        there = module._read_internal(os.path.join(reference, name), n)
        here = module._read_internal(os.path.join(state, name), n + skip)[skip:]
        if name == "p":
            here = here + (problem.pressure - participant.pressure_level)
        worst[name] = float(np.max(np.abs(here - there)))
    there = module._read_field_field(os.path.join(reference, "Trad.nuclearFuelPin"), n)
    here = module._read_field_field(os.path.join(state, "Trad.nuclearFuelPin"), n + skip)[skip:]
    worst["Trad.nuclearFuelPin"] = float(np.max(np.abs(here - there)))
    measured("earlier case, field by field (largest difference over the 32 cells): "
             + ", ".join(f"{name} {gap:.1e}" for name, gap in worst.items()))
    assert max(gap for name, gap in worst.items() if name not in ("U", "p")) <= 1e-6      # K
    assert worst["U"] <= 1e-8 and worst["p"] <= 1e-3                                # m/s, Pa


@pytest.mark.parametrize("case", sorted(EARLIER_TRANSIENTS))
def test_the_earlier_validated_case_transients(case, genfoam):
    """Its three transients with steps of 0.0025 s, at the two cells and the
    times its record prints. There the inlet temperature and the mass flux
    were ramped by GeN-Foam's own time-dependent boundary conditions in one
    run; here they are inputs that change before every step, so each step of
    a ramp is a GeN-Foam run of its own (800 and 2000 of them)."""
    problem, power = earlier_problem()
    table, dt = EARLIER_TRANSIENTS[case], 0.0025
    ramp = {"V2a": 0.0, "V2b": 2.0, "V2c": 5.0}[case[:3]]

    def inputs_at(t):
        if case.startswith("V2a"):
            participant.set_input("power", 1.5 * power)
        elif case.startswith("V2b"):
            participant.set_input("inlet_temperature",
                                  problem.inlet_temperature + 5.0 * min(t, 2.0))
        else:
            participant.set_input("mass_flow", problem.mass_flow * (1.0 - 0.3 * min(t, 5.0) / 5.0))

    participant = genfoam(problem, max_time_step=dt, transient_outer=6, **EARLIER_OPTIONS)
    participant.set_input("power", power)
    participant.advance(1.0)
    names = ("coolant_temperature", "clad_temperature_outer", "clad_temperature_inner",
             "fuel_temperature_surface", "fuel_temperature_centre")

    def row():
        out = outputs(participant)
        return [out[name][0, cell] for cell in (15, 31) for name in names]

    rows, step, runs, seconds = [row()], 0, 0, time.perf_counter()
    participant.start_transient()
    for end in table[1:, 0]:
        last = int(round(end / dt))
        while step < min(last, int(round(ramp / dt))):      # the inputs change: step by step
            step += 1
            inputs_at(step * dt)
            participant.advance(dt)
            runs += 1
        if step < last:
            inputs_at(end)
            participant.advance((last - step) * dt)
            step, runs = last, runs + 1
        rows.append(row())
    seconds = time.perf_counter() - seconds
    assert participant.time == pytest.approx(1.0 + table[-1, 0])
    gap = np.abs(np.array(rows) - table[:, 1:])
    worst = np.unravel_index(np.argmax(gap), gap.shape)
    same = int(np.sum(np.round(np.array(rows), 2) == table[:, 1:]))
    measured(f"earlier case, {case}: of the {gap.size} printed values (2 decimals) {same} are "
             f"the rounded values found here; the largest difference is {gap.max():.4f} K "
             f"(t = {table[worst[0], 0]:g} s, column {worst[1]}); {step} time steps in {runs} "
             f"GeN-Foam runs, {seconds:.1f} s; cladding surface "
             f"{participant.last['wall_superheat']:+.2f} K from saturation at the end")
    assert gap.max() <= 0.0055            # 0.005 is the rounding of the printed values
    assert same >= gap.size - 3           # a value on a rounding boundary may fall either way


# ---- GARNET's own solver and the Rattle engine on the same problem ----------------------
def test_against_garnets_solver_steady(genfoam):
    """The same problem in GARNET's own solver (garnet.th.adapters.internal).
    With the same first-order scheme (omega = 1) the two agree to what
    GeN-Foam's evaluation of the film coefficient and its water tables allow.
    Against the problem's statement (omega = 1/2, second order) the coolant
    outputs agree, and every rod temperature is higher by half the coolant
    temperature rise of a GeN-Foam cell (less the change of the film
    difference with GeN-Foam's coefficient at that temperature), which
    halves with every doubling of axial_refinement."""
    internal = pytest.importorskip("garnet.th.adapters.internal")
    problem = pwr_problem()
    power = cosine(problem)

    def reference(omega):
        participant = internal.InternalParticipant(problem, omega=omega)
        participant.set_input("power", power)
        participant.advance(1.0)
        return outputs(participant)

    upwind, centred = reference(1.0), reference(0.5)
    cell = outputs(steady(genfoam, problem, power, coolant="cell"))
    gaps = {name: float(np.max(np.abs(cell[name] - upwind[name]))) for name in cell}
    measured("against GARNET's solver with the same scheme (omega = 1; coolant='cell'): "
             + ", ".join(f"{name} {gap:.2e}" for name, gap in gaps.items()))
    assert gaps["coolant_temperature"] <= 2e-4 and gaps["coolant_density"] <= 1e-3
    assert gaps["outlet_enthalpy_rise"] <= 1e-6
    assert max(gaps[name] for name in ROD_TEMPERATURES) <= 0.05
    assert np.max(np.abs(cell["heat_transfer_coefficient"]
                         / upwind["heat_transfer_coefficient"] - 1.0)) <= 5e-3

    bias, flux = {}, rod_formulas(problem, power)["flux"]
    for r in (1, 2, 4):
        participant = steady(genfoam, problem, power, axial_refinement=r)
        out = outputs(participant)
        coolant = float(np.max(np.abs(out["coolant_temperature"] - centred["coolant_temperature"])))
        density = float(np.max(np.abs(out["coolant_density"] - centred["coolant_density"])))
        rods = {name: out[name] - centred[name] for name in ROD_TEMPERATURES}
        bias[r] = max(float(np.max(np.abs(gap))) for gap in rods.values())
        # the rod's sink is the water leaving its GeN-Foam cell, and the film
        # coefficient is GeN-Foam's there
        fields = participant.last["fields"]
        half = fields["T"].reshape(2, problem.n_cells, r).mean(axis=2) - out["coolant_temperature"]
        film = flux * (1.0 / out["heat_transfer_coefficient"]
                       - 1.0 / centred["heat_transfer_coefficient"])
        unexplained = max(float(np.max(np.abs(gap - half - film))) for gap in rods.values())
        measured(f"against GARNET's solver (omega = 1/2), axial_refinement {r}: coolant "
                 f"temperature {coolant:.1e} K, density {density:.1e} kg/m^3; rod temperatures "
                 f"{min(float(g.min()) for g in rods.values()):+.3f} to {bias[r]:+.3f} K, of "
                 f"which half a GeN-Foam cell's coolant temperature rise {half.min():+.3f} to "
                 f"{half.max():+.3f} K and the film difference with GeN-Foam's coefficient "
                 f"{film.min():+.3f} to {film.max():+.3f} K; the rest {unexplained:.1e} K")
        assert coolant <= 2e-4 and density <= 1e-3
        assert all(np.all(gap > 0.0) for gap in rods.values()) and unexplained <= 1e-3
    assert 1.9 < bias[1] / bias[2] < 2.1 and 1.9 < bias[2] / bias[4] < 2.1
    # coolant="cell" carries the same half cell in the coolant outputs
    high = cell["coolant_temperature"] - centred["coolant_temperature"]
    low = cell["coolant_density"] - centred["coolant_density"]
    measured(f"coolant='cell' against GARNET's solver (omega = 1/2): coolant temperature up to "
             f"{high.max():+.2f} K, density down to {low.min():+.2f} kg/m^3")
    assert 1.0 < high.max() < 5.0 and np.all(high > 0.0)


def test_against_garnets_solver_transient(genfoam):
    """A power step and an inlet temperature step against GARNET's solver with
    the same convection scheme, time step and number of rings: what
    GeN-Foam's continuity equation, its film coefficient and its rod nodes do
    to a transient. The same with the cladding as GeN-Foam has it. And, to
    tell the rod's radial mesh from the rest, against GARNET's solver with 40
    rings in the pellet and 32 in the cladding, with 11 and with 41 pellet
    nodes in GeN-Foam; and the inlet step with a quarter of the time step."""
    internal = pytest.importorskip("garnet.th.adapters.internal")
    problem = pwr_problem()
    power = cosine(problem)
    times, dt = (0.1, 0.5, 1.0, 2.0), 0.01
    changes = {
        "power x 1.5": lambda p: p.set_input("power", 1.5 * power),
        "inlet +10 K": lambda p: p.set_input("inlet_temperature",
                                             problem.inlet_temperature + 10.0),
    }
    # measured 0.062 and 0.47 K (same rings), 0.18 and 0.51 K (41 nodes against fine rings)
    limits = {"power x 1.5": (0.1, 0.3), "inlet +10 K": (0.7, 0.8)}

    def reference(change, step=dt, ends=times, **rings):
        participant = internal.InternalParticipant(pwr_problem(**rings), omega=1.0)
        participant.set_input("power", power)
        participant.advance(1.0)
        participant.start_transient()
        change(participant)
        out, t = {}, 0.0
        for end in ends:
            for _ in range(int(round((end - t) / step))):
                participant.advance(step)
            t = end
            out[end] = outputs(participant)
        return out

    def gap(a, b):
        gaps = {name: float(np.max(np.abs(a[name] - b[name]))) for name in TEMPERATURES}
        largest = max(gaps, key=gaps.get)
        return gaps, f"{gaps[largest]:.3f} K ({largest.replace('_temperature', '')})"

    for what, change in changes.items():
        own, fine = reference(change), reference(change, fuel_rings=40, clad_rings=32)
        here, coarse = _transient(genfoam, problem, power, change, times, max_time_step=dt,
                                  coolant="cell")
        native = _transient(genfoam, problem, power, change, times, max_time_step=dt,
                            coolant="cell", effective_cladding=False)[0]
        many, finer = _transient(genfoam, problem, power, change, times, max_time_step=dt,
                                 coolant="cell", fuel_nodes=41)
        worst = [0.0, 0.0]
        for end in times:
            gaps, largest = gap(here[end], own[end])
            worst[0] = max(worst[0], max(gaps.values()))
            worst[1] = max(worst[1], max(gap(many[end], fine[end])[0].values()))
            measured(f"{what}, t = {end:g} s, against GARNET's solver (omega = 1, steps of "
                     f"{dt:g} s, the same rings): coolant {gaps['coolant_temperature']:.3f} K, "
                     f"Doppler {gaps['fuel_temperature']:.3f} K, largest {largest}; the cladding "
                     f"as GeN-Foam has it changes GeN-Foam by {gap(native[end], here[end])[1]}; "
                     f"40 and 32 rings change GARNET's solver by {gap(own[end], fine[end])[1]}; "
                     f"GeN-Foam against that: {gap(here[end], fine[end])[1]} with 11 pellet "
                     f"nodes, {gap(many[end], fine[end])[1]} with 41")
        assert worst[0] <= limits[what][0] and worst[1] <= limits[what][1]
    # the inlet step once more with a quarter of the time step, on both sides
    own = reference(change, step=dt / 4.0, ends=times[:2])
    here = _transient(genfoam, problem, power, change, times[:2], max_time_step=dt / 4.0,
                      coolant="cell")[0]
    quarter = [gap(here[end], own[end]) for end in times[:2]]
    measured(f"{what} in steps of {dt / 4.0:g} s on both sides: "
             + ", ".join(f"t = {end:g} s: coolant {gaps['coolant_temperature']:.3f} K, largest "
                         f"{largest}" for end, (gaps, largest) in zip(times, quarter)))
    assert all(max(gaps.values()) <= limits[what][0] for gaps, _ in quarter)
    shares = [float(p._node_area["clad"][0] / np.sum(p._node_area["clad"])) for p in (coarse, finer)]
    measured(f"share of the cladding's heat capacity in GeN-Foam's inner node: {shares[0]:.3f} "
             f"with 11 pellet nodes, {shares[1]:.3f} with 41 (half the thickness: "
             f"{coarse._node_area['clad_exact'][0] / np.sum(coarse._node_area['clad_exact']):.3f})")
    assert shares[1] < shares[0] < 0.5


def test_code_to_code_on_the_reference_problem(genfoam):
    """The conformance reference problem (two channels of 12 cells, the
    temperature-dependent laws, 1.9 % of the power in the coolant) in
    GeN-Foam with the adapter's defaults against GARNET's own solver with
    its defaults: the steady state and the state 2 s after a power step of
    +10 % (steps of 0.01 s on both sides, GeN-Foam in advances of 0.1 s).
    Each difference is taken apart one cause at a time: the constant solids
    (GARNET's solver with GeN-Foam's constants against itself with the laws);
    the mesh (half a GeN-Foam cell's coolant temperature rise, and its
    halving with axial_refinement); where the film coefficient is evaluated
    (GeN-Foam's coefficient at the temperature of the water leaving the
    cell); the water tables (a four times finer table); the time step (half
    of it on both sides)."""
    internal = pytest.importorskip("garnet.th.adapters.internal")
    conformance = pytest.importorskip("garnet.th.conformance")
    problem = conformance.reference_problem()
    power = conformance.reference_power(problem)
    rod = problem.rod

    def run(participant, transient=False, dt=0.01, window=None):
        participant.set_input("power", power)
        participant.advance(1.0)
        if transient:
            participant.start_transient()
            participant.set_input("power", 1.1 * power)
            step = window or dt
            for _ in range(int(round(2.0 / step))):
                participant.advance(step)
        return outputs(participant)

    def gf(**options):
        return genfoam(problem, solid_reference_temperature=REFERENCE, **options)

    def largest(a, b, names=None):
        return {n: float(np.max(np.abs(a[n] - b[n]))) for n in (names or sorted(a))}

    solids = gf()._solids
    constants = problem.with_(rod=Rod(**{**rod.__dict__,
                                         "fuel": Solid(solids["fuel_k"], solids["fuel_rhocp"]),
                                         "clad": Solid(solids["clad_k"], solids["clad_rhocp"])}))
    # ---- steady
    own = run(internal.InternalParticipant(problem))
    own_constant = run(internal.InternalParticipant(constants))
    participant = gf()
    here = run(participant)
    total, by_solids, rest = largest(here, own), largest(own_constant, own), largest(here,
                                                                                    own_constant)
    measured("steady, GeN-Foam against GARNET's solver: " + ", ".join(
        f"{n} {v:.3g}" for n, v in total.items()))
    measured("steady, of that the constant solids (GARNET's solver with the constants against "
             "itself with the laws): " + ", ".join(f"{n} {v:.3g}" for n, v in by_solids.items()))
    half = participant.last["fields"]["T"] - here["coolant_temperature"]
    flux = rod_formulas(constants, power)["flux"]
    film = flux * (1.0 / here["heat_transfer_coefficient"]
                   - 1.0 / own_constant["heat_transfer_coefficient"])
    unexplained = max(float(np.max(np.abs(here[n] - own_constant[n] - half - film)))
                      for n in ROD_TEMPERATURES)
    refined = {r: largest(run(gf(axial_refinement=r)), own_constant, ROD_TEMPERATURES)
               for r in (2, 4)}
    tables = largest(run(gf(water_table_step=0.0625)), here)
    h_ratio = here["heat_transfer_coefficient"] / own_constant["heat_transfer_coefficient"] - 1.0
    measured(f"steady, the rest (GeN-Foam against GARNET's solver with the constants): rod "
             f"temperatures {max(rest[n] for n in ROD_TEMPERATURES):.3f} K = half a GeN-Foam "
             f"cell's coolant temperature rise ({half.min():.3f} to {half.max():.3f} K) + the "
             f"film difference with GeN-Foam's coefficient ({film.min():+.3f} to "
             f"{film.max():+.3f} K; the coefficient {h_ratio.min():+.2e} to {h_ratio.max():+.2e} "
             f"relative) + {unexplained:.1e} K; with 2 and 4 GeN-Foam cells to a cell "
             f"{max(refined[2].values()):.3f} and {max(refined[4].values()):.3f} K; coolant "
             f"{rest['coolant_temperature']:.1e} K, density {rest['coolant_density']:.1e} "
             f"kg/m^3; a water table 4 times finer changes the outputs by at most "
             f"{max(v for n, v in tables.items() if n != 'heat_transfer_coefficient'):.1e} "
             f"(K, kg/m^3, J/kg) and the film coefficient by "
             f"{tables['heat_transfer_coefficient']:.2g} W/(m^2 K)")
    assert rest["coolant_temperature"] <= 1e-4 and rest["coolant_density"] <= 1e-3
    assert by_solids["coolant_temperature"] == 0.0 and by_solids["clad_temperature_outer"] < 1e-9
    assert unexplained <= 1e-4
    rods = max(rest[n] for n in ROD_TEMPERATURES)
    assert 1.9 < rods / max(refined[2].values()) < 2.1
    assert 1.9 < max(refined[2].values()) / max(refined[4].values()) < 2.1
    assert max(v for n, v in tables.items() if n != "heat_transfer_coefficient") <= 1e-3

    # ---- 2 s after +10 % power
    own = run(internal.InternalParticipant(problem), True)
    own_constant_t = run(internal.InternalParticipant(constants), True)
    here_t = run(gf(), True, window=0.1)
    total, by_solids = largest(here_t, own), largest(own_constant_t, own)
    added = {n: float(np.max(np.abs((here_t[n] - own_constant_t[n]) - (here[n] - own_constant[n]))))
             for n in here_t}
    own_half = largest(run(internal.InternalParticipant(constants), True, dt=0.005),
                       own_constant_t)
    here_half = largest(run(gf(max_time_step=0.005), True, window=0.1), here_t)
    same_scheme = largest(run(gf(coolant="cell"), True, window=0.1),
                          run(internal.InternalParticipant(constants, omega=1.0), True))
    measured("2 s after +10 % power, GeN-Foam against GARNET's solver: " + ", ".join(
        f"{n} {v:.3g}" for n, v in total.items()))
    measured("2 s after +10 % power, the constant solids alone: " + ", ".join(
        f"{n} {v:.3g}" for n, v in by_solids.items()))
    measured("2 s after +10 % power, GeN-Foam against GARNET's solver with the constants, less "
             "the same difference in the steady state: " + ", ".join(
                 f"{n} {v:.3g}" for n, v in added.items())
             + "; with the same convection scheme (omega = 1, coolant='cell') the whole "
             f"difference is {max(same_scheme[n] for n in TEMPERATURES):.3f} K and "
             f"{same_scheme['coolant_density']:.3f} kg/m^3; half the time step changes GARNET's "
             f"solver by {max(own_half[n] for n in TEMPERATURES):.4f} K and GeN-Foam by "
             f"{max(here_half[n] for n in TEMPERATURES):.4f} K")
    assert max(added[n] for n in TEMPERATURES) <= 0.1 and added["coolant_density"] <= 0.05
    assert max(same_scheme[n] for n in TEMPERATURES) <= 0.02
    assert by_solids["coolant_density"] > 0.1
    for n in TEMPERATURES:
        assert abs(own_half[n] - here_half[n]) <= 2e-3, (n, own_half[n], here_half[n])


def test_constant_solids_against_the_laws(genfoam):
    """What replacing the laws by constants costs: the conformance reference
    problem (temperature-dependent solids) in GeN-Foam with the laws
    evaluated at 900 K and 600 K, against GARNET's solver with the laws and
    the same first-order scheme."""
    internal = pytest.importorskip("garnet.th.adapters.internal")
    problem = pwr_problem(n_cells=12, fuel=fuel_laws(), clad=clad_laws(), direct_fraction=0.019)
    power = cosine(problem)
    reference = internal.InternalParticipant(problem, omega=1.0)
    reference.set_input("power", power)
    reference.advance(1.0)
    own = outputs(reference)
    for temperatures in (REFERENCE, dict(fuel=1100.0, clad=620.0)):
        out = outputs(steady(genfoam, problem, power, coolant="cell",
                             solid_reference_temperature=temperatures))
        gaps = {name: out[name] - own[name] for name in ROD_TEMPERATURES}
        measured(f"constants at {temperatures['fuel']:g} K (fuel) and {temperatures['clad']:g} K "
                 f"(cladding) against the laws, 17.7 MW per assembly: "
                 + ", ".join(f"{name.replace('_temperature', '')} {gap.min():+.1f} to "
                             f"{gap.max():+.1f} K" for name, gap in gaps.items())
                 + f"; coolant {np.max(np.abs(out['coolant_temperature'] - own['coolant_temperature'])):.1e} K")
        assert np.max(np.abs(out["coolant_temperature"] - own["coolant_temperature"])) <= 2e-4
        assert max(float(np.max(np.abs(gap))) for gap in gaps.values()) < 120.0
        assert max(float(np.max(np.abs(gaps[name]))) for name in
                   ("fuel_temperature_surface", "clad_temperature_inner",
                    "clad_temperature_outer")) < 2.0


def test_against_the_rattle_engine(genfoam):
    """The independent rod-and-channel engine (garnet.th.adapters.rattle) on
    the same problem with constant solids, steady state."""
    rattle = pytest.importorskip("garnet.th.adapters.rattle")
    engine = next((e for e in ("app", "python") if rattle.available(e)[0]), None)
    if engine is None:
        pytest.skip("the Rattle engine is not available: " + rattle.available("app")[1])
    problem = pwr_problem()
    power = cosine(problem)
    other = rattle.RattleParticipant(problem, engine=engine)
    other.set_input("power", power)
    other.advance(1.0)
    theirs = outputs(other)
    participant = steady(genfoam, problem, power)
    out = outputs(participant)
    gaps = {name: float(np.max(np.abs(out[name] - theirs[name]))) for name in out if name in theirs}
    half = participant.last["fields"]["T"] - out["coolant_temperature"]
    film = rod_formulas(problem, power)["flux"] * (1.0 / out["heat_transfer_coefficient"]
                                                    - 1.0 / theirs["heat_transfer_coefficient"])
    rods = {name: out[name] - theirs[name] for name in ROD_TEMPERATURES if name in theirs}
    # the engine's average of the pellet is its own (below the parabola's by 1 / (2 n^2))
    unexplained = max(float(np.max(np.abs(gap - half - film))) for name, gap in rods.items()
                      if name != "fuel_temperature_average")
    measured(f"against the Rattle engine ({engine}): "
             + ", ".join(f"{name} {gap:.2e}" for name, gap in gaps.items())
             + f"; rod temperatures less half a GeN-Foam cell's coolant temperature rise "
             f"(up to {half.max():.3f} K) and the film difference with GeN-Foam's coefficient "
             f"({film.min():+.3f} to {film.max():+.3f} K): {unexplained:.1e} K")
    assert gaps["coolant_temperature"] <= 1e-3 and gaps["coolant_density"] <= 2e-3
    assert gaps["outlet_enthalpy_rise"] <= 1.0
    assert unexplained <= 1e-3


# ---- the conformance tests every adapter runs -------------------------------------------
CONFORMANCE = ("shapes", "zero power", "balance", "causality", "independence", "rod",
               "fixed point", "relaxation", "rollback", "bytes", "water")
#: rows for which this adapter states no allowed value: none (the conductivity
#: integral is stated where a law is replaced; see the adapter's conformance)
NOT_JUDGED = {}


def _conformance_factory(make, **options):
    def factory(problem):
        chosen = dict(options)
        rod = problem.rod
        if any(isinstance(law, Table) for solid in (rod.fuel, rod.clad)
               for law in (solid.conductivity, solid.volumetric_heat_capacity)):
            chosen.setdefault("solid_reference_temperature", REFERENCE)
        return make(problem, **chosen)
    return factory


@pytest.mark.parametrize("name", CONFORMANCE)
def test_conformance(name, genfoam):
    """garnet.th.conformance on its reference problem (two channels of 12
    cells; its temperature-dependent solids at 900 K and 600 K), with the
    adapter's defaults."""
    conformance = pytest.importorskip("garnet.th.conformance")
    assert {test for test, _ in conformance.TESTS} == set(CONFORMANCE)
    seconds = time.perf_counter()
    rows = getattr(conformance, "check_" + name.replace(" ", "_"))(_conformance_factory(genfoam))
    print(conformance.format_table(rows, detail=True))
    measured(f"conformance, {name}: {time.perf_counter() - seconds:.1f} s")
    assert rows and not conformance.failed(rows)
    assert [row.test for row in rows if row.passed is None] == NOT_JUDGED.get(name, [])


def test_conformance_with_the_cell_values_of_genfoam(genfoam):
    """coolant='cell': the film row holds to GeN-Foam's evaluation of the
    correlation, and the water rows show the half cell and are not judged."""
    conformance = pytest.importorskip("garnet.th.conformance")
    factory = _conformance_factory(genfoam, coolant="cell")
    rows = conformance.check_rod(factory) + conformance.check_water(factory) \
        + conformance.check_causality(factory) + conformance.check_balance(factory)
    print(conformance.format_table(rows, detail=True))
    table = {row.test: row for row in rows}
    assert not conformance.failed(rows)
    assert table["rod: film"].passed is True and table["rod: film"].allowed <= 6e-3
    assert table["water: coolant temperature"].passed is None
    assert 1.0 < table["water: coolant temperature"].measured < 4.0
    assert table["water: outlet enthalpy rise"].measured < 1e-3


def test_conformance_on_other_meshes(genfoam):
    """Three channels of 7 cells with 3 fuel rings; one channel; and two
    GeN-Foam cells to a cell."""
    conformance = pytest.importorskip("garnet.th.conformance")
    slow = dict(options={"fixed point": dict(steps=(0.01, 1.0)),
                         "relaxation": dict(steps=30, dt=5.0)})
    for mesh, options in ((dict(n_channels=3, n_cells=7, fuel_rings=3, clad_rings=1), {}),
                          (dict(n_channels=1), {}),
                          (dict(), dict(axial_refinement=2))):
        rows = conformance.run_all(
            _conformance_factory(genfoam, max_time_step=0.1, **options),
            problem=conformance.reference_problem(**mesh),
            constant_problem=conformance.reference_problem(constant_solids=True, **mesh), **slow)
        print(mesh, options)
        print(conformance.format_table(rows))
        assert not conformance.failed(rows)
        unjudged = [row.test for row in rows if row.passed is None]
        assert unjudged == (["independence"] if mesh.get("n_channels") == 1 else [])


# ---- cost ----------------------------------------------------------------------------------
def _clock(participant, call):
    t0 = time.perf_counter()
    call()
    last = participant.last
    return dict(wall=time.perf_counter() - t0, files=last["seconds_files"],
                runner=last["seconds_run"], genfoam=last.get("seconds_execution", float("nan")),
                runs=last["runs"], steps=last["steps"])


def _fastest(clocks):
    return min(clocks, key=lambda clock: clock["wall"])


@pytest.mark.parametrize("channels, cells", ((1, 16), (4, 16), (50, 16)))
def test_cost(channels, cells, genfoam):
    """Wall time of a steady solve and of a transient step (the fastest of
    three or five), split into the adapter's file handling, the start-up of
    a GeN-Foam run (what a run costs beyond its time steps: the process, its
    reading of the case, its writing of the result, the runner) and the
    solve. 50 channels of 16 cells is about a quarter core. With 4 and 50
    channels also: independence."""
    rods = np.full(channels, RODS)
    rods[-1] = RODS / 2.0
    problem = pwr_problem(n_cells=cells, rods=rods)
    factors = 0.6 + 0.8 * np.random.default_rng(1).random(channels)
    power = cosine(problem) * factors[:, None]
    t0 = time.perf_counter()
    participant = genfoam(problem)
    built = time.perf_counter() - t0
    participant.set_input("power", power)
    cold = [_clock(participant, lambda: participant.advance(1.0))]
    first = outputs(participant)
    for _ in range(2):
        again = genfoam(problem)
        again.set_input("power", power)
        cold.append(_clock(again, lambda: again.advance(1.0)))
    warm = []
    for factor in (1.05, 1.0, 1.05):
        participant.set_input("power", factor * power)
        warm.append(_clock(participant, lambda: participant.advance(1.0)))
    cold, warm = _fastest(cold), _fastest(warm)
    participant.start_transient()
    participant.set_input("power", 1.1 * power)
    one = _fastest([_clock(participant, lambda: participant.advance(0.01)) for _ in range(5)])
    many = _clock(participant, lambda: participant.advance(1.0))             # 100 steps
    step = (many["runner"] - one["runner"]) / 99.0
    startup = one["runner"] - step
    t0 = time.perf_counter()
    snapshot = participant.save_state()
    participant.restore_state(snapshot)
    copy = time.perf_counter() - t0
    t0 = time.perf_counter()
    data = participant.state_to_bytes()
    packed = time.perf_counter() - t0
    t0 = time.perf_counter()
    participant.restore_state(participant.state_from_bytes(data))
    unpacked = time.perf_counter() - t0

    def split(clock):
        return (f"{clock['wall']:.3f} s = files {clock['files']:.3f} + start-up "
                f"{clock['runs'] * startup:.3f} + solve "
                f"{clock['runner'] - clock['runs'] * startup:.3f} ({clock['runs']} run, "
                f"{clock['steps']} steps; GeN-Foam's own execution time {clock['genfoam']:.2f} s)")

    measured(f"cost, {channels} channels of {cells} cells: steady from a uniform start "
             f"{split(cold)}; steady from the previous solution {split(warm)}; one transient "
             f"step {split(one)}; 100 steps in one advance {split(many)}; a time step "
             f"{1e3 * step:.2f} ms ({participant.transient_outer} outer iterations), a pseudo-time "
             f"step {1e3 * (cold['runner'] - startup) / cold['steps']:.1f} ms "
             f"({participant.steady_outer}); participant built in {1e3 * built:.0f} ms, save and "
             f"restore {1e3 * copy:.2f} ms, state_to_bytes {1e3 * packed:.1f} ms "
             f"({len(data)} bytes), state_from_bytes and restore {1e3 * unpacked:.1f} ms")
    assert cold["wall"] < 30.0 and warm["wall"] < 30.0 and one["wall"] < 10.0 and step < 1.0
    assert cold["runs"] == 1 and warm["runs"] == 1
    if channels > 2:
        other = power.copy()
        other[0] *= 1.1
        gap = kelvins(first, outputs(steady(genfoam, problem, other)), channels=slice(1, None))
        measured(f"independence, {channels} channels of {cells} cells: +10 % power in channel 0 "
                 f"changes the others by {gap[0]:.2e} K ({gap[1] or 'bit-equal'}); allowed "
                 f"{participant.conformance['independence']:g}")
        assert gap[0] <= participant.conformance["independence"]
