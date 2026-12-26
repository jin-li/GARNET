"""Coupling hosts for a checkpointable transport solver: preCICE and MOOSE.

Both adapters drive a :class:`~garnet.rollback.Steppable` solver (today the
S_N transient, :class:`~garnet.sn_stepper.SNTransientStepper`) only through a
:class:`~garnet.rollback.RollbackController` and exchange cell fields through
a :class:`CellFieldMap`. They differ in who owns the time loop:

* :class:`PreciceAdapter` -- *GARNET owns the loop* (preCICE is a library the
  participant calls). The adapter runs the canonical participant loop and
  maps ``requires_writing_checkpoint`` / ``requires_reading_checkpoint`` onto
  the controller's save / restore. The participant object is passed in, so
  preCICE is imported only by the caller; any object with the preCICE v3
  ``Participant`` methods used here works (the tests use an in-process fake
  that implements serial-implicit coupling).

* :class:`MooseExternalApp` -- *MOOSE owns the loop* (GARNET is a MultiApp
  sub-application, e.g. next to Cardinal's NekRS). This is the Python face a
  MOOSE ``ExternalProblem`` will wrap: ``initial_setup``, ``external_solve``
  (advance to a target time with sub-steps), ``sync_to_app`` /
  ``sync_from_app`` (the ``syncSolutions`` transfers), ``backup`` /
  ``restore`` (opaque bytes, for MOOSE's ``Backup`` / restartable data).
  :func:`moose_reference_loop` reproduces the calls MOOSE makes on a
  sub-application -- backup at the start of a parent step, restore before
  each repeated fixed-point iteration and after a failed solve, dt cut and
  retry -- so the adapter is testable before the MOOSE wrapper exists. When
  the wrapper is written, its tests should replay the same scenarios.

Fields cross as values on the active cells, in the order of
:func:`garnet.coupling.coupling_vertices` / :func:`~garnet.coupling.cell_centroids`
(the preCICE vertex list, or the MOOSE element order the wrapper maps to).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .backend import asnumpy
from .rollback import RollbackController, Steppable


# ---- cell fields --------------------------------------------------------------
class CellFieldMap:
    """Active cells of a mesh as a coupling vertex set.

    ``coords``: (n, dim) vertex coordinates of the active cells; ``flat_idx``:
    their indices into the C-ordered cell array of ``shape``. Use
    ``CellFieldMap.from_problem(problem)`` (same vertex set as the existing
    preCICE coupling) or ``CellFieldMap.from_grid(grid)`` (every cell)."""

    def __init__(self, coords, flat_idx, shape, fill: float = 0.0):
        self.coords = np.ascontiguousarray(coords, dtype=float)
        self.flat_idx = np.asarray(flat_idx, dtype=np.int64)
        self.shape = tuple(int(n) for n in shape)
        self.fill = float(fill)
        if len(self.coords) != len(self.flat_idx):
            raise ValueError("one coordinate per active cell")

    @classmethod
    def from_problem(cls, problem, fill: float = 0.0):
        from .coupling import coupling_vertices
        coords, idx = coupling_vertices(problem)
        return cls(coords, idx, problem.grid.shape, fill)

    @classmethod
    def from_grid(cls, grid, raster=None, fill: float = 0.0):
        from .coupling import cell_centroids
        coords = cell_centroids(grid, raster)
        return cls(coords, np.arange(len(coords)), grid.shape, fill)

    @property
    def n(self) -> int:
        return len(self.flat_idx)

    @property
    def dim(self) -> int:
        return self.coords.shape[1]

    def gather(self, field) -> np.ndarray:
        """A full cell field (any layout with prod(shape) entries, host or
        device) -> the vertex values."""
        flat = np.asarray(asnumpy(field), dtype=float).reshape(-1)
        if flat.size != int(np.prod(self.shape)):
            raise ValueError(f"field has {flat.size} cells, the map {int(np.prod(self.shape))}")
        return np.ascontiguousarray(flat[self.flat_idx])

    def scatter(self, values) -> np.ndarray:
        """Vertex values -> a full cell field (``fill`` off the active cells)."""
        values = np.asarray(values, dtype=float).reshape(-1)
        if values.size != self.n:
            raise ValueError(f"{values.size} values for {self.n} vertices")
        out = np.full(int(np.prod(self.shape)), self.fill)
        out[self.flat_idx] = values
        return out.reshape(self.shape)


class FaceFieldMap:
    """Faces of a structured grid as a coupling vertex set: the face
    counterpart of :class:`CellFieldMap` (same ``coords`` / ``n`` / ``dim``
    / ``scatter`` / ``gather`` interface), for a velocity or face flux from a
    flow code on the same mesh.

    ``coords``: (n, dim) the GARNET face centroids of the host's faces, in
    the host's order; ``flat_idx``: their indices in GARNET's flat face
    vector of ``size`` entries (:class:`garnet.coupling.FaceGeometry`);
    ``normals``: GARNET's unit normals of those faces; ``sign``: per face
    +1 or -1, the host's orientation against GARNET's, or None when the host
    orientation is unknown (then only vector values are taken). Built by
    :func:`garnet.coupling.match_faces` or :meth:`identity`.
    """

    def __init__(self, coords, flat_idx, size, normals, sign=None):
        self.coords = np.ascontiguousarray(coords, dtype=float)
        self.flat_idx = np.asarray(flat_idx, dtype=np.int64)
        self.size = int(size)
        self.normals = np.ascontiguousarray(normals, dtype=float)
        n = len(self.flat_idx)
        if len(self.coords) != n or self.normals.shape != self.coords.shape:
            raise ValueError("one coordinate and one normal per face")
        if n and (self.flat_idx.min() < 0 or self.flat_idx.max() >= self.size
                  or np.unique(self.flat_idx).size != n):
            raise ValueError("flat_idx must name distinct faces of the face vector")
        if sign is not None:
            sign = np.asarray(sign, dtype=float)
            if sign.shape != (n,) or not np.all(np.abs(sign) == 1.0):
                raise ValueError("sign is +1 or -1 per face")
        self.sign = sign

    @classmethod
    def identity(cls, geometry, faces=None, orientation=None):
        """GARNET's own faces (all, or the flat indices ``faces``) in GARNET's
        order. ``orientation="garnet"``: scalar values come in GARNET's
        orientation (sign +1); None: vector values only."""
        if orientation not in (None, "garnet"):
            raise ValueError('orientation is None or "garnet"')
        idx = (np.arange(geometry.size) if faces is None
               else np.asarray(faces, dtype=np.int64).ravel())
        sign = None if orientation is None else np.ones(idx.size)
        return cls(geometry.centroids[idx], idx, geometry.size, geometry.normals[idx], sign)

    @property
    def n(self) -> int:
        return len(self.flat_idx)

    @property
    def dim(self) -> int:
        return self.coords.shape[1]

    def scatter(self, values, *, signed: bool = True) -> np.ndarray:
        """Host values -> GARNET's flat face vector (zero off the map).

        (n,) scalars (normal components in the host's orientation): times
        ``sign`` (refused without one); (n, dim) vectors (a face velocity, or
        a flux times the host's unit normal): projected on GARNET's normals,
        which needs no orientation. ``signed=False``: (n,) values of a face
        property that has no direction (a face density), copied as they are."""
        v = np.asarray(asnumpy(values), dtype=float)
        if not np.all(np.isfinite(v)):
            raise ValueError("face values must be finite")
        out = np.zeros(self.size)
        if not signed:
            if v.shape != (self.n,):
                raise ValueError(f"unsigned face values of shape {v.shape}: expected "
                                 f"({self.n},)")
            out[self.flat_idx] = v
            return out
        if v.shape == (self.n,):
            if self.sign is None:
                raise ValueError("scalar face values need the host's orientation: match "
                                 "with host_normals or orientation='garnet', or send vectors")
            out[self.flat_idx] = self.sign * v
        elif v.shape == (self.n, self.dim):
            out[self.flat_idx] = (v * self.normals).sum(axis=1)
        else:
            raise ValueError(f"face values of shape {v.shape}: expected ({self.n},) scalars "
                             f"or ({self.n}, {self.dim}) vectors")
        return out

    def check_coincident(self, host_coords, tol=None) -> None:
        """Refuse unless ``host_coords`` (a flow code's face centres, e.g. its
        preCICE mesh received with api-access) coincide one to one with this
        map's vertices within ``tol`` (default 1e-6 x the smallest distance
        between two vertices): the gate that makes a nearest-neighbour
        mapping between the two meshes an exact copy."""
        from scipy.spatial import cKDTree
        from .coupling import _match_points
        if self.n < 2:
            raise ValueError("a coincidence check needs at least two faces")
        spacing = float(cKDTree(self.coords).query(self.coords, k=2)[0][:, 1].min())
        host = np.asarray(host_coords, dtype=float)
        if host.ndim != 2 or host.shape[1] != self.dim:
            raise ValueError(f"host face coordinates of shape {host.shape}: expected "
                             f"(n, {self.dim})")
        _match_points(self.coords, host, tol, 2.0 * spacing, False, "face")

    def gather(self, face_vector) -> np.ndarray:
        """GARNET's flat face vector -> the host's faces: (n,) scalars in the
        host's orientation, or (n, dim) vectors along GARNET's normals when
        the map has no orientation."""
        f = np.asarray(asnumpy(face_vector), dtype=float)
        if f.shape != (self.size,):
            raise ValueError(f"face vector shape {f.shape} != ({self.size},)")
        if self.sign is None:
            return f[self.flat_idx, None] * self.normals
        return self.sign * f[self.flat_idx]


def fission_rate_density(stepper):
    """Default output: the stepper's fission source per cell (P(0) = 1)."""
    return stepper.fission_rate_density()


# ---- preCICE -------------------------------------------------------------------
@dataclass
class PreciceAdapter:
    """GARNET as a preCICE participant with implicit-coupling rollback.

    participant : a ``precice.Participant`` (v3 API), constructed by the
        caller with the participant name and the configuration file.
    stepper : the Steppable solver, already :meth:`initialize`-d at t = 0.
    mesh : the participant's mesh name in the preCICE configuration.
    field_map : the vertex set (:class:`CellFieldMap`); its coordinates are
        registered with ``set_mesh_vertices``.
    reads : {preCICE data name: solver input name}, e.g.
        ``{"Temperature": "temperature"}`` (passed to ``stepper.set_input``).
    writes : {preCICE data name: callable(stepper) -> cell field}, e.g.
        ``{"Power": fission_rate_density}``; scaled by ``write_scale``.
    max_step : the solver's own step limit (sub-cycling inside a window).
    face_reads : {preCICE data name: solver input name} read on the face
        mesh ``face_mesh`` that GARNET provides with the vertices of
        ``face_map`` (a :class:`FaceFieldMap`, e.g. ``FaceFieldMap.identity(
        model.face_geometry())``); the configuration maps the flow code's
        face mesh onto it nearest-neighbour (a copy: coincident points).
        Vector data are projected on GARNET's normals; scalar data need the
        map's orientation; names in ``face_unsigned`` (a face density) are
        copied unsigned. Each input is GARNET's flat face vector
        (``coupled_flow(location="face")``).
    host_face_mesh : the flow code's face mesh, ALSO received with
        ``api-access="true"``: its coordinates are checked to coincide one to
        one with ``face_map``'s after ``initialize`` (refused otherwise), so
        a drifted mesh cannot turn the mapping into a smoother.
    """

    participant: object
    stepper: Steppable
    mesh: str
    field_map: CellFieldMap
    reads: dict = field(default_factory=dict)
    writes: dict = field(default_factory=lambda: {"Power": fission_rate_density})
    write_scale: float = 1.0
    max_step: float | None = None
    on_window: Callable | None = None       # callback(record) per converged window
    face_reads: dict = field(default_factory=dict)
    face_mesh: str | None = None
    face_map: FaceFieldMap | None = None
    face_unsigned: tuple = ()
    host_face_mesh: str | None = None
    face_tol: float | None = None

    def __post_init__(self):
        self.controller = RollbackController(self.stepper, max_step=self.max_step)
        self.iterations = 0                 # solver advances, all iterations
        self._window_iterations = 0

    def _write(self):
        for name, fn in self.writes.items():
            self.participant.write_data(self.mesh, name, self.vertex_ids,
                                        self.write_scale * self.field_map.gather(fn(self.stepper)))

    def _read(self, dt):
        for name, key in self.reads.items():
            values = self.participant.read_data(self.mesh, name, self.vertex_ids, dt)
            self.stepper.set_input(key, self.field_map.scatter(values))
        for name, key in self.face_reads.items():
            values = self.participant.read_data(self.face_mesh, name, self.face_ids, dt)
            self.stepper.set_input(key, self.face_map.scatter(
                values, signed=name not in self.face_unsigned))

    def _setup_faces(self):
        """Before initialize: the provided face mesh and the access region of
        the flow code's face mesh."""
        p = self.participant
        if not self.face_reads:
            return
        if self.face_map is None or self.face_mesh is None:
            raise ValueError("face_reads need face_mesh and face_map")
        dims = p.get_mesh_dimensions(self.face_mesh)
        if dims != self.face_map.dim:
            raise ValueError(f"mesh {self.face_mesh!r} is {dims}-D in the preCICE "
                             f"configuration, the face vertices {self.face_map.dim}-D")
        self.face_ids = p.set_mesh_vertices(self.face_mesh, self.face_map.coords)
        if self.host_face_mesh is not None:
            lo, hi = self.face_map.coords.min(axis=0), self.face_map.coords.max(axis=0)
            pad = 1e-3 * float(np.max(hi - lo)) + 1e-9
            box = np.ravel(np.column_stack([lo - pad, hi + pad]))   # xmin, xmax, ymin, ...
            p.set_mesh_access_region(self.host_face_mesh, box)

    def _check_faces(self):
        """After initialize: the flow code's face centres coincide with ours."""
        if self.face_reads and self.host_face_mesh is not None:
            _, coords = self.participant.get_mesh_vertex_ids_and_coordinates(
                self.host_face_mesh)
            self.face_map.check_coincident(coords, self.face_tol)

    def run(self):
        """The participant loop, to the end of the coupling. Returns the
        controller's window history."""
        p, ctl = self.participant, self.controller
        dims = p.get_mesh_dimensions(self.mesh)
        if dims != self.field_map.dim:
            raise ValueError(f"mesh {self.mesh!r} is {dims}-D in the preCICE "
                             f"configuration, the vertices {self.field_map.dim}-D")
        self.vertex_ids = p.set_mesh_vertices(self.mesh, self.field_map.coords)
        self._setup_faces()
        if p.requires_initial_data():
            self._write()
        p.initialize()
        self._check_faces()
        t_window = self.stepper.time
        while p.is_coupling_ongoing():
            if p.requires_writing_checkpoint():
                ctl.save(RollbackController.WINDOW)
                t_window = self.stepper.time
                self._window_iterations = 0
            dt = p.get_max_time_step_size()
            if self.max_step is not None:
                dt = min(dt, self.max_step)
            self._read(dt)
            self.stepper.advance(dt)
            self.iterations += 1
            self._write()
            p.advance(dt)
            if p.requires_reading_checkpoint():
                ctl.restore(RollbackController.WINDOW)
                self._window_iterations += 1
            elif p.is_time_window_complete():
                from .rollback import WindowRecord
                rec = WindowRecord(t_window, self.stepper.time,
                                   self._window_iterations + 1, 0)
                ctl.stats.windows.append(rec)
                ctl.discard(RollbackController.WINDOW)
                if self.on_window is not None:
                    self.on_window(rec)
        p.finalize()
        return ctl.stats.windows


# ---- MOOSE -------------------------------------------------------------------------
class SolveFailed(RuntimeError):
    """``external_solve`` did not converge: MOOSE marks the step failed,
    restores the backup and retries with a smaller dt."""


class MooseExternalApp:
    """The interface a MOOSE ``ExternalProblem`` wrapper calls (push model).

    The C++ side (to be written, e.g. a ``GarnetSNProblem : ExternalProblem``
    embedding Python) maps:

    ==================================  =========================================
    MOOSE                               this class
    ==================================  =========================================
    ``initialSetup()``                  :meth:`initial_setup`
    ``syncSolutions(TO_EXTERNAL_APP)``  :meth:`sync_to_app` per transferred field
    ``externalSolve()``                 :meth:`external_solve` (to time + dt)
    ``syncSolutions(FROM_EXTERNAL_APP)`` :meth:`sync_from_app` per field
    backup (restartable data store)     :meth:`backup` -> bytes
    restore (restartable data load)     :meth:`restore` (bytes)
    ==================================  =========================================

    ``fields_in``: {MOOSE variable name: solver input name};
    ``fields_out``: {MOOSE variable name: callable(stepper) -> cell field},
    both on ``field_map``'s active cells in its order. ``max_step``: the
    solver's step limit inside one MOOSE step (sub-cycling). ``maps``:
    {MOOSE variable name: CellFieldMap or FaceFieldMap} for a variable on
    another vertex set (a cell field in MOOSE's element order from
    :func:`garnet.coupling.match_cells`, a face field from
    :func:`~garnet.coupling.match_faces`); ``unsigned``: MOOSE face
    variables without direction (a face density)."""

    def __init__(self, stepper: Steppable, field_map: CellFieldMap, *,
                 fields_in: dict | None = None, fields_out: dict | None = None,
                 out_scale: float = 1.0, max_step: float | None = None,
                 maps: dict | None = None, unsigned=()):
        self.stepper = stepper
        self.field_map = field_map
        self.maps = dict(maps or {})
        self.unsigned = frozenset(unsigned)
        self.fields_in = dict(fields_in or {})
        self.fields_out = dict(fields_out or {"power_density": fission_rate_density})
        self.out_scale = float(out_scale)
        self.controller = RollbackController(stepper, max_step=max_step)
        self.solves = 0

    @property
    def time(self) -> float:
        return self.stepper.time

    def initial_setup(self) -> None:
        if not getattr(self.stepper, "_initialized", True):
            self.stepper.initialize()

    def sync_to_app(self, name: str, values) -> None:
        fmap = self.maps.get(name, self.field_map)
        if isinstance(fmap, FaceFieldMap):
            values = fmap.scatter(values, signed=name not in self.unsigned)
        else:
            values = fmap.scatter(values)
        self.stepper.set_input(self.fields_in[name], values)

    def sync_from_app(self, name: str) -> np.ndarray:
        return self.out_scale * self.field_map.gather(self.fields_out[name](self.stepper))

    def external_solve(self, dt: float) -> None:
        """Advance from :attr:`time` to :attr:`time` + dt (sub-stepped by
        ``max_step``). Raises :class:`SolveFailed` if a step does not
        converge; the state is then undefined until :meth:`restore`."""
        self.solves += 1
        try:
            for h in self.controller.substeps(dt):
                self.stepper.advance(h)
        except RuntimeError as err:
            if isinstance(err, SolveFailed):
                raise
            raise SolveFailed(str(err)) from err

    def backup(self) -> bytes:
        return self.controller.export_bytes()

    def restore(self, data: bytes) -> None:
        self.controller.import_bytes(data)


@dataclass
class MooseStepRecord:
    t_start: float
    dt: float
    iterations: int
    failures: int


def moose_reference_loop(app: MooseExternalApp, partner: Callable, dts, *,
                         to_app: dict, from_app: dict, partner_state=None,
                         fixed_point_max_its: int = 30, fixed_point_tol: float = 1e-10,
                         dtmin: float = 0.0, cutback: float = 0.5):
    """What a MOOSE parent app does to a sub-application, in Python.

    The parent marches with widths ``dts``; each step is a fixed-point loop
    between the sub-app (``app``) and the parent's own physics (``partner``):

    1. ``app.backup()`` at the start of the step (MOOSE: MultiApp backup when
       the step may be repeated);
    2. iteration k: ``app.restore(backup)`` for k > 1; transfers to the app
       (``to_app``: {app field: partner field}); ``app.external_solve(dt)``;
       transfers back (``from_app``: {partner field: app field});
       ``partner(fields, state, dt) -> (new fields, new state)`` (the parent's
       solve from its own step-start state ``partner_state``);
    3. converged when the relative change of every partner field is below
       ``fixed_point_tol``;
    4. a :class:`SolveFailed` (or no fixed-point convergence) fails the step:
       restore, dt *= ``cutback``, retry (MOOSE's TimeStepper cut-back).

    Returns (records, partner fields, partner state). The partner's fields at
    the start are ``partner_state["fields"]``."""
    records = []
    state = dict(partner_state or {})
    fields = dict(state.pop("fields", {}))
    queue = [float(d) for d in dts]
    while queue:
        dt = queue.pop(0)
        backup = app.backup()
        t0 = app.time
        failures = 0
        while True:
            ok, its = False, 0
            new_fields, new_state = fields, state
            try:
                for its in range(1, fixed_point_max_its + 1):
                    if its > 1:
                        app.restore(backup)
                    for app_name, partner_name in to_app.items():
                        app.sync_to_app(app_name, new_fields[partner_name])
                    app.external_solve(dt)
                    received = {pn: app.sync_from_app(an) for pn, an in from_app.items()}
                    trial = dict(new_fields, **received)
                    out_fields, out_state = partner(trial, state, dt)
                    change = max(
                        float(np.max(np.abs(out_fields[k] - new_fields[k])))
                        / max(float(np.max(np.abs(out_fields[k]))), 1e-300)
                        for k in out_fields)
                    new_fields, new_state = dict(trial, **out_fields), out_state
                    if change < fixed_point_tol:
                        ok = True
                        break
            except SolveFailed:
                ok = False
            if ok:
                fields, state = new_fields, new_state
                records.append(MooseStepRecord(t0, dt, its, failures))
                break
            # failed step: back to its start, cut the width, and keep the
            # rest of the original step for afterwards (same end time)
            failures += 1
            app.restore(backup)
            cut = dt * cutback
            if cut < dtmin or cut <= 0.0:
                raise RuntimeError("time step cut below dtmin")
            queue.insert(0, dt - cut)
            dt = cut
    return records, fields, state
