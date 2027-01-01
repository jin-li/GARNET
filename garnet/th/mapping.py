"""The map between neutronics cells and thermal-hydraulic cells.

docs/th_coupling.md, section 4. The two meshes are related by overlap
volumes: ``overlap[(c, k), j]`` is the volume (cm^3) of neutronics cell ``j``
that lies in cell ``k`` of channel ``c``. Everything follows from that matrix:

* power, neutronics to TH: ``P[c, k] = sum_j overlap[(c, k), j] * q_j`` with
  ``q`` in W/cm^3, so ``P`` is in W. The sum of ``P`` is the integral of ``q``
  over the mapped parts of the cells, whatever the two meshes are;
  :meth:`ChannelMap.to_channels` checks it at every call.
* fields, TH to neutronics: a neutronics cell receives the mean of the TH
  cells it lies in, weighted by the overlap volumes; a cell that overlaps no
  TH cell receives a fill value.

For a Cartesian or extruded neutronics mesh (:meth:`ChannelMap.from_grid`,
:meth:`ChannelMap.extruded`) the matrix is a channel number for each radial
cell (-1: no channel) times the overlap lengths of the two axial meshes::

    overlap[(c, k), (r, m)] = area_r * length([zt_k, zt_k+1] and [zn_m, zn_m+1])
                              if channel[r] == c, else 0

with ``zn`` the neutronics axial faces (cm) and ``zt`` the TH faces moved to
the neutronics frame, ``zt = z_offset + 100 * (z_faces - z_faces[0])``. The
axial meshes need not match. A TH face closer to a neutronics face than
``snap`` times the height of the meshes is the same face: without that, two
meshes that are meant to match differ in the last bits of their faces (cm
against m) and every cell would overlap its neighbour by a sliver.

Any other mesh gives its overlap volumes directly
(:meth:`ChannelMap.from_overlaps`).

Units: neutronics lengths in cm (GARNET's), TH lengths in m (the thermal
problem's), power density in W/cm^3, power in W.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from ..backend import asnumpy

M_TO_CM = 100.0


class ChannelMap:
    """Overlap volumes between neutronics cells and TH cells.

    overlap : (n_channels * n_cells, number of neutronics cells) matrix of
        overlap volumes in cm^3, dense or ``scipy.sparse``; row
        ``c * n_cells + k`` is cell ``k`` of channel ``c``, column ``j`` the
        neutronics cell with flat (C-order) index ``j``.
    cell_shape : shape of the neutronics cell fields (``grid.shape``).
    th_shape : ``(n_channels, n_cells)``.
    cell_volume : the neutronics cell volumes in cm^3 (a scalar or an array
        that broadcasts to ``cell_shape``). Given, a cell may not be mapped
        beyond its volume, and :meth:`unmapped_power` is available.
    rtol : relative tolerance of the conservation check of
        :meth:`to_channels` and of the volume checks.

    Attributes, as arrays of the two meshes' shapes: ``mapped_volume`` (cm^3
    of each neutronics cell that lie in some TH cell), ``mapped`` (bool: the
    cells with a mapped part), ``cell_volume`` (or None) and ``th_volume``
    (cm^3 of neutronics cells in each TH cell).
    """

    def __init__(self, overlap, cell_shape, th_shape, *, cell_volume=None,
                 rtol: float = 1e-10):
        self.cell_shape = tuple(int(n) for n in cell_shape)
        self.th_shape = tuple(int(n) for n in th_shape)
        if len(self.th_shape) != 2 or min(self.th_shape) < 1:
            raise ValueError("th_shape must be (n_channels, n_cells)")
        n_cell, n_th = int(np.prod(self.cell_shape)), int(np.prod(self.th_shape))
        w = sparse.csr_matrix(overlap, dtype=float)
        if w.shape != (n_th, n_cell):
            raise ValueError(f"overlap has shape {w.shape}, expected (n_channels * n_cells, "
                             f"neutronics cells) = {(n_th, n_cell)}")
        w.sum_duplicates()
        if not np.all(np.isfinite(w.data)) or np.any(w.data < 0.0):
            raise ValueError("overlap volumes must be finite and not negative")
        w.eliminate_zeros()
        self.rtol = float(rtol)
        self._overlap = w
        mapped = np.asarray(w.sum(axis=0)).ravel()
        self._mapped_volume = mapped
        self._is_mapped = mapped > 0.0
        # The field map: row j holds the overlaps of neutronics cell j divided
        # by their sum. A cell inside one TH cell has the single weight
        # x / x = 1.0 and receives that cell's value bit for bit.
        mean = w.T.tocsr()
        mean.data = mean.data / np.repeat(mapped, np.diff(mean.indptr))
        self._mean = mean
        self._cell_volume = None
        if cell_volume is not None:
            vol = np.array(np.broadcast_to(np.asarray(asnumpy(cell_volume), dtype=float),
                                           self.cell_shape), dtype=float).ravel()
            if not np.all(np.isfinite(vol)) or np.any(vol <= 0.0):
                raise ValueError("cell volumes must be finite and positive")
            j = int(np.argmax(mapped - vol))
            if mapped[j] > vol[j] * (1.0 + self.rtol):
                raise ValueError(
                    f"neutronics cell {np.unravel_index(j, self.cell_shape)} is mapped over "
                    f"{mapped[j]!r} cm^3, more than its volume {vol[j]!r} cm^3: two TH cells "
                    f"claim the same part of it")
            self._cell_volume = vol

    # ---- constructors ---------------------------------------------------------------
    @classmethod
    def from_overlaps(cls, cell_shape, th_shape, cell, th_cell, volume, *, cell_volume=None,
                      rtol: float = 1e-10) -> "ChannelMap":
        """From a list of overlaps, for any mesh: entry ``i`` says that
        ``volume[i]`` cm^3 of the neutronics cell with flat (C-order) index
        ``cell[i]`` lie in the TH cell with flat index
        ``th_cell[i] = c * n_cells + k``. Entries of the same pair are added."""
        cell = np.asarray(cell, dtype=np.int64).ravel()
        th_cell = np.asarray(th_cell, dtype=np.int64).ravel()
        volume = np.asarray(volume, dtype=float).ravel()
        if not cell.size == th_cell.size == volume.size:
            raise ValueError("cell, th_cell and volume must have one entry for each overlap")
        n_cell, n_th = int(np.prod(cell_shape)), int(np.prod(th_shape))
        if cell.size and (cell.min() < 0 or cell.max() >= n_cell
                          or th_cell.min() < 0 or th_cell.max() >= n_th):
            raise ValueError("an overlap names a cell outside the meshes")
        w = sparse.coo_matrix((volume, (th_cell, cell)), shape=(n_th, n_cell))
        return cls(w, cell_shape, th_shape, cell_volume=cell_volume, rtol=rtol)

    @classmethod
    def extruded(cls, channel, area, cell_z_faces, z_faces, *, z_offset: float = 0.0,
                 n_channels: int | None = None, snap: float = 1e-10,
                 rtol: float = 1e-10) -> "ChannelMap":
        """For a neutronics mesh that is a radial mesh times an axial one.

        channel : integer array over the radial cells (any shape, for example
            ``(nx, ny)``): the channel each radial cell belongs to, -1 for
            none. The neutronics cell fields have the shape
            ``channel.shape + (nz,)``.
        area : radial cell area in cm^2, a scalar or one value for each
            radial cell.
        cell_z_faces : (nz + 1,) neutronics axial faces in cm, ascending.
        z_faces : (n_cells + 1,) TH axial faces in m, ascending
            (``ThermalProblem.z_faces``).
        z_offset : height in cm, in the neutronics frame, at which
            ``z_faces[0]`` sits (for example the thickness of a bottom
            reflector).
        n_channels : number of channels (default: the largest number in
            ``channel`` plus one). Every channel must own a radial cell.
        snap : a TH face within ``snap`` times the height of the meshes of a
            neutronics face is moved onto it (see the module docstring).

        The TH mesh must lie inside the neutronics mesh. Extra attributes:
        ``channel``, ``radial_area``, ``cell_z_faces``, ``th_z_faces`` (cm,
        in the neutronics frame, after the snap), ``axial_overlap``
        ((n_cells, nz) lengths in cm) and ``channel_area`` (cm^2 of radial
        cells in each channel).
        """
        channel = np.array(channel)
        if not np.issubdtype(channel.dtype, np.integer):
            if not np.all(channel == np.round(channel)):
                raise ValueError("channel numbers must be integers")
        channel = channel.astype(np.int64)
        if channel.size == 0 or channel.min() < -1:
            raise ValueError("channel numbers are 0, 1, ... and -1 for no channel")
        if channel.max() < 0:
            raise ValueError("no radial cell belongs to a channel")
        zn = np.array(cell_z_faces, dtype=float).ravel()
        zt_m = np.array(z_faces, dtype=float).ravel()
        for name, z in (("cell_z_faces", zn), ("z_faces", zt_m)):
            if z.size < 2 or not np.all(np.isfinite(z)) or np.any(np.diff(z) <= 0.0):
                raise ValueError(f"{name} must be ascending, with two or more entries")
        area = np.array(np.broadcast_to(np.asarray(area, dtype=float), channel.shape),
                        dtype=float)
        if not np.all(np.isfinite(area)) or np.any(area <= 0.0):
            raise ValueError("radial cell areas must be finite and positive")
        found = int(channel.max()) + 1
        n_channels = found if n_channels is None else int(n_channels)
        if n_channels < found:
            raise ValueError(f"channel numbers reach {found - 1}, n_channels is {n_channels}")
        owned = np.bincount(channel[channel >= 0], minlength=n_channels)
        if np.any(owned == 0):
            raise ValueError(f"channel {int(np.argmin(owned > 0))} owns no radial cell")

        zt = float(z_offset) + M_TO_CM * (zt_m - zt_m[0])
        tol = float(snap) * max(zn[-1] - zn[0], zt[-1] - zt[0])
        nearest = np.clip(np.searchsorted(zn, zt), 1, zn.size - 1)
        nearest = np.where(np.abs(zn[nearest - 1] - zt) <= np.abs(zn[nearest] - zt),
                           nearest - 1, nearest)
        zt = np.where(np.abs(zn[nearest] - zt) <= tol, zn[nearest], zt)
        if np.any(np.diff(zt) <= 0.0):
            raise ValueError("a TH cell is thinner than the snap distance")
        if zt[0] < zn[0] or zt[-1] > zn[-1]:
            raise ValueError(
                f"the TH mesh, {zt[0]:.6g} to {zt[-1]:.6g} cm in the neutronics frame, is not "
                f"inside the neutronics mesh, {zn[0]:.6g} to {zn[-1]:.6g} cm: check z_offset")

        nz, n_cells = zn.size - 1, zt.size - 1
        length = np.maximum(0.0, np.minimum(zt[1:, None], zn[None, 1:])
                            - np.maximum(zt[:-1, None], zn[None, :-1]))       # (n_cells, nz)
        tk, nk = np.nonzero(length)
        radial = np.flatnonzero(channel.ravel() >= 0)
        rows = (channel.ravel()[radial][:, None] * n_cells + tk[None, :]).ravel()
        cols = (radial[:, None] * nz + nk[None, :]).ravel()
        vals = (area.ravel()[radial][:, None] * length[tk, nk][None, :]).ravel()
        w = sparse.coo_matrix((vals, (rows, cols)),
                              shape=(n_channels * n_cells, channel.size * nz))
        out = cls(w, channel.shape + (nz,), (n_channels, n_cells),
                  cell_volume=area[..., None] * np.diff(zn), rtol=rtol)
        # The overlaps of a cell with all TH cells must add up to the part of
        # the cell inside the TH mesh, computed here without the TH cells.
        inside = np.maximum(0.0, np.minimum(zn[1:], zt[-1]) - np.maximum(zn[:-1], zt[0]))
        expected = np.where((channel >= 0)[..., None], area[..., None] * inside, 0.0)
        if not np.allclose(out.mapped_volume, expected, rtol=rtol, atol=0.0):
            raise RuntimeError("the axial overlaps do not add up to the mapped heights")
        out.channel = channel
        out.radial_area = area
        out.cell_z_faces = zn
        out.th_z_faces = zt
        out.axial_overlap = length
        out.channel_area = np.bincount(channel[channel >= 0], weights=area[channel >= 0],
                                       minlength=n_channels)
        return out

    @classmethod
    def from_grid(cls, grid, channel, z_faces, *, z_offset: float = 0.0,
                  n_channels: int | None = None, snap: float = 1e-10,
                  rtol: float = 1e-10) -> "ChannelMap":
        """For a :class:`garnet.grid.Grid` (uniform spacing, cm): ``channel``
        has the shape ``(nx, ny)``; the other arguments are those of
        :meth:`extruded`. The radial cell area is ``dx * dy``; on an r-z grid
        (``ny = 1``) it is the annulus of each radial cell."""
        nx, ny, nz = grid.shape
        channel = np.asarray(channel)
        if channel.shape != (nx, ny):
            raise ValueError(f"channel has shape {channel.shape}, expected (nx, ny) = "
                             f"{(nx, ny)}")
        dx, dy, dz = grid.spacing
        if getattr(grid, "geometry", "cartesian") == "cartesian":
            area = dx * dy
        else:
            area = grid.cell_volumes[:, :, 0] / dz
        return cls.extruded(channel, area, dz * np.arange(nz + 1), z_faces, z_offset=z_offset,
                            n_channels=n_channels, snap=snap, rtol=rtol)

    # ---- sizes ------------------------------------------------------------------------
    @property
    def n_channels(self) -> int:
        return self.th_shape[0]

    @property
    def n_cells(self) -> int:
        return self.th_shape[1]

    @property
    def mapped_volume(self) -> np.ndarray:
        return self._mapped_volume.reshape(self.cell_shape)

    @property
    def mapped(self) -> np.ndarray:
        return self._is_mapped.reshape(self.cell_shape)

    @property
    def cell_volume(self) -> np.ndarray | None:
        return None if self._cell_volume is None else self._cell_volume.reshape(self.cell_shape)

    @property
    def th_volume(self) -> np.ndarray:
        return np.asarray(self._overlap.sum(axis=1)).reshape(self.th_shape)

    # ---- power: neutronics cells -> TH cells ---------------------------------------
    def _flat_cell_field(self, q) -> np.ndarray:
        q = np.asarray(asnumpy(q), dtype=float)
        if q.shape != self.cell_shape:
            raise ValueError(f"the cell field has shape {q.shape}, the map expects "
                             f"{self.cell_shape}")
        if not np.all(np.isfinite(q)):
            raise ValueError("the cell field is not finite")
        return q.ravel()

    def _defect(self, flat, power) -> float:
        scale = float(np.dot(np.abs(flat), self._mapped_volume))
        gap = abs(float(np.sum(power)) - float(np.dot(flat, self._mapped_volume)))
        return gap / scale if scale > 0.0 else gap

    def to_channels(self, q, check: bool = True) -> np.ndarray:
        """Power density ``q`` (W/cm^3, shape ``cell_shape``) -> power of
        each TH cell (W, shape ``(n_channels, n_cells)``). With ``check`` the
        sum of the result must equal the integral of ``q`` over the mapped
        volume within ``rtol`` (:meth:`conservation_defect`)."""
        flat = self._flat_cell_field(q)
        power = (self._overlap @ flat).reshape(self.th_shape)
        if check:
            defect = self._defect(flat, power)
            if not defect <= self.rtol:
                raise RuntimeError(
                    f"the mapped power, {float(power.sum())!r} W, is not the integral of the "
                    f"power density over the mapped cells, "
                    f"{float(np.dot(flat, self._mapped_volume))!r} W (relative defect "
                    f"{defect:.3e})")
        return power

    def conservation_defect(self, q, power) -> float:
        """|sum(power) - integral of q over the mapped volume|, relative to
        the integral of |q| over the mapped volume."""
        return self._defect(self._flat_cell_field(q), power)

    def mapped_power(self, q) -> float:
        """Integral of ``q`` over the parts of the cells that lie in a TH
        cell, in W."""
        return float(np.dot(self._flat_cell_field(q), self._mapped_volume))

    def unmapped_power(self, q) -> float:
        """Integral of ``q`` over the parts of the cells outside every TH
        cell, in W: heat that no channel receives. Needs the cell volumes."""
        if self._cell_volume is None:
            raise RuntimeError("this map was built without cell volumes: the power outside "
                               "the channels cannot be computed")
        outside = np.maximum(self._cell_volume - self._mapped_volume, 0.0)
        return float(np.dot(self._flat_cell_field(q), outside))

    # ---- fields: TH cells -> neutronics cells ----------------------------------------
    def to_cells(self, field, fill) -> np.ndarray:
        """TH field (shape ``(n_channels, n_cells)``) -> neutronics cell
        field (shape ``cell_shape``): the overlap-weighted mean of the TH
        cells each neutronics cell lies in, and ``fill`` (a scalar, or an
        array that broadcasts to ``cell_shape``) where a cell has no channel
        or no axial overlap."""
        field = np.asarray(field, dtype=float)
        if field.shape != self.th_shape:
            raise ValueError(f"the TH field has shape {field.shape}, the map expects "
                             f"{self.th_shape}")
        fill = np.broadcast_to(np.asarray(asnumpy(fill), dtype=float), self.cell_shape)
        out = self._mean @ field.ravel()
        return np.where(self._is_mapped, out, fill.ravel()).reshape(self.cell_shape)

    def __repr__(self):
        return (f"ChannelMap({self.n_channels} channels x {self.n_cells} cells <-> neutronics "
                f"cells {self.cell_shape}, {int(self._is_mapped.sum())} mapped)")
