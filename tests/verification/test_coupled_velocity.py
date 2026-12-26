"""Coupled velocity input on an identical mesh (added 2026-12-26; design:
results/code-review-2026-12-15/velocity/DESIGN.md; user documentation:
docs/precursor_drift.md, "Coupled to a flow code on the same mesh").

* Face geometry (garnet.coupling.face_geometry): the areas are the flow's;
  every cell is closed (the outward area vectors of its faces sum to zero,
  Cartesian, triangular and prisms); every face sits between its two cells
  with its normal from the minus to the plus cell (checked against
  TriRaster.cell_vertices, independent of the face code and of
  TRI_FACE_NORMALS); split and join are inverse.

Broken on purpose (vf-2): the "v" normal flipped; minus and plus of the
"h" family swapped -- each fails a test here.
"""

import math

import numpy as np
import pytest

from garnet import Unsupported, assemble_mesh, MeshGrid
from garnet.coupling import face_geometry
from garnet.grid import Grid
from garnet.hexraster import TriRaster
from garnet.precursor_drift import PrecursorFlow
from garnet.tri import TriGrid

S3 = math.sqrt(3.0)


def _raster(nr, nc, side):
    return TriRaster(np.ones((nr, nc, 2), int), side, (-2, 3))


def _grids():
    """(grid, raster) of every structured kind the face option covers."""
    return [(Grid((3, 4, 2), (6.0, 2.0, 3.0)), None),
            (Grid((3, 1, 4), (6.0, 1.0, 8.0), geometry="cylindrical"), None),
            (TriGrid((3, 4, 2), 1.5, 2.0), _raster(3, 4, 1.5)),
            (TriGrid((3, 4, 2, 2), 1.5, 6.0), _raster(3, 4, 1.5))]


GRID_IDS = ["cartesian", "rz", "tri2d", "prisms"]


def _cell_centroids_independent(grid, raster):
    """Cell centroids from first principles (TriRaster.cell_vertices)."""
    if isinstance(grid, TriGrid):
        shape = grid.shape
        out = []
        for a in range(shape[0]):
            for b in range(shape[1]):
                for t in range(2):
                    xy = raster.cell_vertices(a, b, t).mean(axis=0)
                    for k in range(grid.nz):
                        out.append(xy if len(shape) == 3
                                   else np.r_[xy, (k + 0.5) * grid.dz])
        return np.array(out)
    c = [grid.cell_centers(a) for a in range(3)]
    if grid.geometry == "cylindrical":
        return np.stack(np.meshgrid(c[0], c[2], indexing="ij"), -1).reshape(-1, 2)
    return np.stack(np.meshgrid(*c, indexing="ij"), -1).reshape(-1, 3)


# ------------------------------------------------------------- face geometry
@pytest.mark.parametrize("grid,raster", _grids(), ids=GRID_IDS)
def test_face_areas_are_the_flow_areas(grid, raster):
    geo = face_geometry(grid, raster)
    assert geo.size == sum(int(np.prod(s)) for s in geo.shapes)
    if isinstance(grid, Grid):
        ref = PrecursorFlow(grid, face_velocity=geo.split(np.zeros(geo.size)))._face_areas()
        for got, want in zip(geo.split(geo.areas), ref):
            assert np.array_equal(got, want)
    else:
        h = grid.side
        n_xy = int(geo.offsets[3])
        assert np.all(geo.areas[:n_xy] == h * grid.dz)
        assert np.all(geo.areas[n_xy:] == 0.25 * S3 * h * h)


@pytest.mark.parametrize("grid,raster", [g for g, i in zip(_grids(), GRID_IDS) if i != "rz"],
                         ids=[i for i in GRID_IDS if i != "rz"])
def test_every_cell_is_closed(grid, raster):
    """Sum over a cell's faces of the outward area vector = 0: the normals,
    areas and sides agree (an r-z cell is closed only in 3-D)."""
    geo = face_geometry(grid, raster)
    n = int(np.prod(grid.shape))
    total = np.zeros((n, geo.dim))
    vec = geo.areas[:, None] * geo.normals
    inner = geo.minus >= 0
    np.add.at(total, geo.minus[inner], vec[inner])          # outward of minus: +n
    inner = geo.plus >= 0
    np.add.at(total, geo.plus[inner], -vec[inner])          # outward of plus: -n
    assert np.abs(total).max() < 1e-12 * geo.areas.max()


@pytest.mark.parametrize("grid,raster", _grids(), ids=GRID_IDS)
def test_every_face_sits_between_its_cells(grid, raster):
    """Interior face: centroid at the midpoint of the two cell centroids
    (equal cells) and normal along plus - minus; domain face: the normal
    points away from a minus cell and into a plus cell, the centroid half a
    cell (in-radius on triangles) along it."""
    geo = face_geometry(grid, raster)
    cells = _cell_centroids_independent(grid, raster)
    assert np.allclose(np.linalg.norm(geo.normals, axis=1), 1.0)
    both = (geo.minus >= 0) & (geo.plus >= 0)
    d = cells[geo.plus[both]] - cells[geo.minus[both]]
    unit = d / np.linalg.norm(d, axis=1)[:, None]
    assert np.allclose(unit, geo.normals[both], atol=1e-12)
    # equal neighbours (equilateral on triangles): the face centre is the
    # centroids' midpoint
    mid = 0.5 * (cells[geo.plus[both]] + cells[geo.minus[both]])
    assert np.allclose(mid, geo.centroids[both], atol=1e-12)
    for side, sign in ((geo.minus, 1.0), (geo.plus, -1.0)):
        alone = (side >= 0) & ((geo.minus < 0) | (geo.plus < 0))
        off = geo.centroids[alone] - cells[side[alone]]
        along = sign * np.einsum("ij,ij->i", off, geo.normals[alone])
        assert np.all(along > 0.0)
        # the offset is along the normal only
        assert np.allclose(off, sign * along[:, None] * geo.normals[alone], atol=1e-12)


@pytest.mark.parametrize("grid,raster", _grids(), ids=GRID_IDS)
def test_split_and_join_are_inverse(grid, raster):
    geo = face_geometry(grid, raster)
    v = np.arange(geo.size, dtype=float)
    faces = geo.split(v)
    assert np.array_equal(geo.join(faces), v)
    if isinstance(grid, Grid) and grid.geometry == "cylindrical":
        assert len(faces) == 3 and not faces[1].any()       # the y family inserted
        bad = list(faces)
        bad[1] = np.ones_like(faces[1])
        with pytest.raises(ValueError, match="no y flow"):
            geo.join(bad)
    PrecursorFlow(grid, face_velocity=faces)                # the layout PrecursorFlow takes
    with pytest.raises(ValueError, match="face vector shape"):
        geo.split(v[:-1])


def test_face_geometry_refusals():
    g = TriGrid((3, 4, 2), 1.5, 2.0)
    with pytest.raises(ValueError, match="raster"):
        face_geometry(g)
    with pytest.raises(ValueError, match="not the grid's"):
        face_geometry(g, _raster(3, 5, 1.5))
    mesh = assemble_mesh(np.array([(0., 0.), (0., 1.), (1., 0.), (1., 1.)]), [(0, 2, 3, 1)], [0])
    with pytest.raises(Unsupported, match="precursor drift needs a Grid"):
        face_geometry(MeshGrid(mesh, "reflective"))
