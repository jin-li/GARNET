"""Coupled velocity input on an identical mesh (added 2026-12-26; design:
results/code-review-2026-12-15/velocity/DESIGN.md; user documentation:
docs/precursor_drift.md, "Coupled to a flow code on the same mesh").

* Face geometry (garnet.coupling.face_geometry): the areas are the flow's;
  every cell is closed (the outward area vectors of its faces sum to zero,
  Cartesian, triangular and prisms); every face sits between its two cells
  with its normal from the minus to the plus cell (checked against
  TriRaster.cell_vertices, independent of the face code and of
  TRI_FACE_NORMALS); split and join are inverse.

* The hand-shake (match_cells, match_faces, FaceFieldMap): GARNET's own
  cells and faces listed as a host would (permuted, normals flipped, in m
  and shifted) are matched back exactly; scatter of the host's values gives
  GARNET's field bit for bit (scalars with the sign; vectors projected:
  exact on Cartesian/r-z); points off the mesh, duplicates, count
  mismatches, skewed normals, wrong areas, wrong dimensions and values of
  the wrong shape are refused.

* coupled_flow(location="face"): the flow of a flat face input is
  PrecursorFlow(face_velocity=...) bit for bit on every grid; it is cached
  while the input is unchanged; inputs of the wrong shape and host flow on
  fluid-mask walls are refused; the cell path is unchanged bit for bit.

Broken on purpose (vf-2): the "v" normal flipped; minus and plus of the
"h" family swapped -- each fails a test here. (vf-3, one run): the sign
ignored in scatter, the far-point check, the normal-parallel check and the
value-shape check disabled -- each fails its test. (vf-4, one run): the
face vector reversed before the split, the shape check replaced by a
reshape, the wall check removed, the cell default names changed -- each
fails its test.
"""

import math

import numpy as np
import pytest

from garnet import Unsupported, assemble_mesh, MeshGrid
from garnet.coupling import face_geometry, match_cells, match_faces
from garnet.coupling_backends import FaceFieldMap
from garnet.grid import Grid
from garnet.hexraster import TriRaster
from garnet.precursor_drift import PrecursorFlow, coupled_flow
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


# ------------------------------------------------------------- the hand-shake
SCALE = 0.01                    # a host in metres: GARNET cm = SCALE * x + shift


def _host_faces(geo, seed=3):
    """GARNET's faces listed as a host would: permuted, normals flipped at
    random and scaled like area vectors, in metres and shifted."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(geo.size)
    flip = np.where(rng.random(geo.size) < 0.5, -1.0, 1.0)
    shift = rng.normal(size=geo.dim)
    host_c = (geo.centroids[perm] - shift) / SCALE
    host_n = 3.7 * flip[:, None] * geo.normals[perm]
    return perm, flip, host_c, host_n, shift


@pytest.mark.parametrize("grid,raster", _grids(), ids=GRID_IDS)
def test_match_faces_recovers_the_permutation_and_sign(grid, raster):
    geo = face_geometry(grid, raster)
    perm, flip, host_c, host_n, shift = _host_faces(geo)
    fmap = match_faces(grid, host_c, host_n, raster=raster, length_scale=SCALE, shift=shift,
                       host_areas=geo.areas[perm] / SCALE**2)
    assert np.array_equal(fmap.flat_idx, perm) and np.array_equal(fmap.sign, flip)
    truth = np.random.default_rng(4).normal(size=geo.size)    # GARNET-oriented
    host = flip * truth[perm]                                 # what the host stores
    assert np.array_equal(fmap.scatter(host), truth)
    assert np.array_equal(fmap.gather(truth), host)
    # vectors: the normal component plus a tangential part, projected
    rng = np.random.default_rng(5)
    tangent = rng.normal(size=(geo.size, geo.dim))
    tangent -= np.einsum("ij,ij->i", tangent, geo.normals[perm])[:, None] * geo.normals[perm]
    if isinstance(grid, Grid):          # axis normals: the tangent is exactly orthogonal
        tangent[geo.normals[perm] != 0.0] = 0.0
    vectors = truth[perm][:, None] * geo.normals[perm] + tangent
    got = fmap.scatter(vectors)
    if isinstance(grid, Grid):
        assert np.array_equal(got, truth)
    else:
        assert np.abs(got - truth).max() < 1e-14 * np.abs(vectors).max()


@pytest.mark.parametrize("grid,raster", _grids(), ids=GRID_IDS)
def test_match_cells_recovers_the_permutation(grid, raster):
    from garnet.coupling import cell_centroids
    cells = cell_centroids(grid, raster)
    rng = np.random.default_rng(6)
    perm = rng.permutation(len(cells))
    cmap = match_cells(grid, cells[perm] / SCALE, raster=raster, length_scale=SCALE)
    assert np.array_equal(cmap.flat_idx, perm)
    truth = rng.normal(size=tuple(grid.shape))
    assert np.array_equal(cmap.scatter(truth.ravel()[perm]), truth)
    # a host covering the active cells only (partial), the rest at fill
    active = np.zeros(grid.shape, bool)
    active.ravel()[::2] = True
    sub = perm[active.ravel()[perm]]
    part = match_cells(grid, cells[sub], raster=raster, active=active, fill=-1.0)
    field = part.scatter(truth.ravel()[sub])
    assert np.array_equal(field[active], truth[active]) and np.all(field[~active] == -1.0)
    with pytest.raises(ValueError, match="partial=True"):
        match_cells(grid, cells[sub], raster=raster)
    assert np.array_equal(match_cells(grid, cells[sub], raster=raster,
                                      partial=True).flat_idx, sub)


def test_match_refuses_points_off_the_mesh():
    grid, raster = _grids()[0]
    geo = face_geometry(grid)
    perm, flip, host_c, host_n, shift = _host_faces(geo)
    h = min(grid.spacing)

    def match(c, **kw):
        return match_faces(grid, c, host_n[:len(c)], length_scale=SCALE, shift=shift, **kw)

    near = host_c.copy()
    near[0, 0] += 0.5e-6 * h / SCALE                          # within the default tol
    assert np.array_equal(match(near).flat_idx, perm)
    far = host_c.copy()
    far[0, 0] += 3e-6 * h / SCALE
    with pytest.raises(ValueError, match="farther than tol"):
        match(far)
    dup = host_c.copy()
    dup[1] = dup[0]
    with pytest.raises(ValueError, match="more than one host face"):
        match(dup)
    with pytest.raises(ValueError, match="partial=True"):
        match(host_c[:-1])
    part = match(host_c[:-1], partial=True)                   # the uncovered face: a wall
    assert part.scatter(flip[:-1] * 1.0)[perm[-1]] == 0.0
    with pytest.raises(ValueError, match="tenth of the smallest spacing"):
        match(host_c, tol=0.2 * h)


def test_match_faces_refuses_bad_normals_areas_and_frames():
    grid, raster = _grids()[2]                                # a 2-D lattice
    geo = face_geometry(grid, raster)
    perm, flip, host_c, host_n, shift = _host_faces(geo)
    kw = dict(raster=raster, length_scale=SCALE, shift=shift)
    skew = host_n.copy()
    c, sn = math.cos(0.01), math.sin(0.01)                   # turned by 0.01 rad
    skew[0] = [c * host_n[0, 0] - sn * host_n[0, 1], sn * host_n[0, 0] + c * host_n[0, 1]]
    with pytest.raises(ValueError, match="not parallel"):
        match_faces(grid, host_c, skew, **kw)
    with pytest.raises(ValueError, match="areas differ"):
        match_faces(grid, host_c, host_n, host_areas=1.01 * geo.areas[perm] / SCALE**2, **kw)
    with pytest.raises(ValueError, match="not both"):
        match_faces(grid, host_c, host_n, orientation="garnet", **kw)
    with pytest.raises(ValueError, match=r"expected \(n, 2\)"):
        match_faces(grid, np.c_[host_c, np.zeros(len(host_c))], **kw)
    mesh = assemble_mesh(np.array([(0., 0.), (0., 1.), (1., 0.), (1., 1.)]), [(0, 2, 3, 1)], [0])
    for fn in (match_faces, match_cells):
        with pytest.raises(Unsupported, match="precursor drift needs a Grid"):
            fn(MeshGrid(mesh, "reflective"), np.zeros((1, 2)))


def test_face_map_refuses_values_it_cannot_place():
    grid, raster = _grids()[0]
    geo = face_geometry(grid)
    perm, flip, host_c, host_n, shift = _host_faces(geo)
    blind = match_faces(grid, host_c, length_scale=SCALE, shift=shift)   # no orientation
    with pytest.raises(ValueError, match="orientation"):
        blind.scatter(np.ones(geo.size))
    assert blind.scatter(geo.normals[perm]).sum() == geo.size              # vectors: fine
    assert np.array_equal(match_faces(grid, host_c, length_scale=SCALE, shift=shift,
                                      orientation="garnet").scatter(np.arange(geo.size) + 0.0)[perm],
                          np.arange(geo.size) + 0.0)
    signed = FaceFieldMap.identity(geo, orientation="garnet")
    for bad in (np.ones(geo.size + 1), np.ones((geo.size, 2)), np.ones((1, geo.size))):
        with pytest.raises(ValueError, match="expected"):
            signed.scatter(bad)
    with pytest.raises(ValueError, match="finite"):
        signed.scatter(np.full(geo.size, np.nan))


# ------------------------------------------------------------- coupled_flow, faces
def _same_operator(a, b):
    for name in ("diag", "inlet", "outlet", "divergence"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert all(np.array_equal(x, y) for x, y in zip(a.face_flows, b.face_flows))
    assert (a.offdiag != b.offdiag).nnz == 0 and a.q_out == b.q_out


@pytest.mark.parametrize("grid,raster", _grids(), ids=GRID_IDS)
def test_face_input_is_face_velocity_bit_for_bit(grid, raster):
    geo = face_geometry(grid, raster)
    v = np.random.default_rng(7).normal(size=geo.size)
    flow = coupled_flow(grid, "u_f", location="face")(0.0, {"u_f": v})
    _same_operator(flow, PrecursorFlow(grid, face_velocity=geo.split(v)))


def test_face_input_caches_and_checks_its_shape():
    grid = Grid((3, 2, 2), (3.0, 2.0, 2.0))
    geo = face_geometry(grid)
    start = np.zeros(geo.size)
    start[geo.offsets[2]:] = 1.0                                   # upward
    flow_at = coupled_flow(grid, location="face", initial=start)
    first = flow_at(0.0, {})
    assert first.has_flow and flow_at(0.1, {}) is first
    v = 2.0 * start
    moving = flow_at(0.2, {"face_flow": v})
    assert moving is not first and flow_at(0.3, {"face_flow": v.copy()}) is moving
    assert moving.q_out == pytest.approx(2.0 * first.q_out)
    assert not coupled_flow(grid, location="face")(0.0, {}).has_flow      # at rest
    in_m = coupled_flow(grid, location="face", scale=100.0)(0.0, {"face_flow": start})
    assert in_m.q_out == pytest.approx(100.0 * first.q_out)
    for bad in (np.zeros(geo.size + 1), np.zeros((geo.size, 1)), np.zeros((1, geo.size))):
        with pytest.raises(ValueError, match="flat face vector"):
            flow_at(0.4, {"face_flow": bad})
    with pytest.raises(ValueError, match="finite"):
        flow_at(0.4, {"face_flow": np.full(geo.size, np.inf)})
    with pytest.raises(ValueError, match="flat face vector"):
        coupled_flow(grid, location="face", initial=np.zeros((3,) + grid.shape))
    with pytest.raises(TypeError, match="ONE input name"):
        coupled_flow(grid, ("a", "b", "c"), location="face")
    with pytest.raises(ValueError, match="location"):
        coupled_flow(grid, location="edge")
    with pytest.raises(ValueError, match="apply to location='face'"):
        coupled_flow(grid, quantity="flux")


def test_face_input_refuses_flow_on_walls():
    grid = Grid((4, 1, 3), (4.0, 1.0, 3.0))
    geo = face_geometry(grid)
    fluid = np.zeros(grid.shape, bool)
    fluid[:2] = True                                     # x < 2 cm: the fuel
    v = np.zeros(geo.size)
    z = geo.split(v)[2].copy()
    z[:2] = 5.0                                          # upward in the fuel only
    v = geo.join((np.zeros((5, 1, 3)), np.zeros((4, 2, 3)), z))
    flow_at = coupled_flow(grid, location="face", fluid=fluid)
    _same_operator(flow_at(0.0, {"face_flow": v}),
                   PrecursorFlow(grid, face_velocity=geo.split(v), fluid=fluid))
    x = np.zeros((5, 1, 3))
    x[2] = 1.0                                           # through the fuel/solid interface
    with pytest.raises(ValueError, match="walls of the fluid mask"):
        flow_at(0.1, {"face_flow": geo.join((x, np.zeros((4, 2, 3)), z))})
    # the r = 0 axis of an r-z grid carries no flow but is no wall
    rz = Grid((3, 1, 2), (3.0, 1.0, 2.0), geometry="cylindrical")
    w = np.zeros(face_geometry(rz).size)
    w[0] = 1.0                                           # an x face at r = 0
    assert not coupled_flow(rz, location="face")(0.0, {"face_flow": w}).has_flow


@pytest.mark.parametrize("grid,raster", _grids()[:3], ids=GRID_IDS[:3])
def test_cell_input_is_unchanged(grid, raster):
    """location="cell" (the default) is today's path: PrecursorFlow(grid,
    velocity) from the three named inputs, default names velocity_x/y/z."""
    rng = np.random.default_rng(8)
    v = rng.normal(size=(3,) + tuple(grid.shape))
    if isinstance(grid, TriGrid) or grid.geometry == "cylindrical":
        v[2 if isinstance(grid, TriGrid) else 1] = 0.0
    inputs = {"velocity_x": v[0], "velocity_y": v[1], "velocity_z": v[2]}
    _same_operator(coupled_flow(grid)(0.0, inputs), PrecursorFlow(grid, v))
    _same_operator(coupled_flow(grid, ("velocity_x", "velocity_y", "velocity_z"),
                                location="cell")(0.0, inputs), PrecursorFlow(grid, v))
