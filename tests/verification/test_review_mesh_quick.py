"""Gmsh reader fixes from the 2026-12-15 code review (garnet/mesh.py).

1. ``read_gmsh(path, scale=...)`` multiplies every node coordinate. The file's
   lengths are taken as cm, and a CAD mesh in mm used to run 10x too large with
   no way to convert it.
2. ``$PhysicalNames`` is read into ``Mesh.physical_names`` ({name: (dim, tag)})
   instead of being ignored. MSH 2 writes an element once per physical group it
   belongs to; the copies are now one cell (first tag in ``cell_tag``, every
   group in ``Mesh.cell_groups``) instead of an "edge ... is shared by N cells"
   error.
3. A mesh in the x-z or y-z plane keeps its own (x, z) / (y, z) coordinates.
   The plane fit used to store it rotated 45 degrees and centred, so
   ``add_box`` selected the wrong cells. An oblique plane keeps the fit and
   records it in ``Mesh.plane_frame``.

The breaks were checked in memory (an altered copy of garnet/mesh.py swapped in
before collection); each test's docstring says what failed.
"""

import math

import numpy as np
import pytest

from garnet import ONE_GROUP_DEMO, MeshModel
from garnet.mesh import read_gmsh

FUEL = ONE_GROUP_DEMO.replace(name="fuel")
LEFT = [0, 1, 4, 5, 8, 9, 12, 13]                 # cells of the left half (x < 20)
RIGHT = [2, 3, 6, 7, 10, 11, 14, 15]
PLANES = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}  # in-plane u, v axes; normal axis


def _grid_msh(length=40.0, plane="xy", offset=0.0, names=(), copies=(), place=None):
    """MSH 2.2 text of a 4 x 4 quad grid on [0, length]^2 in a coordinate plane,
    at ``offset`` along its normal (``place`` then maps each node's xyz). Left
    half physical 1, right half 2. Every left quad is written again under each
    tag in ``copies``, with a new element id, as Gmsh's MSH 2 writer does for an
    element in several groups: the k-th copy has its node list rotated by k-1
    (0: the same list, as Gmsh writes it)."""
    n, (u, v, w) = 4, PLANES[plane]
    nid = lambda i, j: j * (n + 1) + i + 1
    nodes = []
    for j in range(n + 1):
        for i in range(n + 1):
            p = [0.0, 0.0, 0.0]
            p[u], p[v], p[w] = i * length / n, j * length / n, offset
            p = p if place is None else place(p)
            nodes.append(f"{nid(i, j)} {float(p[0])!r} {float(p[1])!r} {float(p[2])!r}")
    elems = []
    for j in range(n):
        for i in range(n):
            quad = [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
            elems.append((1 if i < n // 2 else 2, quad))
            if i < n // 2:
                elems += [(t, quad[k:] + quad[:k]) for k, t in enumerate(copies)]
    out = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat"]
    if names:
        out += ["$PhysicalNames", str(len(names)), *names, "$EndPhysicalNames"]
    out += ["$Nodes", str(len(nodes)), *nodes, "$EndNodes", "$Elements", str(len(elems))]
    out += [f"{k + 1} 3 2 {t} 1 " + " ".join(map(str, q)) for k, (t, q) in enumerate(elems)]
    return "\n".join(out + ["$EndElements", ""])


def test_scale_reads_a_mm_mesh_in_cm(tmp_path):
    """A 40 cm square drawn in mm, read with scale=0.1, is the cm mesh.

    Breaks checked on 2026-12-15 (each fails): without the coordinate scaling the
    mm mesh keeps 160000 cm^2, 100x the 1600 asserted; without the argument
    check scale=0 fails late with "cell 0 ... has zero area" (nan and inf fail
    with "SVD did not converge"; -1.0, True and "0.1" read silently).
    """
    mm, cm = tmp_path / "mm.msh", tmp_path / "cm.msh"
    mm.write_text(_grid_msh(length=400.0))
    cm.write_text(_grid_msh(length=40.0))
    ref = read_gmsh(str(cm))
    assert read_gmsh(str(mm)).area.sum() == 160000.0          # default: file units
    mesh = read_gmsh(str(mm), scale=0.1)
    assert mesh.area.sum() == pytest.approx(1600.0, rel=1e-14)
    assert np.allclose(mesh.coords, ref.coords, rtol=0.0, atol=1e-12)
    assert np.allclose(mesh.area, ref.area, rtol=1e-14)
    assert np.allclose([f[3] for f in mesh.faces], [f[3] for f in ref.faces], rtol=1e-14)
    for bad in (0, -1.0, math.nan, math.inf, True, "0.1"):
        with pytest.raises(ValueError, match="scale must be finite and positive"):
            read_gmsh(str(mm), scale=bad)


@pytest.mark.parametrize("order", [1, -1], ids=["gmsh-order", "reversed"])
def test_physical_names_give_the_cells_of_a_named_group(tmp_path, order):
    """$PhysicalNames -> {name: (dim, tag)}; a name that is also a boundary
    (dim 1) group maps to the cells' dimension in either line order.

    Breaks checked on 2026-12-15 (each fails): skipping the section leaves {},
    the old state under which assign(tag="fuel") selected no cells; letting the
    last line win maps "fuel" to the boundary group (1, 7) in the reversed
    order, letting the first win does so in Gmsh's (dim, tag) order.
    """
    names = ['1 5 "outer"', '1 7 "fuel"', '2 1 "fuel"', '2 2 "reflector region"'][::order]
    f = tmp_path / "named.msh"
    f.write_text(_grid_msh(names=names))
    mesh = read_gmsh(str(f))
    assert mesh.physical_names == {"outer": (1, 5), "fuel": (2, 1),
                                   "reflector region": (2, 2)}
    dim, tag = mesh.physical_names["fuel"]
    assert np.flatnonzero(mesh.cell_tag == tag).tolist() == LEFT
    assert np.all(mesh.centroid[LEFT, 0] < 20.0)
    f.write_text(_grid_msh())
    assert read_gmsh(str(f)).physical_names == {}
    f.write_text(_grid_msh(names=['1 "fuel"']).replace("2.2 0 8", "2.0 0 8"))
    assert read_gmsh(str(f)).physical_names == {"fuel": (None, 1)}   # MSH 2.0: no dim


def test_element_in_several_physical_groups_is_one_cell(tmp_path):
    """Each left quad is also written under groups 3 (same node list) and 4
    (rotated list): the mesh is the plain one, cell_tag keeps the first group
    and cell_groups lists all of them.

    Breaks checked on 2026-12-15 (each fails): without the merge the read
    raises "edge (0, 1) is shared by 3 cells"; keying the merge on the node list
    instead of the node set leaves the rotated copies ("edge (1, 6) is shared by
    4 cells"); recording only each cell's first group drops groups 3 and 4.
    """
    plain, dup = tmp_path / "plain.msh", tmp_path / "dup.msh"
    plain.write_text(_grid_msh())
    dup.write_text(_grid_msh(copies=(3, 4)))
    ref, mesh = read_gmsh(str(plain)), read_gmsh(str(dup))
    assert mesh.n_cells == ref.n_cells == 16
    assert mesh.cells == ref.cells and mesh.faces == ref.faces and mesh.bfaces == ref.bfaces
    assert np.array_equal(mesh.area, ref.area)
    assert np.array_equal(mesh.cell_tag, ref.cell_tag)
    assert {g: v.tolist() for g, v in mesh.cell_groups.items()} == {
        1: LEFT, 2: RIGHT, 3: LEFT, 4: LEFT}


@pytest.mark.parametrize("plane", ["xy", "xz", "yz"])
def test_coordinate_plane_keeps_its_own_axes(tmp_path, plane):
    """A 40 cm square in a coordinate plane, 3 cm off the origin, keeps its
    in-plane coordinates in natural order -- (x, y), (x, z), (y, z) -- so
    add_box(x=(0, 20), y=(0, 20)) selects the lower-left quarter.

    Breaks checked on 2026-12-15 (each fails): testing only the z extent (the
    old code) sends x-z and y-z through the plane fit, which stores the square
    rotated 45 degrees and centred in [-28.28, 28.28], where add_box picked 4
    and 3 wrong cells (xy passes, as it must); swapping the two kept axes fails
    all three planes.
    """
    f = tmp_path / "plane.msh"
    f.write_text(_grid_msh(plane=plane, offset=3.0))
    mesh = read_gmsh(str(f))
    h = np.arange(5) * 10.0
    assert np.array_equal(mesh.coords, [(a, b) for b in h for a in h])
    u, v, w = PLANES[plane]
    origin, axes = mesh.plane_frame
    assert np.array_equal(axes, np.eye(3)[[u, v]])
    assert origin[w] == 3.0 and origin[u] == origin[v] == 0.0
    model = MeshModel(mesh).fill(ONE_GROUP_DEMO).add_box(FUEL, x=(0, 20), y=(0, 20))
    picked = mesh.centroid[model.material_map == 1]
    assert sorted(map(tuple, picked.tolist())) == [(5.0, 5.0), (5.0, 15.0),
                                                  (15.0, 5.0), (15.0, 15.0)]


def test_oblique_plane_records_its_frame(tmp_path):
    """The square tilted 0.3 rad about x and moved off the origin keeps the
    fitted, centred projection -- an isometry -- and origin + coords @ axes
    gives back the file's nodes.

    Breaks checked on 2026-12-15 (each fails): recording a zero origin misses
    the nodes by 21.1 cm, recording the fitted normal as the second axis by
    25.0 cm, against the 1e-12 cm asserted.
    """
    c, s = math.cos(0.3), math.sin(0.3)
    tilt = lambda p: (p[0] + 1.0, p[1] * c - p[2] * s + 2.0, p[1] * s + p[2] * c + 5.0)
    f = tmp_path / "tilted.msh"
    f.write_text(_grid_msh(place=tilt))
    mesh = read_gmsh(str(f))
    h = np.arange(5) * 10.0
    xyz = np.array([tilt((a, b, 0.0)) for b in h for a in h])
    origin, axes = mesh.plane_frame
    assert np.allclose(origin + mesh.coords @ axes, xyz, rtol=0.0, atol=1e-12)
    assert np.allclose(axes @ axes.T, np.eye(2), rtol=0.0, atol=1e-14)
    assert np.allclose(mesh.coords.mean(0), 0.0, atol=1e-12)          # centred
    assert np.allclose(mesh.area, 100.0, rtol=1e-13)                  # isometry
