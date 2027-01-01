"""The mesh map of the thermal-hydraulic coupling (garnet.th.mapping.ChannelMap;
docs/th_coupling.md, section 4).

What is checked, each against numbers computed here without the map:

* conservation: on random power densities, random channel layouts and axial
  meshes that do not match, the power of every TH cell equals a brute-force
  sum over the overlaps (loops over cells, intervals intersected one by
  one), the total equals the integral of q over the mapped heights, and
  mapped plus unmapped power is the integral over all cells;
* matching meshes reproduce the fields bit for bit and the power to the
  last bit of the cell volume, although the faces of the two meshes (cm
  against m) differ in their last bits; without the snap they do not;
* a half-size channel receives half the power; fields return to both of its
  radial cells;
* fill values where there is no channel or no axial overlap, and the mean
  over the overlapping part only in a cell that sticks out of the TH mesh;
* wrong-shaped and non-finite fields, a TH mesh outside the neutronics mesh
  and a cell claimed twice are refused; the conservation check of
  to_channels fails when an overlap is spoiled on purpose.

Measured 2026-12-25 (CPU; vv/verification/th-coupling/core.md): on the six
random cases (15 to 76 % of the power outside the channels) the relative
defect is at most 2.8e-16 for the total, 2.2e-16 for a single TH cell and
4.3e-16 for mapped plus unmapped against the integral over all cells.
Matching meshes: 5 of the 13 faces differ between the meshes, by up to
5.7e-14 cm; with the snap 12 axial overlaps, fields and power bit-equal;
without it 17 overlaps (slivers up to 5.7e-14 cm) and a field error of
9.1e-13 K.
"""

import numpy as np
import pytest

from garnet.grid import Grid
from garnet.th.mapping import ChannelMap


def brute_force(grid, channel, z_faces, z_offset, q, n_channels):
    """Power of every TH cell (W), the mapped and the total power, by loops."""
    nx, ny, nz = grid.shape
    dx, dy, dz = grid.spacing
    zt = z_offset + 100.0 * (np.asarray(z_faces) - z_faces[0])
    power = np.zeros((n_channels, len(z_faces) - 1))
    mapped = total = 0.0
    for i in range(nx):
        for j in range(ny):
            for m in range(nz):
                lo, hi = m * dz, (m + 1) * dz
                total += q[i, j, m] * dx * dy * (hi - lo)
                c = channel[i, j]
                if c < 0:
                    continue
                mapped += q[i, j, m] * dx * dy * max(0.0, min(hi, zt[-1]) - max(lo, zt[0]))
                for k in range(len(zt) - 1):
                    overlap = min(hi, zt[k + 1]) - max(lo, zt[k])
                    if overlap > 0.0:
                        power[c, k] += q[i, j, m] * dx * dy * overlap
    return power, mapped, total


def random_case(seed):
    rng = np.random.default_rng(seed)
    nx, ny, nz = (int(n) for n in rng.integers(2, 6, size=3))
    nz += 3
    grid = Grid(shape=(nx, ny, nz), size=(21.4 * nx, 17.3 * ny, 400.0 + 20.0 * rng.random()))
    n_channels = int(rng.integers(1, 4))
    channel = rng.integers(-1, n_channels, size=(nx, ny))
    channel.ravel()[:n_channels] = np.arange(n_channels)        # every channel owns a cell
    n_cells = int(rng.integers(3, 11))
    widths = 0.2 + rng.random(n_cells)                          # non-uniform TH cells
    z_faces = np.concatenate([[0.0], np.cumsum(widths)]) * (3.4 / widths.sum())
    z_offset = 5.0 + 50.0 * rng.random()                        # cm; the TH mesh ends inside
    return grid, channel, z_faces, z_offset, n_channels, rng


@pytest.mark.parametrize("seed", range(6))
def test_power_is_conserved_on_random_fields_with_non_matching_axial_meshes(seed):
    grid, channel, z_faces, z_offset, n_channels, rng = random_case(seed)
    cmap = ChannelMap.from_grid(grid, channel, z_faces, z_offset=z_offset,
                                n_channels=n_channels)
    assert not np.any(np.isin(cmap.th_z_faces, cmap.cell_z_faces))      # nothing matches
    q = rng.random(grid.shape) * 300.0
    power = cmap.to_channels(q)
    expect, mapped, total = brute_force(grid, channel, z_faces, z_offset, q, n_channels)
    assert power.shape == (n_channels, len(z_faces) - 1)
    assert np.max(np.abs(power - expect)) <= 2e-15 * np.max(expect)
    assert abs(power.sum() - mapped) <= 2e-15 * mapped
    assert abs(cmap.mapped_power(q) - mapped) <= 2e-15 * mapped
    assert abs(cmap.mapped_power(q) + cmap.unmapped_power(q) - total) <= 2e-15 * total
    assert cmap.conservation_defect(q, power) <= 2e-15
    # heat is released outside the channels here, and the map says how much
    assert cmap.unmapped_power(q) > 0.05 * total
    # a power density with both signs is conserved too (the map is linear)
    signed = rng.standard_normal(grid.shape)
    assert cmap.conservation_defect(signed, cmap.to_channels(signed)) <= 1e-14


def matching_case():
    grid = Grid(shape=(2, 2, 14), size=(42.84, 42.84, 14 * 367.3 / 12))
    channel = np.array([[0, 1], [2, 3]])
    z_faces = np.linspace(0.0, 3.673, 13)           # 12 cells of 367.3 / 12 cm, as the grid's
    return grid, channel, z_faces, grid.spacing[2]


def test_matching_meshes_reproduce_fields_and_power_exactly():
    grid, channel, z_faces, dz = matching_case()
    cmap = ChannelMap.from_grid(grid, channel, z_faces, z_offset=dz)
    # the test is not trivial: the faces of the two meshes differ in their last bits
    moved = dz + 100.0 * z_faces
    assert np.any(moved != dz * np.arange(1, 14))
    assert np.count_nonzero(cmap.axial_overlap) == 12
    rng = np.random.default_rng(1)
    field = 500.0 + 900.0 * rng.random((4, 12))
    cells = cmap.to_cells(field, fill=-1.0)
    for c, (i, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        assert np.array_equal(cells[i, j, 1:13], field[c])            # bit for bit
        assert np.all(cells[i, j, [0, 13]] == -1.0)                   # the reflector cells
    q = rng.random(grid.shape)
    power = cmap.to_channels(q)
    volume = cmap.cell_volume
    for c, (i, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        assert np.array_equal(power[c], (q * volume)[i, j, 1:13])
    # the map's cell heights are differences of faces k * dz: they equal the grid's dz
    # to the rounding of the top face (measured 1.3e-15), no better
    assert np.max(np.abs(volume / grid.cell_volume - 1.0)) <= 2.0 * np.spacing(14 * dz) / dz
    assert abs(cmap.unmapped_power(q) - (q[:, :, [0, 13]] * volume[:, :, [0, 13]]).sum()) \
        < 1e-12 * power.sum()


def test_without_the_snap_matching_meshes_overlap_their_neighbours():
    """Negative control of the snap: the faces differ in the last bits, so
    cells of the two meshes that are meant to coincide overlap their
    neighbours by slivers, and a field no longer returns bit for bit."""
    grid, channel, z_faces, dz = matching_case()
    raw = ChannelMap.from_grid(grid, channel, z_faces, z_offset=dz, snap=0.0)
    assert np.count_nonzero(raw.axial_overlap) > 12
    slivers = raw.axial_overlap[(raw.axial_overlap > 0) & (raw.axial_overlap < 1e-6)]
    assert slivers.size > 0 and slivers.max() < 1e-12
    field = 500.0 + 900.0 * np.random.default_rng(1).random((4, 12))
    cells = raw.to_cells(field, fill=-1.0)
    assert not np.array_equal(cells[0, 0, 1:13], field[0])
    assert np.max(np.abs(cells[0, 0, 1:13] - field[0])) < 1e-9        # and yet close


@pytest.mark.parametrize("z_offset", (0.0, 7.5))
def test_a_th_mesh_whose_first_face_is_not_at_zero(z_offset):
    """``z_faces`` in the TH problem's own frame (here the heated length from
    1.2 m to 3.4 m of some other reference): ``z_faces[0]`` sits at
    ``z_offset`` whatever its value, so the map equals that of the same mesh
    shifted to start at zero, bit for bit, with and without an offset."""
    rng = np.random.default_rng(7)
    grid = Grid(shape=(2, 1, 9), size=(40.0, 20.0, 270.0))       # 30 cm neutronics cells
    channel = np.array([[0], [1]])
    widths = 0.2 + rng.random(6)
    z_faces = 1.2 + np.concatenate([[0.0], np.cumsum(widths)]) * (2.2 / widths.sum())
    shifted = z_faces - z_faces[0]                  # the same mesh, from zero
    assert z_faces[0] == 1.2 and shifted[0] == 0.0
    cmap = ChannelMap.from_grid(grid, channel, z_faces, z_offset=z_offset)
    zero = ChannelMap.from_grid(grid, channel, shifted, z_offset=z_offset)
    assert cmap.th_z_faces[0] == z_offset
    assert np.array_equal(cmap.th_z_faces, zero.th_z_faces)
    assert np.array_equal(cmap.axial_overlap, zero.axial_overlap)
    q = 100.0 + 200.0 * rng.random(grid.shape)
    assert np.array_equal(cmap.to_channels(q), zero.to_channels(q))
    expect, mapped, _ = brute_force(grid, channel, z_faces, z_offset, q, 2)
    assert np.max(np.abs(cmap.to_channels(q) - expect)) <= 2e-15 * np.max(expect)
    assert abs(cmap.mapped_power(q) - mapped) <= 2e-15 * mapped
    field = 550.0 + 50.0 * rng.random((2, 6))
    assert np.array_equal(cmap.to_cells(field, fill=-1.0), zero.to_cells(field, fill=-1.0))
    # and a matching mesh that starts at 0.5 m: fields return bit for bit
    grid, channel, faces, dz = matching_case()
    faces = 0.5 + faces
    lifted = ChannelMap.from_grid(grid, channel, faces, z_offset=dz)
    assert np.array_equal(lifted.th_z_faces, ChannelMap.from_grid(
        grid, channel, faces - faces[0], z_offset=dz).th_z_faces)
    assert np.array_equal(lifted.th_z_faces, dz * np.arange(1, 14))     # snapped
    field = 500.0 + 900.0 * rng.random((4, 12))
    assert np.array_equal(lifted.to_cells(field, fill=-1.0)[0, 0, 1:13], field[0])


def test_a_half_size_channel_receives_half_the_power():
    # channel 0: two radial cells (a full assembly); channel 1: one (a half assembly)
    grid = Grid(shape=(3, 1, 4), size=(3 * 10.8, 21.6, 4 * 25.0))
    z_faces = np.linspace(0.0, 1.0, 5)
    cmap = ChannelMap.from_grid(grid, np.array([[0], [0], [1]]), z_faces)
    assert np.allclose(cmap.channel_area, [2 * 10.8 * 21.6, 10.8 * 21.6], rtol=1e-15)
    q = np.full(grid.shape, 100.0)
    power = cmap.to_channels(q)
    assert np.allclose(power[0], 100.0 * 2 * 10.8 * 21.6 * 25.0, rtol=1e-15)
    assert np.allclose(power[1], 0.5 * power[0], rtol=1e-15)
    field = np.array([[600.0, 610.0, 620.0, 630.0], [700.0, 710.0, 720.0, 730.0]])
    cells = cmap.to_cells(field, fill=0.0)
    assert np.array_equal(cells[0, 0], field[0]) and np.array_equal(cells[1, 0], field[0])
    assert np.array_equal(cells[2, 0], field[1])
    # the same half channel given by its area: one radial cell of half the width
    half = ChannelMap.extruded(np.array([0, 1]), np.array([21.6 * 21.6, 10.8 * 21.6]),
                               25.0 * np.arange(5), z_faces)
    assert half.cell_shape == (2, 4)
    assert np.allclose(half.to_channels(np.full((2, 4), 100.0)), power, rtol=1e-15)


def test_fill_values_and_the_mean_over_the_overlapping_part():
    # neutronics cells of 10 cm; the TH mesh covers 15 cm .. 45 cm with cells of 12 and 18 cm
    grid = Grid(shape=(2, 1, 6), size=(20.0, 10.0, 60.0))
    cmap = ChannelMap.from_grid(grid, np.array([[0], [-1]]), np.array([0.0, 0.12, 0.30]),
                                z_offset=15.0)
    field = np.array([[600.0, 900.0]])
    cells = cmap.to_cells(field, fill=555.0)
    assert np.all(cells[1] == 555.0)                    # no channel
    assert cells[0, 0, 0] == 555.0 and cells[0, 0, 5] == 555.0      # no axial overlap
    # cell 1 (10..20 cm) lies in TH cell 0 over 15..20 cm only: its value, not a dilution
    assert cells[0, 0, 1] == 600.0
    # cell 2 (20..30 cm): 7 cm in TH cell 0 (to 27 cm), 3 cm in TH cell 1
    assert cells[0, 0, 2] == pytest.approx(0.7 * 600.0 + 0.3 * 900.0, rel=1e-15)
    assert cells[0, 0, 3] == 900.0
    assert cells[0, 0, 4] == 900.0                      # 40..45 cm of it
    assert np.array_equal(cmap.mapped, np.array([[[False, True, True, True, True, False]],
                                                 [[False] * 6]]))
    # a fill field: every unmapped cell takes its own value
    fill = np.arange(12.0).reshape(grid.shape)
    cells = cmap.to_cells(field, fill=fill)
    assert np.array_equal(cells[~cmap.mapped], fill[~cmap.mapped])
    assert np.array_equal(cells[cmap.mapped], cmap.to_cells(field, 0.0)[cmap.mapped])
    # power: only the overlapping parts are mapped; the rest is reported as unmapped
    q = np.ones(grid.shape)
    power = cmap.to_channels(q)
    assert np.allclose(power, [[100.0 * 12.0, 100.0 * 18.0]], rtol=1e-15)
    assert cmap.unmapped_power(q) == pytest.approx(100.0 * (60.0 + 30.0), rel=1e-15)
    # a constant field stays the constant wherever it is mapped
    const = cmap.to_cells(np.full((1, 2), 813.25), fill=0.0)
    assert np.max(np.abs(const[cmap.mapped] - 813.25)) <= 2e-13


def test_wrong_shaped_and_non_finite_fields_are_refused():
    grid = Grid(shape=(2, 3, 4), size=(20.0, 30.0, 40.0))
    cmap = ChannelMap.from_grid(grid, np.zeros((2, 3), dtype=int), np.array([0.0, 0.2, 0.4]))
    q = np.ones(grid.shape)
    for wrong in (q.T, q.ravel(), q[:, :, :3], q[None], np.ones((3, 2, 4))):
        with pytest.raises(ValueError, match="shape"):
            cmap.to_channels(wrong)
        with pytest.raises(ValueError, match="shape"):
            cmap.mapped_power(wrong)
    for wrong in (np.ones((2, 1)), np.ones(2), np.ones((1, 3)), np.ones((1, 2, 1))):
        with pytest.raises(ValueError, match="shape"):
            cmap.to_cells(wrong, fill=0.0)
    bad = q.copy()
    bad[1, 2, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        cmap.to_channels(bad)
    with pytest.raises(ValueError, match="shape"):
        ChannelMap.from_grid(grid, np.zeros((3, 2), dtype=int), np.array([0.0, 0.2]))


def test_inconsistent_geometry_is_refused():
    grid = Grid(shape=(2, 1, 4), size=(20.0, 10.0, 40.0))
    one = np.array([[0], [0]])
    with pytest.raises(ValueError, match="not inside the neutronics mesh"):
        ChannelMap.from_grid(grid, one, np.array([0.0, 0.2, 0.5]))             # 50 cm > 40 cm
    with pytest.raises(ValueError, match="not inside the neutronics mesh"):
        ChannelMap.from_grid(grid, one, np.array([0.0, 0.2]), z_offset=-1.0)
    with pytest.raises(ValueError, match="channel 1 owns no radial cell"):
        ChannelMap.from_grid(grid, one, np.array([0.0, 0.2]), n_channels=2)
    with pytest.raises(ValueError, match="n_channels is 1"):
        ChannelMap.from_grid(grid, np.array([[0], [1]]), np.array([0.0, 0.2]), n_channels=1)
    with pytest.raises(ValueError, match="no radial cell belongs to a channel"):
        ChannelMap.from_grid(grid, np.array([[-1], [-1]]), np.array([0.0, 0.2]))
    with pytest.raises(ValueError, match="ascending"):
        ChannelMap.from_grid(grid, one, np.array([0.0, 0.2, 0.2]))
    # the top face of the TH mesh is the top of the grid up to round-off: accepted
    top = ChannelMap.from_grid(grid, one, np.array([0.0, 0.1, 0.4 * (1 + 1e-15)]))
    assert top.th_z_faces[-1] == 40.0


def test_the_conservation_check_can_fail():
    """Negative control: one overlap spoiled by 0.1 % and to_channels refuses."""
    grid = Grid(shape=(2, 2, 5), size=(20.0, 20.0, 50.0))
    cmap = ChannelMap.from_grid(grid, np.array([[0, 1], [1, -1]]),
                                np.array([0.0, 0.13, 0.31, 0.5]))
    q = 1.0 + np.random.default_rng(0).random(grid.shape)
    cmap.to_channels(q)
    cmap._overlap.data[3] *= 1.001
    with pytest.raises(RuntimeError, match="relative defect"):
        cmap.to_channels(q)
    assert cmap.conservation_defect(q, cmap.to_channels(q, check=False)) > 1e-6


def test_a_map_from_overlap_volumes_equals_the_extruded_one():
    grid, channel, z_faces, z_offset, n_channels, rng = random_case(11)
    ref = ChannelMap.from_grid(grid, channel, z_faces, z_offset=z_offset,
                               n_channels=n_channels)
    nx, ny, nz = grid.shape
    dx, dy, dz = grid.spacing
    zt = z_offset + 100.0 * z_faces
    cell, th_cell, volume = [], [], []
    for i in range(nx):
        for j in range(ny):
            for m in range(nz):
                for k in range(len(zt) - 1):
                    overlap = min((m + 1) * dz, zt[k + 1]) - max(m * dz, zt[k])
                    if channel[i, j] >= 0 and overlap > 0.0:
                        cell.append((i * ny + j) * nz + m)
                        th_cell.append(channel[i, j] * (len(zt) - 1) + k)
                        volume.append(dx * dy * overlap)
    cmap = ChannelMap.from_overlaps(grid.shape, ref.th_shape, cell, th_cell, volume,
                                    cell_volume=grid.cell_volume)
    q = rng.random(grid.shape)
    field = rng.random(ref.th_shape)
    assert np.allclose(cmap.to_channels(q), ref.to_channels(q), rtol=1e-14, atol=0.0)
    assert np.allclose(cmap.to_cells(field, 7.0), ref.to_cells(field, 7.0), rtol=1e-14, atol=0.0)
    assert cmap.unmapped_power(q) == pytest.approx(ref.unmapped_power(q), rel=1e-13)


def test_overlap_volumes_of_a_mesh_that_is_not_extruded():
    # three neutronics cells of 4, 6 and 5 cm^3; two channels of one cell each;
    # cell 1 is shared 2 : 3, cell 2 lies outside both, 1 cm^3 of cell 0 as well
    cmap = ChannelMap.from_overlaps((3,), (2, 1), cell=[0, 1, 1], th_cell=[0, 0, 1],
                                    volume=[3.0, 2.4, 3.6], cell_volume=[4.0, 6.0, 5.0])
    q = np.array([10.0, 20.0, 40.0])
    assert np.allclose(cmap.to_channels(q), [[30.0 + 48.0], [72.0]], rtol=1e-15)
    assert cmap.unmapped_power(q) == pytest.approx(10.0 + 200.0, rel=1e-15)
    cells = cmap.to_cells(np.array([[500.0], [1000.0]]), fill=-3.0)
    assert cells[0] == 500.0 and cells[2] == -3.0
    assert cells[1] == pytest.approx(0.4 * 500.0 + 0.6 * 1000.0, rel=1e-15)
    # without the cell volumes the map works, and says that it cannot see the rest
    bare = ChannelMap.from_overlaps((3,), (2, 1), [0, 1, 1], [0, 0, 1], [3.0, 2.4, 3.6])
    assert np.array_equal(bare.to_channels(q), cmap.to_channels(q))
    with pytest.raises(RuntimeError, match="without cell volumes"):
        bare.unmapped_power(q)
    # a cell claimed beyond its volume, a negative overlap, a cell outside the mesh
    with pytest.raises(ValueError, match="more than its volume"):
        ChannelMap.from_overlaps((3,), (2, 1), [0, 0], [0, 1], [3.0, 3.0], cell_volume=4.0)
    with pytest.raises(ValueError, match="not negative"):
        ChannelMap.from_overlaps((3,), (2, 1), [0], [0], [-1.0])
    with pytest.raises(ValueError, match="outside the meshes"):
        ChannelMap.from_overlaps((3,), (2, 1), [3], [0], [1.0])


def test_an_rz_grid_maps_with_its_annuli():
    grid = Grid(shape=(4, 1, 5), size=(20.0, 1.0, 100.0), geometry="cylindrical")
    cmap = ChannelMap.from_grid(grid, np.array([[0], [0], [1], [-1]]),
                                np.linspace(0.0, 0.6, 4), z_offset=20.0)
    q = np.full(grid.shape, 2.0)
    power = cmap.to_channels(q)
    assert power[0].sum() == pytest.approx(2.0 * np.pi * 10.0 ** 2 * 60.0, rel=1e-14)
    assert power[1].sum() == pytest.approx(2.0 * np.pi * (15.0 ** 2 - 10.0 ** 2) * 60.0,
                                           rel=1e-14)
    total = 2.0 * np.pi * 20.0 ** 2 * 100.0
    assert cmap.mapped_power(q) + cmap.unmapped_power(q) == pytest.approx(total, rel=1e-14)
