"""NEACRP model: more than one thermal channel per fuel assembly (``th_split``).

The default (``th_split=1``) must leave everything as it was: the ``th_``
arrays are the assembly arrays themselves. With s x s channels per assembly
and a power that is uniform over each assembly's radial cells, every
sub-channel must give the same rod and coolant as the one channel of its
assembly, and so the same fields on the neutronics cells and the same edits.
"""
import numpy as np
import pytest

from garnet.benchmarks.neacrp import build_neacrp, build_neacrp_assembly

th = pytest.importorskip("garnet.th")


def test_default_is_the_assembly_layout():
    model = build_neacrp("A2", 2, 14)
    assert model.th_split == 1
    assert model.th_channel is model.channel
    assert model.th_n_channels == model.n_channels == 47
    assert model.th_channel_fraction is model.channel_fraction
    p = model.thermal_problem()
    assert p.n_channels == 47 and p.names[0] == "r1c1"
    assert np.array_equal(p.n_rods, 264 * model.channel_fraction)


@pytest.mark.parametrize("case, refine, split", [("A2", 2, 2), ("A2", 2, 4), ("C2", 1, 2)])
def test_split_layout(case, refine, split):
    model = build_neacrp(case, refine, 14, th_split=split)
    # a cut assembly keeps the squares on its side of the symmetry plane
    assert model.th_n_channels == round(split**2 * model.channel_fraction.sum())
    ch = model.th_channel
    assert ch.shape == model.channel.shape
    assert np.array_equal(ch >= 0, model.channel >= 0)
    # every thermal channel lies in one assembly, and is a square of whole cells
    for c in range(model.th_n_channels):
        assemblies = np.unique(model.channel[ch == c])
        assert assemblies.tolist() == [model.th_assembly_channel[c]]
        xs, ys = np.nonzero(ch == c)
        side = 2 * refine // split
        assert xs.max() - xs.min() + 1 == side and ys.max() - ys.min() + 1 == side
    # the fractions of an assembly's channels add up to the assembly's
    total = np.bincount(model.th_assembly_channel, weights=model.th_channel_fraction)
    assert total == pytest.approx(model.channel_fraction, rel=1e-12)
    assert set(np.round(model.th_channel_fraction * split**2, 12)) == {1.0}
    p = model.thermal_problem()
    assert p.n_channels == model.th_n_channels
    assert p.n_rods.sum() == pytest.approx(264.0 * model.channel_fraction.sum())
    assert p.mass_flow.sum() == pytest.approx(82.12102 * model.channel_fraction.sum())
    assert len(set(p.names)) == p.n_channels


def test_split_refused_where_squares_cut_cells():
    with pytest.raises(ValueError):
        build_neacrp("A2", 1, 14, th_split=4)
    with pytest.raises(ValueError):
        build_neacrp("A2", 1, 14, th_split=0)


def _uniform_power(model, seed=1):
    """W/cm^3 on the grid, the same in every radial cell of an assembly, with
    a different axial shape and level in each assembly."""
    rng = np.random.default_rng(seed)
    nz = model.grid.shape[2]
    z = (np.arange(nz) + 0.5) / nz
    level = 0.5 + rng.random(model.n_channels)
    shape = np.sin(np.pi * z)[None, :] * (1.0 + 0.3 * rng.random((model.n_channels, 1)))
    per = 100.0 * level[:, None] * shape                       # (assembly channels, nz)
    q = np.zeros(model.grid.shape)
    fuel = model.channel >= 0
    q[fuel] = per[model.channel[fuel]]
    return q


@pytest.mark.parametrize("split", [2, 4])
def test_uniform_power_reproduces_one_channel(split):
    from garnet.benchmarks.neacrp_coupled import edits
    from garnet.th import ChannelMap
    from garnet.th.adapters import make
    one = build_neacrp("A2", 2, 14)
    many = build_neacrp("A2", 2, 14, th_split=split)
    q = _uniform_power(one)
    out = {}
    for name, model in (("one", one), ("many", many)):
        problem = model.thermal_problem()
        cmap = ChannelMap.from_grid(model.grid, model.th_channel, problem.z_faces,
                                    z_offset=model.heated_bottom)
        part = make("internal", problem)
        part.set_input("power", cmap.to_channels(q))
        part.advance(1.0)
        out[name] = (model, problem, cmap, part, edits(model, part, cmap, q))
    m1, p1, c1, t1, e1 = out["one"]
    m2, p2, c2, t2, e2 = out["many"]
    parent = m2.th_assembly_channel
    for field in ("fuel_temperature", "fuel_temperature_centre", "fuel_temperature_surface",
                  "coolant_temperature", "coolant_density", "heat_transfer_coefficient"):
        a, b = t1.output(field)[parent], t2.output(field)
        assert np.max(np.abs(a - b)) <= 1e-9 * np.max(np.abs(a)), field
        cells1 = c1.to_cells(t1.output(field), np.nan)
        cells2 = c2.to_cells(t2.output(field), np.nan)
        assert np.allclose(cells1, cells2, rtol=1e-12, atol=0.0, equal_nan=True), field
    for key in ("fission_power_W", "mapped_power_W", "carried_power_W", "doppler_K",
                "centre_max_K", "outlet_K", "fuel_max_K", "peaking_nodal"):
        assert e2[key] == pytest.approx(e1[key], rel=1e-12, abs=1e-9), key


def test_single_assembly_split():
    model = build_neacrp_assembly("A2", (0, 1), refine=2, nz=14, th_split=2)
    p = model.thermal_problem()
    assert p.n_channels == 4 and p.n_rods == pytest.approx([66.0] * 4)
    assert p.names == ("r1c2s00", "r1c2s01", "r1c2s10", "r1c2s11")


# ---- records of a split run ----------------------------------------------------------------
def test_record_of_a_split_run_says_so_and_the_default_record_does_not(tmp_path):
    import json
    from garnet.benchmarks import neacrp_coupled as nc
    split, plain = tmp_path / "split.json", tmp_path / "plain.json"
    base = ["steady", "A2", "--refine", "1", "--nz", "14", "--quiet"]
    assert nc.main(base + ["--th-split", "2", "--out", str(split)]) == 0
    assert nc.main(base + ["--out", str(plain)]) == 0
    a, b = json.loads(split.read_text()), json.loads(plain.read_text())
    assert a["th_split"] == 2 and a["steady"]["mesh"]["th_split"] == 2
    assert a["steady"]["mesh"]["n_channels"] > b["steady"]["mesh"]["n_channels"]
    assert "th_split" not in b and "th_split" not in b["steady"]["mesh"]
    # written by the command line, read back, recognised as a split record
    recs = {r["file"]: r for r in nc.read_records(tmp_path)}
    assert nc._split(recs["split.json"]) == 2 and nc._split(recs["plain.json"]) == 1


def _planted_transient(case, refine, centre, **extra):
    from garnet.benchmarks import neacrp_coupled as nc
    rec = dict(format=nc.RECORD_FORMAT, kind="transient", case=case, adapter="internal",
               refine=refine, nz=57, scheme="implicit", window=None, null=False,
               power_rule="end", t_end=5.0, finished="2026-12-25T00:00:00",
               steady=dict(critical_boron_ppm=1000.0, mesh={},
                           edits=dict(power_defect=1e-16, unmapped_fraction=1e-5,
                                      doppler_C=500.0, centre_max_C=1500.0,
                                      peaking_nodal=2.0)),
               transient=dict(history=[], summary=dict(
                   max_power_percent=108.4, time_of_max_power_s=0.11, final_power_percent=103.6,
                   final_doppler_C=556.0, final_centre_C=centre, final_outlet_C=324.9,
                   rod_worth=dict(worth_pcm=800.0, worth_dollars=1.05))))
    rec.update(extra)
    return rec


def test_split_records_are_used_by_no_criteria_row_nor_by_the_report(tmp_path, capsys):
    import copy
    from garnet.benchmarks import neacrp_coupled as nc
    ordinary = [_planted_transient("A2", 4, 1691.8), _planted_transient("A2", 8, 1700.0),
                _planted_transient("B2", 4, 1588.1)]
    # the same kinds of record, newer, with other values, with several channels per assembly:
    # marked at the top, or only in the steady block (as a record of the first form)
    split = []
    for rec in copy.deepcopy(ordinary):
        rec["finished"] = "2026-12-26T00:00:00"
        rec["transient"]["summary"]["final_centre_C"] += 500.0
        rec["transient"]["summary"]["max_power_percent"] = 50.0
        rec["steady"]["critical_boron_ppm"] = 1.0
        rec["th_split"] = 2
        split.append(rec)
    legacy = copy.deepcopy(split[0])
    del legacy["th_split"]
    legacy["steady"]["mesh"]["th_split"] = 4
    steady_split = [dict(format=nc.RECORD_FORMAT, kind="steady", case="A2", adapter=ad, refine=r,
                         nz=57, finished="2026-12-26T00:00:00", th_split=2,
                         steady=dict(critical_boron_ppm=1.0, mesh={},
                                     edits=dict(power_defect=1.0, unmapped_fraction=1.0,
                                                doppler_C=1.0, centre_max_C=1.0,
                                                peaking_nodal=1.0)))
                    for ad in ("internal", "rattle", "genfoam") for r in (2, 4, 8)]
    only = nc.markdown_table(nc.criteria(ordinary))
    assert nc.markdown_table(nc.criteria(ordinary + split + [legacy] + steady_split)) == only
    # ... and the criteria are not empty: the ordinary r = 4 and r = 8 records are used
    assert "1691.8" in only and "| TP3-8b | A2, r=8, max centre at 5 s | 1700 (+8.2) |" in only
    # the same through the command line, with the records in one folder
    both, alone = tmp_path / "both", tmp_path / "alone"
    for folder, recs in ((both, ordinary + split + [legacy] + steady_split), (alone, ordinary)):
        for i, rec in enumerate(recs):
            nc.write_record(rec, folder / f"{i:02d}.json")
    assert nc.main(["report", str(alone)]) == 0
    out_alone = capsys.readouterr().out
    assert nc.main(["report", str(both)]) == 0
    assert capsys.readouterr().out == out_alone


# ---- the squares of the thermal channels, from the cell geometry alone ----------------------
@pytest.mark.parametrize("case, refine, split", [("A2", 2, 2), ("A2", 2, 4), ("C2", 1, 2),
                                                 ("A2", 4, 2)])
def test_every_channel_holds_the_cells_of_its_square_also_in_cut_assemblies(case, refine,
                                                                            split):
    """The expected square of a channel is computed here from the extent of its assembly's
    cells (the assembly's far face from the symmetry line is the face of the full
    assembly's lattice) and the sub-index, not from ``_th_channels``: the cells mapped to
    the channel are exactly the assembly's cells whose centres lie inside that square, and
    the sub-indices and names kept for a cut assembly are those with cells inside the
    model."""
    model = build_neacrp(case, refine, 14, th_split=split)
    dx, dy = model.grid.spacing[:2]
    nx, ny = model.grid.shape[:2]
    pitch, side = model.pitch, model.pitch / split
    xc, yc = (np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dy
    tol = 1e-9
    expected_names = set()
    seen_cut = 0
    for a, column in enumerate(model.fuel_columns):
        cells = model.channel == a
        ix, iy = np.nonzero(cells)
        # far face of the assembly's cells on each axis: the full lattice square ends there
        x_hi, y_hi = (ix.max() + 1) * dx, (iy.max() + 1) * dy
        x_lo, y_lo = x_hi - pitch, y_hi - pitch
        seen_cut += int(ix.min() == 0 and (ix.max() + 1) * dx < pitch - tol
                        or iy.min() == 0 and (iy.max() + 1) * dy < pitch - tol)
        name = f"r{model.column_row[column] + 1}c{model.column_col[column] + 1}"
        for i in range(split):
            for j in range(split):
                inside_x = (xc > x_lo + i * side - tol) & (xc < x_lo + (i + 1) * side + tol)
                inside_y = (yc > y_lo + j * side - tol) & (yc < y_lo + (j + 1) * side + tol)
                square = cells & inside_x[:, None] & inside_y[None, :]
                if not square.any():
                    continue                              # the square lies outside the model
                expected_names.add(f"{name}s{i}{j}")
                owners = np.unique(model.th_channel[square])
                assert owners.size == 1 and owners[0] >= 0, (name, i, j)
                c = int(owners[0])
                assert model.th_assembly_channel[c] == a
                assert tuple(model.th_sub[c]) == (i, j), (name, model.th_sub[c], (i, j))
                # and the channel holds no cell outside the square
                assert np.array_equal(model.th_channel == c, square), (name, i, j)
    assert seen_cut > 0                                   # the quarter/half core has cut ones
    problem = model.thermal_problem()
    assert set(problem.names) == expected_names and len(problem.names) == len(expected_names)
    assert model.th_n_channels == len(expected_names)
