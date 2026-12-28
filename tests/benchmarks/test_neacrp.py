"""NEACRP 3-D PWR rod-ejection benchmark: data, core model and coupling hooks.

Fast tests run on the coarsest meshes (one radial cell per 10.803 cm, 14 axial
cells) and check the model against things that do not depend on the mesh:
the data file against itself and against published statements of the
specification, a plain-loop evaluation of the cross-section formula,
symmetries, the power normalization, the hooks' contracts. The comparisons
with published results need fine meshes and are marked ``slow``; the numbers
behind their tolerances are in vv/verification/th-coupling/neacrp-neutronics.md.
"""
import numpy as np
import pytest

from garnet.benchmarks import neacrp
from garnet.benchmarks.neacrp import (CASES, FIELDS, build_neacrp, build_neacrp_assembly,
                                      load_data)

COARSE = dict(refine=1, nz=14)


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture(scope="module")
def a1():
    """Case A1 on the coarsest mesh at its critical boron."""
    model = build_neacrp("A1", **COARSE)
    boron, stepper = model.critical_boron()
    return model, boron, stepper


@pytest.fixture(scope="module")
def a1_kinetics(a1):
    """Forward and adjoint solutions of that state and the adjoint-weighted
    generation time (s)."""
    model, boron, _ = a1
    model.boron = boron
    tol = dict(tol_k=1e-11, tol_source=1e-9)
    forward, solver = model.solve(**tol)
    adjoint, _ = model.solve(adjoint=True, **tol)
    materials, mmap = model.materials_at()
    nu_sigma_f = np.array([m.nu_sigma_f for m in materials])[mmap]          # (cells, G)
    production = np.einsum("xyzg,gxyz->xyz", nu_sigma_f, forward.flux) / forward.k_eff
    generation_time = float(
        np.einsum("gxyz,g,gxyz->", adjoint.flux, 1.0 / model.kinetics.velocities, forward.flux)
        / np.einsum("g,gxyz,xyz->", model.chi, adjoint.flux, production))
    return dict(forward=forward, adjoint=adjoint, state=solver.state, tol=tol,
                generation_time=generation_time)


# ---------------------------------------------------------------- data

def test_data_file_is_consistent(data):
    assert data["groups"] == 2 and data["compositions"] == 11
    prov = data["provenance"]
    assert prov["tree"] == "dec8c463e0c3c337db796e9569b044416868d083"
    assert prov["licence"].startswith("MIT") and prov["sha256sums_file_checked"]
    assert len(prov["files_sha256"]) == 19
    for key in ("base", "rod", "boron", "fuel_temperature", "moderator_temperature",
                "coolant_density"):
        table = data["xs"][key] if key == "base" else data["xs"][key]["table"]
        assert np.asarray(table).shape == (11, 2, 7 if key == "base" else 6)
    # reference state of the cross-section formula
    assert data["xs"]["boron"]["reference"] == 1200.2
    assert data["xs"]["fuel_temperature"]["reference"] == 891.45
    assert data["xs"]["moderator_temperature"]["reference"] == 579.75
    assert data["xs"]["coolant_density"]["reference"] == 0.7125
    # reflectors do not fission and do not depend on temperature
    base = np.asarray(data["xs"]["base"])
    assert np.all(base[:3, :, 2:4] == 0.0) and np.all(base[3:, :, 2:4] > 0.0)
    for key in ("fuel_temperature", "moderator_temperature"):
        assert np.all(np.asarray(data["xs"][key]["table"])[:3] == 0.0)
    assert np.any(np.asarray(data["xs"]["coolant_density"]["table"])[0] != 0.0)
    assert np.all(np.asarray(data["xs"]["coolant_density"]["table"])[1:3] == 0.0)
    # kinetics: six families, beta = 0.0076
    kin = data["kinetics"]
    assert len(kin["beta"]) == len(kin["decay"]) == 6 and len(kin["velocity"]) == 2
    assert sum(kin["beta"]) == pytest.approx(0.0076, abs=1e-12)
    # geometry
    for name, n_banks in (("quarter", 7), ("half", 8)):
        g = data["geometry"][name]
        assert sum(g["z_size"]) == pytest.approx(427.3) and len(g["z_size"]) == 18
        assert g["n_banks"] == n_banks
        assert np.asarray(g["planar"]).shape == (3, g["ny"], g["nx"])
    # the static and the transient inputs differ only where they must
    diff = data["cross_check"]["differences"]
    assert len(diff) == 8 and data["cross_check"]["agreements"] == 160
    assert sum("the static input searches the critical boron" in d for d in diff) == 6
    assert any("bank 8 against 3" in d for d in diff)
    assert any("A1t_coarse" in d for d in diff)
    assert data["thermal"]["komodo_source"]["checked_against_source"]


def test_core_layout_matches_published_counts():
    """157 fuel assemblies and 64 reflector positions of 21.606 cm; 49 rodded
    assemblies, 17 and 32 of them at the two positions of case C1 (Sembiring,
    Pinem and Liem, Tri Dasa Mega 17(3), 2015, section "Benchmark problems"
    and Table 1)."""
    quarter, half = build_neacrp("A1", **COARSE), build_neacrp("C1", **COARSE)
    assert quarter.pitch == 21.606 and quarter.grid.size == (183.651, 183.651, 427.3)
    assert half.grid.size == (367.302, 183.651, 427.3)
    assert quarter.n_channels == 47 and half.n_channels == 86
    assert 4 * quarter.channel_fraction.sum() == pytest.approx(157.0)
    assert 2 * half.channel_fraction.sum() == pytest.approx(157.0)
    assert set(np.unique(quarter.channel_fraction)) == {0.25, 0.5, 1.0}
    assert quarter.channel_fraction[0] == 0.25            # the centre assembly
    assert set(np.unique(half.channel_fraction)) == {0.5, 1.0}
    for model, factor in ((quarter, 4), (half, 2)):
        ny, nx = model.assembly_shape
        size = model.data["geometry"][model.geometry]
        frac = (np.asarray(size["x_size"])[model.column_col] / model.pitch
                * np.asarray(size["y_size"])[::-1][model.column_row] / model.pitch)
        reflector = model.channel_of_column < 0
        assert factor * frac[reflector].sum() == pytest.approx(64.0)
        rodded = model.bank_of_column > 0
        assert factor * frac[rodded].sum() == pytest.approx(49.0)
    steps = half.initial_bank_steps[half.bank_of_column[half.bank_of_column > 0] - 1]
    frac = half.channel_fraction[half.channel_of_column[half.bank_of_column > 0]]
    assert 2 * frac[steps == 0.0].sum() == pytest.approx(17.0)
    assert 2 * frac[steps == 228.0].sum() == pytest.approx(32.0)
    # Full power: KOMODO's inputs put 5 assemblies (banks 1, 3 and 8) at 100
    # steps and 44 at 200. Table 1 of Sembiring et al. says 17 and 32, which
    # would cost 406 pcm (41 ppm of boron); KOMODO's critical boron is 4.5 ppm
    # from the reference solution's, so its positions are kept.
    full_power = build_neacrp("C2", **COARSE)
    steps = full_power.initial_bank_steps[half.bank_of_column[half.bank_of_column > 0] - 1]
    assert 2 * frac[steps == 100.0].sum() == pytest.approx(5.0)
    assert 2 * frac[steps == 200.0].sum() == pytest.approx(44.0)


def test_rod_positions_match_published_heights():
    """0, 100, 200 and 228 steps are 37.7, 197.122, 356.545 and 401.183 cm
    (Sembiring, Pinem and Liem 2015, Table 1)."""
    model = build_neacrp("C2", **COARSE)
    for steps, height in ((0, 37.7), (100, 197.122), (200, 356.545), (228, 401.183)):
        assert model.rod_tip_height(steps) == pytest.approx(height, abs=5e-4)
    assert list(model.initial_bank_steps) == [100, 200, 100, 200, 200, 200, 200, 100]


def test_ejection_takes_a_tenth_of_a_second():
    for case in CASES:
        model = build_neacrp(case, **COARSE)
        i = model.ejected_bank - 1
        start = model.initial_bank_steps
        assert np.array_equal(model.bank_steps_at(0.0), start)
        half_way = model.bank_steps_at(0.05)
        assert half_way[i] == pytest.approx(0.5 * (start[i] + 228.0))
        assert np.array_equal(np.delete(half_way, i), np.delete(start, i))
        assert model.bank_steps_at(0.1)[i] == pytest.approx(228.0)
        assert model.bank_steps_at(5.0)[i] == 228.0
        assert np.array_equal(model.ejected_bank_steps(), model.bank_steps_at(5.0))
    assert [build_neacrp(c, **COARSE).ejected_bank for c in CASES] == [1, 1, 3, 3, 8, 8]


# ---------------------------------------------------------------- cross sections

def _cell_by_loops(model, column, k, tf, tm, rho, boron, steps):
    """The cross sections of one (assembly, axial cell), layer by layer and
    piece by piece, from the tables of the data file."""
    data, G = model.data, model.groups
    geom = data["geometry"][model.geometry]
    xs = data["xs"]
    row, col = model.column_row[column], model.column_col[column]
    bank = geom["bank_map"][row][col]
    tip = np.inf if bank == 0 else (data["rods"]["zero_step_position"]
                                    + steps[bank - 1] * data["rods"]["step"])
    z0, z1 = model.z_faces[k], model.z_faces[k + 1]
    edges = np.concatenate([[0.0], np.cumsum(geom["z_size"])])
    out = np.zeros(4 * G + G * G)
    for layer in range(len(geom["z_size"])):
        comp = geom["planar"][geom["planar_of_layer"][layer] - 1][row][col] - 1
        lo, hi = max(z0, edges[layer]), min(z1, edges[layer + 1])
        if hi <= lo:
            continue
        pieces = [(lo, hi, False)] if not lo < tip < hi else [(lo, tip, False), (tip, hi, True)]
        if tip <= lo:
            pieces = [(lo, hi, True)]
        for a, b, rodded in pieces:
            value = np.zeros_like(out)
            for g in range(G):
                for n, src in enumerate((0, 1, 2, 3)):
                    x = xs["base"][comp][g][src]
                    x += xs["boron"]["table"][comp][g][src] * (boron - 1200.2)
                    x += xs["fuel_temperature"]["table"][comp][g][src] * (
                        np.sqrt(tf) - np.sqrt(891.45))
                    x += xs["moderator_temperature"]["table"][comp][g][src] * (tm - 579.75)
                    x += xs["coolant_density"]["table"][comp][g][src] * (rho / 1000.0 - 0.7125)
                    if rodded:
                        x += xs["rod"]["table"][comp][g][src]
                    if bank and n > 0:
                        x = max(x, 0.0)
                    value[n * G + g] = x
                for h in range(G):
                    x = xs["base"][comp][g][5 + h]
                    x += xs["boron"]["table"][comp][g][4 + h] * (boron - 1200.2)
                    x += xs["fuel_temperature"]["table"][comp][g][4 + h] * (
                        np.sqrt(tf) - np.sqrt(891.45))
                    x += xs["moderator_temperature"]["table"][comp][g][4 + h] * (tm - 579.75)
                    x += xs["coolant_density"]["table"][comp][g][4 + h] * (rho / 1000.0 - 0.7125)
                    if rodded:
                        x += xs["rod"]["table"][comp][g][4 + h]
                    if bank:
                        x = max(x, 0.0)
                    value[4 * G + g * G + h] = x
            out += (b - a) / (z1 - z0) * value
    return out


@pytest.mark.parametrize("case, nz, steps", [
    ("A2", 14, None), ("B2", 23, None), ("C1", 14, None),
    ("A1", 57, [57.3, 0.0, 228.0, 113.9, 3.0, 200.0, 227.0])])
def test_cross_sections_follow_the_formula(case, nz, steps):
    model = build_neacrp(case, 1, nz, bank_steps=steps)
    rng = np.random.default_rng(1)
    shape = (model.n_columns, model.nz)
    per_column = dict(fuel_temperature=rng.uniform(560.0, 1500.0, shape),
                      coolant_temperature=rng.uniform(555.0, 600.0, shape),
                      coolant_density=rng.uniform(650.0, 760.0, shape))
    fields = {name: np.where(model.column[:, :, None] >= 0,
                             value[np.maximum(model.column, 0)], np.nan)
              for name, value in per_column.items()}
    got = model.cross_sections(fields, boron=873.0)
    columns = rng.choice(model.n_columns, size=12, replace=False)
    rodded = np.nonzero(model.bank_of_column > 0)[0]
    for column in list(columns) + list(rodded[:6]):
        for k in range(model.nz):
            want = _cell_by_loops(model, column, k, per_column["fuel_temperature"][column, k],
                                  per_column["coolant_temperature"][column, k],
                                  per_column["coolant_density"][column, k], 873.0,
                                  model.bank_steps)
            assert got[column, k] == pytest.approx(want, rel=1e-12, abs=1e-18)
    # the materials carry these numbers, D = 1 / (3 Sigma_tr)
    materials, mmap = model.materials_at(fields, boron=873.0)
    i, j = np.argwhere(model.column == columns[0])[0]
    material = materials[mmap[i, j, 5]]
    row = got[columns[0], 5]
    assert material.diffusion == pytest.approx(1.0 / (3.0 * row[:2]), rel=1e-14)
    assert material.sigma_a == pytest.approx(row[2:4]) and material.nu_sigma_f == pytest.approx(row[4:6])
    assert material.kappa_fission == pytest.approx(row[6:8])
    assert material.sigma_s.ravel() == pytest.approx(row[8:])


def test_top_reflector_of_a_rodded_column_is_rodded_and_not_fissile():
    """A withdrawn rod (228 steps) ends 3.883 cm above the fuel: the top
    reflector of its column carries the rod increment, and the negative
    fission increments are set to zero there."""
    model = build_neacrp("A1", 1, 57)
    assert model.rod_tip_height(228) == pytest.approx(model.heated_top + 3.883, abs=1e-3)
    xs = model.cross_sections()
    with_rod = np.nonzero(model.bank_of_column == 4)[0][0]      # bank 4: at 228 steps
    without = np.nonzero((model.bank_of_column == 0) & (model.channel_of_column >= 0))[0][0]
    top = model.nz - 1
    assert np.all(xs[:, :, 4:8] >= 0.0)
    assert np.all(xs[with_rod, top, 4:8] == 0.0) and np.all(xs[without, top, 4:8] == 0.0)
    rod = np.asarray(model.data["xs"]["rod"]["table"])[0]       # composition 1
    assert xs[with_rod, top, 2:4] - xs[without, top, 2:4] == pytest.approx(rod[:, 1], rel=1e-10)
    # the cell that holds the tip (397.31 to 404.81 cm) is rodded above it only
    k = int(np.searchsorted(model.z_faces, model.rod_tip_height(228))) - 1
    assert model.z_faces[k] > model.heated_top
    fraction = (model.z_faces[k + 1] - model.rod_tip_height(228)) / model.grid.spacing[2]
    assert 0.4 < fraction < 0.5
    assert xs[with_rod, k, 2:4] - xs[without, k, 2:4] == pytest.approx(fraction * rod[:, 1],
                                                                       rel=1e-10)


def test_fields_are_averaged_per_assembly_and_missing_values_filled():
    model = build_neacrp("A2", 2, 57)
    ref = model.reference_state()
    assert ref == dict(fuel_temperature=891.45, coolant_temperature=579.75,
                       coolant_density=712.5)
    zc = 0.5 * (model.z_faces[1:] + model.z_faces[:-1])
    heated = (zc > model.heated_bottom) & (zc < model.heated_top)
    rho = np.full(model.grid.shape, np.nan)
    rho[:, :, heated] = (750.0 - 0.2 * (zc[heated] - 30.0))[None, None, :]
    rho[model.channel < 0] = np.nan                       # nothing outside the fuel
    rho[0, 0, heated] += 4.0                              # one cell of the centre assembly
    f = model.column_fields(dict(coolant_density=rho))
    centre = model.fuel_columns[0]
    n_cells = (model.channel == 0).sum()
    assert f["coolant_density"][centre, heated] == pytest.approx(
        750.0 - 0.2 * (zc[heated] - 30.0) + 4.0 / n_cells)
    first, last = np.nonzero(heated)[0][[0, -1]]
    assert np.all(f["coolant_density"][centre, :first] == f["coolant_density"][centre, first])
    assert np.all(f["coolant_density"][centre, last:] == f["coolant_density"][centre, last])
    reflector = np.nonzero(model.channel_of_column < 0)[0][0]
    assert np.all(f["coolant_density"][reflector] == 712.5)
    assert np.all(f["fuel_temperature"] == 891.45)        # a field that was not given
    with pytest.raises(ValueError, match="shape"):
        model.column_fields(dict(coolant_density=rho[:, :, :-1]))


# ---------------------------------------------------------------- eigenvalue model

def test_quarter_core_is_diagonally_symmetric(a1):
    model, boron, stepper = a1
    q = stepper.power_density()
    assert q.shape == model.grid.shape and np.all(q >= 0.0)
    assert q == pytest.approx(np.swapaxes(q, 0, 1), rel=1e-5, abs=1e-9 * q.max())
    power = model.assembly_power(q)
    fuel = ~np.isnan(power)
    assert np.array_equal(fuel, fuel.T) and fuel.sum() == 47
    assert power[fuel] == pytest.approx(power.T[fuel], rel=1e-5)


def test_half_core_reproduces_the_quarter_core(a1):
    """Case A1 on the half-core model (the one series C uses): same k, and a
    power map that is mirror symmetric and equal to the quarter core's."""
    model, boron, stepper = a1
    half = build_neacrp("A1", geometry="half", boron=boron, **COARSE)
    assert half.n_banks == 8 and half.bank_steps[7] == half.bank_steps[2]
    assert half.power == pytest.approx(2.0 * model.power)
    result, _ = half.solve(tol_k=1e-10, tol_source=1e-8)
    quarter, _ = model.solve(tol_k=1e-10, tol_source=1e-8)
    assert result.k_eff == pytest.approx(quarter.k_eff, abs=2e-8)
    q = half.power_density(result.flux)
    power = half.assembly_power(q)
    assert np.nan_to_num(power) == pytest.approx(np.nan_to_num(power[:, ::-1]), rel=1e-5)
    east = power[:, 8:]
    ref = model.assembly_power(model.power_density(quarter.flux))
    assert np.nan_to_num(east) == pytest.approx(np.nan_to_num(ref), rel=1e-5)


def test_power_normalization_and_edits(a1):
    model, boron, stepper = a1
    assert model.power == pytest.approx(693.75e6 * 1e-6)          # 1e-4 percent
    assert build_neacrp("A2", **COARSE).power == pytest.approx(693.75e6)
    assert build_neacrp("C2", **COARSE).power == pytest.approx(1387.5e6)
    q = stepper.power_density()
    volume = model.grid.cell_volume
    assert q.sum() * volume == pytest.approx(model.power, rel=1e-12)
    assert np.all(q[model.channel < 0] == 0.0)
    layers = model.layer_power(q)
    assert layers.shape == (47, 16) and layers.sum() == pytest.approx(model.power, rel=1e-12)
    coarse = model.layer_power(q, np.linspace(30.0, 397.3, 6))
    assert coarse.sum(axis=1) == pytest.approx(layers.sum(axis=1), rel=1e-12)
    power = model.assembly_power(q)
    fuel = ~np.isnan(power)
    weights = np.zeros(power.shape)
    weights[model.column_row[model.fuel_columns], model.column_col[model.fuel_columns]] = \
        model.channel_fraction
    assert (power[fuel] * weights[fuel]).sum() / weights.sum() == pytest.approx(1.0)
    axial = model.axial_power(q)
    assert (axial * np.diff(model.fuel_layer_edges)).sum() / 367.3 == pytest.approx(1.0)
    peak = model.peaking(q)
    assert peak["assembly"] == pytest.approx(np.nanmax(power))
    assert peak["nodal"] > max(peak["assembly"], peak["axial"])
    assert model.fuel_layer_edges == pytest.approx(
        30.0 + np.concatenate([[0.0], np.cumsum([7.7, 11.0, 15.0] + [30.0] * 10
                                                + [12.8, 12.8, 8.0])]))


def _axial_eigenvalue(model):
    """k of a one-column model by dense linear algebra: two-group finite
    volumes along z (harmonic mean of the diffusion coefficients on a face, the
    zero of the flux on the two outer faces), written out here without any
    solver of the package."""
    G, nz, dz = model.groups, model.nz, model.grid.spacing[2]
    xs = model.cross_sections()[0]                           # (nz, 4 G + G^2)
    diffusion = 1.0 / (3.0 * xs[:, :G])
    sigma_a, nu_sigma_f = xs[:, G:2 * G], xs[:, 2 * G:3 * G]
    sigma_s = xs[:, 4 * G:].reshape(nz, G, G)                 # from, to
    loss = np.zeros((G * nz, G * nz))
    production = np.zeros_like(loss)
    for g in range(G):
        for k in range(nz):
            i = g * nz + k
            loss[i, i] = sigma_a[k, g] + sum(sigma_s[k, g, h] for h in range(G) if h != g)
            for n in (k - 1, k + 1):
                if 0 <= n < nz:
                    d = 2.0 * diffusion[k, g] * diffusion[n, g] / (diffusion[k, g] + diffusion[n, g])
                    loss[i, i] += d / dz**2
                    loss[i, g * nz + n] -= d / dz**2
                else:
                    loss[i, i] += 2.0 * diffusion[k, g] / dz**2
            for h in range(G):
                if h != g:
                    loss[i, h * nz + k] -= sigma_s[k, h, g]
                production[i, h * nz + k] = model.chi[g] * nu_sigma_f[k, h]
    return float(np.max(np.linalg.eigvals(np.linalg.solve(loss, production)).real))


@pytest.mark.parametrize("case, position", [("A2", (0, 1)), ("A1", (0, 0))])
def test_one_assembly_alone_against_a_dense_axial_solution(case, position):
    """One assembly with reflective sides is a problem in z only: k must equal
    the eigenvalue of the axial two-group matrix (A1's central assembly holds a
    fully inserted rod, A2's neighbour none) and must not depend on the radial
    mesh. Measured differences 5e-12 to 1.3e-10 with the eigenvalue converged
    to 1e-11; 2e-9 allowed."""
    model = build_neacrp_assembly(case, position, refine=1, nz=57)
    assert model.grid.shape == (2, 2, 57) and model.n_channels == 1
    assert model.bc == (("reflective", "reflective"), ("reflective", "reflective"),
                        ("zero-flux", "zero-flux"))
    assert model.channel_fraction == pytest.approx([1.0])
    assert model.rated_power == pytest.approx(2775.0e6 / 157)
    tol = dict(tol_k=1e-11, tol_source=1e-9)
    result, _ = model.solve(**tol)
    assert result.k_eff == pytest.approx(_axial_eigenvalue(model), abs=2e-9)
    finer, _ = build_neacrp_assembly(case, position, refine=2, nz=57).solve(**tol)
    assert finer.k_eff == pytest.approx(result.k_eff, abs=1e-10)
    q = model.power_density(result.flux)
    assert q.sum() * model.grid.cell_volume == pytest.approx(model.power, rel=1e-12)
    assert model.assembly_power(q) == pytest.approx(1.0)
    assert q == pytest.approx(np.broadcast_to(q[:1, :1], q.shape), rel=1e-9)
    with pytest.raises(ValueError, match="holds no fuel"):
        build_neacrp_assembly("A2", (0, 8))


@pytest.mark.parametrize("case", ["A1", "A2"])
def test_reference_fields_leave_k_unchanged(case):
    model = build_neacrp(case, **COARSE)
    stepper = model.eigen_stepper(eigen_kwargs=dict(tol_k=1e-10, tol_source=1e-8))
    stepper.advance(1.0)
    k0, materials = stepper.k_eff, model.materials_at()[0]
    fields = model.reference_fields()
    for name in FIELDS:
        stepper.set_input(name, fields[name])
    assert model.materials_at(stepper.inputs)[0] is materials     # the cached objects
    stepper.advance(1.0)
    assert stepper.k_eff == pytest.approx(k0, abs=1e-9)
    # missing values outside the fuel change nothing either
    for name in FIELDS:
        value = fields[name].copy()
        value[model.channel < 0] = np.nan
        value[:, :, :1] = 0.0
        stepper.set_input(name, value)
    assert np.array_equal(model.cross_sections(stepper.inputs), model.cross_sections())
    assert stepper.power_density().sum() * model.grid.cell_volume == pytest.approx(model.power)


def test_feedback_coefficients_have_the_expected_sign_and_size():
    """Full-power configuration (A2) at the reference state. No published
    value of these coefficients was found for the benchmark. The bounds are
    15 % around the values of a finer mesh (r = 2 and 4, nz = 28: -9.80 and
    -9.82 pcm/ppm, -2.67 pcm/K, +21.2 and +21.1 pcm per kg/m^3, -2.64 and
    -2.68 pcm/K); this mesh gives -9.90, -2.68, +21.8 and -2.26."""
    model = build_neacrp("A2", **COARSE)
    tol = dict(tol_k=1e-10, tol_source=1e-8)
    base, solver = model.solve(**tol)

    def k(boron=None, **change):
        fields = model.reference_fields()
        for name, delta in change.items():
            fields[name] = fields[name] + delta
        return model.solve(fields, boron=boron, state0=solver.state, **tol)[0].k_eff

    boron = 1e5 * (k(model.boron + 50.0) - k(model.boron - 50.0)) / 100.0      # pcm/ppm
    doppler = 1e5 * (k(fuel_temperature=50.0) - k(fuel_temperature=-50.0)) / 100.0
    density = 1e5 * (k(coolant_density=10.0) - k(coolant_density=-10.0)) / 20.0
    moderator = 1e5 * (k(coolant_temperature=5.0) - k(coolant_temperature=-5.0)) / 10.0
    assert boron == pytest.approx(-9.8, rel=0.15)           # pcm/ppm
    assert doppler == pytest.approx(-2.67, rel=0.15)        # pcm/K at 891.45 K
    assert density == pytest.approx(21.2, rel=0.15)         # pcm per kg/m^3
    assert moderator == pytest.approx(-2.65, rel=0.2)       # pcm/K at constant density
    # the Doppler term is linear in sqrt(Tf): -159 pcm per sqrt(K) at any temperature
    hot = 1e5 * (k(fuel_temperature=400.0) - k(fuel_temperature=300.0)) / (
        np.sqrt(1291.45) - np.sqrt(1191.45))
    cold = doppler * 100.0 / (np.sqrt(941.45) - np.sqrt(841.45))
    assert hot == pytest.approx(cold, rel=0.02)
    assert k() == pytest.approx(base.k_eff, abs=1e-9)


# ---------------------------------------------------------------- hooks

def test_critical_boron_stepper(a1):
    from scipy.optimize import brentq
    model, boron, stepper = a1
    assert stepper.k_eff == pytest.approx(1.0, abs=1e-7) and model.boron == boron
    assert stepper.critical_boron == boron and stepper.boron_history == [boron]
    fresh = build_neacrp("A1", **COARSE)
    root = brentq(lambda b: fresh.solve(boron=b, tol_k=1e-10, tol_source=1e-8)[0].k_eff - 1.0,
                  400.0, 900.0, xtol=1e-5)
    assert boron == pytest.approx(root, abs=2e-3)
    # the boron follows the fields: a denser coolant needs more boron
    saved = stepper.save_state()
    assert stepper.state_from_bytes(stepper.state_to_bytes())["boron"] == boron
    denser = model.reference_fields()["coolant_density"] + 5.0
    stepper.set_input("coolant_density", denser)
    stepper.advance(1.0)
    assert stepper.k_eff == pytest.approx(1.0, abs=1e-7)
    assert 5.0 < stepper.boron - boron < 20.0 and model.boron == stepper.boron
    q = stepper.power_density()
    assert q.sum() * model.grid.cell_volume == pytest.approx(model.power)
    # rollback: the boron, k and the model's boron come back
    stepper.restore_state(saved)
    assert stepper.boron == boron and model.boron == boron and stepper.step_count == 1
    assert "coolant_density" not in stepper.inputs
    stepper.advance(1.0)
    assert stepper.boron == pytest.approx(boron, abs=2e-3)
    assert stepper.k_eff == pytest.approx(1.0, abs=1e-7)
    model.boron = boron


def test_channel_layout_and_thermal_problem():
    th = pytest.importorskip("garnet.th")
    model = build_neacrp("A2", 2, 14)
    assert model.channel.shape == model.grid.shape[:2] and model.channel.dtype.kind == "i"
    assert model.channel.max() == 46 and model.channel.min() == -1
    assert (model.channel == 0).sum() == 4                    # quarter of the centre assembly
    assert model.heated_bottom == 30.0 and model.heated_top == pytest.approx(397.3)
    problem = model.thermal_problem()
    assert isinstance(problem, th.ThermalProblem)
    assert problem.n_channels == 47 and problem.n_cells == 16
    assert 100.0 * problem.dz == pytest.approx([7.7, 11.0, 15.0] + [30.0] * 10 + [12.8, 12.8, 8.0])
    assert problem.z_faces[0] == 0.0 and problem.z_faces[-1] == pytest.approx(3.673)
    assert problem.n_rods == pytest.approx(264.0 * model.channel_fraction)
    assert problem.n_rods.sum() == pytest.approx(264 * 39.25)
    assert problem.mass_flow == pytest.approx(82.12102 * model.channel_fraction)
    d = 2.0 * (4.1195e-3 + 6.8e-5 + 5.71e-4)                  # 9.517 mm
    assert problem.rod.clad_outer_radius == pytest.approx(0.5 * d)
    area = 1.2655e-2**2 - 0.25 * np.pi * d**2
    assert problem.flow_area == pytest.approx(264.0 * model.channel_fraction * area)
    assert problem.hydraulic_diameter == pytest.approx(4.0 * area / (np.pi * d))
    assert np.all(problem.inlet_temperature == 559.15) and problem.pressure == 15.5e6
    rod = problem.rod
    assert (rod.gap_conductance, rod.doppler_weight, rod.direct_fraction) == (1.0e4, 0.7, 0.019)
    assert rod.fuel.conductivity(1000.0) == pytest.approx(1.05 + 2150.0 / 926.85, rel=1e-6)
    assert rod.clad.conductivity(600.0) == pytest.approx(
        7.51 + 2.09e-2 * 600 - 1.45e-5 * 600**2 + 7.67e-9 * 600**3, rel=1e-6)
    assert rod.fuel.volumetric_heat_capacity(900.0) == pytest.approx(
        10412.0 * (162.3 + 0.3038 * 900 - 2.391e-4 * 900**2 + 6.404e-8 * 900**3), rel=1e-6)
    assert rod.clad.volumetric_heat_capacity(600.0) == pytest.approx(
        6600.0 * (252.54 + 0.11474 * 600), rel=1e-6)
    uniform = model.thermal_problem(n_cells=10)
    assert uniform.n_cells == 10 and uniform.dz == pytest.approx(0.36730)
    assert build_neacrp("C2", **COARSE).thermal_problem().n_channels == 86
    one = build_neacrp_assembly("A2", (0, 1), nz=14).thermal_problem()
    assert one.n_channels == 1 and one.names == ("r1c2",)
    assert one.n_rods == pytest.approx([264.0]) and one.mass_flow == pytest.approx([82.12102])


def test_transient_power_edit_and_exact_rollback(a1):
    model, boron, _ = a1
    model.boron = boron
    dt = 0.005
    detour_power = []

    def march(detour):
        stepper = model.transient_stepper()
        stepper.initialize(dt)
        assert stepper.power == 1.0
        assert stepper.total_power == pytest.approx(model.power, rel=1e-12)
        for _ in range(2):
            stepper.advance(dt)
        if detour:
            saved = stepper.state_from_bytes(stepper.state_to_bytes())
            hot = model.reference_fields()["fuel_temperature"] + 300.0
            stepper.set_input("fuel_temperature", hot)
            for _ in range(2):
                stepper.advance(dt)
            assert stepper.time == pytest.approx(4 * dt)
            detour_power.append(stepper.power)
            stepper.restore_state(saved)
            assert stepper.time == pytest.approx(2 * dt) and not stepper.inputs
        for _ in range(2):
            stepper.advance(dt)
        return stepper

    plain, detoured = march(False), march(True)
    assert plain.time == detoured.time == pytest.approx(4 * dt)
    assert plain.power == detoured.power and plain.power > 1.0
    assert detour_power[0] < 0.9 * plain.power       # the hotter fuel of the detour held it back
    assert all(np.array_equal(a, b) for a, b in zip(plain.flux, detoured.flux))
    assert np.array_equal(plain.power_density(), detoured.power_density())
    assert plain.total_power == detoured.total_power
    # the kappa-weighted power follows the fission-source power closely
    assert plain.total_power / model.power == pytest.approx(plain.power, rel=1e-3)
    assert isinstance(plain, neacrp.DiffusionTransientStepper)


@pytest.mark.parametrize("with_inputs", [True, False])
def test_power_edit_uses_the_problem_function_given_to_set_problem(a1, with_inputs):
    """The edit takes the cross sections from the function the flux solve
    uses, also after ``set_problem`` replaced it (here: the rod fully out)."""
    from garnet.power import power_density
    model, boron, _ = a1
    model.boron = boron
    stepper = model.transient_stepper()
    stepper.initialize(0.005)
    own = stepper.power_density()
    out = model.ejected_bank_steps()
    if with_inputs:
        stepper.set_problem(lambda t, inputs: model.materials_at(inputs, bank_steps=out),
                            with_inputs=True)
    else:
        stepper.set_problem(lambda t: model.materials_at(stepper.inputs, bank_steps=out))
    flux = np.stack([np.asarray(neacrp.asnumpy(f)) for f in stepper.flux])
    mats, mmap = model.materials_at(stepper.inputs, bank_steps=out)
    expected = stepper._power_scale * power_density(flux, mats, mmap, active=model.active)
    got = stepper.power_density()
    assert not np.allclose(expected, own, rtol=1e-6, atol=0.0)    # the function matters here
    assert np.array_equal(got, expected)
    assert stepper.total_power == float(got.sum() * model.grid.cell_volume)
    # the stepper of the model, with its own function, is what it was
    again = model.transient_stepper()
    again.initialize(0.005)
    assert np.array_equal(again.power_density(), own)


def test_transient_without_rod_motion_stays_at_power(a1):
    model, boron, _ = a1
    still = build_neacrp("A1", boron=boron, **COARSE)
    still.ejection["speed"] = 0.0

    def drift(**options):
        stepper = still.transient_stepper(**options)
        stepper.initialize(0.01)
        for _ in range(20):
            stepper.advance(0.01)
        return abs(stepper.power - 1.0)

    # what remains is the tolerance of the initial eigenvalue solve
    assert drift() < 5e-7                                     # measured 1.5e-7
    assert drift(steady_kwargs=dict(tol_k=1e-11, tol_source=1e-9)) < 5e-8   # 2.2e-8


def _point_kinetics(rho_at, beta, decay, generation_time, times, initial_generation_time=None):
    """Amplitude from the point-kinetics equations with reactivity
    ``rho_at(t)``, starting from equilibrium (integrated to 1e-10)."""
    from scipy.integrate import solve_ivp
    beta, decay = np.asarray(beta), np.asarray(decay)

    def rhs(t, y):
        n, c = y[0], y[1:]
        return np.concatenate([[(rho_at(t) - beta.sum()) / generation_time * n + decay @ c],
                               beta / generation_time * n - decay * c])

    first = generation_time if initial_generation_time is None else initial_generation_time
    y0 = np.concatenate([[1.0], beta / (first * decay)])
    sol = solve_ivp(rhs, (0.0, times[-1]), y0, method="Radau", t_eval=times, rtol=1e-10,
                    atol=1e-13, max_step=5e-4)
    return sol.y[0]


def _powers(stepper, dt, times):
    """``stepper.power`` at ``times`` (multiples of ``dt``)."""
    stepper.initialize(dt)
    out = []
    for _ in range(int(round(times[-1] / dt))):
        stepper.advance(dt)
        if np.any(np.isclose(stepper.time, times, rtol=0.0, atol=1e-9)):
            out.append(stepper.power)
    assert len(out) == len(times)
    return np.array(out)


def test_uniform_production_step_follows_point_kinetics(a1, a1_kinetics):
    """An independent reference for the kinetics data as the stepper gets them
    (six families, two velocities): all nu Sigma_f times (1 + eps) from t = 0+.
    The flux keeps its shape, apart from a kinetic distortion of the order of
    (inverse period) x (generation time) = 1e-5, so the amplitude follows the
    point-kinetics equations with rho = eps / (1 + eps) = 0.3 dollars and the
    adjoint-weighted generation time. ``power`` is the fission source, which
    carries the factor 1 + eps. Measured: 8e-6 at 0.05 s, 1e-6 later (BDF2,
    2.5 ms)."""
    import dataclasses
    model, boron, _ = a1
    model.boron = boron
    tol, generation_time = a1_kinetics["tol"], a1_kinetics["generation_time"]
    assert a1_kinetics["adjoint"].k_eff == pytest.approx(a1_kinetics["forward"].k_eff, abs=1e-9)
    assert generation_time == pytest.approx(2.54e-5, rel=0.01)
    materials, mmap = model.materials_at()
    beta, decay = model.kinetics.beta, model.kinetics.decay
    rho = 0.3 * beta.sum()
    eps = rho / (1.0 - rho)
    scaled = [dataclasses.replace(m, nu_sigma_f=m.nu_sigma_f * (1.0 + eps)) for m in materials]
    times = np.array([0.05, 0.1, 0.2])
    point = _point_kinetics(lambda t: rho, beta, decay, generation_time / (1.0 + eps), times,
                            initial_generation_time=generation_time)
    stepper = model.transient_stepper(time_scheme="bdf2", steady_kwargs=tol)
    stepper.set_problem(lambda t, inputs: (scaled, mmap) if t > 0.0 else (materials, mmap),
                        with_inputs=True)
    amplitude = _powers(stepper, 0.0025, times) / (1.0 + eps)
    assert point[0] == pytest.approx(1.0 / (1.0 - 0.3), rel=0.02)      # the prompt jump
    assert amplitude == pytest.approx(point, rel=5e-5)


def test_rod_ejection_against_point_kinetics_on_the_coarse_mesh(a1, a1_kinetics):
    """Frozen feedback, first 0.2 s of case A1, against point kinetics with
    the static reactivity of each rod position, the benchmark's delayed data
    and the adjoint-weighted generation time.

    What to expect: the static worth (0.77 dollars on this mesh) belongs to
    the flux shape of the ejected state, while the delayed neutrons are still
    emitted in the initial shape. The reactivity that drives the spatial
    solution is therefore smaller, and since the power after the prompt jump
    goes like beta / (beta - rho), a few percent of reactivity are several
    times that in power. The point model with the static worth must run
    ahead; with 93 % of it, it must fall behind. Measured: point / spatial =
    1.12 from 0.1 s on; the point model reproduces the spatial power with 96 %
    (at 0.1 s) to 97 % (at 0.3 s) of the static reactivity.
    """
    model, boron, _ = a1
    model.boron = boron
    tol = dict(tol_k=1e-10, tol_source=1e-8)
    forward, generation_time = a1_kinetics["forward"], a1_kinetics["generation_time"]
    positions = np.linspace(0.0, 228.0, 13)
    rho = []
    for s in positions:
        steps = model.initial_bank_steps.copy()
        steps[0] = s
        k = model.solve(bank_steps=steps, state0=a1_kinetics["state"], **tol)[0].k_eff
        rho.append(1.0 / forward.k_eff - 1.0 / k)
    rho = np.array(rho)
    assert np.all(np.diff(rho) > 0.0) and 0.0055 < rho[-1] < 0.0063     # 588 pcm
    times = np.array([0.1, 0.15, 0.2])
    beta, decay = model.kinetics.beta, model.kinetics.decay

    def point(scale):
        return _point_kinetics(
            lambda t: scale * np.interp(min(t, 0.1) * 2280.0, positions, rho),
            beta, decay, generation_time, times)

    spatial = _powers(model.transient_stepper(time_scheme="bdf2"), 0.005, times)
    assert spatial[0] > 3.0 and np.all(np.diff(spatial) > 0.0)   # prompt jump: 1/(1 - 0.77) = 4.4
    assert np.all(point(1.0) > 1.05 * spatial) and np.all(point(1.0) < 1.16 * spatial)
    assert np.all(point(0.93) < spatial)


@pytest.mark.slow
def test_transient_converges_with_the_time_step(a1):
    """Power of case A1 at 0.2 s on the coarse mesh. Backward Euler: first
    order (measured differences 7.72e-3 and 3.80e-3 for 5, 2.5 and 1.25 ms),
    and its extrapolation agrees with the second-order scheme (4e-6). During
    the rod motion the convergence is irregular on this mesh, because the
    volume-weighted tip cell makes the reactivity a broken line in time; see
    vv/verification/th-coupling/neacrp-neutronics.md."""
    model, boron, _ = a1
    model.boron = boron
    at = np.array([0.2])
    euler = [_powers(model.transient_stepper(time_scheme="backward-euler"), dt, at)[0]
             for dt in (0.005, 0.0025, 0.00125)]
    second = [_powers(model.transient_stepper(time_scheme="bdf2"), dt, at)[0]
              for dt in (0.005, 0.0025)]
    assert (euler[0] - euler[1]) / (euler[1] - euler[2]) == pytest.approx(2.0, abs=0.1)
    assert 2.0 * euler[2] - euler[1] == pytest.approx(second[1], rel=2e-5)
    assert second[0] == pytest.approx(second[1], rel=1e-4)
    assert abs(euler[0] - second[1]) > 50.0 * abs(second[0] - second[1])


# ---------------------------------------------------------------- slow: references

#: critical boron (ppm), worth of the ejected rod (pcm) and nodal peaking on
#: the mesh r = 4, nz = 28 (vv/verification/th-coupling/neacrp-neutronics.md)
ZERO_POWER_R4 = dict(A1=(572.296, 796.29, 2.839), B1=(1263.745, 837.03, 1.916),
                     C1=(1144.989, 966.72, 2.177))


@pytest.mark.slow
@pytest.mark.parametrize("case", ["A1", "B1", "C1"])
def test_zero_power_cases_against_published_results(case):
    """Critical boron, static worth of the ejected rod and peaking factor of
    the zero-power cases, 4 cells per 10.8 cm and 28 axial cells, against the
    benchmark's 1993 reference solution and KOMODO's critical boron.

    Tolerances. The mesh study puts this mesh 9 to 11.5 ppm above r = 8 and
    12 to 21 ppm above the estimated limit of the mesh refinement, which is
    where KOMODO's value lies (A1: within 0.5 ppm; B1 and C1: within the 6 ppm
    the extrapolation leaves open); the 1993 reference is 7 to 8 ppm above
    KOMODO. Hence 8 to 20 ppm above KOMODO and 0 to 12 ppm above the
    reference. The rod worth on this mesh is 2.1 % below (A1), 0.9 % above
    (B1) and 1.3 % above (C1) that of r = 8, which is within 1 % of the
    reference: 3.5 %.
    """
    tol = dict(tol_k=1e-9, tol_source=1e-7)
    model = build_neacrp(case, 4, 28)
    boron, stepper = model.critical_boron(eigen_kwargs=tol, tol_k=2e-8)
    peaking = model.peaking(stepper.power_density())["nodal"]
    k_out = model.solve(bank_steps=model.ejected_bank_steps(), **tol)[0].k_eff
    worth = 1e5 * (k_out - stepper.k_eff) / (k_out * stepper.k_eff)
    mine = ZERO_POWER_R4[case]
    assert boron == pytest.approx(mine[0], abs=0.02)
    assert worth == pytest.approx(mine[1], abs=0.1)
    assert peaking == pytest.approx(mine[2], abs=2e-3)
    ref = neacrp.REFERENCES
    assert 0.0 < boron - ref["critical_boron_ppm"][case] < 12.0
    assert 8.0 < boron - model.spec["komodo_boron"] < 20.0
    assert worth == pytest.approx(ref["rod_worth_pcm"][case], rel=0.035)
    if case in ref["peaking_factor"]:
        assert peaking == pytest.approx(ref["peaking_factor"][case], rel=0.01)


@pytest.mark.slow
def test_mesh_convergence_of_k():
    """k of case A1 at 560.53 ppm. Radially (nz = 28) 1.0102143, 1.0034233 and
    1.0011436 for 1, 2 and 4 cells per 10.8 cm: the differences shrink by
    2.98, between first and second order, because the cells are not yet small
    against the thermal diffusion length (2.2 to 2.5 cm). Axially (r = 2) the
    nearly conforming meshes nz = 57 and 114 differ by 0.4 pcm, and nz = 28
    is 4.0 pcm above nz = 57."""
    tol = dict(tol_k=1e-9, tol_source=1e-7)
    k = [build_neacrp("A1", r, 28).solve(**tol)[0].k_eff for r in (1, 2, 4)]
    assert k[0] > k[1] > k[2] > 1.0
    assert (k[0] - k[1]) / (k[1] - k[2]) == pytest.approx(2.98, abs=0.03)
    assert k[2] == pytest.approx(1.0011436, abs=2e-7)
    fine = [build_neacrp("A1", 2, nz).solve(**tol)[0].k_eff for nz in (57, 114)]
    assert abs(fine[0] - fine[1]) < 1e-5
    assert k[1] - fine[0] == pytest.approx(4.0e-5, abs=0.5e-5)
