"""Review fixes of 2026-12-15, Wave 3 group E (leftovers): mesh transient
options, the FEMFFUSION XML reader, and the IAEA-3D top-reflector rod.

Each test fails without its fix (the break and the failure are in each
docstring; breaks run on 2026-12-16 in one scratch process by swapping the
fixed function or table for the old one in memory):

* MeshModel.transient with ``bcf``, ``face_df`` or ``boundary_df`` in
  ``solver_kwargs`` stopped with "TransientSolver.__init__() got an
  unexpected keyword argument"; it now refuses with NotImplementedError
  before any eigen solve, naming the route that works (``bcf`` through
  ``at(t)``'s 5th element, which is checked to reproduce the steady k);
* read_material_xml keeps ``SigF`` as ``kappa_fission`` and
  read_kinetics_xml reads ``Beta``/``Lambda``/``ChiD``/``Velocities`` (both
  were dropped);
* build_iaea puts the top-reflector rod of row 4 above the rod at (4, 12)
  (FEMFFUSION's map, kept as ``layout="femffusion"``, has it at (4, 11)).

CPU only, small problems (a 128-triangle mesh, hand-made 2-group XML files,
IAEA-3D at one cell per node).
"""

import numpy as np
import pytest

from garnet import PWR_TWO_GROUP, DiffusionEigenSolver, Kinetics, Material, MeshModel
from garnet.benchmarks.iaea import build_iaea
from garnet.femffusion import (ENERGY_PER_FISSION_J, read_kinetics_xml, read_material_xml,
                               write_material_xml)
from garnet.mesh import MeshDiffusionEigenSolver, assemble_mesh

TOL = dict(tol_k=1e-10, tol_source=1e-9)
REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
KIN = Kinetics(velocities=[2.0e7, 2.2e5], beta=[0.0065], decay=[0.08])


# ------------------------------------------- MeshModel.transient options
def _mesh_core(n=8, length=20.0):
    """A 20 cm square of 2 n^2 triangles: fuel in [5, 15]^2, reflector
    around, vacuum edge."""
    xs = np.linspace(0.0, length, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    idx = lambda i, j: i * (n + 1) + j
    cells = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            cells += [(a, b, c), (a, c, d)]
    mesh = assemble_mesh(np.c_[X.ravel(), Y.ravel()], cells, [0] * len(cells))
    return (MeshModel(mesh).fill(REFL).add_box(PWR_TWO_GROUP, x=(5, 15), y=(5, 15))
            .set_boundary("vacuum").set_kinetics(KIN))


def _option(name, mesh, value):
    shape = {"bcf": (2, len(mesh.area)), "face_df": (2, len(mesh.faces), 2),
             "boundary_df": (2, len(mesh.bfaces))}[name]
    return np.full(shape, value)


@pytest.mark.parametrize("name", ["bcf", "face_df", "boundary_df"])
def test_mesh_transient_refuses_steady_only_options(name, monkeypatch):
    """The steady solve takes the option; the transient refuses it before any
    eigen solve, with a NotImplementedError naming it. Before the fix:
    TypeError "TransientSolver.__init__() got an unexpected keyword argument
    'bcf'" (likewise face_df, boundary_df). Break checked on 2026-12-16
    (transient._refuse_steady_only_options made a no-op, i.e. the keywords
    accepted and ignored): the transient ran to t = 0.02 without the factors
    and pytest.raises failed for all three options."""
    mm = _mesh_core()
    value = _option(name, mm.mesh, 0.9)
    assert mm.steady(device="cpu", solver_kwargs={name: value}, **TOL).converged
    solves = []
    original = MeshDiffusionEigenSolver.solve
    monkeypatch.setattr(MeshDiffusionEigenSolver, "solve",
                        lambda self, *a, **k: solves.append(1) or original(self, *a, **k))
    with pytest.raises(NotImplementedError, match=name):
        mm.transient(0.02, 0.01, device="cpu", solver_kwargs={name: value})
    assert not solves


def test_mesh_transient_takes_unit_factors_and_bcf_through_at():
    """Unit discontinuity factors change nothing and pass; ``bcf`` returned
    by ``at(t)`` (the route the refusal names) gives the steady k with the
    same bcf as k0 and a null transient that stays at P = 1. Break checked on
    2026-12-16 (the refusal raising for any face_df, unit or not): the unit
    case raised NotImplementedError. The bcf route is not changed by the fix;
    it is checked because the refusal message sends users to it."""
    mm = _mesh_core()
    ones = _option("boundary_df", mm.mesh, 1.0)
    run = mm.transient(0.02, 0.01, device="cpu", solver_kwargs={"boundary_df": ones},
                       steady_kwargs=TOL)
    assert run.power[-1] == pytest.approx(1.0, abs=1e-6)
    bcf = _option("bcf", mm.mesh, 0.6)
    steady = mm.steady(device="cpu", solver_kwargs={"bcf": bcf}, **TOL)
    plain = mm.steady(device="cpu", **TOL)
    assert abs(steady.k_eff - plain.k_eff) > 1e-3             # bcf really matters here
    state = (mm.materials, mm.material_map, None, None, bcf)
    run = mm.transient(0.02, 0.01, device="cpu", at=lambda t: state, steady_kwargs=TOL)
    assert run.k0 == pytest.approx(steady.k_eff, abs=1e-8)
    assert run.power[-1] == pytest.approx(1.0, abs=1e-6)


# ------------------------------------------------- FEMFFUSION XML reader
FUEL_A = Material(name="fuel-a", diffusion=[1.4, 0.4], sigma_a=[0.010, 0.080],
                  nu_sigma_f=[0.007, 0.135], sigma_s=[[0.0, 0.02], [0.001, 0.0]],
                  chi=[0.98, 0.02], kappa_fission=[0.003 * ENERGY_PER_FISSION_J,
                                                    0.055 * ENERGY_PER_FISSION_J])
FUEL_B = Material(name="fuel-b", diffusion=[1.4, 0.4], sigma_a=[0.011, 0.090],
                  nu_sigma_f=[0.006, 0.120], sigma_s=[[0.0, 0.02], [0.0, 0.0]],
                  chi=[1.0, 0.0])                         # no kappa: SigF = nuSigF
MATS = [REFL, FUEL_A, FUEL_B]


def test_xml_reader_keeps_sigf_as_kappa(tmp_path):
    """SigF reads back as kappa_fission (energy_per_fission * SigF; None on an
    all-zero SigF); dropping it sent the power edit back to nu-weighting.
    Break checked on 2026-12-16 (read_material_xml without the SigF lines,
    kappa_fission=None as before): FUEL_A's kappa read back None."""
    path = tmp_path / "mats.xml"
    write_material_xml(MATS, path)
    back = read_material_xml(path)
    assert back[0].kappa_fission is None
    np.testing.assert_allclose(back[1].kappa_fission, FUEL_A.kappa_fission, rtol=1e-15)
    # without kappa the writer's SigF is nuSigF: the power shape is kept
    np.testing.assert_allclose(back[2].kappa_fission, ENERGY_PER_FISSION_J * FUEL_B.nu_sigma_f,
                               rtol=1e-15)
    custom = read_material_xml(path, energy_per_fission=1.0)
    np.testing.assert_allclose(custom[1].kappa_fission, [0.003, 0.055], rtol=1e-15)


def test_xml_kinetics_round_trip(tmp_path):
    """read_kinetics_xml inverts write_material_xml's kinetics: global beta,
    decay and velocities come back as one row, chi_delayed None (the ChiD
    rows are each fissile mix's own Chi); a common delayed spectrum other than
    Chi comes back as chi_delayed; per-mix velocities as a (M, G) table; a
    file without kinetics gives None. Break checked on 2026-12-16
    (read_kinetics_xml returning None, as when the blocks were dropped): the
    first assertion failed."""
    path = tmp_path / "kin.xml"
    kin = Kinetics(velocities=[2.0e7, 2.2e5], beta=[0.0002, 0.0013, 0.0012],
                   decay=[0.0127, 0.0317, 0.115])
    write_material_xml(MATS, path, kinetics=kin)
    back = read_kinetics_xml(path)
    assert back is not None and not back.per_material
    np.testing.assert_array_equal(back.velocities, kin.velocities)
    np.testing.assert_array_equal(back.beta, kin.beta)
    np.testing.assert_array_equal(back.decay, kin.decay)
    assert back.chi_delayed is None

    delayed = Kinetics(velocities=[[2.0e7, 2.2e5], [1.8e7, 2.4e5], [1.9e7, 2.3e5]],
                       beta=kin.beta, decay=kin.decay, chi_delayed=[0.9, 0.1])
    write_material_xml(MATS, path, kinetics=delayed)
    back = read_kinetics_xml(path)
    np.testing.assert_array_equal(back.velocities, delayed.velocities)
    np.testing.assert_array_equal(back.beta, kin.beta)
    np.testing.assert_allclose(back.chi_delayed, np.tile([0.9, 0.1], (3, 1)), rtol=1e-15)

    write_material_xml(MATS, path)
    assert read_kinetics_xml(path) is None


def test_xml_kinetics_refuses_what_garnet_cannot_hold(tmp_path):
    """GARNET's decay constants and delayed spectrum are global: two fissile
    mixes with different Lambda, or different ChiD that are not their own
    Chi, raise; different Beta become a per-material table with a zero row
    for the reflector. Break checked on 2026-12-16 (the Lambda comparison
    removed): the first mix's Lambda was taken silently, no ValueError."""
    path = tmp_path / "kin.xml"
    kin = Kinetics(velocities=[2.0e7, 2.2e5], beta=[0.0065], decay=[0.08])
    write_material_xml(MATS, path, kinetics=kin)
    text = path.read_text()
    lam = "<Lambda> 0.080000000000000002; </Lambda>"
    assert text.count(lam) == 3
    parts = text.split(lam)
    path.write_text(parts[0] + lam + parts[1] + lam + parts[2] + "<Lambda> 0.09; </Lambda>"
                    + parts[3])
    with pytest.raises(ValueError, match="Lambda"):
        read_kinetics_xml(path)

    beta = "<Beta> 0.0064999999999999997; </Beta>"
    assert text.count(beta) == 2
    head, mid, tail = text.split(beta)
    path.write_text(head + beta + mid + "<Beta> 0.007; </Beta>" + tail)
    back = read_kinetics_xml(path)
    np.testing.assert_array_equal(back.beta, [[0.0], [0.0065], [0.007]])

    chid_a = "<ChiD>\n      0.97999999999999998 0.02;\n    </ChiD>"
    assert text.count(chid_a) == 2                       # refl (chi_ref) and fuel-a
    head, refl, rest = text.split(chid_a)
    path.write_text(head + chid_a + refl + "<ChiD>\n      0.5 0.5;\n    </ChiD>" + rest)
    with pytest.raises(ValueError, match="ChiD"):
        read_kinetics_xml(path)


# ----------------------------------------------------- IAEA-3D rod layout
def _octant_symmetric(plane):
    return (np.array_equal(plane, plane.T) and np.array_equal(plane, plane[::-1])
            and np.array_equal(plane, plane[:, ::-1]))


def test_iaea_top_reflector_rods_sit_above_the_rods():
    """Every one of the 19 planes is symmetric under the square's eight
    symmetries, and the rodded-reflector nodes of the top plane are exactly
    the 13 rod positions of the rodded core plane below. FEMFFUSION's layout
    differs in the two top-plane nodes (4, 11)/(4, 12) only. Break checked on
    2026-12-16 (iaea._PLANES["top_rodded"] row 4 put back to
    ".111211121121111."): the top plane is not symmetric and the rodded
    reflector misses (4, 12)."""
    spec = build_iaea(1).material_map
    ff = build_iaea(1, layout="femffusion").material_map
    assert all(_octant_symmetric(spec[:, :, z]) for z in range(19))
    top, below = spec[:, :, 18], spec[:, :, 17]
    assert {tuple(x) for x in np.argwhere(top == 2)} == {tuple(x) for x in np.argwhere(below == 5)}
    assert len(np.argwhere(below == 5)) == 13
    diff = {tuple(x) for x in np.argwhere(spec != ff)}
    assert diff == {(4, 11, 18), (4, 12, 18)}
    assert ff[4, 11, 18] == 2 and ff[4, 12, 18] == 1
    assert not _octant_symmetric(ff[:, :, 18])
    with pytest.raises(ValueError, match="layout"):
        build_iaea(1, layout="published")
