"""MeshModel kinetics: adjoint and transient through the model (P4).

The forward steady solve uses UnstructuredDiffusionSolver (lagged
non-orthogonal correction, CG); the adjoint and the transient use
MeshDiffusionEigenSolver / TransientSolver with MeshGroupOperator (the exact
operator and its transpose). Both discretize the same equations, so the
adjoint eigenvalue and the transient's k0 must equal the forward steady k.
The transient must equal the hand-built low-level transient bit for bit.
Broken variants: the transpose replaced by its symmetric part (the adjoint
misses k) and the drum mix dropped from the transient problem.
"""

import numpy as np
import pytest

from garnet import PWR_TWO_GROUP, HexLattice, Kinetics, Material
from garnet.mesh import MeshDiffusionEigenSolver, MeshGrid, MeshGroupOperator
from garnet.transient import TransientSolver

REFL = Material(name="refl", diffusion=[1.3, 0.3], sigma_a=[0.001, 0.02],
                nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.03], [0.0, 0.0]])
ABS = Material(name="b4c", diffusion=[1.0, 0.3], sigma_a=[0.05, 0.5],
               nu_sigma_f=[0.0, 0.0], sigma_s=[[0.0, 0.01], [0.0, 0.0]])
KIN = Kinetics(velocities=[2.0e7, 2.2e5], beta=[0.0065], decay=[0.08])
TIGHT = dict(tol_k=1e-11, tol_source=1e-10)
FUEL = PWR_TWO_GROUP


@pytest.fixture(scope="module")
def mesh_problem():
    lat = HexLattice(pitch=10.0, refine=4).set_disk(1, FUEL).set_ring(2, REFL)
    for rc in [(2, 0), (0, 2), (-2, 2), (-2, 0), (0, -2), (2, -2)]:
        lat.set_drum(rc, REFL, ABS, 3.5, 4.5, 90.0, 30.0)
    return lat.build_mesh(levels=1)


def test_mesh_adjoint_has_the_forward_eigenvalue(mesh_problem, monkeypatch):
    mm = mesh_problem.to_model()
    k = mm.steady(device="cpu", **TIGHT).k_eff
    adj = mm.steady(device="cpu", adjoint=True, **TIGHT)
    assert adj.adjoint and adj.k_eff == pytest.approx(k, abs=1e-9)
    # Broken on purpose: the symmetric part of the operator as its transpose.
    monkeypatch.setattr(MeshGroupOperator, "apply_transpose",
                        lambda self, phi, out=None: self.symmetric_part.apply(phi, out=out))
    assert abs(mm.steady(device="cpu", adjoint=True, **TIGHT).k_eff - k) > 1e-4   # 397 pcm


def _absorber_down(t):
    return {"b4c": ABS.replace(sigma_a=[0.05, 0.45])} if t > 0 else {}


def test_mesh_transient_is_the_hand_built_solver(mesh_problem):
    q = mesh_problem
    mm = q.to_model().set_kinetics(KIN)
    result = mm.transient(0.03, 0.01, materials_at=_absorber_down, device="cpu",
                          tol_step=1e-10, steady_kwargs=TIGHT)
    mats = list(q.materials)
    names = [m.name for m in mats]
    hot = list(mats)
    hot[names.index("b4c")] = ABS.replace(sigma_a=[0.05, 0.45])

    def problem(t):
        return (hot if t > 0 else mats), q.cell_material, q.mix_material, q.mix_weight

    raw = TransientSolver(MeshGrid(q.mesh, q.alpha_boundary), problem, KIN,
                          group_operator=MeshGroupOperator, eig_solver=MeshDiffusionEigenSolver,
                          device="cpu", linear_solver="gmres").solve(
        0.03, 0.01, tol_step=1e-10, steady_kwargs=TIGHT)
    np.testing.assert_array_equal(result.power, raw.power)
    assert result.power[-1] > 1.0                        # less drum absorption
    k = mm.steady(device="cpu", **TIGHT).k_eff
    assert result.k0 == pytest.approx(k, abs=1e-9)       # same equations as steady()
    assert result.steady.model is mm and result.steady.flux.shape == (2, q.mesh.n_cells)

    # Broken on purpose: the drum mix dropped from the transient problem.
    def nomix(t):
        return (hot if t > 0 else mats), q.cell_material

    bare = TransientSolver(MeshGrid(q.mesh, q.alpha_boundary), nomix, KIN,
                           group_operator=MeshGroupOperator, eig_solver=MeshDiffusionEigenSolver,
                           device="cpu", linear_solver="gmres").solve(
        0.01, 0.01, tol_step=1e-10, steady_kwargs=TIGHT)
    assert abs(1.0 / bare.k0 - 1.0 / result.k0) * 1e5 > 100        # ~2800 pcm


def test_mesh_transient_refusals(mesh_problem):
    mm = mesh_problem.to_model()
    with pytest.raises(ValueError, match="set_kinetics"):
        mm.transient(0.02, 0.01, device="cpu")
    mm.set_kinetics(KIN)
    with pytest.raises(NotImplementedError, match="initial_steady"):
        mm.transient(0.02, 0.01, device="cpu", initial_steady=mm.steady(device="cpu"))
    with pytest.raises(ValueError, match="not both"):
        mm.transient(0.02, 0.01, device="cpu", materials_at=_absorber_down,
                     at=lambda t: None)
    with pytest.raises(TypeError, match="tol_stpe"):
        mm.transient(0.02, 0.01, device="cpu", tol_stpe=1e-6)
    with pytest.raises(ValueError, match="velocities"):
        mesh_problem.to_model().set_kinetics(Kinetics(velocities=[2.2e5], beta=[0.0065],
                                                      decay=[0.08]))
