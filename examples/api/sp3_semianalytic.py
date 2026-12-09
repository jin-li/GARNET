"""SP3 with anisotropic scattering against a semi-analytic solution.

Babcsany and Kis give the SP3 eigenvalue of a bare homogeneous slab with P3
scattering in closed form (garnet.benchmarks.sp3_semianalytic). The same
slab built with the model API and solved with ``steady("sp3")`` converges to
it at second order.

V&V record: vv/verification/analytic/sp3-semianalytic (critical slab, 50
cells: k = 1.00011973, +12.0 pcm; the 1 m slab, 50 cells: +4.9 pcm).

    python examples/api/sp3_semianalytic.py [cells]
"""

import sys

import numpy as np

import garnet
from garnet import Material
from garnet.benchmarks import sp3_semianalytic as sa

XS = sa.TABLE1                     # sigma_t, P0..P3 scattering, nu sigma_f


def run(cells=50, size=sa.PUBLISHED["slab"]["critical_size"]):
    medium = Material(name="medium", diffusion=[1.0], total=[XS["sigma_t"]],
                      sigma_a=[XS["sigma_t"] - XS["sigma_s"][0]],
                      nu_sigma_f=[XS["nu_sigma_f"]],
                      sigma_s_moments=np.array(XS["sigma_s"]).reshape(-1, 1, 1))
    model = garnet.Model(size=(size,), cells=(cells,)).fill(medium).set_boundary("vacuum")
    result = model.steady("sp3", tol_k=1e-11, tol_source=1e-10,
                          solver_kwargs={"anisotropic_scattering": True})
    k_ref = sa.eigenvalue(sa.medium(XS), "slab", size)
    return dict(cells=cells, size=size, k=result.k_eff, k_ref=k_ref,
                error_pcm=(result.k_eff - k_ref) * 1e5)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    for size in (sa.PUBLISHED["slab"]["critical_size"], 100.0):
        out = run(n, size)
        print(f"slab {size:.3f} cm, {n} cells: k = {out['k']:.8f}, semi-analytic "
              f"{out['k_ref']:.8f} ({out['error_pcm']:+.2f} pcm)")
