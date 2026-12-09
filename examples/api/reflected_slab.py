"""Reflected slab: the model API against an exact eigenvalue.

A one-group slab core with a reflector on one side (Lamarsh Ch. 7) has an
analytic eigenvalue. The benchmark builder returns the problem; ``to_model()``
makes it a :class:`garnet.Model`, and ``steady()`` solves it.

V&V record: vv/verification/analytic/reflected-slab (k at 90 cells: +0.44 pcm
from the exact value; the error falls at second order with the mesh).

    python examples/api/reflected_slab.py [cells]
"""

import sys

from garnet.benchmarks.reflected_slab import bare_k, build_reflected_slab, reflected_k


def run(cells=90):
    problem = build_reflected_slab(cells=cells)
    result = problem.to_model().steady(tol_k=1e-11, tol_source=1e-10)
    return dict(cells=cells, k=result.k_eff, k_exact=reflected_k(), k_bare=bare_k(),
                error_pcm=(result.k_eff - reflected_k()) * 1e5)


if __name__ == "__main__":
    out = run(int(sys.argv[1]) if len(sys.argv) > 1 else 90)
    print(f"{out['cells']} cells: k = {out['k']:.8f}, exact {out['k_exact']:.8f} "
          f"({out['error_pcm']:+.2f} pcm); the reflector saves "
          f"{(out['k_exact'] - out['k_bare']) * 1e5:.0f} pcm against the bare core")
