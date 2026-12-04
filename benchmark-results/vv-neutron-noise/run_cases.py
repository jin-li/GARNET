"""Frequency-domain neutron noise against point kinetics, FEMFFUSION and the
global-to-local transition.

    OMP_NUM_THREADS=1 PYTHONPATH=../.. python run_cases.py      # ~2-5 min on CPU

Covers tests/validation/test_noise_point_kinetics.py and
test_noise_femffusion.py, extended to a dense frequency sweep and a mesh ladder.
Writes data/transfer.json, data/femffusion.json, data/localization.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "vv-common"))
sys.path.insert(0, str(HERE.parents[1]))
import vvtools as vv  # noqa: E402

from garnet import (Grid, Kinetics, Material, NoiseSolver, NoiseSource,  # noqa: E402
                    zero_power_transfer_function)
from garnet.backend import asnumpy  # noqa: E402
from garnet.benchmarks import build_femffusion_1d_noise  # noqa: E402
from garnet.tri import TriGrid  # noqa: E402

R = vv.Report(__file__)
FAM = {
    "1-family": ([0.0065], [0.0784]),
    "6-family U-235": ([0.00021, 0.00142, 0.00127, 0.00257, 0.00075, 0.00027],
                       [0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01]),
}
FREQS = np.logspace(-3, 4, 29)
EPS = 1e-3


def mat(sa=0.020):
    return Material(name="crit", diffusion=[1.2], sigma_a=[sa], nu_sigma_f=[0.020])


def cart_grid():
    return Grid(shape=(3, 3, 1), size=(15.0, 15.0, 15.0))


def tri_grid():
    return TriGrid(shape=(4, 4, 2), side=10.0)


# ------------------------------------------- point-kinetics transfer function
sweeps = []
configs = [(g, a, fam) for fam in FAM for g, a in (("Cartesian", "diffusion"), ("Cartesian", "sp3"),
                                                    ("Cartesian", "sp5"))]
configs += [("triangular", a, "1-family") for a in ("diffusion", "sp3")]
for geom, ang, fam in configs:
    beta, decay = FAM[fam]
    kin = Kinetics(velocities=[2.2e5], beta=beta, decay=decay)
    gmk = cart_grid if geom == "Cartesian" else tri_grid
    with vv.Timer() as t_setup:
        ns = NoiseSolver(gmk(), mat(), kinetics=kin, bc="reflective", angular=ang)
        k_pert = NoiseSolver(gmk(), mat(0.020 + EPS), kinetics=kin, bc="reflective",
                             angular=ang).k_eff
    lam = ns.generation_time()
    d_rho = ns.k_eff * (1.0 / ns.k_eff - 1.0 / k_pert)
    pts = []
    with vv.Timer() as t_solve:
        for fhz in FREQS:
            w = 2 * np.pi * fhz
            res = ns.solve(NoiseSource(d_sigma_a=[EPS]), w, tol=1e-11)
            rel = asnumpy(res.relative()[0])
            amp = complex(np.mean(rel))
            pred = complex(zero_power_transfer_function(w, kin, lam) * d_rho)
            pts.append(dict(f=float(fhz), amp_re=amp.real, amp_im=amp.imag, pred_re=pred.real,
                            pred_im=pred.imag, rel_err=abs(amp / pred - 1.0),
                            flatness=float(np.max(np.abs(rel - amp)) / abs(amp)),
                            converged=bool(res.converged), sweeps=res.sweeps))
    worst = max(p["rel_err"] for p in pts)
    print(f"  {geom:10s} {ang:9s} {fam:15s} k={ns.k_eff:.12f} Lambda={lam:.4e} "
          f"max|ratio-1|={worst:.2e} {t_solve.s:.1f}s", flush=True)
    sweeps.append(dict(geometry=geom, angular=ang, families=fam, k_eff=ns.k_eff, Lambda=lam,
                       d_rho=d_rho, setup_s=t_setup.s, solve_s=t_solve.s, points=pts))

# prompt asymptote slope (test_high_frequency_prompt_asymptote)
kin = Kinetics(velocities=[2.2e5], beta=[0.0065], decay=[0.0784])
ns = NoiseSolver(cart_grid(), mat(), kinetics=kin, bc="reflective")
amps = [abs(complex(np.mean(asnumpy(ns.solve(NoiseSource(d_sigma_a=[1e-6]), 2 * np.pi * f,
                                              tol=1e-11).relative()[0])))) for f in (1e3, 1e4)]
slope = float(np.log(amps[1] / amps[0]) / np.log(10.0))
# Cartesian vs triangular on the same flat problem (test_noise_tri_matches_cartesian_slab)
src = NoiseSource(d_sigma_a=[1e-4])
a_c = complex(np.mean(asnumpy(ns.solve(src, 2 * np.pi, tol=1e-11).relative()[0])))
a_t = complex(np.mean(asnumpy(NoiseSolver(tri_grid(), mat(), kinetics=kin, bc="reflective")
                              .solve(src, 2 * np.pi, tol=1e-11).relative()[0])))
print(f"  prompt slope {slope:.6f}; tri/cart-1 = {abs(a_t / a_c - 1):.2e}")
R.save_json("transfer.json", dict(provenance=vv.provenance(), sweeps=sweeps, prompt_slope=slope,
                                  prompt_f=[1e3, 1e4], tri_vs_cart=abs(a_t / a_c - 1.0)))

# ---------------------------------------------------------------- FEMFFUSION
ff = []
XREF = (np.arange(60) + 0.5) * 5.0
for ang in ("diffusion", "sp3"):
    rows = []
    for cells in (60, 120, 240, 480):
        b = build_femffusion_1d_noise(cells=cells, angular=ang)
        with vv.Timer() as t:
            ns = NoiseSolver(b.grid, b.materials, b.material_map, kinetics=b.kinetics, bc=b.bc,
                             angular=b.angular, marshak_vacuum=b.marshak_vacuum)
            res = ns.solve(NoiseSource(d_sigma_a=b.d_sigma_a), 2 * np.pi * b.frequency_hz, tol=1e-10)
        xc = (np.arange(cells) + 0.5) * (300.0 / cells)
        phi1 = np.interp(XREF, xc, asnumpy(ns.flux0[0]).ravel())
        scale = np.dot(b.static_flux_ref, phi1) / np.dot(phi1, phi1)
        df = res.d_flux_numpy()
        groups = []
        for g in range(2):
            raw = scale * df[g].ravel()
            d = np.interp(XREF, xc, raw.real) + 1j * np.interp(XREF, xc, raw.imag)
            ref = b.d_flux_ref[g]
            ip = int(np.argmax(np.abs(ref)))
            groups.append(dict(rel_l2=float(np.linalg.norm(d - ref) / np.linalg.norm(ref)),
                               peak_amp_ratio=float(abs(d[ip]) / abs(ref[ip])),
                               peak_phase_deg=float(np.degrees(np.angle(d[ip] / ref[ip]))),
                               garnet_re=d.real.tolist(), garnet_im=d.imag.tolist()))
        rows.append(dict(cells=cells, k=ns.k_eff, dk_pcm=(ns.k_eff - b.k_eff_ref) * 1e5,
                         converged=bool(res.converged), sweeps=res.sweeps, seconds=t.s, groups=groups))
        print(f"  FEMFFUSION {ang:9s} cells={cells:4d} dk={rows[-1]['dk_pcm']:+.2f} pcm "
              f"L2={groups[0]['rel_l2']:.2e}/{groups[1]['rel_l2']:.2e} {t.s:.1f}s", flush=True)
    b = build_femffusion_1d_noise(cells=60, angular=ang)
    ff.append(dict(angular=ang, k_ref=b.k_eff_ref, x=XREF.tolist(),
                   ref=[dict(re=r.real.tolist(), im=r.imag.tolist()) for r in b.d_flux_ref],
                   rows=rows))
R.save_json("femffusion.json", dict(provenance=vv.provenance(), cases=ff))

# ----------------------------------------------- global-to-local (TWIGL core)
from garnet.benchmarks import build_twigl  # noqa: E402
p = build_twigl("none", cells_per_8cm=2)
mats, mmap = p.problem_at(0.0)
ns = NoiseSolver(p.grid, mats, mmap, kinetics=p.kinetics, bc=p.bc)
nx, ny, _ = p.grid.shape
damp = np.zeros(p.grid.shape, dtype=complex)
damp[nx // 2, ny // 2, 0] = 5e-4
src = NoiseSource(d_sigma_a=[np.zeros(p.grid.shape), damp])
phi0 = asnumpy(ns.flux0[1]).ravel()
loc = []
maps = {}
for fhz in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
    with vv.Timer() as t:
        res = ns.solve(src, 2 * np.pi * fhz, tol=1e-8)
    d = np.abs(res.d_flux_numpy()[1])
    cos = float(np.dot(d.ravel(), phi0) / (np.linalg.norm(d) * np.linalg.norm(phi0)))
    loc.append(dict(f=fhz, cos=cos, converged=bool(res.converged), sweeps=res.sweeps, seconds=t.s))
    if fhz in (0.01, 1000.0):
        maps[str(fhz)] = (d[:, :, 0] / d.max()).tolist()
    print(f"  TWIGL noise f={fhz:g} cos={cos:.4f} sweeps={res.sweeps} {t.s:.1f}s", flush=True)
R.save_json("localization.json", dict(provenance=vv.provenance(), points=loc, maps=maps,
                                      phi0=(phi0.reshape(nx, ny) / phi0.max()).tolist(),
                                      source_cell=[nx // 2, ny // 2]))
print("done")
