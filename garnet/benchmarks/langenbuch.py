"""3D Langenbuch (LMW) operational transient benchmark.

Small 3D LWR (Langenbuch, Maurer & Werner, Nucl. Sci. Eng. 63 (1977) 437; not
part of the ANL-7416 Suppl. 2 collection, whose ID.14 is the LRA BWR; problem
data checked against K.S. Smith, MIT NuclE/MS thesis 1979, Appendix A4.5):
220 x 220 x 200 cm, 11 x 11 x 10 cells of 20 cm, two groups, six delayed
precursor families, zero-flux boundaries. Two control-rod banks move during
the transient:

  - bank 1 (4 rods), initially half inserted (tips at z = 100 cm), withdraws
    at 3 cm/s from t = 0 until fully out at t = 26.7 s;
  - bank 2 (5 rods), initially withdrawn, inserts at 3 cm/s from t = 7.5 s
    to t = 47.5 s (tips from 180 down to 60 cm).

Power first rises with the bank-1 withdrawal, then falls as bank 2 drives the
core subcritical — the classic delayed-critical operational transient.

Rods hang from z = 180 cm (the top 20 cm layer is reflector, with permanently
rodded guide positions). A rodded cell takes the "absorber" composition of
its base material; the cell containing a rod tip gets a volume-weighted mix
(fraction of the cell height covered). Data transcribed from the FEMFFUSION
repository (examples/3D_Langenbuch, https://github.com/Zonni/FEMFFUSION).
The four excised corner cells of the octagonal plant map are filled with
reflector by default (the reference excludes them; the difference sits deep in
the reflector next to a zero-flux boundary). ``excise_corners=True`` removes
them instead, giving FEMFFUSION's and Smith's geometry exactly: pass the
problem's ``active`` and ``mask_bc`` (zero flux on the staircase faces) to the
solver. The two choices differ by 0.2-0.3 pcm in the static k.

Top-reflector rod positions (z = 180-200 cm, the 9 rod columns). This module
fills them with "reflector rodded" (reflector + the rod's absorption
increment, non-fissile), as FEMFFUSION's examples/3D_Langenbuch input does
(material 5 "Absorber 2" in plane 10; read 2026-12-07, request 0061).
Smith's Fig. A4-13 labels them composition 2, i.e. "fuel 1 rodded"
(fissile), and his table lists only four compositions;
``top_reflector_rods="fuel"`` selects that. Static k, FV (2026-12-07):
refine 4 / 8 = 0.999396 / 0.999362 (reflector) and 0.999543 / 0.999513
(fuel), +15 pcm; on 10 cm cells the "fuel" choice lowers P(t) by 0.58 %
(20 s) / 0.75 % (30 s). The original NSE paper was not checked.

Static reference: FEMFFUSION's FE3 three-level limit 0.999484 (+-0.3 pcm;
examples/3D_Langenbuch, corners excised, zero-flux boundaries, bars at their
initial heights) poses the same problem as ``excise_corners=True`` with the
default composition. GARNET's ladder on it is not asymptotic: 0.9993945 /
0.9993593 / 0.9994402 at refine 4 / 8 / 16 (GH200, -9.0 / -12.4 / -4.4 pcm),
see vv/verification/code-to-code/garnet-vs-femffusion (observed order 0.9, re-entrant
staircase corners). A 10-pcm-level difference at refine <= 16 is GARNET's
own mesh error, not a model difference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..grid import Grid
from ..materials import Kinetics, Material

LANGENBUCH_KINETICS = Kinetics(
    velocities=[1.25e7, 2.5e5],
    beta=[0.000247, 0.0013845, 0.001222, 0.0026455, 0.000832, 0.000169],
    decay=[0.0127, 0.0317, 0.115, 0.311, 1.4, 3.87],
)

# Literature reference: relative power peaks ~1.6x near t = 21 s
# (bank-1 withdrawal), then falls as bank 2 inserts. A rounded value only:
# the tabulated trace below has 1.669 at t = 20 s, and GARNET's mesh limit is
# P_max = 1.7257 +- 0.0069 at t = 20.8 s (Richardson from 10/5/2.5 cm cells,
# vv/verification/code-to-code/twigl-langenbuch). Used only as a loose time window.
PEAK_REFERENCE = (21.0, 1.6)

# Published LMW total-power traces, relative to t = 0 (mean power density
# 150 W/cc), first-hand from K.S. Smith, "An analytic nodal method for solving
# the two-group, multidimensional, static and transient neutron diffusion
# equations", MIT NuclE/MS thesis, March 1979 (dspace.mit.edu handle
# 1721.1/15979; local copy dev-refs/Smith_1979_MIT_thesis_NuclE.pdf, not
# committed), section 6.3.1. Same rod programme as here (bank 1 out at 3 cm/s
# for 0 <= t <= 26.666 s, bank 2 in at 3 cm/s for 7.5 <= t <= 47.5 s).
#
# POWER_REFERENCE_SMITH: Table 6-13 "Ref.", a Richardson extrapolation of
# CUBBOX (Langenbuch et al.) solutions, which Smith judges "probably not
# accurate to better than one percent" -- the best reference in the thesis.
POWER_REFERENCE_SMITH = {0.0: 1.000, 5.0: 169.4 / 150, 10.0: 202.0 / 150, 20.0: 260.5 / 150,
                         30.0: 209.9 / 150, 40.0: 123.9 / 150, 50.0: 76.5 / 150,
                         60.0: 58.6 / 150}
# POWER_REFERENCE_QUANDRY_CUSP: Table 6-13 QUANDRY, with Smith's control-rod
# cusping adjustment (flux-weighted constants for partially rodded nodes),
# 10 cm axial mesh, dt = 250 ms; within 1.2 % of the reference above.
POWER_REFERENCE_QUANDRY_CUSP = {0.0: 1.000, 5.0: 169.1 / 150, 10.0: 202.0 / 150,
                                20.0: 262.2 / 150, 30.0: 210.8 / 150, 40.0: 123.0 / 150,
                                50.0: 75.7 / 150, 60.0: 57.9 / 150}
# POWER_REFERENCE_QUANDRY: Table 6-10, dt = 500 ms column -- QUANDRY WITHOUT
# the cusping adjustment (volume-weighted partially rodded nodes, 20 cm axial
# mesh). Smith states this run shows "considerable control rod cusping
# effects" and differs from CUBBOX by more than 5 %. It is the "Reference"
# column of Valavi et al., Radiation Physics and Engineering 2(3) (2021)
# Table 7, from which this repository first transcribed it; the values are
# confirmed digit for digit against the thesis (2026-12-07). Mesh-converged
# GARNET (Richardson from 10/5/2.5 cm, BDF2, GH200 2026-12-04) sits +1.2 to
# +3.3 % above it -- the "unexplained gap" of earlier records, explained by
# this trace's cusping error: against POWER_REFERENCE_SMITH the same GARNET
# trace is within -0.2 to -1.6 % (see vv/verification/code-to-code/twigl-langenbuch).
# Kept for the record; not a test target.
POWER_REFERENCE_QUANDRY = {0.0: 1.000, 5.0: 1.114, 10.0: 1.313, 20.0: 1.669,
                           30.0: 1.340, 40.0: 0.793, 50.0: 0.494, 60.0: 0.379}
# Static k: Smith Table 4-7, QUANDRY reference (10 cm radial, 20 cm axial
# nodes) 0.99966; QUANDRY on 20 cm nodes 0.99974. Nodal values, not converged.
K_QUANDRY_SMITH = 0.99966

# (sigma_tr, sigma_a, nu_sigma_f) per group; sigma_12 is the downscatter.
# All digits as in FEMFFUSION's examples/3D_Langenbuch/3D_Langenbuch.xsec.
_XS = {
    "reflector":       dict(tr=[0.203970032, 1.262616697], sa=[0.002660573, 0.049363510],
                            nsf=[0.0, 0.0], s12=0.02759693),
    "fuel 2":          dict(tr=[0.233817874, 0.950821605], sa=[0.01099263, 0.09925634],
                            nsf=[0.007503284, 0.1378004], s12=0.01717768),
    "fuel 1":          dict(tr=[0.234096699, 0.935525457], sa=[0.01040206, 0.08766217],
                            nsf=[0.006477691, 0.1127328], s12=0.01755550),
    "fuel 1 rodded":   dict(tr=[0.234096699, 0.935525457], sa=[0.01095206, 0.09146217],
                            nsf=[0.006477691, 0.1127328], s12=0.01755550),
    "reflector rodded": dict(tr=[0.203970032, 1.262616697], sa=[0.00321050, 0.05316351],
                             nsf=[0.0, 0.0], s12=0.02759693),
}
# indices in the material list
REFLECTOR, FUEL2, FUEL1, FUEL1_ROD, REFLECTOR_ROD = range(5)

# Rod plan positions (0-indexed row, col in the 11 x 11 map) per bank.
BANK_POSITIONS = {
    1: [(2, 5), (5, 2), (5, 8), (8, 5)],
    2: [(3, 3), (3, 7), (5, 5), (7, 3), (7, 7)],
}
ROD_TOP = 180.0


def rod_tip(bank: int, t: float) -> float:
    """Height of the rod bottom tip (cm); the rod occupies [tip, 180]."""
    if bank == 1:
        return min(100.0 + 3.0 * max(t, 0.0), 180.0)
    if t <= 7.5:
        return 180.0
    return max(180.0 - 3.0 * (t - 7.5), 60.0)


def _material(name: str, xs, f_rod: float = 0.0, rodded=None) -> Material:
    """Build a Material, optionally mixed with its rodded composition."""
    mix = lambda key: (1 - f_rod) * np.asarray(xs[key]) + f_rod * np.asarray(rodded[key]) \
        if f_rod else np.asarray(xs[key])
    tr, sa, nsf, s12 = mix("tr"), mix("sa"), mix("nsf"), mix("s12")
    return Material(name=name, diffusion=1.0 / (3.0 * tr), sigma_a=sa,
                    nu_sigma_f=nsf, sigma_s=[[0.0, float(s12)], [0.0, 0.0]],
                    chi=[1.0, 0.0], total=tr)


@dataclass
class LangenbuchProblem:
    grid: Grid
    kinetics: Kinetics
    bc: str
    problem_at: object  # callable t -> (materials, material_map)
    active: np.ndarray | None = None   # set by excise_corners=True
    mask_bc: str = "zero-flux"


def build_langenbuch(refine: int = 1, excise_corners: bool = False,
                     top_reflector_rods: str = "reflector") -> LangenbuchProblem:
    """Assemble the 3D Langenbuch core at 20/refine cm resolution.

    excise_corners : drop the four corner columns (inactive cells, zero flux on
                     the faces they expose), as FEMFFUSION's input does,
                     instead of filling them with reflector.
    top_reflector_rods : composition of the 9 rod positions in the top
                     reflector layer: "reflector" (default, reflector + rod
                     absorption, non-fissile) or "fuel" (fuel 1 rodded, as
                     labelled in Smith 1979 Fig. A4-13; +15 pcm in k, see the
                     module docstring).
    """
    if top_reflector_rods not in ("reflector", "fuel"):
        raise ValueError(f"top_reflector_rods must be 'reflector' or 'fuel', got {top_reflector_rods!r}")
    top_rod = REFLECTOR_ROD if top_reflector_rods == "reflector" else FUEL1_ROD
    r = refine
    grid = Grid(shape=(11 * r, 11 * r, 10 * r), size=(220.0, 220.0, 200.0))
    base_mats = [_material(k, v) for k, v in _XS.items()]

    # Base map (no moving rods): bottom & top layers reflector, fuel-2 ring
    # around a fuel-1 zone in planes 2-9, rod guides in the top layer rodded.
    plan = np.full((11, 11), REFLECTOR, dtype=np.int64)
    plan[1:10, 2:9] = FUEL2
    plan[2:9, 1:10] = FUEL2
    plan[2:9, 3:8] = FUEL1
    plan[3:8, 2:9] = FUEL1
    base = np.empty((11, 11, 10), dtype=np.int64)
    base[:, :, 0] = REFLECTOR
    base[:, :, 9] = REFLECTOR
    for positions in BANK_POSITIONS.values():
        for (i, j) in positions:
            base[i, j, 9] = top_rod
    for k in range(1, 9):
        base[:, :, k] = plan

    # Refined base map and axial cell edges.
    base = np.kron(base, np.ones((r, r, r), dtype=np.int64))
    dz = 20.0 / r
    z_lo = np.arange(10 * r) * dz

    cache: dict[tuple, tuple] = {}

    def problem_at(t: float):
        tips = (round(rod_tip(1, t), 9), round(rod_tip(2, t), 9))
        if tips in cache:
            return cache[tips]
        mats = list(base_mats)
        mmap = base.copy()
        for bank, tip in zip((1, 2), tips):
            # Rod coverage fraction of each axial cell, [0, 1].
            frac = np.clip((z_lo + dz - tip) / dz, 0.0, 1.0)
            frac[z_lo >= ROD_TOP] = 0.0  # above the guide top: handled by base map
            partial_idx = {}  # axial index -> material index of the mix
            for k in np.nonzero((frac > 0) & (frac < 1))[0]:
                mats.append(_material(f"fuel 1 rodded f={frac[k]:.4f}",
                                      _XS["fuel 1"], f_rod=float(frac[k]),
                                      rodded=_XS["fuel 1 rodded"]))
                partial_idx[int(k)] = len(mats) - 1
            for (i, j) in BANK_POSITIONS[bank]:
                for k in np.nonzero(frac > 0)[0]:
                    cells = np.s_[i * r:(i + 1) * r, j * r:(j + 1) * r, k]
                    if not np.all(mmap[cells] == FUEL1):
                        continue  # only fuel-1 positions are rodded
                    mmap[cells] = FUEL1_ROD if frac[k] >= 1.0 else partial_idx[int(k)]
        cache[tips] = (mats, mmap)
        return cache[tips]

    active = None
    if excise_corners:
        active = np.ones(grid.shape, dtype=bool)
        for i in (0, 10):
            for j in (0, 10):
                active[i * r:(i + 1) * r, j * r:(j + 1) * r, :] = False
    return LangenbuchProblem(grid=grid, kinetics=LANGENBUCH_KINETICS,
                             bc="zero-flux", problem_at=problem_at, active=active)
