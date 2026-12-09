"""Semi-analytic one-group SP3 references with P0-P3 scattering anisotropy.

Babcsány and Kis, "Semi-analytical methods for SP3 equations solver
verification including third-order scattering anisotropy", Ann. Nucl. Energy
148 (2020) 107671, doi:10.1016/j.anucene.2020.107671 (open access, CC BY-NC-ND;
local copy dev-refs/Babcsany-Semi-analytical-SP3.pdf, untracked).

One energy group, homogeneous medium, k-eigenvalue problem, coupled Marshak
vacuum boundary. In the U-form of the paper (Eqs. 26-33),

    -D1 L U1 + Sigma_0 (U1 - 2/3 U2)                 = F (U1 - 2/3 U2)
    -D2 L U2 - 2/3 Sigma_0 (U1 - 2/3 U2) + 5/9 Sigma_2 U2 = -2/3 F (U1 - 2/3 U2)

with U1 = phi0 + 2 phi2, U2 = 3 phi2, F = nuSigma_f / k, Sigma_n = Sigma_t -
Sigma_sn, D1 = 1/(3 Sigma_1), D2 = 1/(7 Sigma_3), and L the radial Laplacian
of a slab (m = 0), an infinite cylinder (m = 1) or a sphere (m = 2). The
vacuum surface (outward normal n) carries the coupled Marshak conditions
(Eqs. 28-29)

     1/2 U1 - 1/8 U2  + n.D1 grad U1 = 0,
    -1/8 U1 + 7/24 U2 + n.D2 grad U2 = 0.

Both moments are combinations of two Helmholtz modes f(B_j r), with B_1^2 > 0
> B_2^2 the roots of the 2x2 determinant (Eqs. 35-37); the mode amplitudes
satisfy U1 = c_j U2 with c_j = 3/(2a) (D2 B_j^2 + b) (Eqs. 45-46). The
boundary conditions then give a 2x2 system whose determinant vanishes at the
eigenvalue (Eqs. 47-55): a transcendental equation in k (or in the size at a
given k), solved here by bracketing and Brent's method. B_2 is imaginary
(B_2 = i kappa), handled with complex arithmetic: cos(i kappa x) = cosh(kappa
x), J0(i kappa r) = I0(kappa r), sin(i kappa r)/(i kappa r) = sinh/(kappa r).

Moment convention: ``sigma_s`` lists the Legendre moments WITHOUT the (2n+1)
factor (Sigma_s1 = mean-cosine-weighted scattering), as the paper's Table 1
and :class:`garnet.Material`'s ``sigma_s_moments``.

Data of the paper: :data:`TABLE1` (Serpent one-group constants, P3 scattering)
and :data:`CAPILLA` (Capilla et al. 2005 2 cm slab, isotropic). Published
results are in :data:`PUBLISHED`. Normalization of the paper's Appendix A:
phi0 = A f(B1 r) + B f(B2 r) with A = 1 (sphere 1.00016), but phi2 = C f(B1 r)
+ D f(B2 r) is scaled to max |phi2| = 1 on its own, so C/A is not the
physical phi2/phi0 ratio (which is (1/3)/(c_1 - 2/3) = -6.534e-4 in every
geometry, :func:`mode_ratio`); C and D equal this module's phi2 amplitudes
times max|phi0|/max|phi2| = 260.651 (slab), 489.127 (cylinder), 786.69
(sphere) to the printed digits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import jv

GEOMETRIES = ("slab", "cylinder", "sphere")

# Paper Table 1: one-group constants (Serpent, BME NTI), 1/cm.
TABLE1 = dict(sigma_t=4.88657e-1,
              sigma_s=(4.72631e-1, 8.45950e-2, 2.43473e-2, 1.21311e-2),
              nu_sigma_f=1.97729e-2)
# Paper Table 5: Capilla et al. (2005) 2 cm slab, isotropic scattering.
CAPILLA = dict(sigma_t=1.0, sigma_s=(0.9,), nu_sigma_f=0.25)

# Published values (paper Sections 5.1-5.4, Tables 2-6, Appendix A).
# Slab sizes are FULL thicknesses (the paper's slab spans x in [-50, 50]).
PUBLISHED = dict(
    slab=dict(size=100.0, k=1.17799, critical_size=43.003868),
    cylinder=dict(size=77.453155, k=1.17799, critical_size=33.791853),
    sphere=dict(size=101.711739, k=1.17799, critical_size=44.663923),
    capilla=dict(size=2.0, k=0.652956),
    B1=3.0358e-2, B2_imag=0.9270,
    # Appendix A amplitudes (A, B, C, D): phi0 with A ~ 1, phi2 scaled to
    # max |phi2| = 1 (see the module docstring).
    appendix=dict(slab=(1.0, -1.14830e-22, -1.70315e-1, 1.49828e-20),
                  cylinder=(1.0, -5.75096e-33, -3.19606e-1, 1.40798e-30),
                  sphere=(1.00016, -5.44889e-42, -5.14043e-1, 2.14527e-39)),
)


@dataclass(frozen=True)
class SP3Medium:
    """One-group medium: total, Legendre scattering moments (P0..P3; missing
    higher moments are zero) and production nuSigma_f, all in 1/cm."""

    sigma_t: float
    sigma_s: tuple
    nu_sigma_f: float

    def sigma_n(self, n: int) -> float:
        s = self.sigma_s[n] if n < len(self.sigma_s) else 0.0
        return self.sigma_t - s

    @property
    def D1(self) -> float:
        return 1.0 / (3.0 * self.sigma_n(1))

    @property
    def D2(self) -> float:
        """U-form second-moment coefficient 1/(7 Sigma_3) (U2 = 3 phi2)."""
        return 1.0 / (7.0 * self.sigma_n(3))

    @property
    def k_inf(self) -> float:
        return self.nu_sigma_f / self.sigma_n(0)


def medium(data) -> SP3Medium:
    """SP3Medium from a dict like :data:`TABLE1`."""
    return SP3Medium(float(data["sigma_t"]), tuple(float(s) for s in data["sigma_s"]),
                     float(data["nu_sigma_f"]))


def bucklings(m: SP3Medium, k: float):
    """(B1^2, B2^2, a, b) for eigenvalue k: the two roots of
    (D1 B^2 + a)(D2 B^2 + b) - 4/9 a^2 = 0 (paper Eq. 35), B1^2 the larger."""
    a = m.sigma_n(0) - m.nu_sigma_f / k
    b = 4.0 / 9.0 * a + 5.0 / 9.0 * m.sigma_n(2)
    D1, D2 = m.D1, m.D2
    roots = np.roots([D1 * D2, D1 * b + D2 * a, a * b - 4.0 / 9.0 * a * a])
    roots = np.sort(np.real_if_close(roots).astype(complex))[::-1]
    return roots[0], roots[1], a, b


def k_of_buckling(m: SP3Medium, B2: float) -> float:
    """k for a given B^2 (paper Eq. 38)."""
    D1, D2, s0, s2 = m.D1, m.D2, m.sigma_n(0), m.sigma_n(2)
    num = m.nu_sigma_f * ((4.0 / 9.0 * D1 + D2) * B2 + 5.0 / 9.0 * s2)
    den = (D1 * D2 * B2 ** 2 + (D1 * (4.0 / 9.0 * s0 + 5.0 / 9.0 * s2) + D2 * s0) * B2
           + 5.0 / 9.0 * s0 * s2)
    return float(num / den)


def _mode(geometry, B, r):
    """f(B r) and df/dr for the symmetric mode of the geometry (complex B)."""
    z = B * r
    if geometry == "slab":
        return np.cos(z), -B * np.sin(z)
    if geometry == "cylinder":
        return jv(0, z), -B * jv(1, z)
    if geometry == "sphere":
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            return np.sin(z) / z, (z * np.cos(z) - np.sin(z)) / (B * r * r)
    raise ValueError(f"geometry must be one of {GEOMETRIES}, got {geometry!r}")


# Coupled Marshak coefficients (paper Eqs. 28-29) -- module-level so a test
# can break them on purpose.
MARSHAK = ((0.5, -0.125), (-0.125, 7.0 / 24.0))


def _bc_matrix(m: SP3Medium, k: float, geometry: str, R: float):
    """2x2 boundary matrix M[eq, mode] at the outer surface r = R (half
    thickness for the slab) and the mode data (B, c)."""
    x1, x2, a, b = bucklings(m, k)
    B = np.sqrt(np.array([x1, x2], dtype=complex))
    c = 1.5 / a * (m.D2 * np.array([x1, x2]) + b)
    f, df = _mode(geometry, B, R)
    (g11, g12), (g21, g22) = MARSHAK
    row1 = (g11 * c + g12) * f + c * m.D1 * df
    row2 = (g21 * c + g22) * f + m.D2 * df
    return np.array([row1, row2]), B, c


def _scaled_det(m, k, geometry, R):
    """Boundary determinant with each mode column scaled by its largest entry
    (the imaginary-buckling mode grows like exp(kappa R): unscaled it swamps
    the determinant)."""
    M, _, _ = _bc_matrix(m, k, geometry, R)
    M = M / np.max(np.abs(M), axis=0, keepdims=True)
    return float(np.real(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]))


def _half(geometry, size):
    return 0.5 * size if geometry == "slab" else size


def eigenvalue(m: SP3Medium, geometry: str, size: float, n_scan: int = 4000) -> float:
    """Fundamental-mode k of a bare homogeneous body. ``size`` is the full
    thickness of a slab or the radius of a cylinder/sphere (cm)."""
    R = _half(geometry, size)
    kinf = m.k_inf
    ks = kinf * (1.0 - np.geomspace(1e-12, 0.999, n_scan))   # descending from k_inf
    d = np.array([_scaled_det(m, k, geometry, R) for k in ks])
    for i in range(len(ks) - 1):
        if np.sign(d[i]) != np.sign(d[i + 1]):
            return brentq(lambda k: _scaled_det(m, k, geometry, R), ks[i + 1], ks[i],
                          xtol=1e-15, rtol=1e-15, maxiter=200)
    raise RuntimeError("no fundamental eigenvalue found below k_inf")


def critical_size(m: SP3Medium, geometry: str, k: float = 1.0, n_scan: int = 4000) -> float:
    """Smallest size (slab: full thickness; cylinder/sphere: radius) whose
    fundamental eigenvalue is ``k``."""
    if k >= m.k_inf:
        raise ValueError("k must be below k_inf")
    x1 = np.real(bucklings(m, k)[0])
    # The fundamental mode's first zero bounds the half size from above.
    first_zero = {"slab": np.pi / 2, "cylinder": 2.404825557695773, "sphere": np.pi}[geometry]
    Rs = np.linspace(1e-6, 1.2 * first_zero / np.sqrt(x1), n_scan)
    d = np.array([_scaled_det(m, k, geometry, R) for R in Rs])
    for i in range(len(Rs) - 1):
        if np.sign(d[i]) != np.sign(d[i + 1]):
            R = brentq(lambda R: _scaled_det(m, k, geometry, R), Rs[i], Rs[i + 1],
                       xtol=1e-13, rtol=1e-15, maxiter=200)
            return 2.0 * R if geometry == "slab" else R
    raise RuntimeError("no critical size found")


@dataclass
class SP3Solution:
    """Semi-analytic SP3 solution: eigenvalue, bucklings, and the moments
    phi0(r), phi2(r) = sum_j (amplitude) f(B_j r), normalized so the phi0
    amplitude of the fundamental (real-buckling) mode is 1."""

    geometry: str
    size: float
    k: float
    B: np.ndarray          # (2,) complex: B1 real, B2 imaginary
    c: np.ndarray          # (2,) U1/U2 amplitude ratios
    A_phi0: np.ndarray     # (2,) phi0 mode amplitudes (complex dtype, real values)
    A_phi2: np.ndarray     # (2,) phi2 mode amplitudes
    medium: SP3Medium

    def _modes(self, r):
        r = np.asarray(r, dtype=float)
        r = np.where(r == 0.0, 1e-300, r) if self.geometry == "sphere" else r
        f1, _ = _mode(self.geometry, self.B[0], r)
        f2, _ = _mode(self.geometry, self.B[1], r)
        return f1, f2

    def phi0(self, r):
        f1, f2 = self._modes(r)
        return np.real(self.A_phi0[0] * f1 + self.A_phi0[1] * f2)

    def phi2(self, r):
        f1, f2 = self._modes(r)
        return np.real(self.A_phi2[0] * f1 + self.A_phi2[1] * f2)

    def cell_average(self, func, lo, hi, n_gauss: int = 8):
        """Exact-to-quadrature cell average of phi0/phi2 over [lo, hi]: plain
        length average on a slab, area (r dr) average on a cylinder, volume
        (r^2 dr) average on a sphere -- the finite-volume cell value."""
        t, w = np.polynomial.legendre.leggauss(n_gauss)
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        r = mid[..., None] + half[..., None] * t
        p = {"slab": 0, "cylinder": 1, "sphere": 2}[self.geometry]
        wr = w * np.abs(r) ** p
        return np.sum(func(r) * wr, axis=-1) / np.sum(wr, axis=-1)


def mode_ratio(m: SP3Medium, k: float):
    """phi2/phi0 amplitude ratio of each mode, (1/3)/(c_j - 2/3): geometry
    independent."""
    x1, x2, a, b = bucklings(m, k)
    c = 1.5 / a * (m.D2 * np.array([x1, x2]) + b)
    return (1.0 / 3.0) / (c - 2.0 / 3.0)


def solve(m: SP3Medium, geometry: str, size: float) -> SP3Solution:
    """k, bucklings and flux moments of a bare homogeneous body (size as in
    :func:`eigenvalue`)."""
    k = eigenvalue(m, geometry, size)
    R = _half(geometry, size)
    M, B, c = _bc_matrix(m, k, geometry, R)
    # Null vector of M (A1, A2) in U2 amplitudes, A1 = 1: second-row form (more
    # robust than the first when the imaginary mode is huge at the surface).
    A = np.array([1.0, -M[1, 0] / M[1, 1]], dtype=complex)
    a_phi0 = (c - 2.0 / 3.0) * A          # phi0 = U1 - 2/3 U2
    a_phi2 = A / 3.0                       # phi2 = U2 / 3
    s = a_phi0[0]
    return SP3Solution(geometry, size, k, B, c, a_phi0 / s, a_phi2 / s, m)


# --- Slab P_N of any odd order (= SP_N in one dimension) --------------------
#
# Independent of the U-form: the first-order P_N moment equations of a slab,
#     n/(2n+1) phi_{n-1}' + (n+1)/(2n+1) phi_{n+1}' + Sigma_n phi_n = F delta_n0 phi_0,
# n = 0..N, phi_{N+1} = 0, Sigma_n = Sigma_t - Sigma_sn. Modes phi = v e^{lambda x}
# solve (lambda T + S) v = 0. A symmetric slab [-l, l] takes, per mode pair
# (lambda, -lambda), phi_n = v_n cosh(lambda x) (n even) / v_n sinh(lambda x)
# (n odd), and the Marshak conditions at x = l (incoming mu < 0)
#     sum_n (2n+1)/2 phi_n(l) int_{-1}^0 P_n P_{2i+1} dmu = 0,  i = 0..(N-1)/2.
# In one dimension SP_N and P_N coincide (equations and Marshak conditions), so
# this verifies the SP5/SP7 solvers and, for N = 3, cross-checks the U-form
# solution above.


def _pn_marshak_integrals(N):
    """I[n, j] = int_{-1}^{0} P_n(mu) P_j(mu) dmu, n, j = 0..N."""
    t, w = np.polynomial.legendre.leggauss(N + 4)
    mu = 0.5 * (t - 1.0)                 # [-1, 0]
    P = np.array([np.polynomial.legendre.Legendre.basis(n)(mu) for n in range(N + 1)])
    return (P * (0.5 * w)) @ P.T


def _pn_slab_matrix(m: SP3Medium, k: float, l: float, N: int):
    n = np.arange(N + 1)
    T = np.zeros((N + 1, N + 1))
    for i in range(N + 1):
        if i > 0:
            T[i, i - 1] = i / (2 * i + 1)
        if i < N:
            T[i, i + 1] = (i + 1) / (2 * i + 1)
    S = np.diag([m.sigma_n(i) for i in range(N + 1)])
    S[0, 0] -= m.nu_sigma_f / k
    lam, V = np.linalg.eig(-np.linalg.solve(T, S))
    # one mode per (lambda, -lambda) pair: Re > 0, or Re = 0 with Im > 0
    keep = (lam.real > 1e-14) | ((np.abs(lam.real) <= 1e-14) & (lam.imag > 0))
    lam, V = lam[keep], V[:, keep]
    V = V / V[0]                         # phase: phi_0 amplitude 1
    I = _pn_marshak_integrals(N)
    odd = n % 2 == 1
    cols = []
    for j in range(len(lam)):
        z = lam[j] * l
        val = np.where(odd, V[:, j] * np.sinh(z), V[:, j] * np.cosh(z))
        scale = max(abs(np.cosh(z)), abs(np.sinh(z)), 1e-300)
        rows = [np.sum((2 * n + 1) / 2.0 * val * I[:, 2 * i + 1]) for i in range((N + 1) // 2)]
        cols.append(np.array(rows) / scale)
    return np.array(cols).T, lam, V


def pn_slab_eigenvalue(m: SP3Medium, size: float, N: int, n_scan: int = 4000) -> float:
    """Fundamental k of a bare slab of full thickness ``size`` in P_N (odd N),
    Marshak vacuum on both faces."""
    if N % 2 != 1:
        raise ValueError("N must be odd")
    l = 0.5 * size

    def det(k):
        Mx, _, _ = _pn_slab_matrix(m, k, l, N)
        d = np.linalg.det(Mx)
        return float(d.real)

    ks = m.k_inf * (1.0 - np.geomspace(1e-12, 0.999, n_scan))
    d = np.array([det(k) for k in ks])
    for i in range(len(ks) - 1):
        if np.sign(d[i]) != np.sign(d[i + 1]):
            return brentq(det, ks[i + 1], ks[i], xtol=1e-15, rtol=1e-15, maxiter=200)
    raise RuntimeError("no fundamental eigenvalue found below k_inf")


__all__ = ["CAPILLA", "GEOMETRIES", "MARSHAK", "PUBLISHED", "SP3Medium", "SP3Solution",
           "TABLE1", "bucklings", "critical_size", "eigenvalue", "k_of_buckling",
           "medium", "mode_ratio", "pn_slab_eigenvalue", "solve"]
