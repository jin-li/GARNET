"""Axial SP3 (1D P3) leakage on independent finite-volume columns, for 2D/1D.

In one dimension the simplified P3 equations are the P3 equations. With the
isotropic in-plane sources of 2D/1D (fission, scattering, the radial
transverse leakage), they read, per group and column (Brantley and Larsen,
NSE 134 (2000) 1, with q0 the whole isotropic source):

    -d/dz(D1 dPhi/dz) + Sig0 phi0                            = q0,
    -d/dz(D2 dphi2/dz) + Sig2 phi2 + 2/5 (Sig0 phi0 - q0)    = 0,

Phi = phi0 + 2 phi2, D1 = 1/(3 Sig1), D2 = 9/(35 Sig3). The first equation
defines the axial leakage L = -d/dz(D1 dPhi/dz) = q0 - Sig0 phi0, so the
second one is

    -d/dz(D2 dphi2/dz) + Sig2 phi2 + 2/5 L = 0,

which no longer contains the source. For a given scalar flux phi0 it fixes
phi2, and L becomes a *linear operator on phi0*:

    L = B11 phi0 + B12 phi2,  B21 phi0 + B22 phi2 = 0
      => L = (B11 - B12 B22^-1 B21) phi0,

B22 tridiagonal in every column. This is what lets the 2D/1D solver keep the
axial operator inside its within-group Krylov solve exactly as it does for
diffusion: the planes see the isotropic leakage of the SP3 axial solution of
their own scalar flux. Setting phi2 = 0 recovers the diffusion operator
:class:`~garnet.axial_diffusion.AxialDiffusionOperator` with Marshak ends.

Discretization: two-point face currents with harmonic-mean conductances for
both moments (as the diffusion operator). Vacuum ends use the coupled
Marshak conditions of Brantley and Larsen for the outward currents
J1 = -D1 dPhi/dn, J2 = -D2 dphi2/dn,

    J1 = 1/2 Phi_s - 3/8 phi2_s,    J2 = -3/40 Phi_s + 21/40 phi2_s,

with the surface values eliminated through the half-cell gradients
(the same law as ``garnet.sp3``'s coupled Marshak block). Reflective ends
carry no current in either moment.

Array functions accept NumPy or CuPy arrays; the coefficient copies for a
backend are made on first use.
"""

from __future__ import annotations

import numpy as np

from .stencil import normalize_bc

_MARSHAK = np.array([[0.5, -3.0 / 8.0], [-3.0 / 40.0, 21.0 / 40.0]])


def _marshak_currents(d1, d2, half):
    """Outward (J1, J2) per unit (Phi_c, phi2_c) at a Marshak face: returns
    C (..., 2, 2) with [J1, J2] = C [Phi_c, phi2_c]. ``half`` is the
    centre-to-face distance."""
    g1, g2 = d1 / half, d2 / half
    # [g1 + 1/2, -3/8; -3/40, g2 + 21/40] [Phi_s; phi2_s] = [g1 Phi_c; g2 phi2_c]
    a11 = g1 + _MARSHAK[0, 0]
    a12 = _MARSHAK[0, 1]
    a21 = _MARSHAK[1, 0]
    a22 = g2 + _MARSHAK[1, 1]
    det = a11 * a22 - a12 * a21
    # surface values per unit cell values: S = A^-1 diag(g1, g2)
    s11, s12 = a22 * g1 / det, -a12 * g2 / det
    s21, s22 = -a21 * g1 / det, a11 * g2 / det
    C = np.empty(np.shape(d1) + (2, 2))
    # J = M S c (equivalently g (c - S c))
    C[..., 0, 0] = _MARSHAK[0, 0] * s11 + _MARSHAK[0, 1] * s21
    C[..., 0, 1] = _MARSHAK[0, 0] * s12 + _MARSHAK[0, 1] * s22
    C[..., 1, 0] = _MARSHAK[1, 0] * s11 + _MARSHAK[1, 1] * s21
    C[..., 1, 1] = _MARSHAK[1, 0] * s12 + _MARSHAK[1, 1] * s22
    return C


class AxialSP3Operator:
    """SP3 axial leakage per unit volume, ``L(phi0)``, on columns ``(..., nz)``.

    ``d1``: D1 = 1/(3 Sigma_1) per cell (the diffusion coefficient of the
    diffusion closure); ``sigma2``, ``sigma3``: Sigma_t - Sigma_s,l for l = 2, 3
    (Sigma_t when the data carry no such moments); ``widths``: positive scalar
    or ``(nz,)`` cm; ``bc``: "vacuum" or "reflective", or a (lower, upper) pair.
    """

    def __init__(self, d1, sigma2, sigma3, widths, bc="vacuum"):
        d1 = np.asarray(d1, float)
        if d1.ndim < 1 or not d1.size:
            raise ValueError("d1 needs a nonempty axial dimension")
        self.shape = d1.shape
        nz = self.shape[-1]
        sigma2 = np.broadcast_to(np.asarray(sigma2, float), self.shape)
        sigma3 = np.broadcast_to(np.asarray(sigma3, float), self.shape)
        w = np.broadcast_to(np.asarray(widths, float), (nz,)).copy()
        for name, a in (("d1", d1), ("sigma2", sigma2), ("sigma3", sigma3), ("widths", w)):
            if not np.all(np.isfinite(a)) or np.any(a <= 0):
                raise ValueError(f"{name} must be finite and positive")
        bcs = normalize_bc(("reflective", "reflective", bc))[2]
        for spec in bcs:
            if spec not in ("vacuum", "reflective"):
                raise ValueError("axial SP3 supports 'vacuum' (Marshak) and "
                                 f"'reflective' ends, got {spec!r}")
        self.bc = bcs
        self.widths = w
        d2 = 9.0 / (35.0 * sigma3)
        self.d1, self.d2 = d1.copy(), d2

        def faces(d):
            return 1.0 / (w[:-1] / (2.0 * d[..., :-1]) + w[1:] / (2.0 * d[..., 1:]))

        c1, c2 = faces(d1), faces(d2)
        self.c1 = c1

        def tri(c):
            """Two-point leakage operator (reflective ends): diag, lower, upper.
            lower[..., i] couples row i+1 to column i, upper[..., i] row i to i+1."""
            diag = np.zeros(self.shape)
            diag[..., :-1] += c / w[:-1]
            diag[..., 1:] += c / w[1:]
            return diag, -c / w[1:], -c / w[:-1]

        a1, a2 = tri(c1), tri(c2)
        # boundary 2x2 current blocks (zero for reflective ends)
        self.ends = []
        b11 = np.zeros(self.shape)
        b12 = np.zeros(self.shape)
        b21 = np.zeros(self.shape)
        b22 = np.zeros(self.shape)
        for end, spec in zip((0, -1), bcs):
            if spec == "vacuum":
                C = _marshak_currents(d1[..., end], d2[..., end], 0.5 * w[end])
            else:
                C = np.zeros(self.shape[:-1] + (2, 2))
            self.ends.append(C)
            # Phi = phi0 + 2 phi2:  J1 = C11 phi0 + (2 C11 + C12) phi2, etc.
            b11[..., end] += C[..., 0, 0] / w[end]
            b12[..., end] += (2.0 * C[..., 0, 0] + C[..., 0, 1]) / w[end]
            b21[..., end] += C[..., 1, 0] / w[end]
            b22[..., end] += (2.0 * C[..., 1, 0] + C[..., 1, 1]) / w[end]
        # L = B11 phi0 + B12 phi2
        self.B11 = (a1[0] + b11, a1[1], a1[2])
        self.B12 = (2.0 * a1[0] + b12, 2.0 * a1[1], 2.0 * a1[2])
        # phi2 equation: A2 phi2 + Sig2 phi2 + J2-ends + 2/5 L = 0
        self.B21 = tuple(0.4 * x for x in self.B11)
        self.B21 = (self.B21[0] + b21, self.B21[1], self.B21[2])
        self.B22 = (a2[0] + sigma2 + b22 + 0.4 * self.B12[0],
                    a2[1] + 0.4 * self.B12[1], a2[2] + 0.4 * self.B12[2])
        diag, lower, upper = self.B22
        # Thomas factors of B22 (diagonally dominant: row sums >= Sigma_2)
        piv = diag.copy()
        mult = np.empty_like(lower)
        for k in range(1, nz):
            mult[..., k - 1] = lower[..., k - 1] / piv[..., k - 1]
            piv[..., k] -= mult[..., k - 1] * upper[..., k - 1]
        if not np.all(np.isfinite(piv)) or np.any(piv <= 0):
            raise ValueError("axial SP3 phi2 factorization has a non-positive pivot")
        self._factors = (1.0 / piv, mult, upper)
        self._dev = {}

    # ---- backend helpers ------------------------------------------------------
    def _coef(self, xp, sel):
        """Coefficient arrays on backend ``xp`` restricted by index ``sel``
        on the leading axes (e.g. a group)."""
        key = (id(xp), sel)
        if key not in self._dev:
            def cv(a):
                a = a if sel is None else a[sel]
                return xp.asarray(np.ascontiguousarray(a))
            self._dev[key] = dict(
                B11=tuple(cv(a) for a in self.B11), B12=tuple(cv(a) for a in self.B12),
                B21=tuple(cv(a) for a in self.B21),
                fac=tuple(cv(a) for a in self._factors))
        return self._dev[key]

    @staticmethod
    def _tri(xp, coef, x):
        diag, lower, upper = coef
        y = diag * x
        y[..., :-1] += upper * x[..., 1:]
        y[..., 1:] += lower * x[..., :-1]
        return y

    @staticmethod
    def _solve(xp, fac, b):
        inv, mult, upper = fac
        r = b.copy()
        nz = r.shape[-1]
        for k in range(1, nz):
            r[..., k] -= mult[..., k - 1] * r[..., k - 1]
        r[..., -1] *= inv[..., -1]
        for k in range(nz - 2, -1, -1):
            r[..., k] -= upper[..., k] * r[..., k + 1]
            r[..., k] *= inv[..., k]
        return r

    def _xp(self, x):
        if isinstance(x, np.ndarray):
            return np
        import cupy
        return cupy

    # ---- operator -------------------------------------------------------------
    def phi2(self, phi0, sel=None):
        """Second moment of the SP3 axial solution for the scalar flux phi0
        (shape of the operator, or of ``self.shape[sel]`` with ``sel``)."""
        xp = self._xp(phi0)
        c = self._coef(xp, sel)
        return -self._solve(xp, c["fac"], self._tri(xp, c["B21"], phi0))

    def leakage(self, phi0, sel=None):
        """Axial leakage per unit volume (outward-current divergence)."""
        xp = self._xp(phi0)
        c = self._coef(xp, sel)
        p2 = -self._solve(xp, c["fac"], self._tri(xp, c["B21"], phi0))
        return self._tri(xp, c["B11"], phi0) + self._tri(xp, c["B12"], p2)

    def currents(self, phi0):
        """Moment-1 (net) current per face, positive in +z, ``(..., nz+1)``,
        host arrays over the whole operator shape."""
        phi0 = np.asarray(phi0, float)
        p2 = self.phi2(phi0)
        Phi = phi0 + 2.0 * p2
        J = np.empty(self.shape[:-1] + (self.shape[-1] + 1,))
        J[..., 1:-1] = self.c1 * (Phi[..., :-1] - Phi[..., 1:])
        for end, C, face in ((0, self.ends[0], 0), (-1, self.ends[1], -1)):
            out = C[..., 0, 0] * Phi[..., end] + C[..., 0, 1] * p2[..., end]
            J[..., face] = -out if end == 0 else out
        return J
