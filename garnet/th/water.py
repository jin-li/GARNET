"""Liquid water at the pressure of a water-cooled core, from the public IAPWS
formulations.

What is implemented, and from which release:

* **Thermodynamic properties**: region 1 (liquid) of the IAPWS Industrial
  Formulation 1997 (IF97; revised release of 2007, equation 7 and table 2):
  the Gibbs free energy ``g(p, T) / (R T) = gamma(pi, tau)``, from which
  :func:`region1` gives specific volume, enthalpy, internal energy, entropy,
  both heat capacities, the speed of sound and ``(d rho / d p)_T``. Range:
  273.15 K <= T <= 623.15 K, saturation pressure <= p <= 100 MPa.
* **T(p, h)**: :func:`temperature_ph_backward` is the IF97 backward equation
  of region 1 (equation 11, table 6), which the release states to agree with
  the basic equation within 25 mK. :func:`temperature_ph` starts from it and
  makes ``NEWTON_STEPS`` Newton steps on the basic equation, so that
  ``temperature_ph(p, enthalpy(p, T)) = T`` to rounding (measured over the
  whole range: 23.6 mK for the backward equation alone, 7e-6 K after one
  step, 2e-12 K after two, and no further change with a third;
  ``tests/verification/test_th_water.py``). The number of steps is fixed:
  the result of one array element then never depends on the other elements.
* **Saturation line**: region 4 of IF97 (equations 30 and 31, table 34).
* **Viscosity**: IAPWS Formulation 2008, without the critical enhancement
  (``mu_2 = 1``, as the release recommends for industrial use).
* **Thermal conductivity**: IAPWS Formulation 2011. :func:`conductivity` is
  the part without the critical enhancement (``lambda_0 * lambda_1``);
  :func:`conductivity_enhancement` is the enhancement in the form the release
  recommends for industrial use with IF97 (its section 4: the reference
  compressibility from table 6). In the liquid of a pressurised-water reactor
  the enhancement is not small, 0.9 % of the conductivity at 565 K and 3 % at
  615 K (15.5 MPa), so :class:`LiquidWater` includes it.

:class:`LiquidWater` is what the channel solver uses: the liquid at one
pressure as functions of temperature or of enthalpy, with the limit of the
liquid range (saturation, or 623.15 K above 16.529 MPa). At one pressure the
34 terms of ``gamma`` collapse to a sum over the powers of ``tau - 1.222``;
the powers are formed by repeated multiplication and all sums by one matrix
product, so the cost of an evaluation is a few tens of array passes.

Limits. Liquid only: no steam, no two-phase mixture, no region 3 (so above
16.529 MPa the range ends at 623.15 K, not at saturation). The basic equation
is a polynomial and stays finite a little beyond saturation (the metastable
liquid), but nothing here is meant to be evaluated there. Its terms cancel
towards 623 K (the sum of their absolute values is up to 500 times
``gamma_pi``), so that rounding leaves about 13 digits in volume and enthalpy
there and 12 in the heat capacities, in any evaluation. All functions are
vectorised over arrays and written against an array module ``xp`` (NumPy;
CuPy has not been run). SI units throughout: Pa, K, J/kg, kg/m^3, Pa s,
W/(m K).

Provenance of the coefficients: typed from memory of the releases on
2026-12-25, not copied from the documents. They reproduce the check values
as typed, also from memory, into ``tests/verification/test_th_water.py``, in
every digit. Against the ``iapws`` package (1.5.5, another typing of the
same releases) the properties agree within 1.2e-13 between 500 K and 615 K
at 15.5 MPa, and over the whole range of each formulation within 4e-13
(3e-12 for ``cv`` and the speed of sound, 3e-12 K for the backward equation,
1.2e-11 K for the saturation temperature). A comparison with the documents
themselves is still to be made.
"""

from __future__ import annotations

from collections import namedtuple

import numpy as np

#: specific gas constant of IF97, J/(kg K)
R = 461.526
T_CRITICAL = 647.096          # K
RHO_CRITICAL = 322.0          # kg/m^3
P_CRITICAL = 22.064e6         # Pa
#: range of region 1
T_MIN = 273.15                # K
T_MAX = 623.15                # K
P_MAX = 100.0e6               # Pa
#: Newton steps of temperature_ph on the basic equation
NEWTON_STEPS = 2

_P1, _T1 = 16.53e6, 1386.0    # reducing pressure and temperature of region 1

# IF97, table 2: exponents and coefficients of the basic equation of region 1
_I1 = (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4,
       5, 8, 8, 21, 23, 29, 30, 31, 32)
_J1 = (-2, -1, 0, 1, 2, 3, 4, 5, -9, -7, -1, 0, 1, 3, -3, 0, 1, 3, 17, -4, 0, 6,
       -5, -2, 10, -8, -11, -6, -29, -31, -38, -39, -40, -41)
_N1 = (0.14632971213167, -0.84548187169114, -0.37563603672040e1,
       0.33855169168385e1, -0.95791963387872, 0.15772038513228,
       -0.16616417199501e-1, 0.81214629983568e-3, 0.28319080123804e-3,
       -0.60706301565874e-3, -0.18990068218419e-1, -0.32529748770505e-1,
       -0.21841717175414e-1, -0.52838357969930e-4, -0.47184321073267e-3,
       -0.30001780793026e-3, 0.47661393906987e-4, -0.44141845330846e-5,
       -0.72694996297594e-15, -0.31679644845054e-4, -0.28270797985312e-5,
       -0.85205128120103e-9, -0.22425281908000e-5, -0.65171222895601e-6,
       -0.14341729937924e-12, -0.40516996860117e-6, -0.12734301741641e-8,
       -0.17424871230634e-9, -0.68762131295531e-18, 0.14478307828521e-19,
       0.26335781662795e-22, -0.11947622640071e-22, 0.18228094581404e-23,
       -0.93537087292458e-25)

# IF97, table 6: backward equation T(p, h) of region 1, p in MPa, h in 2500 kJ/kg
_IB = (0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 5, 6)
_JB = (0, 1, 2, 6, 22, 32, 0, 1, 2, 3, 4, 10, 32, 10, 32, 10, 32, 32, 32, 32)
_NB = (-0.23872489924521e3, 0.40421188637945e3, 0.11349746881718e3,
       -0.58457616048039e1, -0.15285482413140e-3, -0.10866707695377e-5,
       -0.13391744872602e2, 0.43211039183559e2, -0.54010067170506e2,
       0.30535892203916e2, -0.65964749423638e1, 0.93965400878363e-2,
       0.11573647505340e-6, -0.25858641282073e-4, -0.40644363084799e-8,
       0.66456186191635e-7, 0.80670734103027e-10, -0.93477771213947e-12,
       0.58265442020601e-14, -0.15020185953503e-16)
_HB = 2.5e6                   # J/kg, reducing enthalpy of the backward equation

# IF97, table 34: saturation line (region 4)
_N4 = (0.11670521452767e4, -0.72421316703206e6, -0.17073846940092e2,
       0.12020824702470e5, -0.32325550322333e7, 0.14915108613530e2,
       -0.48232657361591e4, 0.40511340542057e6, -0.23855557567849,
       0.65017534844798e3)

# IAPWS 2008 (viscosity), tables 1 and 2: H_i and H_ij (row i, column j)
_MU0 = (1.67752, 2.20462, 0.6366564, -0.241605)
_MU1 = ((5.20094e-1, 2.22531e-1, -2.81378e-1, 1.61913e-1, -3.25372e-2, 0.0, 0.0),
        (8.50895e-2, 9.99115e-1, -9.06851e-1, 2.57399e-1, 0.0, 0.0, 0.0),
        (-1.08374, 1.88797, -7.72479e-1, 0.0, 0.0, 0.0, 0.0),
        (-2.89555e-1, 1.26613, -4.89837e-1, 0.0, 6.98452e-2, 0.0, -4.35673e-3),
        (0.0, 0.0, -2.57040e-1, 0.0, 0.0, 8.72102e-3, 0.0),
        (0.0, 1.20573e-1, 0.0, 0.0, 0.0, 0.0, -5.93264e-4))

# IAPWS 2011 (thermal conductivity), tables 1 and 2: L_k and L_ij
_LAM0 = (2.443221e-3, 1.323095e-2, 6.770357e-3, -3.454586e-3, 4.096266e-4)
_LAM1 = ((1.60397357, -0.646013523, 0.111443906, 0.102997357, -0.0504123634,
          0.00609859258),
         (2.33771842, -2.78843778, 1.53616167, -0.463045512, 0.0832827019,
          -0.00719201245),
         (2.19650529, -4.54580785, 3.55777244, -1.40944978, 0.275418278,
          -0.0205938816),
         (-1.21051378, 1.60812989, -0.621178141, 0.0716373224, 0.0, 0.0),
         (-2.7203370, 4.57586331, -3.18369245, 1.1168348, -0.19268305,
          0.012913842))
# IAPWS 2011, table 6: 1 / zeta(T_R, rho) = sum_i A_ij rhobar^i in five ranges
# of the reduced density (column j), for the critical enhancement
_ZETA_BOUNDS = (0.310559006, 0.776397516, 1.242236025, 1.863354037)
_ZETA_A = ((6.53786807199516, 6.52717759281799, 5.35500529896124,
            1.55225959906681, 1.11999926419994),
           (-5.61149954923348, -6.30816983387575, -3.96415689925446,
            0.464621290821181, 0.595748562571649),
           (3.39624167361325, 8.08379285492595, 8.91990208918795,
            8.93237374861479, 9.88952565078920),
           (-2.27492629730878, -9.82240510197603, -12.0338729505790,
            -11.0321960061126, -10.3255051147040),
           (10.2631854662709, 12.1358413791395, 9.19494865194302,
            6.16780999933360, 4.66861294457414),
           (1.97815050331519, -5.54349664571295, -2.16866274479712,
            -0.965458722086812, -0.503243546373828))
_R_LAMBDA = 461.51805         # J/(kg K): the gas constant of the 2011 release


# ---- region 1: the basic equation, as it is printed -----------------------------------
def region1(p, t, xp=np) -> dict:
    """Properties of the liquid from the basic equation of IF97 region 1.

    ``p`` (Pa) and ``t`` (K) broadcast against each other. Returns a dict of
    arrays: ``v`` (m^3/kg), ``h``, ``u`` (J/kg), ``s``, ``cp``, ``cv``
    (J/(kg K)), ``w`` (m/s) and ``drho_dp`` (kg/(m^3 Pa), at constant T).

    This is the sum over the 34 terms as the release prints it; nothing is
    checked against the range of the region. :class:`LiquidWater` evaluates
    the same equation faster at one pressure.
    """
    p = xp.asarray(p, dtype=float)
    t = xp.asarray(t, dtype=float)
    tau = _T1 / t
    a = 7.1 - p / _P1
    b = tau - 1.222
    s0 = s1 = s2 = s3 = s4 = s5 = 0.0
    for i, j, n in zip(_I1, _J1, _N1):
        term = n * a ** i * b ** j
        s0 = s0 + term
        s1 = s1 + i * term
        s2 = s2 + (i * (i - 1)) * term
        s3 = s3 + j * term
        s4 = s4 + (j * (j - 1)) * term
        s5 = s5 + (i * j) * term
    return _properties(t, tau, p / _P1, s0, -s1 / a, s2 / (a * a), s3 / b,
                       s4 / (b * b), -s5 / (a * b), xp)


def _properties(t, tau, pi, g, g_p, g_pp, g_t, g_tt, g_pt, xp):
    """IF97, table 3: properties from gamma and its derivatives."""
    rt = R * t
    v = rt * g_p / _P1
    mixed = g_p - tau * g_pt
    cp = -R * tau * tau * g_tt
    w2 = rt * g_p * g_p / (mixed * mixed / (tau * tau * g_tt) - g_pp)
    return dict(
        v=v, h=rt * tau * g_t, u=rt * (tau * g_t - pi * g_p), s=R * (tau * g_t - g),
        cp=cp, cv=cp + R * mixed * mixed / g_pp,
        w=xp.sqrt(xp.where(w2 > 0.0, w2, xp.nan)),    # nan, no warning, where w2 <= 0
        drho_dp=-g_pp / (rt * g_p * g_p))


def specific_volume(p, t, xp=np):
    """m^3/kg, IF97 region 1."""
    return region1(p, t, xp)["v"]


def density(p, t, xp=np):
    """kg/m^3, IF97 region 1."""
    return 1.0 / region1(p, t, xp)["v"]


def enthalpy(p, t, xp=np):
    """J/kg, IF97 region 1."""
    return region1(p, t, xp)["h"]


def heat_capacity(p, t, xp=np):
    """Isobaric heat capacity, J/(kg K), IF97 region 1."""
    return region1(p, t, xp)["cp"]


def temperature_ph_backward(p, h, xp=np):
    """T(p, h) by the backward equation of IF97 region 1 (equation 11): within
    25 mK of the basic equation."""
    pi = xp.asarray(p, dtype=float) / 1.0e6
    eta = xp.asarray(h, dtype=float) / _HB + 1.0
    t = 0.0
    for i, j, n in zip(_IB, _JB, _NB):
        t = t + n * pi ** i * eta ** j
    return t


def temperature_ph(p, h, xp=np):
    """T(p, h) consistent with the basic equation to rounding: the backward
    equation, then ``NEWTON_STEPS`` Newton steps on ``enthalpy(p, T) = h``."""
    h = xp.asarray(h, dtype=float)
    t = temperature_ph_backward(p, h, xp)
    for _ in range(NEWTON_STEPS):
        w = region1(p, t, xp)
        t = t - (w["h"] - h) / w["cp"]
    return t


# ---- region 4: the saturation line ----------------------------------------------------
def saturation_pressure(t, xp=np):
    """Pa, at temperature ``t`` (K), 273.15 K to 647.096 K (IF97 equation 30)."""
    n = _N4
    t = xp.asarray(t, dtype=float)
    th = t + n[8] / (t - n[9])
    a = (th + n[0]) * th + n[1]
    b = (n[2] * th + n[3]) * th + n[4]
    c = (n[5] * th + n[6]) * th + n[7]
    q = 2.0 * c / (xp.sqrt(b * b - 4.0 * a * c) - b)
    return 1.0e6 * (q * q) ** 2


def saturation_temperature(p, xp=np):
    """K, at pressure ``p`` (Pa), 611.213 Pa to 22.064 MPa (IF97 equation 31)."""
    n = _N4
    beta = xp.sqrt(xp.sqrt(xp.asarray(p, dtype=float) / 1.0e6))
    e = (beta + n[2]) * beta + n[5]
    f = (n[0] * beta + n[3]) * beta + n[6]
    g = (n[1] * beta + n[4]) * beta + n[7]
    d = 2.0 * g / (-f - xp.sqrt(f * f - 4.0 * e * g))
    m = n[9] + d
    return 0.5 * (m - xp.sqrt(m * m - 4.0 * (n[8] + n[9] * d)))


#: saturation pressure at the upper temperature of region 1: above it the
#: liquid range ends at T_MAX, not at saturation
P_SAT_T_MAX = float(saturation_pressure(T_MAX))
P_MIN = float(saturation_pressure(T_MIN))


# ---- transport properties -------------------------------------------------------------
def _double_sum(rows, u, r):
    """sum_i u^i sum_j rows[i][j] r^j by nested Horner schemes."""
    total = 0.0
    for row in reversed(rows):
        last = max(j for j, c in enumerate(row) if c != 0.0)
        inner = row[last]
        for c in reversed(row[:last]):
            inner = inner * r + c if c != 0.0 else inner * r
        total = total * u + inner
    return total


def viscosity(rho, t, xp=np):
    """Dynamic viscosity, Pa s, at density ``rho`` (kg/m^3) and temperature
    ``t`` (K): IAPWS 2008, equations 10 to 12 with ``mu_2 = 1`` (no critical
    enhancement)."""
    tb = xp.asarray(t, dtype=float) / T_CRITICAL
    rb = xp.asarray(rho, dtype=float) / RHO_CRITICAL
    it = 1.0 / tb
    h = _MU0
    mu0 = 100.0 * xp.sqrt(tb) / (h[0] + it * (h[1] + it * (h[2] + it * h[3])))
    return 1.0e-6 * mu0 * xp.exp(rb * _double_sum(_MU1, it - 1.0, rb - 1.0))


def conductivity(rho, t, xp=np):
    """Thermal conductivity without the critical enhancement, W/(m K), at
    density ``rho`` (kg/m^3) and temperature ``t`` (K): IAPWS 2011,
    ``lambda_0 * lambda_1`` (equations 16 and 17)."""
    tb = xp.asarray(t, dtype=float) / T_CRITICAL
    rb = xp.asarray(rho, dtype=float) / RHO_CRITICAL
    it = 1.0 / tb
    c = _LAM0
    lam0 = xp.sqrt(tb) / (c[0] + it * (c[1] + it * (c[2] + it * (c[3] + it * c[4]))))
    return 1.0e-3 * lam0 * xp.exp(rb * _double_sum(_LAM1, it - 1.0, rb - 1.0))


def conductivity_enhancement(rho, t, cp, cv, drho_dp, mu, xp=np):
    """Critical enhancement of the thermal conductivity, W/(m K): IAPWS 2011,
    equations 18 to 24, with the reference compressibility of its section 4
    (equation 25 and table 6: the form for industrial use, in which
    ``cp``, ``cv`` (J/(kg K)), ``drho_dp`` (kg/(m^3 Pa), at constant T) and the
    viscosity ``mu`` (Pa s) come from IF97 and the 2008 viscosity)."""
    rho = xp.asarray(rho, dtype=float)
    tb = xp.asarray(t, dtype=float) / T_CRITICAL
    rb = rho / RHO_CRITICAL
    column = xp.searchsorted(xp.asarray(_ZETA_BOUNDS), rb, side="left")
    a = xp.asarray(_ZETA_A)
    inv_zeta_ref = a[5][column]
    for i in (4, 3, 2, 1, 0):
        inv_zeta_ref = inv_zeta_ref * rb + a[i][column]
    zeta = drho_dp * (P_CRITICAL / RHO_CRITICAL)
    dchi = xp.maximum(rb * (zeta - 1.5 / (inv_zeta_ref * tb)), 0.0)
    y = (0.13 / 0.40) * (dchi / 0.06) ** (0.630 / 1.239)
    live = y >= 1.2e-7
    ys = xp.where(live, y, 1.0)
    icp = cv / cp
    z = (2.0 / (np.pi * ys)) * (((1.0 - icp) * xp.arctan(ys) + icp * ys)
                                - (1.0 - xp.exp(-1.0 / (1.0 / ys + ys * ys / (3.0 * rb * rb)))))
    lam2 = 177.8514 * rb * (cp / _R_LAMBDA) * tb / (mu * 1.0e6) * z
    return xp.where(live, 1.0e-3 * lam2, 0.0)


# ---- the liquid at one pressure -------------------------------------------------------
def _chain(exponents) -> list:
    """An addition chain for a set of positive integers: steps ``(e, e1, e2)``
    with ``e = e1 + e2``, each of ``e1``, ``e2`` being 1 or an earlier ``e``."""
    have, steps = [1], []

    def need(e):
        if e in have:
            return
        big = max(v for v in have if v < e)
        need(e - big)
        steps.append((e, big, e - big))
        have.append(e)

    for e in sorted(set(exponents)):
        need(e)
    return steps


class _Powers:
    """``x ** e`` for a fixed set of integer exponents, as the rows of one
    array, by repeated multiplication (negative exponents from ``1 / x``)."""

    def __init__(self, exponents):
        self.row = {0: 0}
        self.steps = []
        for sign in (1, -1):
            wanted = [sign * e for e in exponents if sign * e > 0]
            if not wanted:
                continue
            self.row[sign] = len(self.row)
            for e, e1, e2 in _chain(wanted):
                self.row[sign * e] = len(self.row)
                self.steps.append((self.row[sign * e], self.row[sign * e1],
                                   self.row[sign * e2]))
        self.n = len(self.row)

    def table(self, x, xp):
        """``(n, x.size)``: row ``self.row[e]`` holds ``x ** e``."""
        out = xp.empty((self.n, x.size))
        out[0] = 1.0
        if 1 in self.row:
            out[self.row[1]] = x
        if -1 in self.row:
            xp.divide(1.0, x, out=out[self.row[-1]])
        for r, r1, r2 in self.steps:
            xp.multiply(out[r1], out[r2], out=out[r])
        return out


_POW1 = _Powers(_J1)
_POWB = _Powers(_JB)

#: the liquid at one enthalpy or temperature: arrays of one shape
WaterState = namedtuple("WaterState", "temperature density heat_capacity viscosity "
                                      "conductivity prandtl")


class LiquidWater:
    """Liquid water at one pressure (IF97 region 1 with the IAPWS transport
    formulations; see the module docstring).

    ``t_min``, ``t_max`` (K) and ``h_min``, ``h_max`` (J/kg) bound the liquid
    range: ``t_max`` is the saturation temperature, or 623.15 K (the end of
    region 1) for pressures above 16.529 MPa; ``saturated`` says which. The
    methods do not check their arguments against the range; the caller does
    (:meth:`inside`).
    """

    def __init__(self, pressure: float, xp=np):
        p = float(pressure)
        if not P_MIN <= p <= P_MAX:
            raise ValueError(f"pressure {p:g} Pa is outside IF97 region 1 "
                             f"({P_MIN:.1f} Pa to {P_MAX:g} Pa)")
        self.pressure = p
        self.xp = xp
        self.saturated = p <= P_SAT_T_MAX
        self.t_min = T_MIN
        self.t_max = float(saturation_temperature(p)) if self.saturated else T_MAX
        # the 34 terms grouped by the power of (tau - 1.222); rows: gamma,
        # gamma_pi, gamma_pipi, b gamma_tau, b^2 gamma_tautau, b gamma_pitau
        a = 7.1 - p / _P1
        c = np.zeros((6, _POW1.n))
        for i, j, n in zip(_I1, _J1, _N1):
            col = _POW1.row[j]
            g = n * a ** i
            gp = -n * i * a ** (i - 1) if i else 0.0
            c[0, col] += g
            c[1, col] += gp
            c[2, col] += n * i * (i - 1) * a ** (i - 2) if i > 1 else 0.0
            c[3, col] += g * j
            c[4, col] += g * j * (j - 1)
            c[5, col] += gp * j
        self._c = xp.asarray(c)
        self._c_tau = xp.asarray(c[3:5])
        self._c_pi = xp.asarray(c[1:2])
        self._c_energy = xp.asarray(c[[1, 4]])
        # the backward equation grouped by the power of (eta + 1)
        cb = np.zeros((1, _POWB.n))
        for i, j, n in zip(_IB, _JB, _NB):
            cb[0, _POWB.row[j]] += n * (p / 1.0e6) ** i
        self._cb = xp.asarray(cb)
        self.h_min = float(enthalpy(p, self.t_min))
        self.h_max = float(enthalpy(p, self.t_max))

    # ---- sums of the basic equation ---------------------------------------------------
    def _sums(self, t, coefficients):
        """``coefficients @ powers of (tau - 1.222)`` for a flat array ``t``."""
        b = _T1 / t - 1.222
        return coefficients @ _POW1.table(b, self.xp), b

    def _flat(self, values):
        a = self.xp.asarray(values, dtype=float)
        return a.reshape(-1), a.shape

    # ---- thermodynamic properties -----------------------------------------------------
    def inside(self, h):
        """True where the enthalpy lies in the liquid range, the ends excluded
        at the top: ``h_min <= h < h_max``."""
        return (h >= self.h_min) & (h < self.h_max)

    def enthalpy(self, t):
        """J/kg at temperature ``t`` (K)."""
        t, shape = self._flat(t)
        s, b = self._sums(t, self._c_tau)
        return (R * _T1 * s[0] / b).reshape(shape)

    def temperature(self, h):
        """K at enthalpy ``h`` (J/kg): the backward equation, then Newton
        steps on the basic equation (:func:`temperature_ph`)."""
        h, shape = self._flat(h)
        return self._temperature(h).reshape(shape)

    def _temperature(self, h):
        t = (self._cb @ _POWB.table(h / _HB + 1.0, self.xp))[0]
        for _ in range(NEWTON_STEPS):
            s, b = self._sums(t, self._c_tau)
            tau = _T1 / t
            # h(T) = R T* gamma_tau and c_p = -R tau^2 gamma_tautau
            t = t + (R * _T1 * s[0] / b - h) * (b * b) / (R * tau * tau * s[1])
        return t

    def density(self, t):
        """kg/m^3 at temperature ``t`` (K)."""
        t, shape = self._flat(t)
        s, _ = self._sums(t, self._c_pi)
        return (_P1 / (R * t * s[0])).reshape(shape)

    def density_at_enthalpy(self, h):
        """kg/m^3 at enthalpy ``h`` (J/kg)."""
        h, shape = self._flat(h)
        t = self._temperature(h)
        s, _ = self._sums(t, self._c_pi)
        return (_P1 / (R * t * s[0])).reshape(shape)

    def properties(self, t) -> dict:
        """The dict of :func:`region1` at temperature ``t`` (K)."""
        t, shape = self._flat(t)
        s, b = self._sums(t, self._c)
        out = _properties(t, _T1 / t, self.pressure / _P1, s[0], s[1], s[2], s[3] / b,
                          s[4] / (b * b), s[5] / b, self.xp)
        return {k: v.reshape(shape) for k, v in out.items()}

    # ---- the state the channel solver needs -------------------------------------------
    def state(self, t) -> WaterState:
        """Density, heat capacity, viscosity, thermal conductivity (with the
        critical enhancement) and Prandtl number at temperature ``t`` (K)."""
        t, shape = self._flat(t)
        return WaterState(*(v.reshape(shape) for v in self._state(t)))

    def state_at_enthalpy(self, h) -> WaterState:
        """The same at enthalpy ``h`` (J/kg)."""
        h, shape = self._flat(h)
        return WaterState(*(v.reshape(shape) for v in self._state(self._temperature(h))))

    def _state(self, t):
        xp = self.xp
        w = _properties(t, _T1 / t, self.pressure / _P1, *self._gamma(t), xp)
        rho = 1.0 / w["v"]
        mu = viscosity(rho, t, xp)
        lam = conductivity(rho, t, xp) + conductivity_enhancement(
            rho, t, w["cp"], w["cv"], w["drho_dp"], mu, xp)
        return t, rho, w["cp"], mu, lam, w["cp"] * mu / lam

    def _gamma(self, t):
        s, b = self._sums(t, self._c)
        return s[0], s[1], s[2], s[3] / b, s[4] / (b * b), s[5] / b

    def stored_energy(self, h, order: int = 32):
        """``U(h)``, J/m^3: the integral of the density over the enthalpy from
        ``h_min``, the energy a volume of coolant stores in the channel model
        (the mass flow of a channel is the same at every height, so what the
        model conserves is ``U`` and not ``rho h``). Gauss-Legendre quadrature
        of ``rho c_p`` over the temperature; with the default order the
        relative error against an adaptive quadrature is below 1e-13 up to
        saturation at 15.5 MPa (1e-12 with order 24)."""
        xp = self.xp
        h, shape = self._flat(h)
        t = self._temperature(h)
        nodes, weights = np.polynomial.legendre.leggauss(int(order))
        half = 0.5 * (t - self.t_min)
        total = xp.zeros_like(t)
        for x, weight in zip(nodes, weights):
            ti = self.t_min + half * (1.0 + float(x))
            s, b = self._sums(ti, self._c_energy)
            tau = _T1 / ti
            # rho c_p = p* / (R T gamma_pi) * (-R tau^2 gamma_tautau)
            total -= float(weight) * (_P1 / ti) * tau * tau * s[1] / (b * b * s[0])
        return (half * total).reshape(shape)
