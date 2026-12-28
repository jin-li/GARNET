"""Liquid-water properties (garnet.th.water) against the check values that the
IAPWS releases print for the verification of computer programs, and against
the identities a consistent set of properties satisfies.

The check values below are those of the releases, in the units and with the
digits printed there:

* IF97: "Revised Release on the IAPWS Industrial Formulation 1997 for the
  Thermodynamic Properties of Water and Steam" (IAPWS R7-97(2012)), table 5
  (region 1), table 7 (backward equation T(p, h) of region 1), tables 35 and
  36 (saturation line).
* Viscosity: "Release on the IAPWS Formulation 2008 for the Viscosity of
  Ordinary Water Substance" (IAPWS R12-08), table 4 (mu_2 = 1).
* Thermal conductivity: "Release on the IAPWS Formulation 2011 for the
  Thermal Conductivity of Ordinary Water Substance" (IAPWS R15-11), table 4
  (lambda_2 = 0) and, for the critical enhancement in its industrial form, the
  two region-1 points of the verification tables of its section 4.

Provenance: the values, like the coefficients in garnet.th.water, were typed
from memory on 2026-12-25; no copy of the releases was at hand and their
table and section numbers are given as recalled. What speaks for them:
152 coefficients (34 + 20 + 10 of IF97, 25 of the viscosity, 63 of the
conductivity) and 44 check values, typed separately, agree in every printed
digit; the ``iapws`` package (version 1.5.5, an independent typing of the
same releases) computes all 44 values to the printed digits and agrees with
garnet.th.water over the whole range of each formulation (the two optional
tests at the end of this file); and ten of the IF97 values are quoted in
that package's documentation strings. They have still to be compared with
the documents themselves.

A value is compared after rounding to the digits printed, so one wrong digit
of a coefficient that matters at a check point fails the test. A coefficient
that hardly matters at the check points (one of the saturation equations is
an example: a change of 1e-6 moves no printed digit) is caught only by the
comparisons with ``iapws``, which skip when the package is absent.
"""

import numpy as np
import pytest

from garnet.th import water as W


EPS = float(np.finfo(float).eps)


def sig(value, digits):
    """``value`` rounded to ``digits`` significant digits."""
    return float(f"{float(value):.{digits - 1}e}")


def term_sums(p, t):
    """The sums of the absolute values of the terms of ``gamma_tau`` and of
    ``gamma_pi``: what the rounding error of any evaluation of the basic
    equation is proportional to. At the hot end of the range of a
    pressurised-water reactor the terms cancel and the second sum is up to
    500 times ``gamma_pi`` itself."""
    a = 7.1 - p / 16.53e6
    b = 1386.0 / t - 1.222
    terms = list(zip(W._I1, W._J1, W._N1))
    return (sum(abs(n * j) * a ** i * b ** (j - 1) for i, j, n in terms),
            sum(abs(n * i) * a ** max(i - 1, 0) * b ** j for i, j, n in terms))


def assert_equal_to_rounding(p, t, h, v):
    """``h`` and ``v`` against the printed sum (``region1``), within 16 and
    48 units of rounding of the sums of the terms (measured: 1.6 and 5.4)."""
    plain = W.region1(p, t)
    in_tau, in_pi = term_sums(p, t)
    if h is not None:
        assert np.max(np.abs(h - plain["h"]) / (W.R * 1386.0 * in_tau)) < 16.0 * EPS
    if v is not None:
        assert np.max(np.abs(v - plain["v"]) / (W.R * t / 16.53e6 * in_pi)) < 48.0 * EPS


# ---- IF97 region 1, table 5: T (K), p (MPa), then v, h, u, s, cp, w -------------------
TABLE_5 = {
    (300.0, 3.0): dict(v=0.100215168e-2, h=0.115331273e3, u=0.112324818e3,
                       s=0.392294792, cp=0.417301218e1, w=0.150773921e4),
    (300.0, 80.0): dict(v=0.971180894e-3, h=0.184142828e3, u=0.106448356e3,
                        s=0.368563852, cp=0.401008987e1, w=0.163469054e4),
    (500.0, 3.0): dict(v=0.120241800e-2, h=0.975542239e3, u=0.971934985e3,
                       s=0.258041912e1, cp=0.465580682e1, w=0.124071337e4),
}
#: factor from the unit of the table (kJ) to SI
UNIT = dict(v=1.0, h=1e3, u=1e3, s=1e3, cp=1e3, w=1.0)


@pytest.mark.parametrize("state", sorted(TABLE_5))
@pytest.mark.parametrize("one_pressure", (False, True))
def test_region1_reproduces_table_5(state, one_pressure):
    t, p_mpa = state
    got = (W.LiquidWater(p_mpa * 1e6).properties(t) if one_pressure
           else W.region1(p_mpa * 1e6, t))
    for name, printed in TABLE_5[state].items():
        assert sig(got[name] / UNIT[name], 9) == printed, (state, name, float(got[name]))


def test_region1_is_vectorised_over_pressure_and_temperature():
    t = np.array([300.0, 300.0, 500.0])
    p = np.array([3.0e6, 80.0e6, 3.0e6])
    got = W.region1(p, t)
    for i, state in enumerate(((300.0, 3.0), (300.0, 80.0), (500.0, 3.0))):
        for name, printed in TABLE_5[state].items():
            assert sig(got[name][i] / UNIT[name], 9) == printed
    assert sig(W.specific_volume(3e6, 500.0), 9) == 0.120241800e-2
    assert sig(1.0 / W.density(3e6, 500.0), 9) == 0.120241800e-2
    assert sig(W.enthalpy(3e6, 500.0) / 1e3, 9) == 0.975542239e3
    assert sig(W.heat_capacity(3e6, 500.0) / 1e3, 9) == 0.465580682e1


# ---- IF97 table 7: backward equation T(p, h): p (MPa), h (kJ/kg), T (K) ---------------
TABLE_7 = ((3.0, 500.0, 0.391798509e3), (80.0, 500.0, 0.378108626e3),
           (80.0, 1500.0, 0.611041229e3))


@pytest.mark.parametrize("p_mpa, h_kj, printed", TABLE_7)
def test_backward_equation_reproduces_table_7(p_mpa, h_kj, printed):
    assert sig(W.temperature_ph_backward(p_mpa * 1e6, h_kj * 1e3), 9) == printed


def test_backward_equation_is_within_25_mk_of_the_basic_equation():
    """The consistency the release states for the backward equation, over the
    whole of region 1; the largest difference found is the starting error of
    the Newton iteration of temperature_ph."""
    worst = 0.0
    for p in (0.1e6, 1e6, 7e6, 15.5e6, 16.5e6, 30e6, 100e6):
        w = W.LiquidWater(p)
        t = np.linspace(w.t_min, w.t_max, 2001)
        worst = max(worst, float(np.max(np.abs(W.temperature_ph_backward(p, w.enthalpy(t)) - t))))
    print(f"backward equation T(p, h): largest difference {worst * 1e3:.2f} mK")
    assert worst < 0.025


# ---- IF97 tables 35 and 36: the saturation line ---------------------------------------
TABLE_35 = ((300.0, 0.353658941e-2), (500.0, 0.263889776e1), (600.0, 0.123443146e2))    # K, MPa
TABLE_36 = ((0.1, 0.372755919e3), (1.0, 0.453035632e3), (10.0, 0.584149488e3))          # MPa, K


@pytest.mark.parametrize("t, p_mpa", TABLE_35)
def test_saturation_pressure_reproduces_table_35(t, p_mpa):
    assert sig(W.saturation_pressure(t) / 1e6, 9) == p_mpa


@pytest.mark.parametrize("p_mpa, t", TABLE_36)
def test_saturation_temperature_reproduces_table_36(p_mpa, t):
    assert sig(W.saturation_temperature(p_mpa * 1e6), 9) == t


def test_saturation_equations_invert_each_other():
    t = np.linspace(W.T_MIN, W.T_CRITICAL, 501)
    back = W.saturation_temperature(W.saturation_pressure(t))
    assert np.max(np.abs(back - t)) < 1e-9                 # measured 2e-11 K
    assert sig(W.P_SAT_T_MAX / 1e6, 6) == 16.5292           # IF97: p_s(623.15 K) = 16.5292 MPa


# ---- IAPWS 2008, table 4: T (K), rho (kg/m^3), viscosity (micro Pa s) -----------------
VISCOSITY = ((298.15, 998.0, 889.735100), (298.15, 1200.0, 1437.649467),
             (373.15, 1000.0, 307.883622), (433.15, 1.0, 14.538324),
             (433.15, 1000.0, 217.685358), (873.15, 1.0, 32.619287),
             (873.15, 100.0, 35.802262), (873.15, 600.0, 77.430195),
             (1173.15, 1.0, 44.217245), (1173.15, 100.0, 47.640433),
             (1173.15, 400.0, 64.154608))


@pytest.mark.parametrize("t, rho, printed", VISCOSITY)
def test_viscosity_reproduces_table_4(t, rho, printed):
    assert round(float(W.viscosity(rho, t)) * 1e6, 6) == printed


def test_viscosity_is_vectorised():
    t, rho, printed = (np.array(c) for c in zip(*VISCOSITY))
    assert np.array_equal(np.round(W.viscosity(rho, t) * 1e6, 6), printed)


# ---- IAPWS 2011, table 4: T (K), rho (kg/m^3), conductivity (mW/(m K)), lambda_2 = 0 --
CONDUCTIVITY = ((298.15, 0.0, 18.4341883), (298.15, 998.0, 607.712868),
                (298.15, 1200.0, 799.038144), (873.15, 0.0, 79.1034659))


@pytest.mark.parametrize("t, rho, printed", CONDUCTIVITY)
def test_conductivity_without_enhancement_reproduces_table_4(t, rho, printed):
    assert sig(float(W.conductivity(rho, t)) * 1e3, 9) == printed


# ---- IAPWS 2011, section 4, region 1: p (MPa), T (K), conductivity (mW/(m K)) ---------
INDUSTRIAL = ((20.0, 620.0, 0.481485195e3), (50.0, 620.0, 0.545038940e3))


@pytest.mark.parametrize("p_mpa, t, printed", INDUSTRIAL)
def test_conductivity_with_enhancement_reproduces_the_industrial_values(p_mpa, t, printed):
    """Thermodynamic input from IF97 region 1, viscosity from the 2008
    formulation, reference compressibility from table 6 of the release."""
    state = W.LiquidWater(p_mpa * 1e6).state(t)
    assert sig(float(state.conductivity) * 1e3, 9) == printed
    # the same from the functions of (rho, T), and the size of the enhancement
    w = W.region1(p_mpa * 1e6, t)
    rho = 1.0 / w["v"]
    mu = W.viscosity(rho, t)
    plain = W.conductivity(rho, t)
    extra = W.conductivity_enhancement(rho, t, w["cp"], w["cv"], w["drho_dp"], mu)
    assert sig(float(plain + extra) * 1e3, 9) == printed
    assert 0.01 < float(extra / plain) < 0.03
    assert float(state.prandtl) == pytest.approx(float(w["cp"] * mu / (plain + extra)), rel=1e-12)


def test_enhancement_vanishes_far_from_the_critical_point():
    w = W.LiquidWater(15.5e6)
    cold = w.state(np.array([300.0, 400.0]))
    assert np.array_equal(cold.conductivity, W.conductivity(cold.density, cold.temperature))


# ---- consistency of the set -----------------------------------------------------------
PRESSURES = (0.1e6, 7.0e6, 15.5e6, 16.5e6, 17.5e6, 100.0e6)


@pytest.mark.parametrize("p", PRESSURES)
def test_temperature_of_enthalpy_inverts_the_basic_equation(p):
    """T(p, h(p, T)) = T: measured 2e-12 K at the hot end, 3e-13 K elsewhere."""
    w = W.LiquidWater(p)
    t = np.linspace(w.t_min, w.t_max, 5001)
    h = w.enthalpy(t)
    assert np.max(np.abs(w.temperature(h) - t)) < 1e-10
    assert np.max(np.abs(W.temperature_ph(p, h) - t)) < 1e-10
    assert_equal_to_rounding(p, t, h, None)
    assert np.all(np.diff(h) > 0.0)


@pytest.mark.parametrize("p", PRESSURES)
def test_heat_capacity_is_the_derivative_of_the_enthalpy(p):
    w = W.LiquidWater(p)
    t = np.linspace(w.t_min + 1.0, w.t_max - 1.0, 401)
    d = 0.05
    # fourth-order central difference; rounding of h limits it to about 1e-9
    slope = (8.0 * (W.enthalpy(p, t + d) - W.enthalpy(p, t - d))
             - (W.enthalpy(p, t + 2 * d) - W.enthalpy(p, t - 2 * d))) / (12.0 * d)
    assert np.max(np.abs(slope / W.heat_capacity(p, t) - 1.0)) < 1e-9      # measured 5e-11
    assert np.max(np.abs(slope / w.properties(t)["cp"] - 1.0)) < 1e-9


@pytest.mark.parametrize("p", (7.0e6, 15.5e6, 50.0e6))
def test_pressure_derivatives_are_consistent(p):
    """(dh/dp)_T = v - T (dv/dT)_p, and drho_dp is the derivative of the density."""
    t = np.linspace(300.0, 550.0, 26)
    dp, dt = 1.0e3, 0.05
    dh_dp = (W.enthalpy(p + dp, t) - W.enthalpy(p - dp, t)) / (2 * dp)
    dv_dt = (W.specific_volume(p, t + dt) - W.specific_volume(p, t - dt)) / (2 * dt)
    w = W.region1(p, t)
    # the two sides pass through zero near 520 K: compared on the scale of v
    assert np.max(np.abs(dh_dp - (w["v"] - t * dv_dt)) / w["v"]) < 1e-6
    drho = (W.density(p + dp, t) - W.density(p - dp, t)) / (2 * dp)
    assert np.max(np.abs(drho / w["drho_dp"] - 1.0)) < 1e-6
    # c_p - c_v = T v alpha^2 / kappa_T, with both coefficients from the volume
    alpha = dv_dt / w["v"]
    kappa = w["drho_dp"] * w["v"]
    assert np.max(np.abs((w["cp"] - w["cv"]) / (t * w["v"] * alpha ** 2 / kappa) - 1.0)) < 1e-5


@pytest.mark.parametrize("p", PRESSURES)
def test_one_pressure_evaluation_equals_the_printed_sum(p):
    """LiquidWater groups the 34 terms by the power of tau and forms the
    powers by multiplication; region1 is the sum as the release prints it."""
    w = W.LiquidWater(p)
    t = np.linspace(w.t_min, w.t_max, 1001).reshape(7, 143)
    fast, plain = w.properties(t), W.region1(p, t)
    # h, u and s pass through zero near 273.16 K: compared on the scales R T and R
    scale = dict(plain, h=W.R * t, u=W.R * t, s=W.R)
    for name in plain:
        assert fast[name].shape == t.shape
        assert np.max(np.abs(fast[name] - plain[name]) / scale[name]) < 1e-10, name
    assert_equal_to_rounding(p, t, w.enthalpy(t), 1.0 / w.density(t))
    at_h = w.state_at_enthalpy(plain["h"])
    assert np.max(np.abs(at_h.density * plain["v"] - 1.0)) < 1e-12
    assert np.max(np.abs(w.density_at_enthalpy(plain["h"]) * plain["v"] - 1.0)) < 1e-12
    assert np.max(np.abs(at_h.heat_capacity / plain["cp"] - 1.0)) < 1e-10


def test_an_element_does_not_depend_on_its_neighbours():
    """Fixed work for each element: what the bit-equal independence of the
    channels in the solver rests on."""
    w = W.LiquidWater(15.5e6)
    h = np.linspace(1.20e6, 1.60e6, 64)
    other = h.copy()
    other[1::2] = 1.0e6
    a, b = w.state_at_enthalpy(h), w.state_at_enthalpy(other)
    for x, y in zip(a, b):
        assert np.array_equal(x[0::2], y[0::2])


def test_liquid_range():
    w = W.LiquidWater(15.5e6)
    assert w.saturated and w.t_min == 273.15
    assert w.t_max == float(W.saturation_temperature(15.5e6))
    assert sig(w.t_max, 6) == 617.942                      # 344.79 deg C at 15.5 MPa
    assert w.h_max == pytest.approx(float(W.enthalpy(15.5e6, w.t_max)), rel=1e-14)
    assert np.array_equal(w.inside(np.array([w.h_min - 1.0, w.h_min, 1.3e6, w.h_max])),
                          [False, True, True, False])
    high = W.LiquidWater(17.5e6)                           # above p_s(623.15 K): no region 3
    assert not high.saturated and high.t_max == W.T_MAX
    for p in (100.0, 101.0e6):
        with pytest.raises(ValueError, match="outside IF97 region 1"):
            W.LiquidWater(p)


def test_stored_energy_is_the_integral_of_the_density_over_the_enthalpy():
    integrate = pytest.importorskip("scipy.integrate")
    p = 15.5e6
    w = W.LiquidWater(p)
    worst = 0.0
    for t in (280.0, 450.0, 565.15, 600.0, 617.5):
        h = float(w.enthalpy(t))
        # d h = c_p dT at constant pressure
        exact = integrate.quad(lambda x: float(W.density(p, x) * W.heat_capacity(p, x)),
                               w.t_min, t, epsabs=0.0, epsrel=1e-13, limit=200)[0]
        worst = max(worst, abs(float(w.stored_energy(h)) / exact - 1.0))
    assert worst < 1e-12
    assert abs(float(w.stored_energy(w.h_min))) < 1e-3     # J/m^3, of about 1e9
    h = np.array([[1.2e6, 1.3e6], [1.4e6, 1.5e6]])
    u = w.stored_energy(h)
    assert u.shape == h.shape
    # dU/dh = rho
    d = 50.0
    slope = (w.stored_energy(h + d) - w.stored_energy(h - d)) / (2 * d)
    assert np.max(np.abs(slope / w.density_at_enthalpy(h) - 1.0)) < 1e-8


# ---- optional: the iapws package ------------------------------------------------------
def test_against_the_iapws_package_in_the_range_of_a_pwr():
    """500 K to 615 K at 15.5 MPa, every 0.5 K. The package evaluates the same
    formulations (IF97, viscosity 2008, conductivity 2011 with the industrial
    enhancement) from its own copy of the coefficients, one state at a time."""
    iapws = pytest.importorskip("iapws")
    p = 15.5e6
    t = np.linspace(500.0, 615.0, 231)
    w = W.LiquidWater(p)
    mine = w.state(t)
    ref = [iapws.IAPWS97(P=p / 1e6, T=float(v)) for v in t]
    assert all(r.region == 1 for r in ref)
    pairs = dict(
        density=(mine.density, [r.rho for r in ref]),
        enthalpy=(w.enthalpy(t), [r.h * 1e3 for r in ref]),
        heat_capacity=(mine.heat_capacity, [r.cp * 1e3 for r in ref]),
        viscosity=(mine.viscosity, [r.mu for r in ref]),
        conductivity=(mine.conductivity, [r.k for r in ref]),
        prandtl=(mine.prandtl, [r.Prandt for r in ref]),
    )
    worst = {name: float(np.max(np.abs(a / np.array(b) - 1.0))) for name, (a, b) in pairs.items()}
    print("largest relative differences against iapws, 500 K to 615 K at 15.5 MPa:")
    for name, value in worst.items():
        print(f"  {name:14s} {value:.2e}")
    assert max(worst.values()) < 1e-11, worst
    # the saturation line
    sat = iapws.IAPWS97(P=p / 1e6, x=0.0)
    assert abs(w.t_max - sat.T) < 1e-9
    assert abs(w.h_max / (sat.h * 1e3) - 1.0) < 1e-12
    # T(p, h): the package, too, starts from the backward equation and iterates on the
    # basic one, so both return the temperature the enthalpy was computed at
    h = w.enthalpy(t[::23])
    back = np.array([iapws.IAPWS97(P=p / 1e6, h=float(v) / 1e3).T for v in h])
    inverse = max(float(np.max(np.abs(back - t[::23]))),
                  float(np.max(np.abs(back - w.temperature(h)))))
    print(f"  T(p, h)        {inverse:.2e} K")
    assert inverse < 1e-10


def _private(module, name):
    """A function of the package that is not part of its public interface."""
    function = getattr(module, name, None)
    if function is None:
        pytest.skip(f"this version of iapws has no {module.__name__}.{name}")
    return function


def test_the_iapws_package_computes_the_check_values_typed_here():
    """The check values of this file were typed from memory of the releases
    (module docstring). The package is another typing of the same
    formulations: it computes each of the 44 values to the digits printed,
    which speaks for the values and not only for the coefficients."""
    iapws = pytest.importorskip("iapws")
    from iapws import _iapws, iapws97
    backward = _private(iapws97, "_Backward1_T_Ph")
    viscosity, conductivity = _private(_iapws, "_Viscosity"), _private(_iapws, "_ThCond")
    count = 0
    for (t, p_mpa), printed in TABLE_5.items():
        state = iapws.IAPWS97(T=t, P=p_mpa)
        for name, value in printed.items():
            assert sig(getattr(state, name), 9) == value, (t, p_mpa, name)
            count += 1
    for p_mpa, h_kj, printed in TABLE_7:
        assert sig(backward(p_mpa, h_kj), 9) == printed
        count += 1
    for t, p_mpa in TABLE_35:
        assert sig(iapws.IAPWS97(T=t, x=0.0).P, 9) == p_mpa
        count += 1
    for p_mpa, t in TABLE_36:
        assert sig(iapws.IAPWS97(P=p_mpa, x=0.0).T, 9) == t
        count += 1
    for t, rho, printed in VISCOSITY:
        assert round(viscosity(rho, t) * 1e6, 6) == printed
        count += 1
    for t, rho, printed in CONDUCTIVITY:
        assert sig(conductivity(rho, t) * 1e3, 9) == printed
        count += 1
    for p_mpa, t, printed in INDUSTRIAL:
        assert sig(iapws.IAPWS97(P=p_mpa, T=t).k * 1e3, 9) == printed
        count += 1
    assert count == 44


def test_against_the_iapws_package_over_the_whole_range_of_each_formulation():
    """Region 1 from the saturation line to 100 MPa, the saturation line up
    to the critical point, and the transport formulations from 273 K to
    1173 K and 0 to 1200 kg/m^3: every coefficient table against another
    typing of it, also where a pressurised-water reactor does not go. The
    largest differences in the heat capacities and the speed of sound are
    at the hot end near saturation, where the terms of the basic equation
    cancel (module docstring of garnet.th.water)."""
    iapws = pytest.importorskip("iapws")
    from iapws import _iapws, iapws97
    region1, backward = _private(iapws97, "_Region1"), _private(iapws97, "_Backward1_T_Ph")
    p_sat, t_sat = _private(iapws97, "_PSat_T"), _private(iapws97, "_TSat_P")
    viscosity, conductivity = _private(_iapws, "_Viscosity"), _private(_iapws, "_ThCond")
    worst, states = {}, 0

    def note(name, value):
        worst[name] = max(worst.get(name, 0.0), abs(float(value)))

    for t in np.linspace(W.T_MIN, W.T_MAX, 36):
        low = float(W.saturation_pressure(t))
        for p in np.concatenate(([1.0001 * low + 1.0],
                                 np.geomspace(max(1.01 * low, 1.0e3), W.P_MAX, 9))):
            p = min(float(p), W.P_MAX)
            ref, mine = region1(float(t), p / 1e6), W.region1(p, t)
            note("v", mine["v"] / ref["v"] - 1.0)
            note("h", (mine["h"] - ref["h"] * 1e3) / (W.R * t))    # h and s pass through zero
            note("s", (mine["s"] - ref["s"] * 1e3) / W.R)
            note("cp", mine["cp"] / (ref["cp"] * 1e3) - 1.0)
            note("cv", mine["cv"] / (ref["cv"] * 1e3) - 1.0)
            note("w", mine["w"] / ref["w"] - 1.0)
            note("backward equation, K",
                 W.temperature_ph_backward(p, ref["h"] * 1e3) - backward(p / 1e6, ref["h"]))
            state = iapws.IAPWS97(T=float(t), P=p / 1e6)
            if state.region != 1:
                continue
            states += 1
            liquid = W.LiquidWater(p).state(t)
            note("density", liquid.density / state.rho - 1.0)
            note("viscosity of the liquid", liquid.viscosity / state.mu - 1.0)
            note("conductivity of the liquid", liquid.conductivity / state.k - 1.0)
            note("Prandtl number", liquid.prandtl / state.Prandt - 1.0)
    assert states > 300
    for t in np.linspace(W.T_MIN, W.T_CRITICAL, 400):
        note("saturation pressure", W.saturation_pressure(t) / (p_sat(float(t)) * 1e6) - 1.0)
    for p in np.geomspace(611.213, W.P_CRITICAL, 400):
        note("saturation temperature, K", W.saturation_temperature(p) - t_sat(float(p) / 1e6))
    for t in np.linspace(273.15, 1173.15, 46):
        for rho in np.concatenate(([0.0, 1.0e-3, 1.0], np.linspace(10.0, 1200.0, 30))):
            if rho > 0.0:
                note("viscosity", W.viscosity(rho, t) / viscosity(float(rho), float(t)) - 1.0)
            note("conductivity", W.conductivity(rho, t) / conductivity(float(rho), float(t)) - 1.0)
    print("largest differences against iapws over the whole range (relative, or K):")
    for name, value in worst.items():
        print(f"  {name:26s} {value:.2e}")
        loose = name in ("cv", "w") or name.endswith("K")
        assert value < (1e-10 if loose else 1e-11), name


def test_speed_of_sound_out_of_range_is_nan_without_a_warning():
    """Past the validity range of region 1 the expression under the root of the
    speed of sound is negative: the result is NaN and no warning is raised."""
    import warnings
    t = np.linspace(613.15, 1073.15, 47)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for p in (1.0e5, 1.0e7, 1.6e7, 5.0e7):
            out = W.region1(p, t)
            assert np.all(np.isnan(out["w"][t >= 723.15])), p
            # the other properties are still computed, as before
            assert np.all(np.isfinite(out["v"]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inside = W.region1(np.array([1.5e7]), np.array([573.15]))["w"]
    assert np.isfinite(inside).all() and 900.0 < inside[0] < 1100.0   # 966 m/s at 300 C


def test_speed_of_sound_in_range_is_the_root_of_the_unmodified_expression():
    """In range the result is finite and positive over a grid of 1000 points
    (the bit-for-bit comparison with the version before the change was made by
    running both trees, see the report of 2026-12-25)."""
    t = np.linspace(553.15, 613.15, 40)[:, None]
    p = np.linspace(10.0e6, 17.0e6, 25)[None, :]
    w = W.region1(p, t)["w"]
    assert w.size == 1000 and np.all(np.isfinite(w)) and np.all(w > 0.0)
