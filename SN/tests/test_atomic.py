"""Tests for SN.atomic nitrogen rate coefficients against Utils.CrossSectionFunctions.Nitrogen."""
import numpy as np
import pytest

import SN.atomic as atomic
from SN.kinetics import backward_euler_step
from Utils.CrossSectionFunctions import Nitrogen

N = Nitrogen()


def test_rr_coeff_matches_jitclass():
    T_vals = np.logspace(-5, 0, 40)
    got = atomic.rr_coeff(T_vals)
    for m in range(7):
        expected = np.array([N.rr_n(T, m + 1) for T in T_vals])
        np.testing.assert_allclose(got[:, m], expected, rtol=1e-12)


def test_eii_coeff_matches_jitclass():
    T_vals = np.logspace(-5, 0, 40)
    got = atomic.eii_coeff(T_vals)
    for m in range(7):
        expected = np.array([N.sigma_n(T, m) for T in T_vals])
        mask = np.isfinite(expected)
        np.testing.assert_allclose(got[mask, m], expected[mask], rtol=1e-12)


def test_tbr_eii_detailed_balance_log_space():
    T_vals = np.linspace(0.005, 0.5, 60)
    eii = atomic.eii_coeff(T_vals)
    tbr = atomic.tbr_coeff(T_vals)
    saha = atomic.saha_factor(T_vals)
    lhs = np.log(tbr) - np.log(eii)
    rhs = atomic.ETH / T_vals[:, None] - np.log(saha)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-12)


def test_finite_and_nonnegative_everywhere():
    T_vals = np.logspace(-7, 1, 50)
    with np.errstate(all='raise'):
        for fn in (atomic.rr_coeff, atomic.eii_coeff, atomic.tbr_coeff):
            out = fn(T_vals)
            assert np.all(np.isfinite(out))
            assert np.all(out >= 0)
        ratio = atomic.saha_ratio(T_vals, np.full_like(T_vals, 1e21))
        assert np.all(np.isfinite(ratio))
        assert np.all(ratio >= 0)


def test_saha_factor_matches_textbook_quantum_concentration():
    T = np.array([0.1])
    T_K = T / 8.617333262e-8  # keV -> K using CODATA k_B, independent of Constants.py
    n_Q_cm3 = 2.4147e15 * T_K ** 1.5  # textbook n_Q = 2.4147e21 * T[K]^1.5 m^-3 -> cm^-3
    core = atomic.saha_factor(T)[0] / (2 * (atomic.G_STAT[1:] / atomic.G_STAT[:-1]))
    np.testing.assert_allclose(core, n_Q_cm3[0], rtol=1e-3)


def test_saha_equilibrium_matches_kinetics_steady_state():
    ne = 1e21
    dt = 1e12
    for T in (0.02, 0.05, 0.1):
        T_arr = np.array([T])
        ion_rate = ne * atomic.eii_coeff(T_arr)
        rec_rate = ne ** 2 * atomic.tbr_coeff(T_arr)
        n_old = np.zeros((1, 8))
        n_old[0, 0] = 1.0
        n_new = backward_euler_step(n_old, ion_rate, rec_rate, dt)[0]
        expected_ratio = atomic.saha_ratio(T_arr, np.array([ne]))[0]
        # Population fractions below ~1e-6 are within float64 roundoff of the linear
        # solve (8 states can span >15 decades), so a looser threshold than 1e-30
        # is needed for the ratio itself to be numerically meaningful.
        mask = (n_new[:-1] > 1e-6) & (n_new[1:] > 1e-6)
        got_ratio = n_new[1:][mask] / n_new[:-1][mask]
        np.testing.assert_allclose(got_ratio, expected_ratio[mask], rtol=1e-8)


def test_rr_coeff_decreasing_with_temperature():
    T_vals = np.logspace(-3, 0, 30)
    rr = atomic.rr_coeff(T_vals)
    for m in range(7):
        assert np.all(np.diff(rr[:, m]) <= 0)


def test_rr_coeff_order_of_magnitude_N7_to_N6():
    rr = atomic.rr_coeff(np.array([0.1]))[0, 6]
    print(f"\nrr_coeff(T=0.1 keV)[m=6] (N VII -> N VI) = {rr:.6e} cm^3/ns")
    assert 1e-22 < rr < 1e-20
