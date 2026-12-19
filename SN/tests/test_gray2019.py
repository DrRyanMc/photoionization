"""Tests for SN.benchmarks.gray2019."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate

import Utils.Constants as Constants
from SN import atomic, kinetics, multigroup
from SN.benchmarks.gray2019 import make_ramp_source, radiation_temperature, ramp_temperature, rate_ratios

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_ramp_temperature():
    assert ramp_temperature(0.0, 0.1, 1.0) == 0.0
    assert ramp_temperature(0.5, 0.1, 1.0) == pytest.approx(0.05)
    assert ramp_temperature(1.0, 0.1, 1.0) == pytest.approx(0.1)
    assert ramp_temperature(2.0, 0.1, 1.0) == pytest.approx(0.1)
    assert ramp_temperature(0.3, 0.1, 0.0) == pytest.approx(0.1)  # ramp_ns = 0 -> constant


def test_make_ramp_source():
    edges = multigroup.make_group_edges(0.001, 5.0, 30, spacing='linear')
    T_peak = 0.1
    J = make_ramp_source(edges, T_peak, ramp_ns=1.0)
    assert np.all(J(0.0) == 0.0)

    J_half = J(0.5)
    J_ref = multigroup.incident_group_current(edges, 0.05)
    mask = J_ref > 1e-6*J_ref.sum()
    rel = np.abs(J_half[mask] - J_ref[mask])/J_ref[mask]
    assert np.all(rel < 1e-3)

    J_scaled = make_ramp_source(edges, T_peak, ramp_ns=1.0, scale=2.0)
    assert np.allclose(J_scaled(0.5), 2.0*J_half)


def test_radiation_temperature():
    """Recover T from phi_g = c*N_g for a fine-group blackbody photon spectrum."""
    T = 0.08  # keV
    edges = np.geomspace(1e-4, 2.0, 2001)
    E_lo, E_hi = edges[:-1], edges[1:]
    E_mid = 0.5*(E_lo + E_hi)

    def integrand(E):
        x = E/T
        return E*E/np.expm1(x) if x < 700 else 0.0

    N = np.array([integrate.quad(integrand, lo, hi, epsabs=0, epsrel=1e-10)[0]
                  for lo, hi in zip(E_lo, E_hi)])
    N *= 8*np.pi/(Constants.h**3*Constants.c**3)
    phi = Constants.c*N

    assert radiation_temperature(phi, E_mid) == pytest.approx(T, rel=5e-3)


def test_rate_ratios():
    """Hand-built 1-cell state: gamma == ne*eii/Gamma exactly; alpha*(beta-1) == gamma (Eq. 6)."""
    n = np.zeros((1, 8))
    n[0, 2], n[0, 3], n[0, 4] = 1e15, 1e13, 1e11  # only N III, N IV, N V populated
    n_total = n.sum()
    T = np.array([0.05])
    sigma_pi = np.full((7, 4), 1e-18)
    phi = np.full((4, 1), 1e20)

    ratios = rate_ratios(n, T, phi, sigma_pi)
    Gamma = kinetics.photoionization_rates(sigma_pi, phi)
    sigma_eii = atomic.eii_coeff(T)
    ne = n @ np.arange(8)
    gamma_expected = ne[:, None]*sigma_eii/Gamma

    populated = (n[:, :-1] >= 1e-12*n_total) & (n[:, 1:] >= 1e-12*n_total)
    assert populated.sum() == 2  # transitions N III->N IV and N IV->N V
    assert np.allclose(ratios['gamma'][populated], gamma_expected[populated])
    assert np.all(np.isnan(ratios['alpha'][~populated]))

    valid = populated & ~np.isnan(ratios['beta'])
    assert np.allclose(ratios['alpha'][valid]*(ratios['beta'][valid] - 1.0), ratios['gamma'][valid])


def test_cli_smoke(tmp_path):
    out = tmp_path / 'tmp'
    subprocess.run([sys.executable, '-m', 'SN.benchmarks.gray2019', '--cells', '10', '--dt', '0.05',
                    '--t-end', '1.0', '--groups', '30', '--sn', '2', '--out', str(out)],
                   cwd=REPO_ROOT, check=True, timeout=600)
    assert out.with_suffix('.png').exists()
    with np.load(f"{out}.npz") as d:
        for key in ('x', 'times', 'zbar', 'Te', 'TR', 'n', 'phi', 'source_t', 'source_T_keV',
                    'args', 'alpha', 'beta', 'gamma'):
            assert key in d.files
        assert d['TR'].shape == (2, 10)  # output times 0.5, 1.0 ns; 10 cells
