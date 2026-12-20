"""Tests for SN.sesame: skipped entirely unless SESAME_PATH points at a licensed SESAME ascii2 file."""
import numpy as np
import pytest

from SN import eos
from SN.sesame import mean_ionization, read_table, sesame_path

pytestmark = pytest.mark.skipif(sesame_path() is None, reason="SESAME_PATH not set (or file missing); SESAME data are licensed and not bundled")


def test_table_601_sizes():
    data = read_table(sesame_path(), 25004, 601)
    assert data.size == 5552
    nr, nt = int(round(data[0])), int(round(data[1]))
    assert (nr, nt) == (90, 60)
    assert 2 + nr + nt + nr*nt == data.size


def test_zbar_bounds_and_monotonic_in_T():
    table = mean_ionization(sesame_path(), material=25004)
    assert table.zbar.min() >= 0.0
    assert table.zbar.max() <= 7.0

    rho = 0.0116
    i = np.argmin(np.abs(table.log_rho - np.log10(rho)))
    rho_grid = 10.0**table.log_rho[i]
    T_keV = 10.0**table.log_T_eV/1.0e3  # full native T grid, in keV
    z = table(np.full_like(T_keV, rho_grid), T_keV)
    assert np.all(np.diff(z) >= -1.0e-9)


def test_compare_with_saha_eos():
    table = mean_ionization(sesame_path(), material=25004)
    rho_gcc = 0.0116
    N = 5.0e20  # N atoms/cm^3 (mass per atom 14.0067*1.66054e-24 g -> consistent with rho_gcc)
    T_eV = np.array([3.0, 10.0, 30.0, 50.0, 100.0, 200.0])
    T_keV = T_eV/1.0e3

    _, Z_saha = eos.saha_fractions(N, T_keV)
    Z_sesame = table(np.full_like(T_keV, rho_gcc), T_keV)

    print("\n  T [eV]   Z_saha   Z_sesame   dZ")
    for t, zs, zm in zip(T_eV, Z_saha, Z_sesame):
        print(f"  {t:6.1f}   {zs:6.3f}   {zm:7.3f}   {zm - zs:+6.3f}")

    dZ = np.abs(Z_sesame - Z_saha)
    assert np.all(dZ[T_eV >= 30.0] < 1.0)
