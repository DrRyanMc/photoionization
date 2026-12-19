"""Fast tests for SN.benchmarks.convergence_study helpers and one tiny driver smoke run."""
import numpy as np
import pytest

from SN.benchmarks.convergence_study import compare, front_position, observed_order, run_case

TIMES = np.array([0.2, 0.4, 0.6, 0.8, 1.0])


def _profile(M):
    """Return analytic (x, Zbar, Te [keV]) on M cell centers of [0, 1]; the front widens with time."""
    x = (np.arange(M) + 0.5)/M
    s = 0.1*(1.0 + TIMES)[:, None]
    return x, 1.0 + 4.0*np.exp(-x/s), 0.1*np.exp(-x/(2.0*s))


def _write_npz(path, M):
    """Write a driver-format npz of the analytic profile with M cells."""
    x, zbar, Te = _profile(M)
    np.savez(path, x=x, times=TIMES, zbar=zbar, Te=Te, n=np.zeros((len(TIMES), M, 8)),
             source_t=np.array([0.0, TIMES[-1]]), source_T_keV=np.full(2, 0.1))
    return path


def test_front_position():
    """Analytic crossings for step and linear profiles; nan when zbar never drops below the level."""
    x = np.arange(101)/100.0
    assert front_position(x, np.where(x < 0.42, 5.0, 1.0)) == pytest.approx(0.41625)
    assert front_position(x, 4.0 - 2.0*x) == pytest.approx(0.75)
    assert np.isnan(front_position(x, np.full_like(x, 3.0)))


def test_compare_identical_is_zero(tmp_path):
    """Identical runs give zero differences at every output time."""
    a = _write_npz(tmp_path/'a.npz', 50)
    b = _write_npz(tmp_path/'b.npz', 50)
    res = compare(a, b)
    for key in ('max_abs_dZbar', 'relL1_Zbar', 'relL1_Te', 'dx_front'):
        np.testing.assert_array_equal(res[key], 0.0)


def test_compare_interpolates_fine_to_coarse(tmp_path):
    """Coarse (M=50) and fine (M=100) samples of one smooth profile agree to relative L1 below 1e-3."""
    coarse = _write_npz(tmp_path/'coarse.npz', 50)
    fine = _write_npz(tmp_path/'fine.npz', 100)
    res = compare(coarse, fine)
    assert np.all(res['relL1_Zbar'] < 1e-3)
    assert np.all(res['relL1_Te'] < 1e-3)


def test_observed_order():
    """An error ratio of 4 under a factor-2 refinement gives order 2."""
    assert observed_order(4e-2, 1e-2) == pytest.approx(2.0)


def test_run_case_smoke(tmp_path):
    """Tiny PI driver run writes <out>.npz; a second call with the same output is cached."""
    # Budget: 10 cells, 20 steps, PI only; expected well under 60 s.
    npz = run_case(tmp_path/'smoke', cells=10, dt=0.05, extra_args=('--physics', 'pi'))
    assert npz.exists()
    with np.load(npz) as d:
        assert d['zbar'].shape == (len(TIMES), 10)
    mtime = npz.stat().st_mtime_ns
    run_case(tmp_path/'smoke', cells=10, dt=0.05, extra_args=('--physics', 'pi'))
    assert npz.stat().st_mtime_ns == mtime
