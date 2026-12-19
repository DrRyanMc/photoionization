"""Fast, simulation-free tests for SN/benchmarks/gray2019_params.py."""
import csv
import json

import numpy as np
import pytest

from SN.benchmarks import gray2019_params as gp

M = 50
TIMES_NS = np.array([0.5, 1.0, 2.0, 3.0])
IDX_PEAK = 30
DX = 1.0 / M  # cm


def _make_synthetic_npz(path):
    """Build a (M=50)-cell, 4-time synthetic run with known peak locations/values.

    n[:, :, m] for m in (2, 4, 5) peaks at cell IDX_PEAK (used by transitions NII-NIII,
    NIV-NV, NV-NVI via TRANSITIONS = {1: NII-NIII, 3: NIV-NV, 4: NV-NVI} -> n[:, i+1]).
    alpha/beta/gamma are NaN everywhere except at IDX_PEAK for one (time, transition) each,
    with NII-NIII left NaN at t=3 ns to exercise the NaN -> +inf mapping.
    zbar(t, x) = 2.5 + S*(x_front(t) - x) crosses 2.5 exactly at x_front(t)[mm] = t[ns],
    so x(zbar=2.5) and the 2-3 ns front speed are known analytically (1 mm, 2 mm, 3 mm, 1 mm/ns).
    """
    x = (np.arange(M) + 0.5) * DX  # cm

    peak = np.clip(1.0 - 0.1 * np.abs(np.arange(M) - IDX_PEAK), 0.0, None)
    n = np.zeros((4, M, 8))
    for m in (2, 4, 5):
        n[:, :, m] = peak

    alpha = np.full((4, M, 7), np.nan)
    beta = np.full((4, M, 7), np.nan)
    gamma = np.full((4, M, 7), np.nan)
    alpha[0, IDX_PEAK, 1], beta[0, IDX_PEAK, 1], gamma[0, IDX_PEAK, 1] = 10.0, 2.5, 0.1      # NII-NIII @0.5ns
    alpha[1, IDX_PEAK, 3], beta[1, IDX_PEAK, 3], gamma[1, IDX_PEAK, 3] = 1.0, 1.5, 1.0       # NIV-NV   @1ns
    alpha[2, IDX_PEAK, 4], beta[2, IDX_PEAK, 4], gamma[2, IDX_PEAK, 4] = 1000.0, 2.8, 0.001   # NV-NVI   @2ns
    # alpha/beta/gamma[3, IDX_PEAK, 1] (NII-NIII @3ns) left NaN: unpopulated.

    S = 20.0  # 1/cm
    x_front_cm = TIMES_NS / 10.0  # x_front[mm] = t[ns] by construction
    zbar = 2.5 + S * (x_front_cm[:, None] - x[None, :])

    Te = np.full((4, M), 0.05)
    TR = np.full((4, M), 0.08)
    args = json.dumps({'density': 4.3e20, 't_peak_ev': 100.0})

    np.savez(path, x=x, times=TIMES_NS, zbar=zbar, Te=Te, TR=TR, n=n,
             alpha=alpha, beta=beta, gamma=gamma, args=args)
    return path


def test_to_bins_log10_edges_inf_negatives():
    vals = np.array([-100.0, -2.0, -1.2, -0.4, 0.0, 0.4, 1.2, 2.0, 100.0, np.inf, np.nan])
    expected = np.array([0, 0, 1, 2, 2, 3, 4, 4, 4, 4, 4])
    np.testing.assert_array_equal(gp.to_bins(vals, 'log10_alpha'), expected)
    np.testing.assert_array_equal(gp.to_bins(vals, 'log10_gamma'), expected)


def test_to_bins_beta_edges_inf_negatives():
    vals = np.array([0.0, 1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 5.0, np.nan, np.inf])
    expected = np.array([0, 0, 1, 2, 3, 4, 4, 4, 4, 4])
    np.testing.assert_array_equal(gp.to_bins(vals, 'beta'), expected)


def test_load_paper_shapes_and_counts():
    for figure in (9, 10):
        paper = gp.load_paper(gp.DATA_DIR / f'gray2019_fig{figure}_rates.csv')
        assert len(paper) == 15
        assert {case for case, _ in paper} == set(gp.FIG_CASES[figure])
        assert {quantity for _, quantity in paper} == set(gp.QUANTITIES)
        for grid in paper.values():
            assert grid.shape == (3, 4)
            assert grid.dtype.kind in 'iu'
            assert ((grid >= 0) & (grid <= 4)).all()


def test_load_paper_100ev_nv_nvi_top_left_matches_csv():
    path = gp.DATA_DIR / 'gray2019_fig9_rates.csv'
    with open(path) as f:
        reader = csv.DictReader(line for line in f if line.strip() and not line.lstrip().startswith('#'))
        row = next(r for r in reader if r['case'] == '100eV' and r['quantity'] == 'log10_alpha'
                   and r['transition'] == 'NV-NVI' and float(r['t_ns']) == 0.5)
    expected_bin = int(gp.to_bins(np.array(float(row['value'])), 'log10_alpha'))
    assert expected_bin == 4  # top/blue bin, per the digitized CSV value itself (not assumed)

    paper = gp.load_paper(path)
    assert paper[('100eV', 'log10_alpha')][0, 0] == expected_bin


def test_sim_grid_known_peaks_and_nan_to_inf(tmp_path):
    grids = gp.sim_grid(_make_synthetic_npz(tmp_path / 'synthetic.npz'))

    assert grids['log10_alpha'][2, 0] == pytest.approx(1.0)   # NII-NIII @0.5ns: log10(10)
    assert grids['beta'][2, 0] == pytest.approx(2.5)
    assert grids['log10_gamma'][2, 0] == pytest.approx(-1.0)  # log10(0.1)

    assert grids['log10_alpha'][1, 1] == pytest.approx(0.0)   # NIV-NV @1ns: log10(1)
    assert grids['beta'][1, 1] == pytest.approx(1.5)
    assert grids['log10_gamma'][1, 1] == pytest.approx(0.0)

    assert grids['log10_alpha'][0, 2] == pytest.approx(3.0)   # NV-NVI @2ns: log10(1000)
    assert grids['beta'][0, 2] == pytest.approx(2.8)
    assert grids['log10_gamma'][0, 2] == pytest.approx(-3.0)  # log10(0.001)

    assert np.isinf(grids['log10_alpha'][2, 3])  # NII-NIII @3ns: unpopulated -> +inf
    assert np.isinf(grids['beta'][2, 3])
    assert np.isinf(grids['log10_gamma'][2, 3])


def test_front_metrics_known_position_and_speed(tmp_path):
    m = gp.front_metrics(_make_synthetic_npz(tmp_path / 'synthetic.npz'))
    half_cell_mm = 0.5 * 10 * DX

    assert m['x1_mm'] == pytest.approx(1.0, abs=half_cell_mm)
    assert m['x2_mm'] == pytest.approx(2.0, abs=half_cell_mm)
    assert m['x3_mm'] == pytest.approx(3.0, abs=half_cell_mm)
    assert m['speed_mm_per_ns'] == pytest.approx(1.0, abs=2 * half_cell_mm)
    assert m['density'] == pytest.approx(4.3e20)
    assert m['t_peak_ev'] == pytest.approx(100.0)


def test_plot_comparison_runs_and_saves_png(tmp_path, monkeypatch):
    path = _make_synthetic_npz(tmp_path / 'synthetic.npz')
    for case in gp.FIG_CASES[9]:
        monkeypatch.setitem(gp.FIG_RUNS[9], case, path)

    out_png = tmp_path / 'fig9_comparison.png'
    agreements = gp.plot_comparison(9, out_png)

    assert out_png.exists() and out_png.stat().st_size > 0
    assert set(agreements) == set(gp.QUANTITIES)
    for exact, within1 in agreements.values():
        assert 0.0 <= exact <= 1.0
        assert exact <= within1 <= 1.0
