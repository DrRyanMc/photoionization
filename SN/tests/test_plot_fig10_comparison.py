"""Tests for SN.benchmarks.plot_fig10_comparison."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from SN.benchmarks.plot_fig10_comparison import DATA_DIR, TIMES, load_digitized, plot_comparison

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_load_digitized():
    te = load_digitized(DATA_DIR / 'henis2022_fig10_Te.csv')
    zbar = load_digitized(DATA_DIR / 'henis2022_fig10_Z.csv')
    for data in (te, zbar):
        assert set(data) == set(TIMES)
        for x, _ in data.values():
            assert np.all(np.diff(x) >= 0)

    x, Te = te[1.0]
    assert Te[x == 0.0].item() == pytest.approx(120.0)
    x, Z = zbar[1.0]
    assert Z[x == 0.0].item() == pytest.approx(5.0)


def _write_run(path, M=50):
    x = np.linspace(0.0, 1.0, M)
    times = np.array(TIMES)
    profile = np.array([np.exp(-x/(0.1*t + 0.05)) for t in TIMES])
    np.savez(path, x=x, times=times, zbar=5.0*profile, Te=0.1*profile, n=np.ones((len(TIMES), M)))
    return path


def test_plot_comparison_smoke(tmp_path):
    run_a = _write_run(tmp_path / 'a.npz')
    run_b = _write_run(tmp_path / 'b.npz')
    png = tmp_path / 'fig.png'
    plot_comparison([(run_a, 'run A'), (run_b, 'run B')], png)
    assert png.exists() and png.stat().st_size > 0

    run_cli = _write_run(tmp_path / 'fake.npz')
    cli_png = tmp_path / 'cli.png'
    subprocess.run([sys.executable, '-m', 'SN.benchmarks.plot_fig10_comparison', f'{run_cli}:fake',
                    '--out', str(cli_png)], cwd=REPO_ROOT, check=True)
    assert cli_png.exists() and cli_png.stat().st_size > 0
