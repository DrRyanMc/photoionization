"""Time-dependent source history for the Henis & Salzmann Fig. 10 driver."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from SN import multigroup
from SN.benchmarks.henis2022_fig10 import load_temperature_history, make_source

REPO_ROOT = Path(__file__).resolve().parents[2]
FIG5_CSV = REPO_ROOT / 'docs' / 'data' / 'henis2022_fig5_Teff.csv'


def _edges():
    return multigroup.make_group_edges(0.001, 5.0, 30, 'linear')


def test_load_fig5_history():
    t, T = load_temperature_history(FIG5_CSV)
    assert t[0] == 0.0
    assert np.isclose(T[0], 0.073)
    assert np.isclose(T.max(), 0.175)
    assert np.all(np.diff(t) >= 0.0)


def test_scaled_source_matches_constant_at_peak_and_mid():
    edges = _edges()
    history = load_temperature_history(FIG5_CSV)
    J = make_source(edges, history=history, peak_keV=0.1)

    ref = multigroup.incident_group_current(edges, 0.1)
    mask = ref > 1e-6*ref.sum()
    np.testing.assert_allclose(J(1.0)[mask], ref[mask], rtol=1e-3)

    ref_half = multigroup.incident_group_current(edges, 0.1*153/175)
    np.testing.assert_allclose(J(0.5)[mask], ref_half[mask], rtol=1e-3)


def test_constant_source_equals_incident_current():
    edges = _edges()
    J = make_source(edges)
    ref = multigroup.incident_group_current(edges, 0.1)
    np.testing.assert_array_equal(J(0.0), ref)
    np.testing.assert_array_equal(J(5.0), ref)


def test_total_current_increases_with_temperature():
    edges = _edges()
    J = make_source(edges, history=load_temperature_history(FIG5_CSV), peak_keV=0.1)
    assert J(0.3).sum() < J(0.6).sum()


def test_driver_smoke_with_history(tmp_path):
    out = tmp_path / 'smoke'
    subprocess.run(
        [sys.executable, '-m', 'SN.benchmarks.henis2022_fig10', '--physics', 'pi', '--cells', '20',
         '--dt', '0.05', '--source-history', 'docs/data/henis2022_fig5_Teff.csv',
         '--source-peak-ev', '100', '--out', str(out)],
        cwd=REPO_ROOT, check=True, timeout=600,
        env={**os.environ, 'MPLBACKEND': 'Agg'})
    npz_path = Path(f'{out}.npz')
    assert npz_path.exists()
    with np.load(npz_path) as data:
        assert 'source_t' in data.files and 'source_T_keV' in data.files
        assert data['source_t'][0] == 0.0
        assert np.isclose(data['source_T_keV'].max(), 0.1)
