"""
Gray et al. (2019) Phys. Plasmas 26, 052901, Figs. 9 & 10: colour-binned rate-ratio
(alpha/beta/gamma, Eqs. 4-6) maps vs. peak drive temperature (Fig. 9, 10 atm) and
nitrogen pressure (Fig. 10, 100 eV). Compares our runs (SN.benchmarks.gray2019)
against the digitized figures in docs/data/gray2019_fig{9,10}_rates.csv.

Usage: python -m SN.benchmarks.gray2019_params [--fig 9|10|all] [--outdir DIR]
"""
import argparse
import csv
import json
import os
from pathlib import Path

# Threaded BLAS slows the small per-step matrix products; set before numpy loads.
for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from SN.benchmarks.gray2019 import peak_rate_ratios

DATA_DIR = Path(__file__).resolve().parents[2] / 'docs' / 'data'

# Column i of n/alpha/beta/gamma is the transition between charge states i and i+1.
TRANSITIONS = {'NII-NIII': 1, 'NIV-NV': 3, 'NV-NVI': 4}
TIMES = (0.5, 1.0, 2.0, 3.0)
QUANTITIES = ('log10_alpha', 'beta', 'log10_gamma')
# Row order (top -> bottom) matching the Gray figures, and their y-axis labels.
ROW_TRANSITIONS = ('NV-NVI', 'NIV-NV', 'NII-NIII')
ROW_LABELS = ('N VI\u2192N V', 'N V\u2192N IV', 'N III\u2192N II')

BIN_EDGES = {
    'log10_alpha': (-2.0, -1.2, -0.4, 0.4, 1.2, 2.0),
    'log10_gamma': (-2.0, -1.2, -0.4, 0.4, 1.2, 2.0),
    'beta': (1.0, 1.4, 1.8, 2.2, 2.6, 3.0),
}
COLORS = ('red', 'yellow', '#00ff00', 'cyan', 'blue')

# Nominal run (10 atm, 100 eV) serves as both the '100eV' case of Fig. 9 and the
# '10atm' case of Fig. 10.
SN_PARAMS_DIR = Path('/tmp/sn_params')
NOMINAL_RUN = Path('/tmp/sn_gray/split_s1.npz')

FIG_CASES = {9: ('80eV', '90eV', '100eV', '120eV', '140eV'),
             10: ('2.5atm', '5atm', '10atm', '20atm', '40atm')}

FIG_RUNS = {
    9: {'80eV': SN_PARAMS_DIR / 'T80.npz', '90eV': SN_PARAMS_DIR / 'T90.npz',
        '100eV': NOMINAL_RUN, '120eV': SN_PARAMS_DIR / 'T120.npz',
        '140eV': SN_PARAMS_DIR / 'T140.npz'},
    10: {'2.5atm': SN_PARAMS_DIR / 'P2.5.npz', '5atm': SN_PARAMS_DIR / 'P5.npz',
         '10atm': NOMINAL_RUN, '20atm': SN_PARAMS_DIR / 'P20.npz',
         '40atm': SN_PARAMS_DIR / 'P40.npz'},
}

FRONT_CASES = (
    ('80eV', FIG_RUNS[9]['80eV']), ('90eV', FIG_RUNS[9]['90eV']),
    ('100eV/10atm', NOMINAL_RUN), ('120eV', FIG_RUNS[9]['120eV']), ('140eV', FIG_RUNS[9]['140eV']),
    ('2.5atm', FIG_RUNS[10]['2.5atm']), ('5atm', FIG_RUNS[10]['5atm']),
    ('20atm', FIG_RUNS[10]['20atm']), ('40atm', FIG_RUNS[10]['40atm']),
)


def _nearest_index(values, target):
    """Return the index of the entry of `values` closest to `target`."""
    return int(np.argmin(np.abs(np.asarray(values, dtype=float) - target)))


def to_bins(values, quantity):
    """Return the 0..4 bin index of `values` (array-like) for `quantity`, clipping out-of-range
    values to the end bins; NaN is treated as +inf (Gray's convention for unpopulated states)."""
    edges = np.asarray(BIN_EDGES[quantity], dtype=float)
    values = np.asarray(values, dtype=float)
    filled = np.where(np.isnan(values), np.inf, values)
    bins = np.digitize(filled, edges[1:-1])
    return np.clip(bins, 0, len(edges) - 2).astype(int)


def load_paper(path):
    """Return {(case, quantity): (3,4) int bin array} digitized from a Fig. 9/10 CSV.

    Rows are ordered NV-NVI (top), NIV-NV, NII-NIII (bottom); columns are TIMES.
    """
    with open(path) as f:
        lines = [line for line in f if line.strip() and not line.lstrip().startswith('#')]
    reader = csv.DictReader(lines)
    raw = {}
    for row in reader:
        key = (row['case'], row['quantity'])
        grid = raw.setdefault(key, np.full((len(ROW_TRANSITIONS), len(TIMES)), np.nan))
        r = ROW_TRANSITIONS.index(row['transition'])
        c = _nearest_index(TIMES, float(row['t_ns']))
        grid[r, c] = float(row['value'])
    return {key: to_bins(grid, key[1]) for key, grid in raw.items()}


def sim_grid(npz_path):
    """Return {quantity: (3,4) array} of log10(alpha)/beta/log10(gamma) at the peak of each
    transition, at the stored time nearest each entry of TIMES; NaN (unpopulated) -> +inf."""
    d = np.load(npz_path, allow_pickle=True)
    x, times, n = d['x'], d['times'], d['n']
    alpha, beta, gamma = d['alpha'], d['beta'], d['gamma']
    grids = {q: np.full((len(ROW_TRANSITIONS), len(TIMES)), np.nan) for q in QUANTITIES}
    for c, t in enumerate(TIMES):
        ti = _nearest_index(times, t)
        ratios = {'alpha': alpha[ti], 'beta': beta[ti], 'gamma': gamma[ti]}
        peaks = peak_rate_ratios(x, n[ti], ratios)
        for r, transition in enumerate(ROW_TRANSITIONS):
            i = TRANSITIONS[transition]
            a, b, g = peaks['alpha'][i], peaks['beta'][i], peaks['gamma'][i]
            grids['log10_alpha'][r, c] = np.inf if np.isnan(a) else np.log10(a)
            grids['beta'][r, c] = np.inf if np.isnan(b) else b
            grids['log10_gamma'][r, c] = np.inf if np.isnan(g) else np.log10(g)
    return grids


def _front_position(x_mm, zbar):
    """Return x [mm] where zbar crosses 2.5, linearly interpolated between the first cell with
    zbar < 2.5 and its (source-side) neighbour; NaN if zbar never drops below 2.5."""
    below = zbar < 2.5
    if not below.any():
        return float('nan')
    i = int(np.argmax(below))
    if i == 0:
        return float(x_mm[0])
    x0, x1 = x_mm[i - 1], x_mm[i]
    z0, z1 = zbar[i - 1], zbar[i]
    w = (2.5 - z0) / (z1 - z0)
    return float(x0 + w * (x1 - x0))


def front_metrics(npz_path):
    """Return front-position/speed and Gray/Drake photon-flux diagnostics for one run."""
    d = np.load(npz_path, allow_pickle=True)
    x_mm = 10.0 * d['x']
    times = np.asarray(d['times'])
    zbar, Te, TR = d['zbar'], d['Te'], d['TR']
    args = json.loads(str(d['args']))

    idx = {t: _nearest_index(times, t) for t in (1.0, 2.0, 3.0)}
    x_front = {t: _front_position(x_mm, zbar[idx[t]]) for t in (1.0, 2.0, 3.0)}
    speed = (x_front[3.0] - x_front[2.0]) / (3.0 - 2.0)

    i3 = idx[3.0]
    density = float(args['density'])
    t_peak_ev = float(args['t_peak_ev'])
    F = 2.36e23 * t_peak_ev**3  # Gray/Drake photon-flux estimate, cm^-2 s^-1
    v_F_mm_per_ns = (F / density) * 1e-8  # cm/s -> mm/ns

    return {
        'x1_mm': x_front[1.0], 'x2_mm': x_front[2.0], 'x3_mm': x_front[3.0],
        'speed_mm_per_ns': speed, 'Te0_eV': 1e3 * float(Te[i3, 0]), 'TR0_eV': 1e3 * float(TR[i3, 0]),
        'density': density, 't_peak_ev': t_peak_ev, 'F': F, 'v_F_mm_per_ns': v_F_mm_per_ns,
        'ratio': speed / v_F_mm_per_ns if v_F_mm_per_ns else float('nan'),
    }


def bin_agreement(paper, sim):
    """Return (fraction exact bin match, fraction within one bin) between two bin-index arrays."""
    diff = np.abs(np.asarray(paper) - np.asarray(sim))
    return float(np.mean(diff == 0)), float(np.mean(diff <= 1))


def plot_comparison(figure, out_png):
    """Save a Gray-digitized-vs-SN colour-binned comparison for `figure` in {9, 10}; return
    {quantity: (exact_fraction, within_one_fraction)} over the cases with an available run."""
    paper = load_paper(DATA_DIR / f'gray2019_fig{figure}_rates.csv')
    cases = FIG_CASES[figure]
    runs = FIG_RUNS[figure]
    n_t = len(TIMES)

    cmap = ListedColormap(list(COLORS)).with_extremes(bad='#808080')
    norm = BoundaryNorm(np.arange(-0.5, 5.5, 1.0), cmap.N)

    fig, axes = plt.subplots(3, 2, figsize=(14, 7.5))
    agreements = {}
    for row, quantity in enumerate(QUANTITIES):
        paper_blocks, sn_blocks, mask_blocks = [], [], []
        avail_paper, avail_sn = [], []
        for case in cases:
            paper_blocks.append(paper[(case, quantity)])
            path = runs.get(case)
            if path is not None and Path(path).exists():
                bins = to_bins(sim_grid(path)[quantity], quantity)
                sn_blocks.append(bins)
                mask_blocks.append(np.zeros_like(bins, dtype=bool))
                avail_paper.append(paper[(case, quantity)])
                avail_sn.append(bins)
            else:
                print(f"note: missing SN run for figure {figure} case {case}; drawing grey")
                sn_blocks.append(np.zeros((len(ROW_TRANSITIONS), n_t), dtype=int))
                mask_blocks.append(np.ones((len(ROW_TRANSITIONS), n_t), dtype=bool))

        paper_row = np.concatenate(paper_blocks, axis=1)
        sn_row = np.ma.array(np.concatenate(sn_blocks, axis=1), mask=np.concatenate(mask_blocks, axis=1))
        if avail_sn:
            agreements[quantity] = bin_agreement(np.concatenate(avail_paper, axis=1), np.concatenate(avail_sn, axis=1))
        else:
            agreements[quantity] = (float('nan'), float('nan'))
        exact, within1 = agreements[quantity]

        ax_p, ax_s = axes[row]
        ax_p.imshow(paper_row, cmap=cmap, norm=norm, aspect='auto', interpolation='none')
        ax_s.imshow(sn_row, cmap=cmap, norm=norm, aspect='auto', interpolation='none')

        centers = [i * n_t + (n_t - 1) / 2 for i in range(len(cases))]
        ax_p.set_xticks(centers)
        ax_p.set_xticklabels(cases)
        ax_p.xaxis.set_ticks_position('top')
        ax_p.xaxis.set_label_position('top')
        ax_s.set_xticks(np.arange(len(cases) * n_t))
        ax_s.set_xticklabels([f"{t:g}" for _ in cases for t in TIMES], fontsize=7)

        for ax in (ax_p, ax_s):
            ax.set_yticks(range(len(ROW_LABELS)))
            ax.set_yticklabels(ROW_LABELS)
            for k in range(1, len(cases)):
                ax.axvline(k * n_t - 0.5, color='black', linewidth=1)

        ax_p.set_title(f"{quantity} \u2014 Gray (Fig. {figure}) digitized")
        ax_s.set_title(f"{quantity} \u2014 SN (bin-exact {exact:.2f}, within-one {within1:.2f})")

    fig.suptitle(f"Gray et al. 2019, Fig. {figure} comparison")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return agreements


FRONT_METRICS_HEADER = ('case', 'density[cm^-3]', 'T_peak[eV]', 'x@1ns[mm]', 'x@2ns[mm]', 'x@3ns[mm]',
                        'speed[mm/ns]', 'v_F[mm/ns]', 'ratio', 'Te0@3ns[eV]', 'TR0@3ns[eV]')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fig', choices=('9', '10', 'all'), default='all')
    parser.add_argument('--outdir', default=str(SN_PARAMS_DIR))
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    figures = (9, 10) if args.fig == 'all' else (int(args.fig),)
    for figure in figures:
        out_png = outdir / f'fig{figure}_comparison.png'
        agreements = plot_comparison(figure, out_png)
        print(f"\nFigure {figure} -> {out_png}")
        for quantity, (exact, within1) in agreements.items():
            print(f"  {quantity}: bin-exact={exact:.2f}, within-one={within1:.2f}")

    print("\nFront metrics:")
    print("  " + "  ".join(FRONT_METRICS_HEADER))
    rows = []
    for label, path in FRONT_CASES:
        if not Path(path).exists():
            print(f"  note: skipping {label}: run not found at {path}")
            continue
        m = front_metrics(path)
        row = (label, m['density'], m['t_peak_ev'], m['x1_mm'], m['x2_mm'], m['x3_mm'],
               m['speed_mm_per_ns'], m['v_F_mm_per_ns'], m['ratio'], m['Te0_eV'], m['TR0_eV'])
        rows.append(row)
        print("  " + "  ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in row))

    csv_path = outdir / 'front_metrics.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(FRONT_METRICS_HEADER)
        writer.writerows(rows)
    print(f"\nSaved front-metrics table to {csv_path}")


if __name__ == '__main__':
    main()
