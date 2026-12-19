"""
Overlay digitized Henis & Salzmann (2022) Fig. 10 curves on SN results from SN.benchmarks.henis2022_fig10.

Usage: python -m SN.benchmarks.plot_fig10_comparison run1.npz[:label1] [run2.npz[:label2] ...] --out fig.png [--xmax 0.4]
"""
import argparse
import io
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

DATA_DIR = Path(__file__).resolve().parents[2] / 'docs' / 'data'
TIMES = (0.2, 0.4, 0.6, 0.8, 1.0)
TIME_COLORS = ('#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd')


def load_digitized(path):
    """Return {t_ns: (x_cm, value)} from a digitized CSV with '#' comments and a header row."""
    with open(path) as f:
        lines = [line for line in f if line.strip() and not line.lstrip().startswith('#')]
    data = np.loadtxt(io.StringIO(''.join(lines[1:])), delimiter=',', ndmin=2)
    return {float(t): (data[data[:, 0] == t, 1], data[data[:, 0] == t, 2]) for t in np.unique(data[:, 0])}


def load_run(path):
    """Load an SN benchmark .npz; Te is returned in eV (None for runs without the energy equation)."""
    with np.load(path) as d:
        Te = 1e3*d['Te'] if 'Te' in d.files else None
        return {'x': d['x'], 'times': d['times'], 'zbar': d['zbar'], 'Te': Te}


def plot_comparison(runs, out_path, xmax=0.4):
    """Plot one row per (npz_path, label) run against the digitized paper curves."""
    paper_Te = load_digitized(DATA_DIR / 'henis2022_fig10_Te.csv')
    paper_Z = load_digitized(DATA_DIR / 'henis2022_fig10_Z.csv')

    fig, axes = plt.subplots(len(runs), 2, figsize=(10, 3.2*len(runs)), squeeze=False)
    for (path, label), (ax_T, ax_Z) in zip(runs, axes):
        run = load_run(path)
        for ax, paper, sim, ylabel in ((ax_T, paper_Te, run['Te'], 'Te [eV]'),
                                       (ax_Z, paper_Z, run['zbar'], r'$\langle Z\rangle$')):
            for t, color in zip(TIMES, TIME_COLORS):
                if t in paper:
                    x_paper, y_paper = paper[t]
                    ax.plot(x_paper, y_paper, '--o', color=color, markersize=4)
                for k in np.flatnonzero(np.isclose(run['times'], t)):
                    if sim is not None:
                        ax.plot(run['x'], sim[k], '-', color=color)
            ax.set_xlim(0.0, xmax)
            ax.set_xlabel('x [cm]')
            ax.set_ylabel(ylabel)
        ax_T.set_title(label)

    handles = [Line2D([], [], color=c, label=f'{t:.1f} ns') for t, c in zip(TIMES, TIME_COLORS)]
    handles += [Line2D([], [], color='k', ls='--', marker='o', label='paper (digitized)'),
                Line2D([], [], color='k', ls='-', label='SN')]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _parse_run(arg):
    path, sep, label = arg.partition(':')
    return path, label if sep else Path(path).stem


def main(argv=None):
    parser = argparse.ArgumentParser(description='Compare SN results with digitized Henis & Salzmann (2022) Fig. 10.')
    parser.add_argument('runs', nargs='+', metavar='run.npz[:label]')
    parser.add_argument('--out', default='fig10_comparison.png')
    parser.add_argument('--xmax', type=float, default=0.4)
    args = parser.parse_args(argv)
    plot_comparison([_parse_run(r) for r in args.runs], args.out, xmax=args.xmax)


if __name__ == '__main__':
    main()
