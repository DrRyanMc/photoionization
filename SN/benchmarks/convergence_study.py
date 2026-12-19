"""Mesh, time-step, and angular convergence study for the Henis & Salzmann Fig. 10 driver.

Usage: python -m SN.benchmarks.convergence_study --kind mesh|dt|angles --outdir DIR [--extra "--recombination split"] [--jobs N]
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONT_LEVEL = 2.5
BASE_CELLS = 400
BASE_DT = 1e-4
MESH_CELLS = (100, 200, 400, 800)
DT_VALUES = (4e-4, 2e-4, 1e-4, 5e-5)
ANGLE_ORDERS = (4, 8, 16)  # the last run is the reference


def run_case(out, cells, dt, extra_args=()):
    """Run the Fig. 10 driver to <out>.npz (skipped if present); return the npz path."""
    out = Path(out).resolve()
    npz = out.with_name(out.name + '.npz')
    if npz.exists():
        return npz
    env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
           'MKL_NUM_THREADS': '1', 'MPLBACKEND': 'Agg'}
    cmd = [sys.executable, '-m', 'SN.benchmarks.henis2022_fig10', '--cells', str(cells),
           '--dt', str(dt), '--out', str(out), *extra_args]
    with open(out.with_name(out.name + '.log'), 'w') as log:
        subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    return npz


def front_position(x, zbar, level=FRONT_LEVEL):
    """Return the first x where zbar drops below level (linear interpolation); nan if never."""
    below = np.flatnonzero(np.asarray(zbar) < level)
    if below.size == 0:
        return np.nan
    i = below[0]
    if i == 0:
        return float(x[0])
    x0, x1 = x[i - 1], x[i]
    z0, z1 = zbar[i - 1], zbar[i]
    return float(x0 + (level - z0)*(x1 - x0)/(z1 - z0))


def _load(path):
    """Read the fields compare() needs from a driver npz."""
    with np.load(path) as d:
        return {k: d[k] for k in ('x', 'times', 'zbar', 'Te')}


def _rel_l1(u, ref, w):
    """Cell-width-weighted relative L1 difference of u from ref."""
    return float(np.sum(w*np.abs(u - ref))/np.sum(w*np.abs(ref)))


def compare(npz_coarse, npz_fine):
    """Per-time differences of a coarse and fine run; the fine run is interpolated onto the coarse centers."""
    c, f = _load(npz_coarse), _load(npz_fine)
    if not np.allclose(c['times'], f['times']):
        raise ValueError('output times differ between runs')
    w = np.gradient(c['x'])
    keys = ('max_abs_dZbar', 'relL1_Zbar', 'relL1_Te', 'x_front_coarse', 'x_front_fine', 'dx_front')
    out = {k: [] for k in keys}
    for zc, zf, Tc, Tf in zip(c['zbar'], f['zbar'], c['Te'], f['Te']):
        zf_c = np.interp(c['x'], f['x'], zf)
        Tf_c = np.interp(c['x'], f['x'], Tf)
        xc = front_position(c['x'], zc)
        xf = front_position(f['x'], zf)
        out['max_abs_dZbar'].append(np.max(np.abs(zc - zf_c)))
        out['relL1_Zbar'].append(_rel_l1(zc, zf_c, w))
        out['relL1_Te'].append(_rel_l1(Tc, Tf_c, w))
        out['x_front_coarse'].append(xc)
        out['x_front_fine'].append(xf)
        out['dx_front'].append(xf - xc)
    result = {k: np.array(v) for k, v in out.items()}
    result['times'] = c['times']
    return result


def observed_order(e_coarse, e_mid):
    """Return the observed convergence order log2(e_coarse/e_mid) for a refinement factor of 2."""
    return np.log2(np.asarray(e_coarse)/np.asarray(e_mid))


def _plan(kind, extra):
    """Return [(label, cells, dt, extra_args)] for each run of a study kind; the reference is last."""
    if kind == 'mesh':
        return [(f'cells{c}', c, BASE_DT, extra) for c in MESH_CELLS]
    if kind == 'dt':
        return [(f'dt{d:g}', BASE_CELLS, d, extra) for d in DT_VALUES]
    return [('beam', BASE_CELLS, BASE_DT, extra)] + [
        (f'iso{n}', BASE_CELLS, BASE_DT, (*extra, '--isotropic', str(n))) for n in ANGLE_ORDERS]


def _print_rows(rows, times):
    """Print per-time comparison rows."""
    print(f"{'pair':<22}{'t [ns]':>8}{'relL1 Zbar':>13}{'relL1 Te':>12}{'dx_front [cm]':>16}")
    for name, c in rows.items():
        for i, t in enumerate(times):
            print(f"{name:<22}{t:>8.1f}{c['relL1_Zbar'][i]:>13.3e}{c['relL1_Te'][i]:>12.3e}"
                  f"{c['dx_front'][i]:>16.4e}")


def _jsonable(results):
    """Convert compare() results to plain lists for JSON."""
    return {name: {k: np.asarray(v).tolist() for k, v in c.items()} for name, c in results.items()}


def main(argv=None):
    """Run one study kind (cached), print comparison tables, and write <kind>_summary.json."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--kind', choices=('mesh', 'dt', 'angles'), required=True)
    p.add_argument('--outdir', required=True)
    p.add_argument('--extra', default='', help='driver options added to every run, e.g. "--recombination split"')
    p.add_argument('--jobs', type=int, default=1, help='concurrent driver runs')
    args = p.parse_args(argv)

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    plan = _plan(args.kind, tuple(shlex.split(args.extra)))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_case, outdir/f'{args.kind}_{label}', cells, dt, extra)
                   for label, cells, dt, extra in plan]
        runs = {label: f.result() for (label, *_), f in zip(plan, futures)}

    labels = list(runs)
    ref = labels[-1]
    to_ref = {lab: compare(runs[lab], runs[ref]) for lab in labels[:-1]}
    if args.kind == 'angles':
        pairs = {f'{lab} vs {ref}': c for lab, c in to_ref.items()}
    else:
        pairs = {f'{a} vs {b}': compare(runs[a], runs[b]) for a, b in zip(labels[:-1], labels[1:])}
    orders = {}
    if args.kind != 'angles':
        for a, b in zip(labels[:-2], labels[1:-1]):
            orders[f'{a}/{b}'] = {m: observed_order(to_ref[a][m], to_ref[b][m]).tolist()
                                  for m in ('relL1_Zbar', 'relL1_Te')}

    times = to_ref[labels[0]]['times']
    print(f'reference: {ref}')
    _print_rows(pairs, times)
    for name, o in orders.items():
        print(f'observed order {name} (per output time): '
              f"Zbar [{', '.join(f'{v:.2f}' for v in o['relL1_Zbar'])}]  "
              f"Te [{', '.join(f'{v:.2f}' for v in o['relL1_Te'])}]")
    if args.kind == 'angles':
        print('note: beam is a different physical model; these differences are not a convergence sequence')

    summary = {'kind': args.kind, 'extra': args.extra, 'reference': ref, 'times': times.tolist(),
               'runs': {lab: str(path) for lab, path in runs.items()},
               'pairs': _jsonable(pairs), 'to_reference': _jsonable(to_ref), 'observed_order': orders}
    (outdir/f'{args.kind}_summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
