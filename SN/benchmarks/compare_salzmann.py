"""
Compare SN.photoionization.PIFrontSolver with the independent Henis & Salzmann (2022)
reference implementation (SN.benchmarks.salzmann_reference) on the Fig. 10 problem
(paper_group_edges, 340 groups; 100 eV blackbody; nitrogen at 4.3e20 cm^-3).

Usage: python -m SN.benchmarks.compare_salzmann [--cells 400] [--dt 1e-4] [--t-end 1.0]
                                                 [--length 1.0] [--out compare_salzmann]

Smoke-test only with a short run, e.g. --t-end 0.02 --cells 100; the full 1 ns, 400-cell
case is expensive and not meant to be run casually.
"""
import argparse
import os

# Threaded BLAS slows the small per-step matrix products; set before numpy loads.
for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import Utils.CrossSectionFunctions as xsf
from SN import kinetics, multigroup, quadrature
from SN.benchmarks.salzmann_reference import run_reference
from SN.photoionization import PIFrontSolver

T_SOURCE = 0.1
N_ATOM = 4.3e20
OUTPUT_TIMES = (0.2, 0.4, 0.6, 0.8, 1.0)
TE_INITIAL = 1e-5  # keV; not given in the paper
TIME_COLORS = ('#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cells', type=int, default=400)
    parser.add_argument('--dt', type=float, default=1e-4)
    parser.add_argument('--t-end', type=float, default=1.0)
    parser.add_argument('--length', type=float, default=1.0)
    parser.add_argument('--out', default='compare_salzmann')
    args = parser.parse_args()

    output_times = tuple(t for t in OUTPUT_TIMES if t <= args.t_end)
    if not output_times or output_times[-1] < args.t_end:
        output_times = output_times + (args.t_end,)

    group_edges = multigroup.paper_group_edges()
    sigma_pi = multigroup.group_cross_sections(group_edges, xsf.Nitrogen())
    group_energy = 0.5*(group_edges[:-1] + group_edges[1:])
    J = multigroup.incident_group_current(group_edges, T_SOURCE)
    mu, w = quadrature.beam()
    edges = np.linspace(0.0, args.length, args.cells + 1)
    x = 0.5*(edges[:-1] + edges[1:])

    solver = PIFrontSolver(edges, sigma_pi, N_ATOM, lambda t: J, mu, w, args.dt,
                            group_energy=group_energy, Te0=TE_INITIAL, processes=('rr',),
                            c=1e8, tol=1e-10)
    snaps_sn = solver.run(args.t_end, output_times)

    ref = run_reference(edges, sigma_pi, group_energy, lambda t: J, N_ATOM, args.dt, args.t_end,
                         Te0=TE_INITIAL, processes=('rr',), output_times=output_times)
    snaps_ref = ref['snapshots']

    h = np.diff(edges)
    zbar_sn, Te_sn, zbar_ref, Te_ref = {}, {}, {}, {}
    print(f"{'t [ns]':>8}  {'d_Z (L1 rel)':>14}  {'d_Te (L1 rel)':>14}")
    for t in output_times:
        n_sn, _, T_sn = snaps_sn[t]
        n_ref, T_ref = snaps_ref[t]
        zbar_sn[t], Te_sn[t] = kinetics.mean_charge(n_sn), T_sn
        zbar_ref[t], Te_ref[t] = kinetics.mean_charge(n_ref), T_ref

        dZ = np.sum(h*np.abs(zbar_sn[t] - zbar_ref[t]))/np.sum(h*np.abs(zbar_ref[t]))
        dT = np.sum(h*np.abs(Te_sn[t] - Te_ref[t]))/np.sum(h*np.abs(Te_ref[t]))
        print(f"{t:8.2f}  {dZ:14.4e}  {dT:14.4e}")

    fig, (ax_T, ax_Z) = plt.subplots(1, 2, figsize=(10, 4))
    for t, color in zip(output_times, TIME_COLORS):
        ax_T.plot(x, 1e3*Te_sn[t], '-', color=color, label=f"{t:.1f} ns")
        ax_T.plot(x, 1e3*Te_ref[t], '--', color=color)
        ax_Z.plot(x, zbar_sn[t], '-', color=color, label=f"{t:.1f} ns")
        ax_Z.plot(x, zbar_ref[t], '--', color=color)
    for ax, label in ((ax_T, 'Te [eV]'), (ax_Z, r'$\langle Z\rangle$')):
        ax.set_xlim(0, 0.4)
        ax.set_xlabel('x [cm]')
        ax.set_ylabel(label)
    ax_Z.legend()
    fig.tight_layout()
    fig.savefig(f"{args.out}.png", dpi=150)

    np.savez(f"{args.out}.npz", x=x, times=np.array(output_times),
             zbar_sn=np.array([zbar_sn[t] for t in output_times]),
             Te_sn=np.array([Te_sn[t] for t in output_times]),
             zbar_ref=np.array([zbar_ref[t] for t in output_times]),
             Te_ref=np.array([Te_ref[t] for t in output_times]))


if __name__ == '__main__':
    main()
