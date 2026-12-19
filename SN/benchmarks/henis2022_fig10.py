"""
Henis & Salzmann (2022) Fig. 10 problem: N at 4.3e20 cm^-3, constant 100 eV blackbody,
incident current sigma_SB T^4. See docs/SN_benchmark_target.md.

Usage: python -m SN.benchmarks.henis2022_fig10 [--physics pi|full] [--isotropic N] [--cells M] [--dt DT]
           [--source-history PATH] [--source-peak-ev EV]
"""
import argparse
import os

# Threaded BLAS slows the small per-step matrix products (measured 28 vs 21 ms/step); set before numpy loads.
for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import matplotlib.pyplot as plt
import numpy as np

import Utils.CrossSectionFunctions as xsf
from SN import kinetics, multigroup, quadrature
from SN.photoionization import PIFrontSolver

T_SOURCE = 0.1
N_ATOM = 4.3e20
LENGTH = 1.0
OUTPUT_TIMES = (0.2, 0.4, 0.6, 0.8, 1.0)
TE_INITIAL = 1e-5  # keV; not given in the paper


def load_temperature_history(path):
    """Return (t [ns], T [keV]) from a t_ns,Teff_eV CSV; the first value is held back to t = 0."""
    with open(path) as f:
        rows = [line.split(',') for line in f if line.strip() and not line.startswith('#')]
    t = np.array([float(r[0]) for r in rows[1:]])  # rows[0] is the header
    T = 1e-3*np.array([float(r[1]) for r in rows[1:]])
    if t[0] > 0.0:
        t = np.concatenate(([0.0], t))
        T = np.concatenate(([T[0]], T))
    return t, T


def scale_temperature_history(T, peak_keV=None):
    """Return T [keV] rescaled so its maximum is peak_keV (unchanged if None)."""
    if peak_keV is None:
        return T
    return T*(peak_keV/T.max())


def make_source(group_edges, history=None, peak_keV=None, T_const=T_SOURCE, n_table=120):
    """Return J(t) -> (G,) incident photon current [1/(cm^2 ns)] for a constant or history-driven source.

    history is (t [ns], T [keV]); J interpolates a table of blackbody currents, linearly in log(J) vs log(T).
    """
    if history is None:
        J = multigroup.incident_group_current(group_edges, T_const)
        return lambda t: J

    t_hist, T_hist = history
    T_hist = scale_temperature_history(np.asarray(T_hist, dtype=float), peak_keV)
    T_grid = np.geomspace(0.5*T_hist.min(), 1.01*T_hist.max(), n_table)
    log_J = np.array([np.log(np.maximum(multigroup.incident_group_current(group_edges, T), 1e-300))
                      for T in T_grid])
    log_T_grid = np.log(T_grid)

    def J(t):
        log_T = np.log(np.interp(t, t_hist, T_hist))
        i = min(max(np.searchsorted(log_T_grid, log_T, side='right') - 1, 0), n_table - 2)
        w = (log_T - log_T_grid[i])/(log_T_grid[i + 1] - log_T_grid[i])
        return np.exp((1.0 - w)*log_J[i] + w*log_J[i + 1])

    return J


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--physics', choices=('pi', 'full'), default='full',
                        help='pi: photoionization only; full: + Te equation, RR, EII, TBR')
    parser.add_argument('--processes', default='rr,eii,tbr', help='comma list used with --physics full')
    parser.add_argument('--collision-scale', type=float, default=1.0,
                        help='multiplies EII and TBR rates together (preserves detailed balance)')
    parser.add_argument('--rr-scale', type=float, default=1.0, help='multiplies radiative recombination rates')
    parser.add_argument('--recombination', choices=('escape', 'split'), default='escape',
                        help='escape: all RR energy lost (paper); split: transport ground-capture photons')
    parser.add_argument('--excited-escape', type=float, default=1.0,
                        help='split model: escape fraction of excited-capture free-bound photon energy')
    parser.add_argument('--line-escape', type=float, default=None,
                        help='split model: escape fraction of cascade-line energy (default: --excited-escape)')
    parser.add_argument('--emission-sn', type=int, default=8, help='S_N order of the recombination field')
    parser.add_argument('--isotropic', type=int, default=0, help='S_N order; 0 = normal beam (paper)')
    parser.add_argument('--cells', type=int, default=400)
    parser.add_argument('--groups', type=int, default=340, help='linear groups over 1-5000 eV (340 = paper grid)')
    parser.add_argument('--dt', type=float, default=1e-4)
    parser.add_argument('--out', default='henis2022_fig10')
    parser.add_argument('--source-history', default=None,
                        help='CSV t_ns,Teff_eV source temperature history (default: constant 100 eV)')
    parser.add_argument('--source-peak-ev', type=float, default=None,
                        help='rescale the history so its maximum temperature is this value [eV]')
    args = parser.parse_args()
    if args.source_peak_ev is not None and args.source_history is None:
        parser.error('--source-peak-ev requires --source-history')
    peak_keV = None if args.source_peak_ev is None else 1e-3*args.source_peak_ev

    group_edges = multigroup.make_group_edges(0.001, 5.0, args.groups, spacing='linear')
    sigma_pi = multigroup.group_cross_sections(group_edges, xsf.Nitrogen())
    raw_history = load_temperature_history(args.source_history) if args.source_history else None
    J = make_source(group_edges, history=raw_history, peak_keV=peak_keV)
    if raw_history is None:
        source_t, source_T = np.array([0.0, OUTPUT_TIMES[-1]]), np.full(2, T_SOURCE)
        description = f"constant T = {1e3*T_SOURCE:.0f} eV"
    else:
        source_t, raw_T = raw_history
        source_T = scale_temperature_history(raw_T, peak_keV)
        description = (f"history {args.source_history}, T = {1e3*source_T.min():.0f}-"
                       f"{1e3*source_T.max():.0f} eV")
    print(f"source: {description}")
    mu, w = quadrature.gauss_legendre(args.isotropic) if args.isotropic else quadrature.beam()
    edges = np.linspace(0.0, LENGTH, args.cells + 1)
    physics = {}
    if args.physics == 'full':
        physics = dict(group_energy=0.5*(group_edges[:-1] + group_edges[1:]),
                       processes=tuple(p for p in args.processes.split(',') if p), Te0=TE_INITIAL,
                       rate_scale=(args.collision_scale, args.rr_scale, args.collision_scale),
                       recombination=args.recombination, excited_escape=args.excited_escape,
                       line_escape=args.line_escape,
                       group_edges=group_edges, emission_sn=args.emission_sn)

    solver = PIFrontSolver(edges, sigma_pi, N_ATOM, J, mu, w, dt=args.dt, tol=1e-8, **physics)
    U0 = np.sum(solver.U*solver.h) if solver.energy else 0.0
    snaps = solver.run(OUTPUT_TIMES[-1], OUTPUT_TIMES)

    x = 0.5*(edges[:-1] + edges[1:])
    h = solver.history
    print(f"iterations per step: mean {np.mean(h['iterations']):.2f}, max {max(h['iterations'])}; "
          f"Newton per step: mean {np.mean(h['newton_iterations']):.1f}, max {max(h['newton_iterations'])}")
    absorbed = (np.sum(h['photons_in']) + np.sum(h['photons_emitted']) - np.sum(h['photons_out'])
                - h['radiation_content'][-1])
    print(f"photon balance: {(absorbed - np.sum(h['photoionizations']))/np.sum(h['photons_in']):.2e}")
    if solver.energy:
        balance = (np.sum(h['energy_in']) - np.sum(h['energy_out']) - h['radiation_energy'][-1]
                   - (h['material_energy'][-1] - U0) - np.sum(h['energy_rr']))
        print(f"energy balance: {balance/np.sum(h['energy_in']):.2e}")

    zbar = {t: kinetics.mean_charge(n) for t, (n, _, _) in snaps.items()}
    Te = {t: T for t, (_, _, T) in snaps.items()}
    np.savez(f"{args.out}.npz", x=x, times=np.array(OUTPUT_TIMES),
             zbar=np.array([zbar[t] for t in OUTPUT_TIMES]),
             Te=np.array([Te[t] for t in OUTPUT_TIMES]),
             n=np.array([snaps[t][0] for t in OUTPUT_TIMES]),
             source_t=source_t, source_T_keV=source_T)

    fig, (ax_T, ax_Z) = plt.subplots(1, 2, figsize=(10, 4))
    for t in OUTPUT_TIMES:
        i = np.argmax(zbar[t] < 2.5)
        print(f"t = {t:.1f} ns: Zbar(0) = {zbar[t][0]:.2f}, Te(0) = {1e3*Te[t][0]:.1f} eV, "
              f"x(Zbar=2.5) = {x[i]:.3f} cm")
        ax_T.plot(x, 1e3*Te[t], label=f"{t:.1f} ns")
        ax_Z.plot(x, zbar[t], label=f"{t:.1f} ns")
    for ax, label in ((ax_T, 'Te [eV]'), (ax_Z, r'$\langle Z\rangle$')):
        ax.set_xlim(0, 0.4)
        ax.set_xlabel('x [cm]')
        ax.set_ylabel(label)
    ax_Z.legend()
    fig.tight_layout()
    fig.savefig(f"{args.out}.png", dpi=150)


if __name__ == '__main__':
    main()
