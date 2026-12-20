"""
Gray et al. (2019) Phys. Plasmas 26, 052901, Fig. 2 (nominal "Sn-nLTE" HELIOS run):
N at 4.3e20 cm^-3, 7 mm slab, T_R ramped 0 -> 100 eV over 1 ns then held, isotropic
(Gauss-Legendre) incident field. See docs/SN_benchmark_gray2019.md.

Usage: python -m SN.benchmarks.gray2019 [--cells M] [--dt DT] [--density N] [--t-peak-ev EV]
           [--ramp-ns NS] [--source-scale S] [--sn N] [--groups G] [--processes LIST]
           [--recombination escape|split] [--excited-escape F] [--line-escape F]
           [--emission-sn N] [--collision-scale S] [--t-end NS] [--out PATH]
"""
import argparse
import io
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

import Utils.Constants as Constants
import Utils.CrossSectionFunctions as xsf
from SN import atomic, excited, kinetics, multigroup, quadrature
from SN.photoionization import PIFrontSolver

DATA_DIR = Path(__file__).resolve().parents[2] / 'docs' / 'data'
LENGTH = 0.7  # cm (7 mm slab, Sec. II)
OUTPUT_TIMES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
N_ATOM = 4.3e20  # 1/cm^3 (Henis & Salzmann 2022 convention)
TE_INITIAL = 1e-5  # keV; not given in the paper
TIME_COLORS = ('#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b')
ROMAN = ('I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII')


def ramp_temperature(t, T_peak, ramp_ns):
    """Return T(t) = T_peak*min(t/ramp_ns, 1) (same units as T_peak); ramp_ns = 0 -> constant T_peak."""
    if ramp_ns <= 0:
        return T_peak
    return T_peak*min(t/ramp_ns, 1.0)


def make_ramp_source(group_edges, T_peak, ramp_ns, scale=1.0, n_table=150):
    """Return J(t) -> (G,) incident photon current [1/(cm^2 ns)] for the linear T_R ramp.

    Precomputes a table of blackbody group currents on geomspace(1e-3*T_peak, 1.001*T_peak)
    and interpolates linearly in log(J) vs log(T) per group; returns zeros below the table floor.
    """
    T_min = 1e-3*T_peak
    T_grid = np.geomspace(T_min, 1.001*T_peak, n_table)
    log_J = np.array([np.log(np.maximum(multigroup.incident_group_current(group_edges, T), 1e-300))
                      for T in T_grid])
    log_T_grid = np.log(T_grid)
    G = log_J.shape[1]

    def J(t):
        T = ramp_temperature(t, T_peak, ramp_ns)
        if T < T_min:
            return np.zeros(G)
        log_T = np.log(T)
        i = min(max(np.searchsorted(log_T_grid, log_T, side='right') - 1, 0), n_table - 2)
        w = (log_T - log_T_grid[i])/(log_T_grid[i + 1] - log_T_grid[i])
        return scale*np.exp((1.0 - w)*log_J[i] + w*log_J[i + 1])

    return J


def radiation_temperature(phi, group_energy):
    """Return T_R [keV] from E_R = sum_g phi_g E_g / c [keV/cm^3]: T_R = (E_R*keV2GJ/a)^(1/4)."""
    E_R = np.tensordot(group_energy, np.asarray(phi, dtype=float), axes=([0], [0]))/Constants.c
    return (E_R*Constants.keV2GJ/Constants.a)**0.25


def rate_ratios(n, T, phi, sigma_pi):
    """Return {'alpha', 'beta', 'gamma'}, each (M, 7), per Gray et al. (2019) Eqs. 4-6."""
    n = np.asarray(n, dtype=float)
    charge = np.arange(n.shape[1])
    ne = n @ charge
    Gamma = kinetics.photoionization_rates(sigma_pi, phi)
    sigma_eii = atomic.eii_coeff(T)
    R = atomic.rr_coeff(T) + ne[:, None]*atomic.tbr_coeff(T)

    n_i, n_ip1 = n[:, :-1], n[:, 1:]
    n_total = n.sum(axis=1, keepdims=True)
    unpopulated = (n_i < 1e-12*n_total) | (n_ip1 < 1e-12*n_total) | (Gamma == 0)

    with np.errstate(divide='ignore', invalid='ignore'):
        alpha = (n_ip1/n_i)*ne[:, None]*R/Gamma
        beta = (n_i/n_ip1)*sigma_eii/R + 1.0
        gamma = ne[:, None]*sigma_eii/Gamma

    ratios = {'alpha': alpha, 'beta': beta, 'gamma': gamma}
    for arr in ratios.values():
        arr[unpopulated] = np.nan
    return ratios


def peak_rate_ratios(x, n, ratios):
    """Return, per transition i (N_{i+1} -> N_i): x at the peak of n[:, i+1] and alpha/beta/gamma there."""
    n_transitions = n.shape[1] - 1
    idx = np.argmax(n[:, 1:], axis=0)
    cols = np.arange(n_transitions)
    return {'x_peak': x[idx], 'alpha': ratios['alpha'][idx, cols],
            'beta': ratios['beta'][idx, cols], 'gamma': ratios['gamma'][idx, cols]}


def load_digitized(path):
    """Return {t_ns: (x_mm, value)} from a digitized CSV with '#' comments and a header row."""
    with open(path) as f:
        lines = [line for line in f if line.strip() and not line.lstrip().startswith('#')]
    data = np.loadtxt(io.StringIO(''.join(lines[1:])), delimiter=',', ndmin=2)
    return {float(t): (data[data[:, 0] == t, 1], data[data[:, 0] == t, 2]) for t in np.unique(data[:, 0])}


def _plot(x_mm, output_times, Te, TR, zbar, out_path):
    paper = {'Te': load_digitized(DATA_DIR / 'gray2019_fig2_Te.csv'),
             'TR': load_digitized(DATA_DIR / 'gray2019_fig2_TR.csv'),
             'Zbar': load_digitized(DATA_DIR / 'gray2019_fig2_Z.csv')}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key, sim, ylabel in zip(axes, ('Te', 'TR', 'Zbar'), (Te, TR, zbar),
                                    ('Te [eV]', r'$T_R$ [eV]', r'$\langle Z\rangle$')):
        for t, color in zip(output_times, TIME_COLORS):
            ax.plot(x_mm, sim[t], '-', color=color, label=f"{t:.1f} ns")
            if t in paper[key]:
                xp, yp = paper[key][t]
                ax.plot(xp, yp, '--o', color=color, markersize=4)
        ax.set_xlabel('x [mm]')
        ax.set_ylabel(ylabel)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cells', type=int, default=280)
    parser.add_argument('--dt', type=float, default=1e-4)
    parser.add_argument('--density', type=float, default=N_ATOM)
    parser.add_argument('--t-peak-ev', type=float, default=100.0)
    parser.add_argument('--ramp-ns', type=float, default=1.0)
    parser.add_argument('--source-scale', type=float, default=1.0)
    parser.add_argument('--sn', type=int, default=8, help='Gauss-Legendre order of the incident field; 0 = normal beam')
    parser.add_argument('--groups', type=int, default=340, help='linear groups over 1-5000 eV (paper grid)')
    parser.add_argument('--processes', default='rr,eii,tbr')
    parser.add_argument('--recombination', choices=('escape', 'split'), default='escape')
    parser.add_argument('--excited-escape', type=float, default=1.0)
    parser.add_argument('--transport-free-bound', action='store_true',
                        help='transport excited-capture free-bound photons (replaces --excited-escape)')
    parser.add_argument('--two-temperature', action='store_true', help='separate ion temperature')
    parser.add_argument('--energy-model', choices=('populations', 'lte_eos', 'no_ionization'), default='populations')
    parser.add_argument('--no-inner-shell', action='store_true',
                        help='omit K-shell photoionization of N I-N IV (as in HELIOS-CR nominal N model)')
    parser.add_argument('--line-escape', type=float, default=None)
    parser.add_argument('--emission-sn', type=int, default=4, help='S_N order of the recombination field')
    parser.add_argument('--collision-scale', type=float, default=1.0,
                        help='multiplies EII and TBR rates together (preserves detailed balance)')
    parser.add_argument('--t-end', type=float, default=3.0)
    parser.add_argument('--excited', action='store_true', help='n=2 levels of He-/H-like N with transported lines')
    parser.add_argument('--line-profile', choices=('voigt', 'flat'), default='voigt')
    parser.add_argument('--line-subgroups', type=int, default=0,
                        help='log-spaced groups per side resolving each line (0 = base grid only)')
    parser.add_argument('--line-window-ev', type=float, default=35.0, help='half-width of the refined window')
    parser.add_argument('--line-flat-width-ev', type=float, default=170.0)
    parser.add_argument('--line-lorentz-ev', type=float, default=0.1, help='Lorentzian FWHM (natural + Stark)')
    parser.add_argument('--line-ion-temp-ev', type=float, default=50.0, help='ion temperature for Doppler widths')
    parser.add_argument('--out', default='gray2019')
    args = parser.parse_args()

    group_edges = multigroup.make_group_edges(0.001, 5.0, args.groups, spacing='linear')
    if args.excited and args.line_subgroups:
        group_edges = multigroup.insert_line_edges(group_edges, excited.E_LINE, 1e-4, 1e-3*args.line_window_ev,
                                                   args.line_subgroups)
    material = multigroup.WithoutInnerShell(xsf.Nitrogen()) if args.no_inner_shell else xsf.Nitrogen()
    sigma_pi = multigroup.group_cross_sections(group_edges, material)
    group_energy = 0.5*(group_edges[:-1] + group_edges[1:])
    T_peak = 1e-3*args.t_peak_ev
    J = make_ramp_source(group_edges, T_peak, args.ramp_ns, scale=args.source_scale)
    mu, w = quadrature.gauss_legendre(args.sn) if args.sn else quadrature.beam()

    edges = np.linspace(0.0, LENGTH, args.cells + 1)
    x = 0.5*(edges[:-1] + edges[1:])
    cs = args.collision_scale
    physics = dict(group_energy=group_energy, Te0=TE_INITIAL,
                   processes=tuple(p for p in args.processes.split(',') if p),
                   rate_scale=(cs, 1.0, cs), recombination=args.recombination,
                   excited_escape=args.excited_escape, line_escape=args.line_escape,
                   transport_free_bound=args.transport_free_bound, two_temperature=args.two_temperature,
                   energy_model=args.energy_model,
                   group_edges=group_edges, emission_sn=args.emission_sn)
    if args.excited:
        physics.update(excited=True, line_profile=args.line_profile, line_ion_temperature=1e-3*args.line_ion_temp_ev,
                       line_lorentz_fwhm=1e-3*args.line_lorentz_ev, line_flat_width=1e-3*args.line_flat_width_ev)

    solver = PIFrontSolver(edges, sigma_pi, args.density, J, mu, w, dt=args.dt, tol=1e-8, **physics)
    U0 = np.sum(solver.U*solver.h)
    output_times = tuple(t for t in OUTPUT_TIMES if t <= args.t_end + 1e-9)
    Ti_snap = {}
    if args.two_temperature:
        snaps = {}
        for t in output_times:
            snaps.update(solver.run(t, (t,)))
            Ti_snap[t] = solver.Ti.copy()
        solver.run(args.t_end)
    else:
        snaps = solver.run(args.t_end, output_times)

    h = solver.history
    print(f"iterations per step: mean {np.mean(h['iterations']):.2f}, max {max(h['iterations'])}; "
          f"Newton per step: mean {np.mean(h['newton_iterations']):.1f}, max {max(h['newton_iterations'])}")
    absorbed = (np.sum(h['photons_in']) + np.sum(h['photons_emitted']) - np.sum(h['photons_out'])
                - h['radiation_content'][-1])
    print(f"photon balance: {(absorbed - np.sum(h['photoionizations']) - np.sum(h['photoexcitations']))/np.sum(h['photons_in']):.2e}")
    if args.excited:
        print(f"groups: {group_energy.size}; photoexcitations / photons in: "
              f"{np.sum(h['photoexcitations'])/np.sum(h['photons_in']):.3e}")
    balance = (np.sum(h['energy_in']) - np.sum(h['energy_out']) - h['radiation_energy'][-1]
               - (h['material_energy'][-1] - U0) - np.sum(h['energy_rr']))
    print(f"energy balance: {balance/np.sum(h['energy_in']):.2e}")

    n_exc = {t: snaps[t][0][:, atomic.Z + 1:] for t in output_times}
    snaps = {t: (solver.charge_states(n), phi, T) for t, (n, phi, T) in snaps.items()}
    zbar = {t: kinetics.mean_charge(n) for t, (n, _, _) in snaps.items()}
    Te = {t: T for t, (_, _, T) in snaps.items()}
    TR = {t: radiation_temperature(phi, group_energy) for t, (_, phi, _) in snaps.items()}
    ratios = {t: rate_ratios(snaps[t][0], snaps[t][2], snaps[t][1], sigma_pi) for t in output_times}
    peaks = {t: peak_rate_ratios(x, snaps[t][0], ratios[t]) for t in output_times}

    for t in output_times:
        i = np.argmax(zbar[t] < 2.5)
        print(f"t = {t:.1f} ns: Zbar(0) = {zbar[t][0]:.2f}, Te(0) = {1e3*Te[t][0]:.1f} eV, "
              f"TR(0) = {1e3*TR[t][0]:.1f} eV, x(Zbar=2.5) = {10*x[i]:.3f} mm")
        pk = peaks[t]
        print("  transition    x_peak[mm]  log10(alpha)     beta   log10(gamma)")
        for i_t in range(7):
            label = f"N{ROMAN[i_t + 1]:>4}->N{ROMAN[i_t]:<4}"
            print(f"  {label}  {10*pk['x_peak'][i_t]:9.3f}  {np.log10(pk['alpha'][i_t]):11.3f}  "
                  f"{pk['beta'][i_t]:7.3f}  {np.log10(pk['gamma'][i_t]):11.3f}")

    source_t = np.linspace(0.0, args.t_end, 100)
    source_T_keV = np.array([ramp_temperature(t, T_peak, args.ramp_ns) for t in source_t])
    np.savez(f"{args.out}.npz", x=x, times=np.array(output_times),
             zbar=np.array([zbar[t] for t in output_times]),
             Te=np.array([Te[t] for t in output_times]),
             TR=np.array([TR[t] for t in output_times]),
             n=np.array([snaps[t][0] for t in output_times]),
             n_exc=np.array([n_exc[t] for t in output_times]),
             Ti=np.array([Ti_snap.get(t, Te[t]) for t in output_times]),
             group_edges=group_edges,
             phi=np.array([snaps[t][1] for t in output_times]),
             source_t=source_t, source_T_keV=source_T_keV, args=json.dumps(vars(args)),
             alpha=np.array([ratios[t]['alpha'] for t in output_times]),
             beta=np.array([ratios[t]['beta'] for t in output_times]),
             gamma=np.array([ratios[t]['gamma'] for t in output_times]))

    _plot(10*x, output_times, {t: 1e3*Te[t] for t in output_times}, {t: 1e3*TR[t] for t in output_times},
          zbar, f"{args.out}.png")


if __name__ == '__main__':
    main()
