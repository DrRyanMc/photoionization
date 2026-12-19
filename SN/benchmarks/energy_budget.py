"""
Electron thermal energy budget per cell from a saved ground-state-model snapshot (n, T, phi), using the
same rates and recombination-energy model as PIFrontSolver (recombination='split').

Thermal power density [keV/(cm^3 ns)] = sum of
  pi_heat  : photoelectron energy, n_m sum_g sigma_mg phi_g (E_g - Eth_m)   (per stage m)
  eii      : -n_e n_m S_m Eth_m                                            (ionization energy taken)
  tbr      : +n_e^2 n_{m+1} R3_m Eth_m
  rr_ground: n_e n_{m+1} (ag_m Eth_m - agE_m)       (ground captures: electron kinetic energy radiated)
  rr_exc   : n_e n_{m+1} exc_m [Eth_m - p_fb (1.5 T + Eth_m/n^2) - p_line Eth_m (1 - 1/n^2)]
plus fb_escape = n_e n_{m+1} exc_m p_fb (1.5 T + Eth_m/n^2), the free-bound power that leaves the gas
(for transport_free_bound runs: the local free-bound emission, part of which is reabsorbed as pi_heat).

Usage: python -m SN.benchmarks.energy_budget RUN.npz [RUN2.npz ...] [--x-range 1 3] [--times 2 3]
"""
import argparse
import json

import numpy as np

import Utils.CrossSectionFunctions as xsf
from SN import atomic, multigroup


def budget(n, T, phi, group_edges, sigma_pi, p_fb=1.0, p_line=0.0, inv_n2=0.25):
    """Return {term: (M,) or (M, 7)} thermal power densities [keV/(cm^3 ns)]."""
    E = 0.5*(group_edges[:-1] + group_edges[1:])
    ne = n @ np.arange(n.shape[1])
    I = (sigma_pi @ phi).T
    e = ((sigma_pi*E) @ phi).T
    eth = atomic.ETH[None, :]
    lower, upper = n[:, :-1], n[:, 1:]
    rr, eii, tbr = atomic.rr_coeff(T), atomic.eii_coeff(T), atomic.tbr_coeff(T)
    spec = atomic.ground_recombination_spectrum(T, group_edges, sigma_pi)
    ag = spec.sum(axis=2)
    cap = np.where(ag > rr, rr/np.where(ag > 0, ag, 1.0), 1.0)
    ag, agE = ag*cap, (spec @ E)*cap
    exc = np.maximum(rr - ag, 0.0)
    T_col, ne_col = T[:, None], ne[:, None]
    fb = exc*p_fb*(1.5*T_col + inv_n2*eth)
    return {
        'pi_heat': lower*(e - eth*I),
        'eii': -ne_col*lower*eii*eth,
        'tbr': ne_col**2*upper*tbr*eth,
        'rr_ground': ne_col*upper*(ag*eth - agE),
        'rr_exc': ne_col*upper*(exc*eth - fb - exc*p_line*(1.0 - inv_n2)*eth),
        'fb_escape': ne_col*upper*fb,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--x-range', type=float, nargs=2, default=(1.0, 3.0), help='mm')
    parser.add_argument('--times', type=float, nargs='+', default=(2.0, 3.0))
    args = parser.parse_args()

    cache = {}
    for path in args.runs:
        d = np.load(path)
        run_args = json.loads(str(d['args']))
        if run_args.get('excited') or run_args.get('recombination') != 'split':
            print(f"{path}: only ground-state 'split' runs are supported; skipping")
            continue
        G = run_args['groups']
        if G not in cache:
            edges = multigroup.make_group_edges(0.001, 5.0, G, spacing='linear')
            cache[G] = (edges, multigroup.group_cross_sections(edges, xsf.Nitrogen()))
        edges, sigma_pi = cache[G]
        p_fb = run_args.get('excited_escape', 1.0)
        transported = run_args.get('transport_free_bound', False)
        if transported:
            p_fb = 1.0
        p_line = run_args.get('line_escape')
        p_line = p_fb if p_line is None else p_line
        x_mm = 10*d['x']
        sel = (x_mm >= args.x_range[0]) & (x_mm <= args.x_range[1])
        print(f"\n{path}  (n={run_args['density']:.2e}, p_fb={p_fb}, p_line={p_line}); "
              f"plateau mean over x in [{args.x_range[0]}, {args.x_range[1]}] mm, units keV/(cm^3 ns)")
        for t in args.times:
            k = int(np.argmin(abs(d['times'] - t)))
            n, T, phi = d['n'][k], d['Te'][k], d['phi'][k]
            b = budget(n, T, phi, edges, sigma_pi, p_fb, p_line)
            mean = {key: val[sel].mean(axis=0) for key, val in b.items()}
            pi = mean['pi_heat']
            total = pi.sum() + sum(mean[key].sum() for key in ('eii', 'tbr', 'rr_ground', 'rr_exc'))
            ne = (n[sel] @ np.arange(8)).mean()
            print(f"  t={t:.1f} ns: Te={1e3*T[sel].mean():.1f} eV, Zbar={ne/n[sel].sum(1).mean():.2f}")
            print("    PI heating by stage N I..N VII: " + ' '.join(f"{v:.2e}" for v in pi))
            for key in ('eii', 'tbr', 'rr_ground', 'rr_exc', 'fb_escape'):
                label = 'fb_emitted' if (key == 'fb_escape' and transported) else key
                print(f"    {label:10s} {mean[key].sum():+.3e}")
            print(f"    net thermal {total:+.3e}   (PI total {pi.sum():.3e})")


if __name__ == '__main__':
    main()
