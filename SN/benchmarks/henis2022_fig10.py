"""
Henis & Salzmann (2022) Fig. 10 problem: N at 4.3e20 cm^-3, constant 100 eV blackbody,
incident current sigma_SB T^4. See docs/SN_benchmark_target.md.

Usage: python -m SN.benchmarks.henis2022_fig10 [--isotropic N] [--cells M] [--dt DT]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

import Utils.CrossSectionFunctions as xsf
from SN import kinetics, multigroup, quadrature
from SN.photoionization import PIFrontSolver

T_SOURCE = 0.1
N_ATOM = 4.3e20
LENGTH = 1.0
OUTPUT_TIMES = (0.2, 0.4, 0.6, 0.8, 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--isotropic', type=int, default=0, help='S_N order; 0 = normal beam (paper)')
    parser.add_argument('--cells', type=int, default=400)
    parser.add_argument('--dt', type=float, default=1e-4)
    parser.add_argument('--out', default='henis2022_fig10')
    args = parser.parse_args()

    group_edges = multigroup.paper_group_edges()
    sigma_pi = multigroup.group_cross_sections(group_edges, xsf.Nitrogen())
    J = multigroup.incident_group_current(group_edges, T_SOURCE)
    mu, w = quadrature.gauss_legendre(args.isotropic) if args.isotropic else quadrature.beam()
    edges = np.linspace(0.0, LENGTH, args.cells + 1)

    solver = PIFrontSolver(edges, sigma_pi, N_ATOM, lambda t: J, mu, w, dt=args.dt, tol=1e-8)
    snaps = solver.run(OUTPUT_TIMES[-1], OUTPUT_TIMES)

    x = 0.5*(edges[:-1] + edges[1:])
    h = solver.history
    print(f"iterations per step: mean {np.mean(h['iterations']):.2f}, max {max(h['iterations'])}")
    absorbed = np.sum(h['photons_in']) - np.sum(h['photons_out']) - h['radiation_content'][-1]
    print(f"photon balance: {(absorbed - np.sum(h['electrons_created']))/np.sum(h['photons_in']):.2e}")

    zbar = {t: kinetics.mean_charge(n) for t, (n, _) in snaps.items()}
    np.savez(f"{args.out}.npz", x=x, times=np.array(OUTPUT_TIMES),
             zbar=np.array([zbar[t] for t in OUTPUT_TIMES]),
             n=np.array([snaps[t][0] for t in OUTPUT_TIMES]))

    for t in OUTPUT_TIMES:
        i = np.argmax(zbar[t] < 2.5)
        print(f"t = {t:.1f} ns: Zbar(0) = {zbar[t][0]:.2f}, x(Zbar=2.5) = {x[i]:.3f} cm")
        plt.plot(x, zbar[t], label=f"{t:.1f} ns")
    plt.xlim(0, 0.4)
    plt.xlabel('x [cm]')
    plt.ylabel(r'$\langle Z\rangle$')
    plt.legend()
    plt.savefig(f"{args.out}.png", dpi=150)


if __name__ == '__main__':
    main()
