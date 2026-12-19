"""
Henis & Salzmann (2022) Fig. 10 problem: N at 4.3e20 cm^-3, constant 100 eV blackbody,
incident current sigma_SB T^4. See docs/SN_benchmark_target.md.

Usage: python -m SN.benchmarks.henis2022_fig10 [--physics pi|full] [--isotropic N] [--cells M] [--dt DT]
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
TE_INITIAL = 1e-5  # keV; not given in the paper


class ScaledCollisionsSolver(PIFrontSolver):
    """Scales EII and TBR by the same factor, preserving detailed balance (sensitivity studies)."""

    collision_scale = 1.0

    def _coefficients(self, T):
        eii, rr, tbr = super()._coefficients(T)
        return self.collision_scale*eii, rr, self.collision_scale*tbr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--physics', choices=('pi', 'full'), default='full',
                        help='pi: photoionization only; full: + Te equation, RR, EII, TBR')
    parser.add_argument('--processes', default='rr,eii,tbr', help='comma list used with --physics full')
    parser.add_argument('--collision-scale', type=float, default=1.0, help='multiplies EII and TBR rates')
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
    physics = {}
    if args.physics == 'full':
        physics = dict(group_energy=0.5*(group_edges[:-1] + group_edges[1:]),
                       processes=tuple(p for p in args.processes.split(',') if p), Te0=TE_INITIAL)

    ScaledCollisionsSolver.collision_scale = args.collision_scale
    solver = ScaledCollisionsSolver(edges, sigma_pi, N_ATOM, lambda t: J, mu, w, dt=args.dt, tol=1e-8, **physics)
    U0 = np.sum(solver.U*solver.h) if solver.energy else 0.0
    snaps = solver.run(OUTPUT_TIMES[-1], OUTPUT_TIMES)

    x = 0.5*(edges[:-1] + edges[1:])
    h = solver.history
    print(f"iterations per step: mean {np.mean(h['iterations']):.2f}, max {max(h['iterations'])}; "
          f"Newton per step: mean {np.mean(h['newton_iterations']):.1f}, max {max(h['newton_iterations'])}")
    absorbed = np.sum(h['photons_in']) - np.sum(h['photons_out']) - h['radiation_content'][-1]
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
             n=np.array([snaps[t][0] for t in OUTPUT_TIMES]))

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
