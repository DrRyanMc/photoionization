"""
Time-dependent photoionization front in a 1D slab: multigroup S_N transport (pure absorber)
coupled to charge-state kinetics. Each backward-Euler step iterates
    n -> sigma(n) -> transport sweep -> phi -> rates -> n
to convergence, so photons absorbed equal ionizations to the iteration tolerance.
"""
import numpy as np

import Utils.Constants as Constants
from SN import kinetics, transport


class PIFrontSolver:
    def __init__(self, edges, sigma_pi, n_atom, incident_current, mu, w, dt,
                 c=Constants.c, lumped=True, tol=1e-10, max_iter=200):
        """
        edges            : (M+1,) cell edges [cm]
        sigma_pi         : (Z, G) group photoionization cross sections [cm^2]
        n_atom           : scalar or (M,) nucleus density [1/cm^3]; starts neutral
        incident_current : callable t [ns] -> (G,) half-range photon current at x=0 [1/(cm^2 ns)]
        mu, w            : angular quadrature (use quadrature.beam() for the paper's model)
        """
        self.edges = np.asarray(edges, dtype=float)
        self.h = np.diff(self.edges)
        self.sigma_pi = np.asarray(sigma_pi, dtype=float)
        Z, G = self.sigma_pi.shape
        M = self.h.size
        self.mu, self.w = np.asarray(mu, dtype=float), np.asarray(w, dtype=float)
        self.incident_current = incident_current
        self.dt, self.c, self.lumped = dt, c, lumped
        self.tol, self.max_iter = tol, max_iter

        self.n = np.zeros((M, Z + 1))
        self.n[:, 0] = n_atom
        self.n_atom = self.n.sum(axis=1)
        self.psi = np.zeros((G, self.mu.size, M, 2))
        self.phi = np.zeros((G, M))
        self.t = 0.0

        self.history = {k: [] for k in ('t', 'iterations', 'photons_in', 'photons_out',
                                        'photons_absorbed', 'electrons_created',
                                        'radiation_content')}

    def radiation_content(self):
        """Photons in the slab per unit area."""
        return np.sum(self.phi*self.h)/self.c

    def step(self):
        dt = self.dt
        t_new = self.t + dt
        J = np.broadcast_to(self.incident_current(t_new), (self.sigma_pi.shape[1],))
        psi_left = transport.isotropic_inflow(self.mu, self.w, J)
        inv_cdt = 1.0/(self.c*dt)
        rec = np.zeros((self.n.shape[0], self.sigma_pi.shape[0]))

        n_k = self.n
        for it in range(1, self.max_iter + 1):
            sigma = kinetics.absorption_coefficient(n_k, self.sigma_pi)
            psi = transport.sweep(self.edges, self.mu, sigma, psi_left, psi_old=self.psi,
                                  inv_cdt=inv_cdt, lumped=self.lumped)
            phi = transport.cell_average(transport.scalar_flux(psi, self.w))
            rates = kinetics.photoionization_rates(self.sigma_pi, phi)
            n_new = kinetics.backward_euler_step(self.n, rates, rec, dt)
            err = np.max(np.abs(n_new - n_k).sum(axis=1)/self.n_atom)
            n_k = n_new
            if err < self.tol:
                break
        else:
            raise RuntimeError(f"Coupling iteration did not converge at t={t_new:.4e} ns (err={err:.2e})")

        pos, neg = self.mu > 0, self.mu < 0
        hist = self.history
        hist['t'].append(t_new)
        hist['iterations'].append(it)
        hist['photons_in'].append(dt*J.sum())
        hist['photons_out'].append(dt*(np.sum(self.w[pos]*self.mu[pos]*psi[:, pos, -1, 1])
                                       + np.sum(self.w[neg]*np.abs(self.mu[neg])*psi[:, neg, 0, 0])))
        hist['photons_absorbed'].append(dt*np.sum(sigma*phi*self.h))
        hist['electrons_created'].append(np.sum(self.h*(kinetics.electron_density(n_k)
                                                        - kinetics.electron_density(self.n))))

        self.n, self.psi, self.phi, self.t = n_k, psi, phi, t_new
        hist['radiation_content'].append(self.radiation_content())

    def run(self, t_end, output_times=()):
        """Advance to t_end; return {t: (n, phi)} snapshots at the steps nearest output_times."""
        snapshots = {}
        pending = sorted(output_times)
        n_steps = int(round((t_end - self.t)/self.dt))
        for _ in range(n_steps):
            self.step()
            while pending and self.t >= pending[0] - 0.5*self.dt:
                snapshots[pending.pop(0)] = (self.n.copy(), self.phi.copy())
        return snapshots
