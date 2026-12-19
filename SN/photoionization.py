"""
Time-dependent photoionization front in a 1D slab: multigroup S_N transport (pure absorber)
coupled to charge-state kinetics and, optionally, the electron energy equation of
Henis & Salzmann (2022), Eq. (3) / (A2)-(A5).

Each backward-Euler step iterates
    (n, T) -> sigma(n) -> transport sweep -> phi -> local Newton solve for (n, T)
to convergence. The local solve is fully implicit in the collisional rates, so photons
absorbed equal photoionizations and energy is conserved to the iteration tolerance.

Material energy per volume: U = 1.5 (n_atom + n_e) T + sum_m n_m B_m (thermal + ionization).
Radiative recombination photons (energy 1.5 T + Eth) leave the system, as in the paper.
"""
import numpy as np

import Utils.Constants as Constants
from SN import atomic, kinetics, transport

PROCESSES = ('rr', 'eii', 'tbr')


class PIFrontSolver:
    def __init__(self, edges, sigma_pi, n_atom, incident_current, mu, w, dt,
                 group_energy=None, Te0=1e-5, processes=(), n_init=None, c=Constants.c, lumped=True,
                 tol=1e-10, max_iter=200, newton_tol=1e-11, newton_max=25):
        """
        edges            : (M+1,) cell edges [cm]
        sigma_pi         : (Z, G) group photoionization cross sections [cm^2]
        n_atom           : scalar or (M,) nucleus density [1/cm^3]; starts neutral unless n_init given
        incident_current : callable t [ns] -> (G,) half-range photon current at x=0 [1/(cm^2 ns)]
        mu, w            : angular quadrature (quadrature.beam() for the paper's model)
        group_energy     : (G,) photon energy per group [keV]; enables the temperature equation
        Te0              : initial electron temperature [keV], scalar or (M,)
        processes        : subset of ('rr', 'eii', 'tbr'); requires nitrogen (Z = 7)
        n_init           : (M, Z+1) initial charge-state densities; overrides n_atom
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
        self.newton_tol, self.newton_max = newton_tol, newton_max

        unknown = set(processes) - set(PROCESSES)
        if unknown:
            raise ValueError(f"Unknown processes {unknown}")
        self.energy = group_energy is not None
        if (processes or self.energy) and Z != atomic.Z:
            raise ValueError("Collisional processes and the energy equation use nitrogen data (Z = 7).")
        self.processes = tuple(processes)
        self.group_energy = None if group_energy is None else np.asarray(group_energy, dtype=float)
        self.charge = np.arange(Z + 1, dtype=float)

        self.n = np.zeros((M, Z + 1))
        self.n[:, 0] = n_atom
        if n_init is not None:
            self.n[:] = n_init
        self.n_atom = self.n.sum(axis=1)
        self.T = np.zeros(M) + Te0
        self.psi = np.zeros((G, self.mu.size, M, 2))
        self.phi = np.zeros((G, M))
        self.t = 0.0
        self.U = self._material_energy(self.n, self.T) if self.energy else None

        self.history = {k: [] for k in (
            't', 'iterations', 'newton_iterations', 'photons_in', 'photons_out',
            'photons_absorbed', 'photoionizations', 'electrons_created', 'radiation_content',
            'energy_in', 'energy_out', 'energy_absorbed', 'energy_rr', 'radiation_energy',
            'material_energy')}

    # ---- material model -------------------------------------------------------------------

    def _material_energy(self, n, T):
        return 1.5*(self.n_atom + n @ self.charge)*T + n @ atomic.B_CUM

    def _coefficients(self, T):
        zero = np.zeros((T.size, self.sigma_pi.shape[0]))
        return (atomic.eii_coeff(T) if 'eii' in self.processes else zero,
                atomic.rr_coeff(T) if 'rr' in self.processes else zero,
                atomic.tbr_coeff(T) if 'tbr' in self.processes else zero)

    def _rr_power(self, n, T, rr):
        """Energy density rate carried off by radiative-recombination photons [keV/(cm^3 ns)]."""
        ne = n @ self.charge
        return ne*np.sum(n[:, 1:]*rr*(1.5*T[:, None] + atomic.ETH[None, :]), axis=1)

    def _residual(self, n, T, coeffs, I_pi, e_pi, dt=None):
        """Scaled backward-Euler residuals: (M, Z+1) for n, (M,) for the energy equation."""
        dt = self.dt if dt is None else dt
        eii, rr, tbr = coeffs
        ne = (n @ self.charge)[:, None]
        K = kinetics.generator(I_pi + ne*eii, ne*(rr + ne*tbr))
        Rn = (n - self.n - dt*np.einsum('mij,mj->mi', K, n))/self.n_atom[:, None]
        if not self.energy:
            return Rn, np.zeros_like(T)
        gain = np.sum(e_pi*n[:, :-1], axis=1) - self._rr_power(n, T, rr)
        RT = (self._material_energy(n, T) - self.U - dt*gain)/(1.5*self.n_atom)
        return Rn, RT

    def _local_solve(self, n, T, I_pi, e_pi):
        """
        Solve the per-cell (n, T) backward-Euler system for a fixed radiation field. Newton from
        the current iterate first; if that fails (collisional ionization is autocatalytic, so
        Newton can overshoot when dt*rate >> 1), continue in dt: solve the same equation with
        theta*dt for theta increasing to 1, starting each stage from the previous solution.
        """
        n_new, T_new, total, ok = self._newton(n, T, I_pi, e_pi, self.dt)
        if ok:
            return n_new, T_new, total
        theta, dtheta = 0.0, 0.125
        n_c, T_c = self.n, self.T
        while theta < 1.0:
            step = min(dtheta, 1.0 - theta)
            n_try, T_try, k, ok = self._newton(n_c, T_c, I_pi, e_pi, (theta + step)*self.dt)
            total += k
            if ok:
                theta += step
                n_c, T_c = n_try, T_try
                dtheta = 2.0*step
            else:
                dtheta = 0.5*step
                if dtheta < 1e-8:
                    raise RuntimeError(f"Local solve failed at t={self.t + self.dt:.4e} ns (theta={theta:.3e})")
        return n_c, T_c, total

    def _newton(self, n, T, I_pi, e_pi, dt):
        """Newton iteration for the backward-Euler system with step dt. Returns (n, T, iterations, converged)."""
        M, L = n.shape
        q = self.charge
        eye = np.eye(L)[None, :, :]
        prev_step = np.inf
        for k in range(1, self.newton_max + 1):
            coeffs = self._coefficients(T)
            eii, rr, tbr = coeffs
            Rn, RT = self._residual(n, T, coeffs, I_pi, e_pi, dt)
            if not (np.all(np.isfinite(Rn)) and np.all(np.isfinite(RT))):
                return n, T, k, False
            if max(np.max(np.abs(Rn)), np.max(np.abs(RT)/T)) < self.newton_tol:
                return n, T, k - 1, True
            F = np.concatenate([Rn, RT[:, None]], axis=1)

            # Analytic d/dn (scaled by n_atom on both sides, so the scaling cancels).
            ne = (n @ q)[:, None]
            K = kinetics.generator(I_pi + ne*eii, ne*(rr + ne*tbr))
            dK_dne_n = np.einsum('mij,mj->mi', kinetics.generator(eii, rr + 2.0*ne*tbr), n)
            J = np.zeros((M, L + 1, L + 1))
            J[:, :L, :L] = eye - dt*K - dt*dK_dne_n[:, :, None]*q[None, None, :]
            if self.energy:
                Tc = T[:, None]
                rr_e = rr*(1.5*Tc + atomic.ETH[None, :])
                drr_dn = q[None, :]*np.sum(n[:, 1:]*rr_e, axis=1)[:, None]
                drr_dn[:, 1:] += ne*rr_e
                dgain_dn = -drr_dn
                dgain_dn[:, :-1] += e_pi
                J[:, L, :L] = (1.5*q[None, :]*Tc + atomic.B_CUM[None, :] - dt*dgain_dn)/1.5
                dT = 1e-7*T
                Rn_T, RT_T = self._residual(n, T + dT, self._coefficients(T + dT), I_pi, e_pi, dt)
                J[:, :L, L] = (Rn_T - Rn)/dT[:, None]
                J[:, L, L] = (RT_T - RT)/dT
            else:
                J[:, L, L] = 1.0

            dx = -np.linalg.solve(J, F[:, :, None])[:, :, 0]
            n = np.maximum(n + dx[:, :L]*self.n_atom[:, None], 0.0)
            n *= (self.n_atom/n.sum(axis=1))[:, None]
            T_new = np.clip(T + dx[:, L], 0.2*T, 5.0*T)
            dT_rel = np.abs(T_new - T)/T
            T = T_new
            step = max(np.max(np.abs(dx[:, :L])), np.max(dT_rel))
            # Ill-conditioned (dt*rate >> 1) systems stall at a round-off floor above newton_tol.
            if step < self.newton_tol or (step < 1e-7 and step > 0.25*prev_step):
                return n, T, k, True
            prev_step = step
        return n, T, self.newton_max, False

    # ---- time stepping --------------------------------------------------------------------

    def radiation_content(self):
        """Photons in the slab per unit area."""
        return np.sum(self.phi*self.h)/self.c

    def step(self):
        dt = self.dt
        t_new = self.t + dt
        J = np.broadcast_to(self.incident_current(t_new), (self.sigma_pi.shape[1],))
        psi_left = transport.isotropic_inflow(self.mu, self.w, J)
        inv_cdt = 1.0/(self.c*dt)
        sigma_e = self.sigma_pi*self.group_energy[None, :] if self.energy else None

        n_k, T_k = self.n, self.T
        newton_total = 0
        for it in range(1, self.max_iter + 1):
            sigma = kinetics.absorption_coefficient(n_k, self.sigma_pi)
            psi = transport.sweep(self.edges, self.mu, sigma, psi_left, psi_old=self.psi,
                                  inv_cdt=inv_cdt, lumped=self.lumped)
            phi = transport.cell_average(transport.scalar_flux(psi, self.w))
            I_pi = kinetics.photoionization_rates(self.sigma_pi, phi)
            e_pi = kinetics.photoionization_rates(sigma_e, phi) if self.energy else None
            n_new, T_new, k = self._local_solve(n_k, T_k, I_pi, e_pi)
            newton_total += k
            err = max(np.max(np.abs(n_new - n_k).sum(axis=1)/self.n_atom),
                      np.max(np.abs(T_new - T_k)/T_new))
            n_k, T_k = n_new, T_new
            if err < self.tol:
                break
        else:
            raise RuntimeError(f"Coupling iteration did not converge at t={t_new:.4e} ns (err={err:.2e})")

        self._record(t_new, it, newton_total, J, psi, sigma, phi, I_pi, n_k, T_k)
        self.n, self.T, self.psi, self.phi, self.t = n_k, T_k, psi, phi, t_new
        if self.energy:
            self.U = self._material_energy(n_k, T_k)
        self.history['radiation_content'].append(self.radiation_content())
        if self.energy:
            self.history['radiation_energy'].append(np.sum(self.group_energy[:, None]*phi*self.h)/self.c)
            self.history['material_energy'].append(np.sum(self.U*self.h))

    def _record(self, t_new, it, newton_total, J, psi, sigma, phi, I_pi, n_new, T_new):
        dt = self.dt
        pos, neg = self.mu > 0, self.mu < 0
        out_g = (np.sum(self.w[pos]*self.mu[pos]*psi[:, pos, -1, 1], axis=1)
                 + np.sum(self.w[neg]*np.abs(self.mu[neg])*psi[:, neg, 0, 0], axis=1))
        absorbed_g = np.sum(sigma*phi*self.h, axis=1)
        hist = self.history
        hist['t'].append(t_new)
        hist['iterations'].append(it)
        hist['newton_iterations'].append(newton_total)
        hist['photons_in'].append(dt*J.sum())
        hist['photons_out'].append(dt*out_g.sum())
        hist['photons_absorbed'].append(dt*absorbed_g.sum())
        hist['photoionizations'].append(dt*np.sum(self.h*np.sum(I_pi*n_new[:, :-1], axis=1)))
        hist['electrons_created'].append(np.sum(self.h*((n_new - self.n) @ self.charge)))
        if self.energy:
            E = self.group_energy
            _, rr, _ = self._coefficients(T_new)
            hist['energy_in'].append(dt*np.sum(J*E))
            hist['energy_out'].append(dt*np.sum(out_g*E))
            hist['energy_absorbed'].append(dt*np.sum(absorbed_g*E))
            hist['energy_rr'].append(dt*np.sum(self.h*self._rr_power(n_new, T_new, rr)))

    def run(self, t_end, output_times=()):
        """Advance to t_end; return {t: (n, phi, T)} snapshots at the steps nearest output_times."""
        snapshots = {}
        pending = sorted(output_times)
        n_steps = int(round((t_end - self.t)/self.dt))
        for _ in range(n_steps):
            self.step()
            while pending and self.t >= pending[0] - 0.5*self.dt:
                snapshots[pending.pop(0)] = (self.n.copy(), self.phi.copy(), self.T.copy())
        return snapshots
