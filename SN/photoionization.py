"""
Time-dependent photoionization front in a 1D slab: multigroup S_N transport (pure absorber)
coupled to charge-state kinetics and, optionally, the electron energy equation of
Henis & Salzmann (2022), Eq. (3) / (A2)-(A5).

Each backward-Euler step iterates
    (n, T) -> sigma(n) -> transport sweep -> phi -> local Newton solve for (n, T)
to convergence. The local solve is fully implicit in the collisional rates, so photons
absorbed equal photoionizations and energy is conserved to the iteration tolerance.

Material energy per volume: U = 1.5 (n_atom + n_e) T + sum_m n_m B_m (thermal + ionization).
Recombination energy (1.5 T + Eth per capture):
  recombination='escape' (paper): all of it leaves the system.
  recombination='split': captures into the ground state (Milne relation, atomic.ground_recombination_spectrum)
      emit photons that are transported in a diffuse S_N field and may be reabsorbed. Captures into an
      excited level n (total - ground) emit a free-bound photon (1.5 T + Eth/n^2; escape fraction
      excited_escape) and cascade lines (Eth (1 - 1/n^2); escape fraction line_escape). Non-escaping
      energy is retained as heat (reabsorbed / collisionally de-excited).
excited=True (needs 'split'): adds lumped n=2 levels of He-like and H-like N (SN.excited, states 8 and 9) with
  photoionization from n=2, electron-impact excitation/ionization, three-body recombination into n=2, and the
  He-alpha / Ly-alpha resonance lines absorbed from and re-emitted (complete redistribution) into the diffuse
  S_N field over the group structure. Excited captures of He-/H-like ions populate n=2 instead of cascading.
"""
import numpy as np

import Utils.Constants as Constants
from SN import atomic, eos, excited as exc, kinetics, level_solve, local_solve, quadrature, transport
from SN import recombination as recomb_kernel

PROCESSES = ('rr', 'eii', 'tbr')
RECOMBINATION_MODELS = ('escape', 'split')
ENERGY_MODELS = ('populations', 'lte_eos', 'no_ionization')


class PIFrontSolver:
    def __init__(self, edges, sigma_pi, n_atom, incident_current, mu, w, dt,
                 group_energy=None, Te0=1e-5, processes=(), n_init=None, rate_scale=(1.0, 1.0, 1.0),
                 recombination='escape', excited_escape=1.0, line_escape=None, excited_level=2,
                 group_edges=None, emission_sn=8, transport_free_bound=False,
                 excited=False, line_profile='voigt', line_ion_temperature=0.05, line_lorentz_fwhm=1e-4,
                 line_flat_width=None, two_temperature=False, energy_model='populations',
                 c=Constants.c, lumped=True,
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
        rate_scale       : multipliers on the (eii, rr, tbr) rate coefficients (sensitivity studies)
        recombination    : 'escape' or 'split' (see module docstring); 'split' needs group_edges and 'rr'
        excited_escape   : escape fraction of the excited-capture free-bound photon energy ('split')
        line_escape      : escape fraction of the cascade-line energy ('split'; default = excited_escape)
        excited_level    : principal quantum number n of excited captures (hydrogenic binding Eth/n^2)
        group_edges      : (G+1,) photon group edges [keV] for the Milne recombination spectrum
        emission_sn      : Gauss-Legendre order for the diffuse (recombination) radiation field
        transport_free_bound : emit the excited-capture free-bound photons into the diffuse field (Milne-Kramers
                           spectrum above the level's binding energy) instead of using excited_escape ('split')
        excited          : add the n=2 levels of He-/H-like N ('split' only); n then has Z+3 columns
        line_profile     : 'voigt' (line_ion_temperature [keV] Doppler, line_lorentz_fwhm [keV]) or 'flat'
                           (uniform over line_flat_width [keV])
        two_temperature  : separate ion temperature Ti (starts at Te0) coupled by Coulomb e-i exchange
        energy_model     : 'populations' (ionization/excitation energy from the level populations), 'lte_eos'
                           (internal energy from the Saha EOS of SN.eos, as in an EOS-table code) or
                           'no_ionization' (thermal energy only; a bound)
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
        self._flags = np.array([float(p in self.processes) for p in ('eii', 'rr', 'tbr')])*np.asarray(rate_scale, float)
        self.group_energy = None if group_energy is None else np.asarray(group_energy, dtype=float)
        self.charge = np.arange(Z + 1, dtype=float)

        if recombination not in RECOMBINATION_MODELS:
            raise ValueError(f"recombination must be one of {RECOMBINATION_MODELS}")
        self.split = recombination == 'split'
        if self.split and (group_edges is None or not self.energy or 'rr' not in self.processes):
            raise ValueError("recombination='split' needs group_edges, group_energy and the 'rr' process.")
        self.excited_escape = float(excited_escape) if self.split else 1.0
        p_line = self.excited_escape if (line_escape is None or not self.split) else float(line_escape)
        self.transport_fb = bool(transport_free_bound)
        if self.transport_fb and not self.split:
            raise ValueError("transport_free_bound needs recombination='split'.")
        p_fb = 0.0 if self.transport_fb else self.excited_escape
        self._escape = np.array([p_fb, p_line, 1.0/excited_level**2])
        self._fb_threshold = atomic.ETH/excited_level**2
        self.group_edges = None if group_edges is None else np.asarray(group_edges, dtype=float)
        if self.split:
            self.mu_e, self.w_e = quadrature.gauss_legendre(emission_sn)
            self.psi_e = np.zeros((G, self.mu_e.size, M, 2))
            self._milne = recomb_kernel.milne_tables(self.group_edges, self.sigma_pi)

        self.excited = bool(excited)
        self.two_t = bool(two_temperature)
        if self.two_t and not self.energy:
            raise ValueError("two_temperature needs group_energy (the energy equation).")
        if energy_model not in ENERGY_MODELS:
            raise ValueError(f"energy_model must be one of {ENERGY_MODELS}")
        if energy_model != 'populations' and (self.two_t or not self.energy):
            raise ValueError("energy_model other than 'populations' needs the energy equation and one temperature.")
        self.energy_model = energy_model
        L = Z + 1
        self.B = atomic.B_CUM if self.energy else None
        if self.two_t or energy_model != 'populations':
            self._network = level_solve.ground_network()
        if self.excited:
            if not self.split:
                raise ValueError("excited=True needs recombination='split'.")
            L = Z + 3
            self.charge = np.concatenate((self.charge, exc.CHARGE))
            self.B = np.concatenate((atomic.B_CUM, atomic.B_CUM[exc.LOWER] + exc.E_EXC))
            self._network = level_solve.excited_network()
            self.sigma_exc = exc.photoionization_cross_sections(self.group_edges)
            self.line_P = exc.line_profile_fractions(self.group_edges, line_profile, line_ion_temperature,
                                                     line_lorentz_fwhm, line_flat_width)
            self.sigma_line = exc.line_cross_sections(self.group_edges, self.line_P)
            self.A_line = exc.einstein_a()
            self.E_line = self.line_P @ self.group_energy
            self._fb_threshold = self._fb_threshold.copy()
            self._fb_threshold[exc.LOWER] = exc.I2

        self.n = np.zeros((M, L))
        self.n[:, 0] = n_atom
        if n_init is not None:
            self.n[:] = 0.0
            self.n[:, :np.shape(n_init)[1]] = n_init
        self.n_atom = self.n.sum(axis=1)
        if energy_model == 'no_ionization':
            self.B = np.zeros(L)
        self._eos_logT, self._eos_logU = np.zeros(0), np.zeros((M, 0))
        if energy_model == 'lte_eos':
            self._eos_logT, self._eos_logU = eos.energy_table(self.n_atom)
        self.T = np.zeros(M) + Te0
        self.Ti = self.T.copy() if self.two_t else None
        self.psi = np.zeros((G, self.mu.size, M, 2))
        self.phi = np.zeros((G, M))
        self.t = 0.0
        self.U = self._material_energy(self.n, self.T) if self.energy else None

        self.history = {k: [] for k in (
            't', 'iterations', 'newton_iterations', 'photons_in', 'photons_out',
            'photons_absorbed', 'photoionizations', 'electrons_created', 'radiation_content',
            'energy_in', 'energy_out', 'energy_absorbed', 'energy_rr', 'radiation_energy',
            'material_energy', 'photons_emitted', 'energy_emitted', 'photoexcitations')}

    # ---- material model -------------------------------------------------------------------

    def _material_energy(self, n, T, Ti=None):
        """Thermal + ionization energy density; with two temperatures, ions at Ti (default self.Ti)."""
        if self.energy_model == 'lte_eos':
            return eos.interpolate(self._eos_logT, self._eos_logU, T)
        if self.two_t:
            Ti = self.Ti if Ti is None else Ti
            return 1.5*(n @ self.charge + level_solve.CE_FLOOR*self.n_atom)*T + 1.5*self.n_atom*Ti + n @ self.B
        return 1.5*(self.n_atom + n @ self.charge)*T + n @ self.B

    def charge_states(self, n=None):
        """(M, Z+1) charge-state densities, n=2 levels folded into their ground states."""
        n = self.n if n is None else n
        if not self.excited:
            return n
        folded = n[:, :atomic.Z + 1].copy()
        folded[:, exc.LOWER] += n[:, exc.EXCITED]
        return folded

    def _opacity(self, n):
        """(G, M) absorption coefficient [1/cm]."""
        Z = self.sigma_pi.shape[0]
        sigma = self.sigma_pi.T @ n[:, :Z].T
        if self.excited:
            sigma += self.sigma_exc.T @ n[:, exc.EXCITED].T + self.sigma_line.T @ n[:, exc.LOWER].T
        return sigma

    def _coefficients(self, T):
        zero = np.zeros((T.size, self.sigma_pi.shape[0]))
        s_eii, s_rr, s_tbr = self._flags
        return (s_eii*atomic.eii_coeff(T) if s_eii else zero,
                s_rr*atomic.rr_coeff(T) if s_rr else zero,
                s_tbr*atomic.tbr_coeff(T) if s_tbr else zero)

    def _ground_coefficients(self, T):
        """Milne ground-capture spectrum (M, Z, G) [cm^3/ns], capped at the total RR rate, and ag, agE (M, Z)."""
        M, Z = T.size, self.sigma_pi.shape[0]
        if not self.split:
            return None, np.zeros((M, Z)), np.zeros((M, Z))
        spectrum = atomic.ground_recombination_spectrum(T, self.group_edges, self.sigma_pi)
        ag = spectrum.sum(axis=2)
        rr = self._flags[1]*atomic.rr_coeff(T)
        cap = np.where(ag > rr, rr/np.where(ag > 0, ag, 1.0), 1.0)
        spectrum *= cap[:, :, None]
        return spectrum, ag*cap, spectrum @ self.group_energy

    def _rr_loss(self, T, rr, ag, agE):
        """Recombination energy leaving the gas per (n_e n_{m+1}) [keV cm^3/ns], shape (M, Z)."""
        p_fb, p_line, inv_n2 = self._escape
        return agE + np.maximum(rr - ag, 0.0)*(p_fb*(1.5*T[:, None] + inv_n2*atomic.ETH[None, :])
                                               + p_line*(1.0 - inv_n2)*atomic.ETH[None, :])

    def _rr_power(self, n, T, rr, ag=None, agE=None):
        """Energy density rate removed from the gas by recombination radiation [keV/(cm^3 ns)]."""
        ag = np.zeros_like(rr) if ag is None else ag
        agE = np.zeros_like(rr) if agE is None else agE
        ne = n @ self.charge
        return ne*np.sum(n[:, 1:]*self._rr_loss(T, rr, ag, agE), axis=1)

    def _residual(self, n, T, coeffs, I_pi, e_pi, dt=None, ag=None, agE=None):
        """Scaled backward-Euler residuals: (M, Z+1) for n, (M,) for the energy equation."""
        dt = self.dt if dt is None else dt
        eii, rr, tbr = coeffs
        ne = (n @ self.charge)[:, None]
        K = kinetics.generator(I_pi + ne*eii, ne*(rr + ne*tbr))
        Rn = (n - self.n - dt*np.einsum('mij,mj->mi', K, n))/self.n_atom[:, None]
        if not self.energy:
            return Rn, np.zeros_like(T)
        gain = np.sum(e_pi*n[:, :-1], axis=1) - self._rr_power(n, T, rr, ag, agE)
        RT = (self._material_energy(n, T) - self.U - dt*gain)/(1.5*self.n_atom)
        return Rn, RT

    def _local_solve(self, n, T, I_pi, e_pi, ag, agE):
        """Per-cell backward-Euler solve for (n, T) at a fixed radiation field (SN.local_solve)."""
        M = n.shape[0]
        e = e_pi if self.energy else np.zeros_like(I_pi)
        U_old = self.U if self.energy else np.zeros(M)
        n_new, T_new, iters, ok = local_solve.solve_cells(
            np.ascontiguousarray(n), np.ascontiguousarray(T), self.n, self.T, U_old, self.n_atom,
            np.ascontiguousarray(I_pi), np.ascontiguousarray(e), np.ascontiguousarray(ag),
            np.ascontiguousarray(agE), self._escape, self.dt, self.energy, self._flags,
            self.newton_tol, self.newton_max)
        if not ok.all():
            raise RuntimeError(f"Local solve failed at t={self.t + self.dt:.4e} ns in cells {np.flatnonzero(~ok)}")
        return n_new, T_new, int(iters.max())

    def _network_arrays(self, rates):
        """Per-cell photo-rates a, decay rates c, photon energies erad (M, K) and absorbed energies (M, L)."""
        I_pi, e_pi = rates['I_pi'], rates['e_pi']
        M, Z = I_pi.shape
        if not self.excited:
            eabs = np.zeros((M, Z + 1))
            eabs[:, :Z] = e_pi
            return I_pi, np.zeros_like(I_pi), np.zeros_like(I_pi), eabs
        a = np.hstack((I_pi, rates['R_line'], rates['I_exc']))
        c = np.zeros_like(a)
        erad = np.zeros_like(a)
        c[:, Z:Z + 2] = self.A_line
        erad[:, Z:Z + 2] = self.E_line
        eabs = np.zeros((M, Z + 3))
        eabs[:, :Z] = e_pi
        eabs[:, exc.LOWER] += rates['e_line']
        eabs[:, exc.EXCITED] = rates['e_exc']
        return a, c, erad, eabs

    def _local_solve_levels(self, n, T, rates, ag, agE):
        """Per-cell solve for the level network (SN.level_solve): excited levels and/or two temperatures."""
        a, c, erad, eabs = self._network_arrays(rates)
        lo, hi, kind, idx = self._network
        U_old, Ti_old = self.U, -np.ones(n.shape[0])
        if self.two_t:
            U_old, Ti_old = self.U - 1.5*self.n_atom*self.Ti, self.Ti
        n_new, T_new, iters, ok = level_solve.solve_cells(
            np.ascontiguousarray(n), np.ascontiguousarray(T), self.n, self.T, U_old, self.n_atom, self.charge,
            self.B, lo, hi, kind, idx, self.excited, a, c, erad, eabs, ag, agE, self._escape, self.dt, True,
            Ti_old, self._eos_logT, self._eos_logU, self._flags, self.newton_tol, self.newton_max)
        if not ok.all():
            raise RuntimeError(f"Local solve failed at t={self.t + self.dt:.4e} ns in cells {np.flatnonzero(~ok)}")
        return n_new, T_new, int(iters.max())

    def _photo_rates(self, phi):
        """Photoionization (and, with excited levels, photoexcitation) rates and absorbed energies per particle."""
        E = self.group_energy
        rates = {'I_pi': kinetics.photoionization_rates(self.sigma_pi, phi),
                 'e_pi': kinetics.photoionization_rates(self.sigma_pi*E[None, :], phi) if self.energy else None}
        if self.excited:
            rates.update(I_exc=(self.sigma_exc @ phi).T, e_exc=((self.sigma_exc*E) @ phi).T,
                         R_line=(self.sigma_line @ phi).T, e_line=((self.sigma_line*E) @ phi).T)
        return rates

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

        n_k, T_k = self.n, self.T
        newton_total = 0
        psi_e, emission = None, None
        for it in range(1, self.max_iter + 1):
            sigma = self._opacity(n_k)
            psi = transport.sweep(self.edges, self.mu, sigma, psi_left, psi_old=self.psi,
                                  inv_cdt=inv_cdt, lumped=self.lumped)
            phi = transport.cell_average(transport.scalar_flux(psi, self.w))
            M, Z = n_k.shape[0], self.sigma_pi.shape[0]
            ag, agE = np.zeros((M, Z)), np.zeros((M, Z))
            if self.split:
                emission = np.empty_like(phi)
                rr_k = self._flags[1]*atomic.rr_coeff(T_k)
                recomb_kernel.ground_capture(T_k, n_k, n_k @ self.charge, rr_k, *self._milne, self.group_energy,
                                             ag, agE, emission)
                if self.transport_fb:
                    recomb_kernel.excited_capture(T_k, n_k, n_k @ self.charge, rr_k, ag, self._fb_threshold,
                                                  self.group_edges, self.group_energy, agE, emission)
                if self.excited:
                    emission += self.line_P.T @ (n_k[:, exc.EXCITED]*self.A_line).T
                q = (emission/np.sum(self.w_e))[:, None, :, None]
                psi_e = transport.sweep(self.edges, self.mu_e, sigma, np.zeros((sigma.shape[0], self.mu_e.size)),
                                        q=q, psi_old=self.psi_e, inv_cdt=inv_cdt, lumped=self.lumped)
                phi = phi + transport.cell_average(transport.scalar_flux(psi_e, self.w_e))
            rates = self._photo_rates(phi)
            if self.excited or self.two_t or self.energy_model != 'populations':
                n_new, T_new, k = self._local_solve_levels(n_k, T_k, rates, ag, agE)
            else:
                n_new, T_new, k = self._local_solve(n_k, T_k, rates['I_pi'], rates['e_pi'], ag, agE)
            newton_total += k
            err = max(np.max(np.abs(n_new - n_k).sum(axis=1)/self.n_atom),
                      np.max(np.abs(T_new - T_k)/T_new))
            n_k, T_k = n_new, T_new
            if err < self.tol:
                break
        else:
            raise RuntimeError(f"Coupling iteration did not converge at t={t_new:.4e} ns (err={err:.2e})")

        self._record(t_new, it, newton_total, J, psi, psi_e, emission, sigma, phi, rates, n_k, T_k, ag, agE)
        self.n, self.T, self.psi, self.phi, self.t = n_k, T_k, psi, phi, t_new
        if self.split:
            self.psi_e = psi_e
        if self.two_t:
            self.Ti = level_solve.ion_temperatures(n_k, self.charge, T_k, self.Ti, self.n_atom, dt)
        if self.energy:
            self.U = self._material_energy(n_k, T_k)
        self.history['radiation_content'].append(self.radiation_content())
        if self.energy:
            self.history['radiation_energy'].append(np.sum(self.group_energy[:, None]*phi*self.h)/self.c)
            self.history['material_energy'].append(np.sum(self.U*self.h))

    @staticmethod
    def _leakage(psi, mu, w):
        """Photon current leaving through both faces, per group."""
        pos, neg = mu > 0, mu < 0
        return (np.sum(w[pos]*mu[pos]*psi[:, pos, -1, 1], axis=1)
                + np.sum(w[neg]*np.abs(mu[neg])*psi[:, neg, 0, 0], axis=1))

    def _record(self, t_new, it, newton_total, J, psi, psi_e, emission, sigma, phi, rates, n_new, T_new, ag, agE):
        dt = self.dt
        out_g = self._leakage(psi, self.mu, self.w)
        emitted_g = np.zeros_like(out_g)
        if self.split:
            out_g = out_g + self._leakage(psi_e, self.mu_e, self.w_e)
            emitted_g = np.sum(emission*self.h, axis=1)
        absorbed_g = np.sum(sigma*phi*self.h, axis=1)
        hist = self.history
        hist['t'].append(t_new)
        hist['iterations'].append(it)
        hist['newton_iterations'].append(newton_total)
        hist['photons_in'].append(dt*J.sum())
        hist['photons_out'].append(dt*out_g.sum())
        hist['photons_emitted'].append(dt*emitted_g.sum())
        hist['photons_absorbed'].append(dt*absorbed_g.sum())
        Z = self.sigma_pi.shape[0]
        ionizations = np.sum(rates['I_pi']*n_new[:, :Z], axis=1)
        excitations = np.zeros_like(ionizations)
        if self.excited:
            ionizations += np.sum(rates['I_exc']*n_new[:, exc.EXCITED], axis=1)
            excitations = np.sum(rates['R_line']*n_new[:, exc.LOWER], axis=1)
        hist['photoionizations'].append(dt*np.sum(self.h*ionizations))
        hist['photoexcitations'].append(dt*np.sum(self.h*excitations))
        hist['electrons_created'].append(np.sum(self.h*((n_new - self.n) @ self.charge)))
        if self.energy:
            E = self.group_energy
            hist['energy_in'].append(dt*np.sum(J*E))
            hist['energy_out'].append(dt*np.sum(out_g*E))
            hist['energy_emitted'].append(dt*np.sum(emitted_g*E))
            hist['energy_absorbed'].append(dt*np.sum(absorbed_g*E))
            if self.excited:
                lo, hi, kind, idx = self._network
                escaping = level_solve.escaping_power(n_new, T_new, self.charge, lo, hi, kind, idx, True, ag, agE,
                                                      self._escape, self._flags)
                hist['energy_rr'].append(dt*np.sum(self.h*escaping))
                return
            _, rr, _ = self._coefficients(T_new)
            # Gas loses ground-capture energy to the diffuse field and excited-capture energy to escape.
            ground = (n_new @ self.charge)*np.sum(n_new[:, 1:]*agE, axis=1)
            hist['energy_rr'].append(dt*np.sum(self.h*(self._rr_power(n_new, T_new, rr, ag, agE) - ground)))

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
