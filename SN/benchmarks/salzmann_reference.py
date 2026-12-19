"""
Independent reference implementation of the Henis & Salzmann (2022), Sec. 2.2, in-line
model: quasi-static beam transport (Eq. 5, c -> infinity) with explicit (forward-Euler)
charge-state kinetics and electron-temperature update, for cross-checking
SN.photoionization.PIFrontSolver. Uses SN.atomic for rate coefficients and binding
energies but does not import PIFrontSolver.

Units: keV, cm, ns.
"""
import numpy as np

from SN import atomic

SUPPORTED_PROCESSES = ('rr',)


def _material_energy(n, T, n_atom, charge):
    return 1.5*(n_atom + n @ charge)*T + n @ atomic.B_CUM


def run_reference(edges, sigma_pi, group_energy, incident_current, n_atom, dt, t_end,
                   Te0=1e-5, processes=('rr',), output_times=()):
    """
    edges            : (M+1,) cell edges [cm]
    sigma_pi         : (Z, G) group photoionization cross sections [cm^2], charge states 0..Z-1
    group_energy     : (G,) photon energy per group [keV]
    incident_current : callable t [ns] -> (G,) incident photon current at x=0 [1/(cm^2 ns)]
    n_atom           : scalar or (M,) nucleus density [1/cm^3]; starts neutral
    dt, t_end        : time step and end time [ns]
    Te0              : initial electron temperature [keV], scalar or (M,)
    processes        : subset of ('rr',); only radiative recombination is supported here
    output_times     : times [ns] at which to snapshot (n, T); step nearest each time

    Returns {'n': (M, Z+1), 'T': (M,), 'snapshots': {t: (n, T)}, 'history': {...}}.
    """
    unknown = set(processes) - set(SUPPORTED_PROCESSES)
    if unknown:
        raise ValueError(f"Unsupported processes {sorted(unknown)}; only {SUPPORTED_PROCESSES} is supported")
    use_rr = 'rr' in processes

    edges = np.asarray(edges, dtype=float)
    h = np.diff(edges)
    M = h.size
    sigma_pi = np.asarray(sigma_pi, dtype=float)
    Z, G = sigma_pi.shape
    if use_rr and Z != atomic.Z:
        raise ValueError("Radiative recombination uses nitrogen data (Z = 7).")
    group_energy = np.asarray(group_energy, dtype=float)
    charge = np.arange(Z + 1, dtype=float)

    n = np.zeros((M, Z + 1))
    n_atom = np.broadcast_to(n_atom, (M,)).astype(float)
    n[:, 0] = n_atom
    T = np.broadcast_to(Te0, (M,)).astype(float).copy()
    U = _material_energy(n, T, n_atom, charge)

    history = {k: [] for k in (
        't', 'photons_in', 'photons_out', 'photoionizations',
        'energy_in', 'energy_out', 'energy_rr', 'material_energy')}
    snapshots = {}
    pending = sorted(output_times)

    n_steps = int(round(t_end/dt))
    t = 0.0
    for _ in range(n_steps):
        t_new = t + dt
        J0 = np.broadcast_to(incident_current(t_new), (G,)).astype(float)

        # Quasi-static beam attenuation (Eq. 5), frozen opacity over the step.
        kappa = n[:, :Z, None]*sigma_pi[None, :, :]          # (M, Z, G)
        kappa_tot = kappa.sum(axis=1)                        # (M, G)
        tau = h[:, None]*kappa_tot                           # (M, G)
        cumsum_incl = np.cumsum(tau, axis=0)
        cumsum_excl = cumsum_incl - tau
        J_in = J0[None, :]*np.exp(-cumsum_excl)              # (M, G), current entering each cell
        A = J_in*(-np.expm1(-tau))                           # (M, G), absorbed current per cell
        J_out = J0*np.exp(-cumsum_incl[-1])                  # (G,), transmitted current

        frac = np.divide(kappa, kappa_tot[:, None, :], out=np.zeros_like(kappa),
                          where=kappa_tot[:, None, :] > 0)   # (M, Z, G)
        P = np.einsum('ig,img->im', A, frac)/h[:, None]       # (M, Z) photoionization rate density, m -> m+1
        E = np.einsum('ig,g->i', A, group_energy)/h           # (M,) absorbed energy rate density

        photons_in = dt*J0.sum()
        photons_out = dt*J_out.sum()
        photoionizations = dt*np.sum(h[:, None]*P)
        energy_in = dt*np.sum(J0*group_energy)
        energy_out = dt*np.sum(J_out*group_energy)

        if use_rr:
            rr = atomic.rr_coeff(T)                          # (M, Z), col m = m+1 -> m
            ne = n @ charge
            R = ne[:, None]*n[:, 1:]*rr                       # (M, Z), rate density m+1 -> m
            rr_power = ne*np.sum(n[:, 1:]*rr*(1.5*T[:, None] + atomic.ETH[None, :]), axis=1)
        else:
            R = np.zeros((M, Z))
            rr_power = np.zeros(M)
        energy_rr = dt*np.sum(h*rr_power)

        n_new = n.copy()
        n_new[:, 0] += dt*(-P[:, 0] + R[:, 0])
        if Z > 1:
            n_new[:, 1:Z] += dt*(P[:, :Z - 1] - P[:, 1:] - R[:, :Z - 1] + R[:, 1:])
        n_new[:, Z] += dt*(P[:, Z - 1] - R[:, Z - 1])

        floor = -1e-12*n_atom[:, None]
        assert np.all(n_new >= floor), f"n went negative beyond round-off at t={t_new:.4e} ns; reduce dt"
        n_new = np.maximum(n_new, 0.0)

        U_new = U + dt*(E - rr_power)
        ne_new = n_new @ charge
        T_new = (U_new - n_new @ atomic.B_CUM)/(1.5*(n_atom + ne_new))

        n, T, U, t = n_new, T_new, U_new, t_new

        history['t'].append(t)
        history['photons_in'].append(photons_in)
        history['photons_out'].append(photons_out)
        history['photoionizations'].append(photoionizations)
        history['energy_in'].append(energy_in)
        history['energy_out'].append(energy_out)
        history['energy_rr'].append(energy_rr)
        history['material_energy'].append(np.sum(U*h))

        while pending and t >= pending[0] - 0.5*dt:
            snapshots[pending.pop(0)] = (n.copy(), T.copy())

    return {'n': n, 'T': T, 'snapshots': snapshots, 'history': history}
