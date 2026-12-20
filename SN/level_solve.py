"""
Compiled per-cell backward-Euler solve for a general level network (ground charge states plus excited
levels) and the electron temperature. Generalizes SN.local_solve, which it reproduces when there are no
excited levels.

Each transition k connects a lower level lo[k] to an upper level hi[k] with net upward flow
    f_k = (a_k + b_k n_e) n_lo - (c_k + d_k n_e + e_k n_e^2) n_hi,
a_k: photo-rate (photoionization or photoexcitation, fixed during the solve), c_k: spontaneous decay (fixed),
b_k, d_k, e_k: electron-impact up, two-body down (radiative recombination or collisional de-excitation) and
three-body down coefficients (functions of T). Kinds: 0 = ground ionization m -> m+1 (index m),
1 = excitation ground -> n=2 (index j), 2 = ionization of n=2 level j.
Energy (per cell): U = 1.5 (N + n_e) T + sum_s n_s B_s, with
    dU/dt = sum_s e_s n_s - sum_k n_hi (n_e Lam_k(T) + c_k Erad_k),
e_s: absorbed photon energy per particle in level s, Lam_k: recombination energy leaving the gas per
(n_e n_hi), Erad_k: photon energy per spontaneous decay (re-emitted into the transported field).
Two-temperature option (Ti_old >= 0): U = 1.5 n_e T + sum_s n_s B_s is the electron energy and the ions
(1.5 N Ti) exchange Q = kappa (T - Ti) with it (NRL Coulomb rate); the backward-Euler ion equation is
eliminated exactly, Ti = (1.5 N Ti_old + dt kappa T)/(1.5 N + dt kappa). Ti_old < 0: single temperature.
LTE-EOS option (eos_logT non-empty): U = U_eos(T) from a per-cell table (SN.eos) replaces the population-
based energy, so ionization/excitation energy follows LTE while the kinetics (and opacities) stay non-LTE.
"""
import numpy as np
from numba import njit

from SN import atomic, excited
from SN.local_solve import cell_rates, _rr_loss

KIND_ION, KIND_EXC, KIND_EXC_ION = 0, 1, 2

_E_EXC = excited.E_EXC.copy()
_I2 = excited.I2.copy()
_G_RATIO = excited.G_EXC/excited.G_LOWER
_VR = 1e-9*8.63e-6*8.0*np.pi/np.sqrt(3.0)*excited.G_LOWER*excited.F_LINE*(excited._RYD/excited.E_EXC)/excited.G_EXC
_K_PER_KEV = excited._K_PER_KEV
_LOTZ = 1e-9*6.7e-7*excited._LOTZ_A/1e-14
_SAHA_X = 2.0*excited.G_NEXT/excited.G_EXC
_SAHA_C = 2.0*np.pi*atomic.Constants.me_keV/(atomic.Constants.h*atomic.Constants.c)**2
# NRL nu_eq^{e|i} = 1.8e-19 sqrt(me mi) sum(Z^2 n) lnL/(mi Te)^1.5 [1/s], cgs masses, Te in eV; here per ns.
_MI = 14.007*1.66054e-24
_NU_EI = 1e-9*1.8e-19*np.sqrt(9.10938e-28*_MI)/_MI**1.5
# Electron heat capacity floor 1.5 CE_FLOOR N keeps the energy equation solvable in neutral cells.
CE_FLOOR = 1e-6


@njit(cache=True)
def exchange_coeff(n, q, T):
    """Electron-ion energy exchange coefficient kappa = 1.5 n_e nu_eq^{e|i} [1/(cm^3 ns)]."""
    ne = 0.0
    z2 = 0.0
    for s in range(n.size):
        ne += q[s]*n[s]
        z2 += q[s]*q[s]*n[s]
    if ne <= 0.0:
        return 0.0
    T_ev = 1e3*T
    lnL = max(2.0, 23.0 - np.log(np.sqrt(ne)*(z2/ne)*T_ev**-1.5))
    return 1.5*ne*_NU_EI*z2*lnL/T_ev**1.5


@njit(cache=True)
def _exchange(n, q, T, Ti_old, N, dt):
    """Implicit electron-to-ion power with the ion equation eliminated [keV/(cm^3 ns)]."""
    kappa = exchange_coeff(n, q, T)
    return kappa*1.5*N*(T - Ti_old)/(1.5*N + dt*kappa)


@njit(cache=True)
def ion_temperatures(n, q, T, Ti_old, N, dt):
    """Backward-Euler ion temperature per cell given the new (n, T)."""
    Ti = np.empty_like(T)
    for i in range(T.size):
        kappa = exchange_coeff(n[i], q, T[i])
        Ti[i] = (1.5*N[i]*Ti_old[i] + dt*kappa*T[i])/(1.5*N[i] + dt*kappa)
    return Ti


def ground_network(Z=atomic.Z):
    """(lo, hi, kind, index) for the ground-state chain only (equivalent to SN.local_solve)."""
    m = np.arange(Z)
    return m, m + 1, np.zeros(Z, np.int64), m


def excited_network():
    """Ground chain plus He-/H-like n=2 levels (states 8, 9)."""
    lo, hi, kind, idx = ground_network()
    j = np.arange(2)
    return (np.concatenate((lo, excited.LOWER, excited.EXCITED)),
            np.concatenate((hi, excited.EXCITED, excited.NEXT_ION)),
            np.concatenate((kind, np.full(2, KIND_EXC), np.full(2, KIND_EXC_ION))),
            np.concatenate((idx, j, j)))


@njit(cache=True)
def _expe1(x):
    """exp(x) E1(x): Abramowitz & Stegun 5.1.53 (x <= 1) and 5.1.56 (x > 1), |rel err| < 5e-7."""
    if x <= 1.0:
        e1 = (-np.log(x) - 0.57721566 + x*(0.99999193 + x*(-0.24991055 + x*(0.05519968
              + x*(-0.00976004 + x*0.00107857)))))
        return np.exp(x)*e1
    num = x*(x*(x*(x + 8.5733287401) + 18.0590169730) + 8.6347608925) + 0.2677737343
    den = x*(x*(x*(x + 9.5733223454) + 25.6329561486) + 21.0996530827) + 3.9584969228
    return num/(den*x)


@njit(cache=True)
def excited_rates(T, mult, cdn, cup, sion, tbr):
    """n=2 coefficients [cm^3/ns, cm^6/ns]; mult = (eii, rr, tbr) multipliers (eii also scales excitation)."""
    T_ev = 1e3*T
    for j in range(2):
        y = _E_EXC[j]/T
        gaunt = max(0.2, np.sqrt(3.0)/(2.0*np.pi)*_expe1(y))
        cdn[j] = mult[0]*_VR[j]*gaunt/np.sqrt(T*_K_PER_KEV)
        cup[j] = cdn[j]*_G_RATIO[j]*np.exp(-y)
        x = _I2[j]/T
        pref = _LOTZ*_expe1(x)/(x*T_ev**1.5)
        sion[j] = mult[0]*pref*np.exp(-x)
        tbr[j] = mult[2]*pref/(_SAHA_X[j]*(_SAHA_C*T)**1.5)


@njit(cache=True)
def cell_coeffs(T, flags, lo, kind, idx, route, ag, agE, f, b, d, e2, lam):
    """T-dependent transition coefficients. route: excited captures of He-/H-like go to n=2 (kinds 2)."""
    Z = ag.size
    eii, rr, tbr = np.empty(Z), np.empty(Z), np.empty(Z)
    cell_rates(T, flags, eii, rr, tbr)
    cdn, cup, sion, tbx = np.empty(2), np.empty(2), np.empty(2), np.empty(2)
    excited_rates(T, flags, cdn, cup, sion, tbx)
    for k in range(lo.size):
        i = idx[k]
        if kind[k] == KIND_ION:
            b[k] = eii[i]
            e2[k] = tbr[i]
            if route and i >= Z - 2:
                d[k] = min(rr[i], ag[i])
                lam[k] = agE[i]
            else:
                d[k] = rr[i]
                lam[k] = _rr_loss(T, rr, ag, agE, f, i)
        elif kind[k] == KIND_EXC:
            b[k] = cup[i]
            d[k] = cdn[i]
            e2[k] = 0.0
            lam[k] = 0.0
        else:
            m = Z - 2 + i
            b[k] = sion[i]
            d[k] = max(rr[m] - ag[m], 0.0)
            e2[k] = tbx[i]
            lam[k] = d[k]*f[0]*(1.5*T + _I2[i])


@njit(cache=True)
def eos_energy(logT, logU, T):
    """Log-log interpolation of a tabulated LTE energy, linear extrapolation outside the grid."""
    x = np.log(T)
    i = min(max(np.searchsorted(logT, x) - 1, 0), logT.size - 2)
    w = (x - logT[i])/(logT[i + 1] - logT[i])
    return np.exp((1.0 - w)*logU[i] + w*logU[i + 1])


@njit(cache=True)
def cell_residual(n, T, n_old, U_old, N, q, B, lo, hi, a, c, erad, eabs, dt, energy, Ti_old, eos_logT, eos_logU,
                  b, d, e2, lam, F):
    L = n.size
    ne = 0.0
    for s in range(L):
        ne += q[s]*n[s]
    for s in range(L):
        F[s] = n[s] - n_old[s]
    gain = 0.0
    for k in range(lo.size):
        nl, nh = n[lo[k]], n[hi[k]]
        flow = (a[k] + b[k]*ne)*nl - (c[k] + (d[k] + e2[k]*ne)*ne)*nh
        F[lo[k]] += dt*flow
        F[hi[k]] -= dt*flow
        gain -= nh*(ne*lam[k] + c[k]*erad[k])
    for s in range(L):
        F[s] /= N
    if not energy:
        F[L] = 0.0
        return
    if Ti_old >= 0.0:
        U = 1.5*(ne + CE_FLOOR*N)*T
        gain -= _exchange(n, q, T, Ti_old, N, dt)
    else:
        U = 1.5*(N + ne)*T
    for s in range(L):
        U += n[s]*B[s]
        gain += eabs[s]*n[s]
    if eos_logT.size > 0:
        U = eos_energy(eos_logT, eos_logU, T)
    F[L] = (U - U_old - dt*gain)/(1.5*N)


@njit(cache=True)
def cell_jacobian(n, T, n_old, U_old, N, q, B, lo, hi, kind, idx, route, a, c, erad, eabs, ag, agE, f,
                  dt, energy, Ti_old, eos_logT, eos_logU, flags, b, d, e2, lam, F, J):
    """Jacobian of cell_residual w.r.t. (n/N, T); F must hold the residual at (n, T)."""
    L = n.size
    ne = 0.0
    for s in range(L):
        ne += q[s]*n[s]
    J[:, :] = 0.0
    dne = np.zeros(L + 1)  # d(numerator)/d(n_e) for each row
    for k in range(lo.size):
        l, h = lo[k], hi[k]
        up = a[k] + b[k]*ne
        down = c[k] + (d[k] + e2[k]*ne)*ne
        J[l, l] += dt*up
        J[h, l] -= dt*up
        J[l, h] -= dt*down
        J[h, h] += dt*down
        dflow = b[k]*n[l] - (d[k] + 2.0*e2[k]*ne)*n[h]
        dne[l] += dt*dflow
        dne[h] -= dt*dflow
        if energy:
            J[L, h] += dt*(ne*lam[k] + c[k]*erad[k])/1.5
            dne[L] += dt*n[h]*lam[k]/1.5
    for i in range(L):
        J[i, i] += 1.0
        for j in range(L):
            J[i, j] += dne[i]*q[j]
    if not energy:
        J[L, L] = 1.0
        return
    for j in range(L):
        dU = 0.0 if eos_logT.size > 0 else 1.5*q[j]*T + B[j]
        J[L, j] += (dU - dt*eabs[j])/1.5 + dne[L]*q[j]
    if Ti_old >= 0.0:
        Q0 = _exchange(n, q, T, Ti_old, N, dt)
        dn = 1e-7*N
        n_p = n.copy()
        for j in range(L):
            n_p[j] = n[j] + dn
            J[L, j] += dt*(_exchange(n_p, q, T, Ti_old, N, dt) - Q0)/dn/1.5
            n_p[j] = n[j]
    dT = 1e-7*T
    K = lo.size
    b2, d2, e22, lam2 = np.empty(K), np.empty(K), np.empty(K), np.empty(K)
    cell_coeffs(T + dT, flags, lo, kind, idx, route, ag, agE, f, b2, d2, e22, lam2)
    F2 = np.empty_like(F)
    cell_residual(n, T + dT, n_old, U_old, N, q, B, lo, hi, a, c, erad, eabs, dt, energy, Ti_old, eos_logT, eos_logU,
                  b2, d2, e22, lam2, F2)
    for i in range(L + 1):
        J[i, L] = (F2[i] - F[i])/dT


@njit(cache=True)
def cell_newton(n0, T0, n_old, U_old, N, q, B, lo, hi, kind, idx, route, a, c, erad, eabs, ag, agE, f,
                dt, energy, Ti_old, eos_logT, eos_logU, flags, tol, max_iter):
    """Returns (n, T, iterations, converged)."""
    L, K = n0.size, lo.size
    n = n0.copy()
    T = T0
    b, d, e2, lam = np.empty(K), np.empty(K), np.empty(K), np.empty(K)
    F = np.empty(L + 1)
    J = np.empty((L + 1, L + 1))
    prev_step = np.inf
    for it in range(1, max_iter + 1):
        cell_coeffs(T, flags, lo, kind, idx, route, ag, agE, f, b, d, e2, lam)
        cell_residual(n, T, n_old, U_old, N, q, B, lo, hi, a, c, erad, eabs, dt, energy, Ti_old, eos_logT, eos_logU,
                      b, d, e2, lam, F)
        res = abs(F[L])/T
        for s in range(L):
            res = max(res, abs(F[s]))
        if not np.isfinite(res):
            return n, T, it, False
        if res < tol:
            return n, T, it - 1, True
        cell_jacobian(n, T, n_old, U_old, N, q, B, lo, hi, kind, idx, route, a, c, erad, eabs, ag, agE, f,
                      dt, energy, Ti_old, eos_logT, eos_logU, flags, b, d, e2, lam, F, J)
        dx = -np.linalg.solve(J, F)
        step = 0.0
        total = 0.0
        for s in range(L):
            step = max(step, abs(dx[s]))
            n[s] = max(n[s] + dx[s]*N, 0.0)
            total += n[s]
        for s in range(L):
            n[s] *= N/total
        T_new = min(max(T + dx[L], 0.2*T), 5.0*T)
        step = max(step, abs(T_new - T)/T)
        T = T_new
        if step < tol or (step < 1e-7 and step > 0.25*prev_step):
            return n, T, it, True
        prev_step = step
    return n, T, max_iter, False


@njit(cache=True)
def cell_solve(n_guess, T_guess, n_old, T_old, U_old, N, q, B, lo, hi, kind, idx, route, a, c, erad, eabs,
               ag, agE, f, dt, energy, Ti_old, eos_logT, eos_logU, flags, tol, max_iter):
    """Newton from the guess; on failure, continuation in dt from the old state."""
    n, T, total, ok = cell_newton(n_guess, T_guess, n_old, U_old, N, q, B, lo, hi, kind, idx, route, a, c,
                                  erad, eabs, ag, agE, f, dt, energy, Ti_old, eos_logT, eos_logU, flags,
                                  tol, max_iter)
    if ok:
        return n, T, total, True
    theta, dtheta = 0.0, 0.125
    n_c, T_c = n_old.copy(), T_old
    while theta < 1.0:
        step = min(dtheta, 1.0 - theta)
        n_try, T_try, k, ok = cell_newton(n_c, T_c, n_old, U_old, N, q, B, lo, hi, kind, idx, route, a, c,
                                          erad, eabs, ag, agE, f, (theta + step)*dt, energy, Ti_old,
                                          eos_logT, eos_logU, flags, tol, max_iter)
        total += k
        if ok:
            theta += step
            n_c, T_c = n_try, T_try
            dtheta = 2.0*step
        else:
            dtheta = 0.5*step
            if dtheta < 1e-8:
                return n_c, T_c, total, False
    return n_c, T_c, total, True


@njit(cache=True)
def solve_cells(n_guess, T_guess, n_old, T_old, U_old, N, q, B, lo, hi, kind, idx, route, a, c, erad, eabs,
                ag, agE, f, dt, energy, Ti_old, eos_logT, eos_logU, flags, tol, max_iter):
    """Per-cell arrays: a (M, K), c (M, K), erad (M, K), eabs (M, L), ag/agE (M, Z), Ti_old (M,),
    eos_logU (M, len(eos_logT)) (eos_logT empty: population-based energy)."""
    M = n_guess.shape[0]
    n_new = np.empty_like(n_guess)
    T_new = np.empty(M)
    iters = np.zeros(M, dtype=np.int64)
    ok = np.ones(M, dtype=np.bool_)
    for i in range(M):
        n_i, T_i, k, ok_i = cell_solve(n_guess[i], T_guess[i], n_old[i], T_old[i], U_old[i], N[i], q, B,
                                       lo, hi, kind, idx, route, a[i], c[i], erad[i], eabs[i], ag[i], agE[i],
                                       f, dt, energy, Ti_old[i], eos_logT, eos_logU[i], flags, tol, max_iter)
        n_new[i] = n_i
        T_new[i] = T_i
        iters[i] = k
        ok[i] = ok_i
    return n_new, T_new, iters, ok


@njit(cache=True)
def escaping_power(n, T, q, lo, hi, kind, idx, route, ag, agE, f, flags):
    """Per cell: recombination energy leaving the gas, excluding ground-capture photons [keV/(cm^3 ns)]."""
    M, L = n.shape
    K = lo.size
    Z = ag.shape[1]
    out = np.zeros(M)
    b, d, e2, lam = np.empty(K), np.empty(K), np.empty(K), np.empty(K)
    for i in range(M):
        cell_coeffs(T[i], flags, lo, kind, idx, route, ag[i], agE[i], f, b, d, e2, lam)
        ne = 0.0
        for s in range(L):
            ne += q[s]*n[i, s]
        for k in range(K):
            out[i] += ne*n[i, hi[k]]*lam[k]
        for m in range(Z):
            out[i] -= ne*n[i, m + 1]*agE[i, m]
    return out
