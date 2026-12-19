"""
Compiled per-cell backward-Euler solve for charge states and electron temperature.

Same equations as PIFrontSolver._residual: for each cell, unknowns x = (n/N, T) with
    Rn = (n - n_old - dt K(T, n_e) n)/N
    RT = (U(n, T) - U_old - dt [sum_m e_m n_m - n_e sum_m n_{m+1} L_m(T)])/(1.5 N)
where L_m = agE_m + max(rr_m - ag_m, 0)*(p_fb (1.5 T + Eth_m/n^2) + p_line Eth_m (1 - 1/n^2)) is the
recombination energy leaving the gas (ag = agE = 0, p_fb = p_line = 1 recovers "all recombination
radiation escapes").
Newton with an analytic n-Jacobian and a finite-difference T column; if Newton fails, the
same equation is solved by continuation in dt (theta*dt, theta -> 1).
"""
import numpy as np
from numba import njit

import Utils.Constants as Constants
from SN import atomic

_ETH = atomic.ETH.copy()
_B_CUM = atomic.B_CUM.copy()
_SAHA_G = 2.0*atomic.G_STAT[1:]/atomic.G_STAT[:-1]
_SAHA_C = 2.0*np.pi*Constants.me_keV/(Constants.h*Constants.c)**2
_RR = np.vstack([atomic._RR_A, atomic._RR_B, atomic._RR_T0, atomic._RR_T1, atomic._RR_C, atomic._RR_T2])
_EII = np.vstack([atomic._EII_A, atomic._EII_P, atomic._EII_X, atomic._EII_K])


@njit(cache=True)
def cell_rates(T, mult, eii, rr, tbr):
    """Rate coefficients times mult = (eii, rr, tbr) multipliers; 0 disables a process."""
    for m in range(eii.size):
        U = _ETH[m]/T
        pref = 1e-9*_EII[0, m]*(1.0 + _EII[1, m]*np.sqrt(U))/(_EII[2, m] + U)*U**_EII[3, m]
        eii[m] = mult[0]*pref*np.exp(-U) if mult[0] != 0.0 else 0.0
        tbr[m] = mult[2]*pref/(_SAHA_G[m]*(_SAHA_C*T)**1.5) if mult[2] != 0.0 else 0.0
        if mult[1] != 0.0:
            B = _RR[1, m] + _RR[4, m]*np.exp(-_RR[5, m]/T)
            s0 = np.sqrt(T/_RR[2, m])
            rr[m] = mult[1]*1e-9*_RR[0, m]/(s0*(1.0 + s0)**(1.0 - B)*(1.0 + np.sqrt(T/_RR[3, m]))**(1.0 + B))
        else:
            rr[m] = 0.0


@njit(cache=True)
def _rr_loss(T, rr, ag, agE, f, m):
    """
    Energy radiated away per (n_e n_{m+1}) [keV cm^3/ns]: ground-capture photons + escaping parts of
    excited captures into level n: free-bound photon (1.5T + Eth/n^2, escape f[0]) and cascade lines
    (Eth (1 - 1/n^2), escape f[1]); f = (p_fb, p_line, 1/n^2).
    """
    exc = max(rr[m] - ag[m], 0.0)
    return agE[m] + exc*(f[0]*(1.5*T + f[2]*_ETH[m]) + f[1]*(1.0 - f[2])*_ETH[m])


@njit(cache=True)
def cell_residual(n, T, n_old, U_old, N, I, e, ag, agE, f, dt, energy, eii, rr, tbr, F):
    L = n.size
    ne = 0.0
    for m in range(L):
        ne += m*n[m]
    for m in range(L):
        F[m] = n[m] - n_old[m]
    for m in range(L - 1):
        up = (I[m] + ne*eii[m])*n[m]
        down = ne*(rr[m] + ne*tbr[m])*n[m + 1]
        F[m] -= dt*(down - up)
        F[m + 1] -= dt*(up - down)
    for m in range(L):
        F[m] /= N
    if not energy:
        F[L] = 0.0
        return
    gain = 0.0
    U = 1.5*(N + ne)*T
    for m in range(L - 1):
        gain += e[m]*n[m] - ne*n[m + 1]*_rr_loss(T, rr, ag, agE, f, m)
    for m in range(L):
        U += n[m]*_B_CUM[m]
    F[L] = (U - U_old - dt*gain)/(1.5*N)


@njit(cache=True)
def cell_jacobian(n, T, n_old, U_old, N, I, e, ag, agE, f, dt, energy, flags, eii, rr, tbr, F, J):
    """Jacobian of cell_residual w.r.t. (n/N, T); F must hold the residual at (n, T)."""
    L = n.size
    ne = 0.0
    for m in range(L):
        ne += m*n[m]
    J[:, :] = 0.0
    dKn = np.zeros(L)
    for m in range(L - 1):
        ion = I[m] + ne*eii[m]
        rec = ne*(rr[m] + ne*tbr[m])
        J[m, m] += dt*ion
        J[m + 1, m] -= dt*ion
        J[m, m + 1] -= dt*rec
        J[m + 1, m + 1] += dt*rec
        flow = eii[m]*n[m] - (rr[m] + 2.0*ne*tbr[m])*n[m + 1]
        dKn[m] -= flow
        dKn[m + 1] += flow
    for i in range(L):
        J[i, i] += 1.0
        for j in range(L):
            J[i, j] -= dt*dKn[i]*j
    if not energy:
        J[L, L] = 1.0
        return
    s = 0.0
    for m in range(L - 1):
        s += n[m + 1]*_rr_loss(T, rr, ag, agE, f, m)
    for j in range(L):
        dgain = -j*s
        if j >= 1:
            dgain -= ne*_rr_loss(T, rr, ag, agE, f, j - 1)
        if j < L - 1:
            dgain += e[j]
        J[L, j] = (1.5*j*T + _B_CUM[j] - dt*dgain)/1.5
    dT = 1e-7*T
    eii2, rr2, tbr2 = np.empty_like(eii), np.empty_like(rr), np.empty_like(tbr)
    cell_rates(T + dT, flags, eii2, rr2, tbr2)
    F2 = np.empty_like(F)
    cell_residual(n, T + dT, n_old, U_old, N, I, e, ag, agE, f, dt, energy, eii2, rr2, tbr2, F2)
    for i in range(L + 1):
        J[i, L] = (F2[i] - F[i])/dT


@njit(cache=True)
def cell_newton(n0, T0, n_old, U_old, N, I, e, ag, agE, f, dt, energy, flags, tol, max_iter):
    """Returns (n, T, iterations, converged)."""
    L = n0.size
    n = n0.copy()
    T = T0
    eii, rr, tbr = np.empty(L - 1), np.empty(L - 1), np.empty(L - 1)
    F = np.empty(L + 1)
    J = np.empty((L + 1, L + 1))
    prev_step = np.inf
    for k in range(1, max_iter + 1):
        cell_rates(T, flags, eii, rr, tbr)
        cell_residual(n, T, n_old, U_old, N, I, e, ag, agE, f, dt, energy, eii, rr, tbr, F)
        res = abs(F[L])/T
        for m in range(L):
            res = max(res, abs(F[m]))
        if not np.isfinite(res):
            return n, T, k, False
        if res < tol:
            return n, T, k - 1, True
        cell_jacobian(n, T, n_old, U_old, N, I, e, ag, agE, f, dt, energy, flags, eii, rr, tbr, F, J)
        dx = -np.linalg.solve(J, F)
        step = 0.0
        total = 0.0
        for m in range(L):
            step = max(step, abs(dx[m]))
            n[m] = max(n[m] + dx[m]*N, 0.0)
            total += n[m]
        for m in range(L):
            n[m] *= N/total
        T_new = min(max(T + dx[L], 0.2*T), 5.0*T)
        step = max(step, abs(T_new - T)/T)
        T = T_new
        # Ill-conditioned (dt*rate >> 1) systems stall at a round-off floor above tol.
        if step < tol or (step < 1e-7 and step > 0.25*prev_step):
            return n, T, k, True
        prev_step = step
    return n, T, max_iter, False


@njit(cache=True)
def cell_solve(n_guess, T_guess, n_old, T_old, U_old, N, I, e, ag, agE, f, dt, energy, flags, tol, max_iter):
    """Newton from the guess; on failure, continuation in dt from the old state."""
    n, T, total, ok = cell_newton(n_guess, T_guess, n_old, U_old, N, I, e, ag, agE, f, dt, energy, flags,
                                  tol, max_iter)
    if ok:
        return n, T, total, True
    theta, dtheta = 0.0, 0.125
    n_c, T_c = n_old.copy(), T_old
    while theta < 1.0:
        step = min(dtheta, 1.0 - theta)
        n_try, T_try, k, ok = cell_newton(n_c, T_c, n_old, U_old, N, I, e, ag, agE, f, (theta + step)*dt,
                                          energy, flags, tol, max_iter)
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
def solve_cells(n_guess, T_guess, n_old, T_old, U_old, N, I, e, ag, agE, f, dt, energy, flags, tol, max_iter):
    """ag, agE : (M, Z) ground-state recombination [cm^3/ns] and energy [keV cm^3/ns] coefficients."""
    M = n_guess.shape[0]
    n_new = np.empty_like(n_guess)
    T_new = np.empty(M)
    iters = np.zeros(M, dtype=np.int64)
    ok = np.ones(M, dtype=np.bool_)
    for i in range(M):
        n_i, T_i, k, ok_i = cell_solve(n_guess[i], T_guess[i], n_old[i], T_old[i], U_old[i], N[i],
                                       I[i], e[i], ag[i], agE[i], f, dt, energy, flags, tol, max_iter)
        n_new[i] = n_i
        T_new[i] = T_i
        iters[i] = k
        ok[i] = ok_i
    return n_new, T_new, iters, ok
