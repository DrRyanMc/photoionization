"""Compiled ground-state (Milne) recombination: coefficients and isotropic emission source per cell."""
import numpy as np
from numba import njit

import Utils.Constants as Constants
from SN import atomic

_ETH = atomic.ETH.copy()
_SAHA_G = 2.0*atomic.G_STAT[1:]/atomic.G_STAT[:-1]
_SAHA_C = 2.0*np.pi*Constants.me_keV/(Constants.h*Constants.c)**2
_X_CUT = 80.0  # exp(-80) ~ 2e-35: groups this far above threshold do not contribute


def milne_tables(group_edges, sigma_pi):
    """Per-(transition, group) prefactor and integration limits used by ground_capture."""
    lo, hi = group_edges[:-1][None, :], group_edges[1:][None, :]
    eth = atomic.ETH[:, None]
    a = np.maximum(lo, eth)
    b = np.minimum(hi, atomic.EMAX[:, None])
    above = (hi > eth) & (b > a)
    sigma_above = np.where(above, sigma_pi*(hi - lo)/np.where(above, hi - a, 1.0), 0.0)
    pref = 8.0*np.pi/(Constants.h**3*Constants.c**2)*sigma_above
    return np.ascontiguousarray(pref), np.ascontiguousarray(np.where(above, a, 0.0)), np.ascontiguousarray(b)


@njit(cache=True)
def ground_capture(T, n, ne, rr, pref, a, b, E, ag, agE, emission):
    """
    For each cell: capped ground-capture coefficients ag [cm^3/ns], agE [keV cm^3/ns] (M, Z) and the
    isotropic emission rate density emission[g, i] = n_e sum_m n_{m+1} alpha_{g,m} [photons/(cm^3 ns)].
    Matches atomic.ground_recombination_spectrum (capped at rr) summed/contracted accordingly.
    n : (M, >= Z+1) level densities, ground charge states first; ne : (M,) electron density.
    """
    M, Z = rr.shape
    G = E.size
    spec = np.empty(G)
    for i in range(M):
        Ti = T[i]
        for g in range(G):
            emission[g, i] = 0.0
        for m in range(Z):
            saha = _SAHA_G[m]*(_SAHA_C*Ti)**1.5
            eth = _ETH[m]
            total = 0.0
            g_last = -1
            for g in range(G):
                spec[g] = 0.0
                if pref[m, g] == 0.0:
                    continue
                xa = (a[m, g] - eth)/Ti
                if xa > _X_CUT:
                    break
                xb = (b[m, g] - eth)/Ti
                lo, hi = a[m, g], b[m, g]
                val = Ti*(np.exp(-xa)*(lo*lo + 2*lo*Ti + 2*Ti*Ti) - np.exp(-xb)*(hi*hi + 2*hi*Ti + 2*Ti*Ti))
                spec[g] = pref[m, g]*max(val, 0.0)/saha
                total += spec[g]
                g_last = g
            cap = 1.0
            if total > rr[i, m] and total > 0.0:
                cap = rr[i, m]/total
            ag[i, m] = cap*total
            s_e = 0.0
            weight = ne[i]*n[i, m + 1]*cap
            for g in range(g_last + 1):
                s_e += spec[g]*E[g]
                emission[g, i] += weight*spec[g]
            agE[i, m] = cap*s_e


@njit(cache=True)
def excited_capture(T, n, ne, rr, ag, threshold, edges, E, agE, emission):
    """
    Free-bound emission of captures into excited levels, exc = max(rr - ag, 0), added to emission[g, i]
    [photons/(cm^3 ns)], with the photon energy per capture added to agE (so the gas loses exactly what is
    emitted). Spectrum: Milne relation with a Kramers cross section above threshold[m] (binding energy of the
    level), alpha(E) ~ exp(-(E - I)/T)/E, integrated exactly in the exponential with 1/E at mid-group.
    """
    M, Z = rr.shape
    G = E.size
    w = np.empty(G)
    for i in range(M):
        Ti = T[i]
        for m in range(Z):
            exc = rr[i, m] - ag[i, m]
            if exc <= 0.0 or n[i, m + 1] == 0.0:
                continue
            I = threshold[m]
            total = 0.0
            g_last = -1
            for g in range(G):
                w[g] = 0.0
                lo, hi = edges[g], edges[g + 1]
                if hi <= I:
                    continue
                a = max(lo, I)
                xa = (a - I)/Ti
                if xa > _X_CUT:
                    break
                w[g] = -Ti*np.exp(-xa)*np.expm1(-(hi - a)/Ti)/(0.5*(a + hi))
                total += w[g]
                g_last = g
            if total <= 0.0:
                continue
            weight = ne[i]*n[i, m + 1]*exc/total
            s_e = 0.0
            for g in range(g_last + 1):
                s_e += w[g]*E[g]
                emission[g, i] += weight*w[g]
            agE[i, m] += exc*s_e/total
