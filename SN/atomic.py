"""Vectorized nitrogen atomic rate coefficients (keV, cm, ns units).

Ports the per-level scalar fits in Utils/CrossSectionFunctions.py (class Nitrogen)
to numpy arrays over an array of temperatures T, shape (M,) -> (M, 7), column m
being the transition between charge states m and m+1. Does not use the buggy
`tbr_n`; three-body recombination is derived here from detailed balance.
"""
import numpy as np

import Utils.Constants as Constants

Z = 7

# Ionization energies Eth[m], state m -> m+1 [keV] (Nitrogen().Eth).
ETH = np.array([0.01453, 0.02960, 0.04745, 0.07747, 0.09789, 0.5521, 0.6671])

# Ground-TERM statistical weights (2S+1)(2L+1) for states 0..7: N I 4S, N II 3P, N III 2P, N IV 1S,
# N V 2S, N VI 1S, N VII 2S, bare. Utils' g_q uses J-level weights (N II 3P0 = 1, N III 2P1/2 = 2), which
# is wrong when fine-structure levels are thermally populated and makes Milne ground recombination exceed
# the total recombination rate for N II -> N I.
G_STAT = np.array([4.0, 9.0, 6.0, 1.0, 2.0, 1.0, 2.0, 1.0])

# Cumulative ionization energy to reach state m from state 0 [keV].
B_CUM = np.concatenate(([0.0], np.cumsum(ETH)))

# Inner-shell (K) edges where Nitrogen().pi_n switches to a subshell sum (Nitrogen().Emax); He-/H-like
# have no inner shell. Photoionization above these leaves a 1s hole, i.e. not the ground state.
EMAX = np.array([0.4048, 0.4236, 0.4473, 0.4753, 0.5043, np.inf, np.inf])

# Radiative recombination fit parameters (rr_n1..rr_n7), column m = level (m+1).
_RR_A = np.array([6.387e-10, 2.410e-9, 7.923e-10, 1.553e-10, 6.245e-11, 2.388e-10, 6.170e-10])
_RR_B = np.array([0.7308, 0.7948, 0.7768, 0.6682, 0.4985, 0.6732, 0.7481])
_RR_T0 = np.array([9.467e-2, 0.1231, 3.750, 1.823e2, 1.957e3, 3.960e2, 1.316e2]) * Constants.k_B
_RR_T1 = np.array([2.954e6, 3.016e6, 3.468e6, 7.751e6, 2.177e7, 3.583e7, 3.427e7]) * Constants.k_B
_RR_C = np.array([0.2440, 0.0774, 0.0223, 0.0, 0.0, 0.0, 0.0])
_RR_T2 = np.array([6.739e4, 1.106e5, 7.206e4, 0.0, 0.0, 0.0, 0.0]) * Constants.k_B

# Electron-impact ionization (Voronov 1997) fit parameters (sigma_n1..sigma_n7), column m = level m.
_EII_P = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0])
_EII_A = np.array([0.482e-7, 0.298e-7, 0.810e-8, 0.371e-8, 0.151e-8, 0.371e-9, 0.777e-10])
_EII_X = np.array([0.0652, 0.310, 0.350, 0.549, 0.0167, 0.546, 0.624])
_EII_K = np.array([0.42, 0.30, 0.24, 0.18, 0.74, 0.29, 0.16])

_IS2INS = 1e-9  # Conversion factor from 1/s to 1/ns.


def rr_coeff(T):
    """Radiative recombination coefficient [cm^3/ns], column m = m+1 -> m."""
    T = np.atleast_1d(np.asarray(T, float))[:, None]
    with np.errstate(under='ignore'):
        B = _RR_B + _RR_C * np.exp(-_RR_T2 / T)
    return _IS2INS * _RR_A / (np.sqrt(T / _RR_T0) * (1 + np.sqrt(T / _RR_T0)) ** (1 - B)
                              * (1 + np.sqrt(T / _RR_T1)) ** (1 + B))


def _eii_pref(U):
    """A*(1+P*sqrt(U))/(X+U)*U**k, i.e. eii_coeff without the exp(-U) factor."""
    return _IS2INS * _EII_A * (1 + _EII_P * np.sqrt(U)) / (_EII_X + U) * U ** _EII_K


def eii_coeff(T):
    """Electron-impact ionization coefficient [cm^3/ns], column m = m -> m+1."""
    T = np.atleast_1d(np.asarray(T, float))[:, None]
    U = ETH / T
    with np.errstate(under='ignore'):
        return _eii_pref(U) * np.exp(-U)


def saha_factor(T):
    """LTE n_{m+1}*n_e/n_m without the exp(-ETH/T) factor [cm^-3], shape (M, 7)."""
    T = np.atleast_1d(np.asarray(T, float))[:, None]
    hc = Constants.h * Constants.c
    core = (2 * np.pi * Constants.me_keV * T / hc ** 2) ** 1.5
    return 2 * (G_STAT[1:] / G_STAT[:-1]) * core


def tbr_coeff(T):
    """Three-body recombination coefficient [cm^6/ns], column m = m+1 -> m (detailed balance)."""
    T_col = np.atleast_1d(np.asarray(T, float))[:, None]
    U = ETH / T_col
    return _eii_pref(U) / saha_factor(T)


def saha_ratio(T, ne):
    """Equilibrium n_{m+1}/n_m, shape (M, 7). ne : (M,) electron density [cm^-3]."""
    T_col = np.atleast_1d(np.asarray(T, float))[:, None]
    ne_col = np.atleast_1d(np.asarray(ne, float))[:, None]
    U = ETH / T_col
    with np.errstate(under='ignore'):
        return saha_factor(T) * np.exp(-U) / ne_col


def ground_recombination_spectrum(T, group_edges, sigma_pi):
    """
    Milne-relation (detailed balance) recombination into the ground state of charge state m
    from m+1, per photon-energy group [cm^3/ns], shape (M, 7, G):
        alpha_g(E) dE = 8 pi E^2 / (h^3 c^2) sigma_m(E) exp(-(E - ETH_m)/T) dE / saha_factor_m(T).
    sigma_pi : (7, G) flat group-averaged cross sections; within the threshold group the average is
    rescaled to the part of the group above threshold. Only the outer-shell channel (E < EMAX) is used.
    Remaining non-ground channels in the total cross sections (e.g. 2s ionization) make this an upper
    bound for N I-N III; callers should cap it at the total recombination rate.
    """
    T = np.atleast_1d(np.asarray(T, float))
    lo, hi = group_edges[:-1][None, :], group_edges[1:][None, :]
    a = np.maximum(lo, ETH[:, None])
    above = hi > ETH[:, None]
    sigma_above = np.where(above, sigma_pi*(hi - lo)/np.where(above, hi - a, 1.0), 0.0)
    pref = 8.0*np.pi/(Constants.h**3*Constants.c**2)*sigma_above
    b = np.minimum(hi, EMAX[:, None])
    above &= b > a

    Tc = T[:, None, None]
    x_a = (a - ETH[:, None])[None]/Tc
    x_b = (b - ETH[:, None])[None]/Tc
    with np.errstate(under='ignore', over='ignore', invalid='ignore'):
        integral = Tc*(np.exp(-x_a)*(a**2 + 2*a*Tc + 2*Tc**2) - np.exp(-x_b)*(b**2 + 2*b*Tc + 2*Tc**2))
    integral = np.where(above[None], np.maximum(integral, 0.0), 0.0)
    return pref[None]*integral/saha_factor(T)[:, :, None]
