"""
Charge-state kinetics for a single element with Z+1 charge states m = 0..Z.

dn_m/dt = I_{m-1} n_{m-1} - (I_m + A_m) n_m + A_{m+1} n_{m+1}
where I_m [1/ns] ionizes m -> m+1 and A_m [1/ns] recombines m -> m-1.
Rates are frozen over a step and advanced with backward Euler; the resulting matrix is an
M-matrix with zero column sums, so densities stay non-negative and sum(n) is conserved.
"""
import numpy as np


def generator(ion_rate, rec_rate):
    """
    ion_rate : (M, Z)  rate for m -> m+1, m = 0..Z-1
    rec_rate : (M, Z)  rate for m+1 -> m, m = 0..Z-1
    Returns K with shape (M, Z+1, Z+1) such that dn/dt = K n.
    """
    M, Z = ion_rate.shape
    K = np.zeros((M, Z + 1, Z + 1))
    m = np.arange(Z)
    K[:, m + 1, m] += ion_rate
    K[:, m, m] -= ion_rate
    K[:, m, m + 1] += rec_rate
    K[:, m + 1, m + 1] -= rec_rate
    return K


def backward_euler_step(n_old, ion_rate, rec_rate, dt):
    """Solve (I - dt K) n_new = n_old per cell. n_old : (M, Z+1)."""
    K = generator(ion_rate, rec_rate)
    A = np.eye(n_old.shape[1])[None, :, :] - dt*K
    n_new = np.maximum(np.linalg.solve(A, n_old[:, :, None])[:, :, 0], 0.0)
    # Restores exact conservation lost to round-off when dt*rate is huge (ill-conditioned A).
    return n_new*(n_old.sum(axis=1)/n_new.sum(axis=1))[:, None]


def photoionization_rates(sigma_pi, phi):
    """
    sigma_pi : (Z, G) group cross sections [cm^2] for charge states 0..Z-1
    phi      : (G, M) cell-average scalar photon flux [photons/(cm^2 ns)]
    Returns (M, Z) photoionization rates [1/ns].
    """
    return np.einsum('mg,gi->im', sigma_pi, phi)


def absorption_coefficient(n, sigma_pi):
    """n : (M, Z+1) densities [1/cm^3] -> (G, M) absorption coefficient [1/cm]."""
    return np.einsum('mg,im->gi', sigma_pi, n[:, :-1])


def electron_density(n):
    return n @ np.arange(n.shape[1])


def mean_charge(n):
    return electron_density(n)/n.sum(axis=1)
