"""
LTE (Saha) equation of state for nitrogen from SN.atomic data, used by the solver's energy_model='lte_eos'
(a HELIOS-like energy equation: internal energy from an LTE EOS, non-LTE kinetics for the opacities).

Ground-term statistical weights only (no excited-level partition functions, no continuum lowering), so
this is the LTE limit of our own kinetics. E(N, T) = 1.5 N (1 + Z) T + N * sum_m f_m B_m   [keV/cm^3].
"""
import numpy as np

from SN import atomic


def saha_fractions(N, T, iterations=200):
    """LTE charge-state fractions f (..., Z+1) and mean charge for nucleus density N [1/cm^3] and T [keV]."""
    N, T = np.broadcast_arrays(np.asarray(N, float), np.asarray(T, float))
    shape = T.shape
    N, T = N.ravel(), T.ravel()
    log_S = np.log(atomic.saha_factor(T)) - atomic.ETH[None, :]/T[:, None]  # log(n_{m+1} n_e / n_m)
    cum = np.concatenate((np.zeros((T.size, 1)), np.cumsum(log_S, axis=1)), axis=1)
    m = np.arange(atomic.Z + 1)

    def fractions(log_ne):
        log_x = cum - m[None, :]*log_ne[:, None]
        log_x -= log_x.max(axis=1, keepdims=True)
        x = np.exp(log_x)
        return x/x.sum(axis=1, keepdims=True)

    lo = np.log(1e-30*N)
    hi = np.log(atomic.Z*N)
    for _ in range(iterations):
        mid = 0.5*(lo + hi)
        excess = fractions(mid) @ m*N - np.exp(mid)  # electrons supplied by the ions minus guessed n_e
        lo = np.where(excess > 0, mid, lo)
        hi = np.where(excess > 0, hi, mid)
    f = fractions(0.5*(lo + hi))
    return f.reshape(shape + (atomic.Z + 1,)), (f @ m).reshape(shape)


def internal_energy(N, T):
    """LTE internal energy density [keV/cm^3]: thermal (ions + electrons) + ionization."""
    f, Zbar = saha_fractions(N, T)
    return 1.5*np.asarray(N)*(1.0 + Zbar)*np.asarray(T) + np.asarray(N)*(f @ atomic.B_CUM)


def energy_table(N_cells, T_min=1e-6, T_max=2.0, points=801):
    """(log T grid (K,), log U table (M, K)) for log-log interpolation of the LTE energy per cell."""
    T = np.geomspace(T_min, T_max, points)
    N_cells = np.atleast_1d(np.asarray(N_cells, float))
    unique, inverse = np.unique(N_cells, return_inverse=True)
    logU = np.log(np.array([internal_energy(np.full_like(T, n), T) for n in unique]))
    return np.log(T), np.ascontiguousarray(logU[inverse])


def interpolate(logT_grid, logU, T):
    """Per-cell LTE energy: logU (M, K) table rows, T (M,) -> (M,); log-log, linear extrapolation outside."""
    x = np.log(T)
    i = np.clip(np.searchsorted(logT_grid, x) - 1, 0, logT_grid.size - 2)
    w = (x - logT_grid[i])/(logT_grid[i + 1] - logT_grid[i])
    rows = np.arange(logU.shape[0])
    return np.exp((1.0 - w)*logU[rows, i] + w*logU[rows, i + 1])
