"""
Multigroup, time-dependent S_N transport in a 1D slab for a pure absorber.

Discretization: linear discontinuous Galerkin in space (lumped or consistent mass),
backward Euler in time, upwind sweeps. Angular flux is stored at the two nodes of each
cell: psi[g, n, i, 0] at the left edge of cell i, psi[g, n, i, 1] at the right edge.

Equation solved per group g and direction mu_n:
    mu d(psi)/dx + (sigma + 1/(c dt)) psi = q + psi_old/(c dt)
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _cell(a, s, h, q_up, q_dn, psi_in, m_d, m_o):
    # Local frame with flow toward the downstream node; a = |mu|, s = sigma*h.
    a11 = 0.5*a + s*m_d
    a12 = 0.5*a + s*m_o
    a21 = -0.5*a + s*m_o
    a22 = 0.5*a + s*m_d
    b1 = a*psi_in + h*(m_d*q_up + m_o*q_dn)
    b2 = h*(m_o*q_up + m_d*q_dn)
    det = a11*a22 - a12*a21
    return (b1*a22 - a12*b2)/det, (a11*b2 - a21*b1)/det


@njit(cache=True)
def _sweep(edges, mu, sigma, q, psi_left, psi_right, m_d, m_o, psi):
    G, M = sigma.shape
    N = mu.size
    for g in range(G):
        for n in range(N):
            a = abs(mu[n])
            if mu[n] > 0.0:
                inflow = psi_left[g, n]
                for i in range(M):
                    h = edges[i + 1] - edges[i]
                    up, dn = _cell(a, sigma[g, i]*h, h, q[g, n, i, 0], q[g, n, i, 1], inflow, m_d, m_o)
                    psi[g, n, i, 0] = up
                    psi[g, n, i, 1] = dn
                    inflow = dn
            else:
                inflow = psi_right[g, n]
                for i in range(M - 1, -1, -1):
                    h = edges[i + 1] - edges[i]
                    up, dn = _cell(a, sigma[g, i]*h, h, q[g, n, i, 1], q[g, n, i, 0], inflow, m_d, m_o)
                    psi[g, n, i, 1] = up
                    psi[g, n, i, 0] = dn
                    inflow = dn


def sweep(edges, mu, sigma, psi_left, psi_right=None, q=None, psi_old=None, inv_cdt=0.0, lumped=True):
    """
    One transport solve (exact for a pure absorber; no iteration needed).

    edges     : (M+1,) cell edges [cm]
    mu        : (N,) direction cosines
    sigma     : (G, M) absorption coefficient [1/cm]
    psi_left  : (G, N) incoming angular flux at x = edges[0]; only mu > 0 entries are used
    psi_right : (G, N) incoming angular flux at x = edges[-1]; only mu < 0 entries used (default vacuum)
    q         : source broadcastable to (G, N, M, 2), nodal values
    psi_old   : (G, N, M, 2) previous-time angular flux, required if inv_cdt > 0
    inv_cdt   : 1/(c dt) [1/cm]; 0 gives a steady-state solve
    Returns psi with shape (G, N, M, 2).
    """
    edges = np.asarray(edges, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sigma = np.ascontiguousarray(sigma, dtype=float)
    G, M = sigma.shape
    N = mu.size
    shape = (G, N, M, 2)

    q_tot = np.zeros(shape)
    if q is not None:
        q_tot += np.broadcast_to(q, shape)
    if inv_cdt > 0.0:
        q_tot += inv_cdt*psi_old

    psi_left = np.ascontiguousarray(np.broadcast_to(psi_left, (G, N)), dtype=float)
    if psi_right is None:
        psi_right = np.zeros((G, N))
    psi_right = np.ascontiguousarray(np.broadcast_to(psi_right, (G, N)), dtype=float)

    m_d, m_o = (0.5, 0.0) if lumped else (1.0/3.0, 1.0/6.0)
    psi = np.empty(shape)
    _sweep(edges, mu, sigma + inv_cdt, q_tot, psi_left, psi_right, m_d, m_o, psi)
    return psi


def scalar_flux(psi, w):
    """Nodal scalar flux, shape (G, M, 2)."""
    return np.tensordot(w, psi, axes=(0, 1))


def cell_average(nodal):
    """Cell average of a linear nodal field (..., M, 2) -> (..., M)."""
    return 0.5*(nodal[..., 0] + nodal[..., 1])


def current(psi, mu, w):
    """Nodal net current, shape (G, M, 2)."""
    return np.tensordot(w*mu, psi, axes=(0, 1))


def isotropic_inflow(mu, w, incident_current):
    """
    Angular flux on incoming (mu > 0) directions giving the requested half-range
    current per group. With the beam quadrature this is a normally incident beam.
    incident_current : (G,) -> returns (G, N)
    """
    incident_current = np.atleast_1d(incident_current)
    pos = mu > 0.0
    psi = np.zeros((incident_current.size, mu.size))
    psi[:, pos] = incident_current[:, None]/np.sum(w[pos]*mu[pos])
    return psi
