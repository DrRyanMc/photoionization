"""Multigroup energy discretization and cross-section averaging utilities.

Units: energy keV, length cm, time ns.
"""
import numpy as np
from scipy import integrate
from scipy.special import zeta as _hurwitz_zeta

import Utils.Constants as Constants

_ZETA3 = float(_hurwitz_zeta(3.0, 1.0))

# L-subshell thresholds from Utils/CrossSectionFunctions.py pi_n1, pi_n2, pi_n3
# (Eth_subshell arrays) not already present in Nitrogen().Eth or Nitrogen().Emax.
NITROGEN_EXTRA_BREAKPOINTS = np.array([0.02541, 0.03796, 0.05545])


def paper_group_edges():
    """Return the 341-edge (340-group) Henis & Salzmann (2022) energy grid [keV]."""
    return np.linspace(0.001, 5.0, 341)


def make_group_edges(e_min, e_max, n_groups, spacing='linear'):
    """Return n_groups+1 group edges [keV] spaced linearly or logarithmically."""
    if spacing == 'linear':
        return np.linspace(e_min, e_max, n_groups + 1)
    if spacing == 'log':
        return np.logspace(np.log10(e_min), np.log10(e_max), n_groups + 1)
    raise ValueError("spacing must be 'linear' or 'log'")


def insert_line_edges(edges, centers, core, outer, n_side):
    """
    Add edges at E0 +/- geomspace(core, outer, n_side) around each line centre E0 [keV] to resolve its profile
    (one core group of half-width core, log-spaced wing groups out to outer). Existing edges within the
    refined window are removed so that no sliver groups remain.
    """
    edges = np.asarray(edges, float)
    offsets = np.geomspace(core, outer, n_side)
    keep = np.ones(edges.size, bool)
    new = []
    for E0 in np.atleast_1d(centers):
        keep &= np.abs(edges - E0) > outer
        new.append(E0 - offsets)
        new.append(E0 + offsets)
    return np.unique(np.concatenate([edges[keep]] + new))


def _number_integrand(x):
    """Integrand x^2/(e^x - 1) of the Planck photon-number spectrum."""
    if x < 1e-8:
        return x
    if x > 700:
        return 0.0
    return x*x/np.expm1(x)


def _energy_integrand(x):
    """Integrand x^3/(e^x - 1) of the Planck photon-energy spectrum."""
    if x < 1e-8:
        return x*x
    if x > 700:
        return 0.0
    return x**3/np.expm1(x)


def _quad(integrand, a, b):
    """Integrate integrand from a to b with a tight relative tolerance."""
    val, _ = integrate.quad(integrand, a, b, epsabs=0, epsrel=1e-12, limit=200)
    return val


def _planck_fraction(e_lo, e_hi, T, integrand, total):
    """Shared implementation for the Planck number/energy fraction functions."""
    lo, hi = np.broadcast_arrays(np.asarray(e_lo, dtype=float), np.asarray(e_hi, dtype=float))
    scalar = lo.ndim == 0
    lo = np.atleast_1d(lo)
    hi = np.atleast_1d(hi)
    out = np.empty(lo.shape, dtype=float)
    flat_out, flat_lo, flat_hi = out.reshape(-1), lo.reshape(-1), hi.reshape(-1)
    for i in range(flat_lo.size):
        flat_out[i] = _quad(integrand, flat_lo[i]/T, flat_hi[i]/T)/total
    return out.item() if scalar else out


def planck_number_fraction(e_lo, e_hi, T):
    """Fraction of blackbody photon number in [e_lo, e_hi] keV at temperature T [keV]."""
    return _planck_fraction(e_lo, e_hi, T, _number_integrand, 2*_ZETA3)


def planck_energy_fraction(e_lo, e_hi, T):
    """Fraction of blackbody photon energy in [e_lo, e_hi] keV at temperature T [keV]."""
    return _planck_fraction(e_lo, e_hi, T, _energy_integrand, np.pi**4/15)


def blackbody_energy_current(T):
    """Return the blackbody energy current sigma_SB*T^4 [keV/(cm^2 ns)]."""
    return Constants.a*Constants.c*T**4/4/Constants.keV2GJ


def blackbody_photon_current(T):
    """Return the blackbody photon number current [photons/(cm^2 ns)]."""
    mean_photon_energy = (np.pi**4/15)/(2*_ZETA3)*T
    return blackbody_energy_current(T)/mean_photon_energy


def incident_group_current(edges, T):
    """Return per-group incident photon current [photons/(cm^2 ns)], shape (G,)."""
    edges = np.asarray(edges, dtype=float)
    return blackbody_photon_current(T)*planck_number_fraction(edges[:-1], edges[1:], T)


def cross_section_breakpoints(material):
    """Return sorted unique photon energies [keV] where sigma(E) is discontinuous."""
    pts = np.concatenate((material.Eth, material.Emax, NITROGEN_EXTRA_BREAKPOINTS))
    return np.unique(pts)


# Verner 1s subshell fit (E0 [keV], sigma0 [Mb], ya, P) for N I-N V, from Utils/CrossSectionFunctions.py.
_N_K_SHELL = np.array([[0.1270, 47.48, 138.0, 1.252],
                       [0.1242, 50.02, 91.00, 1.335],
                       [0.1220, 52.35, 94.28, 1.335],
                       [0.1070, 70.46, 53.42, 1.552],
                       [0.1060, 73.04, 55.47, 1.528]])


class WithoutInnerShell:
    """Nitrogen cross sections with 1s photoionization removed for the given charge states (E >= Emax)."""

    def __init__(self, material, levels=(0, 1, 2, 3)):
        self.material = material
        self.levels = tuple(levels)
        self.Eth, self.Emax = material.Eth, material.Emax

    def k_shell(self, E, level):
        E0, sigma0, ya, P = _N_K_SHELL[level]
        y = E/E0
        return 1e-18*sigma0*(y - 1.0)**2*y**(0.5*P - 5.5)*(1.0 + np.sqrt(y/ya))**(-P)

    def pi_n(self, E, level):
        sigma = self.material.pi_n(E, level)
        if level in self.levels and E >= self.Emax[level]:
            sigma -= self.k_shell(E, level)
        return sigma


def _sub_edges(lo, hi, breakpoints):
    """Return sorted sub-interval edges within [lo, hi] including interior breakpoints."""
    interior = breakpoints[(breakpoints > lo) & (breakpoints < hi)]
    return np.concatenate(([lo], np.sort(interior), [hi]))


def _planck_weight(E, T):
    """Unnormalized photon-number Planck weight E^2/(e^(E/T) - 1)."""
    x = E/T
    return E*T if x < 1e-10 else E*E/np.expm1(x)


def group_cross_sections(edges, material, weight='flat', T=None):
    """Return group-averaged photoionization cross sections, shape (7, G) [cm^2]."""
    edges = np.asarray(edges, dtype=float)
    n_groups = edges.size - 1
    n_levels = material.Eth.size
    breakpoints = cross_section_breakpoints(material)
    result = np.zeros((n_levels, n_groups))

    if weight not in ('flat', 'planck'):
        raise ValueError("weight must be 'flat' or 'planck'")
    if weight == 'planck' and T is None:
        raise ValueError("T is required for weight='planck'")

    for g in range(n_groups):
        lo, hi = edges[g], edges[g + 1]
        sub_edges = _sub_edges(lo, hi, breakpoints)

        if weight == 'flat':
            denom = hi - lo
        else:
            denom = 2*_ZETA3*T**3*planck_number_fraction(lo, hi, T)

        for level in range(n_levels):
            eth = material.Eth[level]
            if hi <= eth:
                continue

            numer = 0.0
            for i in range(sub_edges.size - 1):
                a, b = sub_edges[i], sub_edges[i + 1]
                if b <= eth:
                    continue
                a = max(a, eth)

                if weight == 'flat':
                    def integrand(E, level=level):
                        return float(material.pi_n(float(E), int(level)))
                else:
                    def integrand(E, level=level):
                        return float(material.pi_n(float(E), int(level)))*_planck_weight(E, T)

                val, _ = integrate.quad(integrand, a, b, epsabs=0, epsrel=1e-10, limit=200)
                numer += val

            result[level, g] = numer/denom

    return result
