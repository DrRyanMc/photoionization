"""
Lumped n = 2 excited levels of He-like (N VI) and H-like (N VII) nitrogen (keV, cm, ns units).

States are appended to the ground charge states 0..7: index 8 = N VI 1s2l, index 9 = N VII 2l. Each level
is coupled to its ground state by the resonance line (He-alpha 1s^2 1S - 1s2p 1P, Ly-alpha), electron-impact
excitation (van Regemorter) and de-excitation (detailed balance), and to the next ground ion by
photoionization (Kramers, g_bf = 1), electron-impact ionization (Lotz) and three-body recombination
(detailed balance). Sublevels of n = 2 are assumed statistically populated (fast l- and spin-changing
collisions at n_e ~ 1e21 cm^-3), so the lumped level has the total weight and the line uses the
absorption oscillator strength of the resonance transition.
"""
import numpy as np
from scipy import integrate, special

import Utils.Constants as Constants
from SN import atomic

LOWER = np.array([5, 6])        # ground states: N VI 1s^2, N VII 1s
EXCITED = np.array([8, 9])      # lumped n = 2 levels
NEXT_ION = np.array([6, 7])     # ion left after ionizing the n = 2 electron
CHARGE = np.array([5.0, 6.0])

# Statistically weighted n = 2 energy above ground [keV]: N VI 2 3S 419.80, 2 3P 426.33, 2 1S 426.4,
# 2 1P 430.69 eV (weights 3, 9, 1, 3); N VII hydrogenic 3/4 of the ionization energy.
E_EXC = np.array([0.42593, 0.75*atomic.ETH[6]])
I2 = atomic.ETH[LOWER] - E_EXC  # ionization energy of the n = 2 level [keV]
G_LOWER = atomic.G_STAT[LOWER]
G_EXC = np.array([16.0, 8.0])
G_NEXT = atomic.G_STAT[NEXT_ION]

E_LINE = np.array([0.43069, 0.50030])  # He-alpha (w), Ly-alpha [keV]
F_LINE = np.array([0.675, 0.4162])     # absorption oscillator strengths

_RYD = 0.0136057  # keV
_K_PER_KEV = 1.0/Constants.k_B
_NS = 1e-9  # 1/s -> 1/ns
_LINE_STRENGTH = 1.0976e-19  # pi e^2/(m c) * h [cm^2 keV]: integral of sigma over photon energy per unit f
_KRAMERS = 1.0758e-19  # sigma_th = _KRAMERS/(n I_n) [cm^2] with I_n in keV (7.91e-18 n/Z^2 with Z^2 = n^2 I_n/Ryd)
_LOTZ_A = 4.5e-14  # cm^2 eV^2


def einstein_a():
    """Spontaneous decay rate of the lumped level [1/ns]: A = 6.670e15 (g_l/g_u) f / lambda[A]^2 s^-1."""
    lam = 12.39842/E_LINE
    return _NS*6.670e15*(G_LOWER/G_EXC)*F_LINE/lam**2


def _expe1(x):
    """exp(x) E1(x), finite for large x (asymptotic series above x = 50)."""
    x = np.asarray(x, float)
    big = x > 50.0
    xs = np.where(big, 1.0, x)
    xb = np.where(big, x, 50.0)
    return np.where(big, (1.0 - 1.0/xb + 2.0/xb**2 - 6.0/xb**3 + 24.0/xb**4)/xb,
                    np.exp(xs)*special.exp1(xs))


def deexcitation_coeff(T):
    """Electron-impact de-excitation n=2 -> ground [cm^3/ns], shape (M, 2) (van Regemorter, ions)."""
    T = np.atleast_1d(np.asarray(T, float))[:, None]
    y = E_EXC/T
    gaunt = np.maximum(0.2, np.sqrt(3.0)/(2.0*np.pi)*_expe1(y))
    omega = 8.0*np.pi/np.sqrt(3.0)*G_LOWER*F_LINE*(_RYD/E_EXC)*gaunt
    return _NS*8.63e-6*omega/(G_EXC*np.sqrt(T*_K_PER_KEV))


def excitation_coeff(T):
    """Electron-impact excitation ground -> n=2 [cm^3/ns] by detailed balance, shape (M, 2)."""
    T_col = np.atleast_1d(np.asarray(T, float))[:, None]
    with np.errstate(under='ignore'):
        return deexcitation_coeff(T)*(G_EXC/G_LOWER)*np.exp(-E_EXC/T_col)


def _lotz_pref(T):
    """Lotz ionization rate without exp(-I2/T) [cm^3/ns]: 6.7e-7 a q T^-1.5 e^x E1(x)/x (eV units)."""
    T_ev = 1e3*np.atleast_1d(np.asarray(T, float))[:, None]
    x = 1e3*I2/T_ev
    return _NS*6.7e-7*(_LOTZ_A/1e-14)*_expe1(x)/(x*T_ev**1.5)


def ionization_coeff(T):
    """Electron-impact ionization of the n=2 level [cm^3/ns], shape (M, 2)."""
    T_col = np.atleast_1d(np.asarray(T, float))[:, None]
    with np.errstate(under='ignore'):
        return _lotz_pref(T)*np.exp(-I2/T_col)


def saha_factor(T):
    """LTE n_next n_e / n_exc without exp(-I2/T) [cm^-3], shape (M, 2)."""
    T = np.atleast_1d(np.asarray(T, float))[:, None]
    core = (2*np.pi*Constants.me_keV*T/(Constants.h*Constants.c)**2)**1.5
    return 2*(G_NEXT/G_EXC)*core


def tbr_coeff(T):
    """Three-body recombination into the n=2 level [cm^6/ns] by detailed balance, shape (M, 2)."""
    return _lotz_pref(T)/saha_factor(T)


def photoionization_cross_sections(group_edges):
    """Flat group averages of the Kramers n=2 cross section sigma_th (I2/E)^3 [cm^2], shape (2, G)."""
    lo, hi = group_edges[:-1][None, :], group_edges[1:][None, :]
    I = I2[:, None]
    sigma_th = _KRAMERS/(2.0*I)
    a = np.maximum(lo, I)
    integral = np.where(hi > I, 0.5*sigma_th*I**3*(a**-2 - hi**-2), 0.0)
    return integral/(hi - lo)


def _voigt_cdf(d, sigma, gamma):
    """CDF of a Voigt profile (Gaussian std sigma, Lorentzian HWHM gamma) at offsets d [keV]."""
    out = np.empty_like(d)
    far = 40.0*(sigma + gamma)
    for i, x in enumerate(d):
        if abs(x) > far:
            out[i] = 0.5 + np.arctan(x/gamma)/np.pi
        else:
            val, _ = integrate.quad(special.voigt_profile, 0.0, x, args=(sigma, gamma),
                                    points=[0.0] if x != 0.0 else None, limit=200, epsabs=1e-14)
            out[i] = 0.5 + val
    return out


def line_profile_fractions(group_edges, profile='voigt', ion_temperature=0.05, lorentz_fwhm=1e-4,
                           flat_width=None):
    """
    Fraction of each line profile in each group, shape (2, G), normalized to 1 over the grid.
    profile='voigt': Doppler (ions at ion_temperature [keV]) convolved with a Lorentzian of FWHM
    lorentz_fwhm [keV] (natural + electron-impact). profile='flat': uniform over flat_width [keV] centred on
    the line (a group-averaged, Planck-mean-like line opacity).
    """
    edges = np.asarray(group_edges, float)
    mass = 14.007*931494.1  # keV
    P = np.zeros((2, edges.size - 1))
    for k, E0 in enumerate(E_LINE):
        if profile == 'voigt':
            cdf = _voigt_cdf(edges - E0, E0*np.sqrt(ion_temperature/mass), 0.5*lorentz_fwhm)
        elif profile == 'flat':
            cdf = np.clip((edges - (E0 - 0.5*flat_width))/flat_width, 0.0, 1.0)
        else:
            raise ValueError("profile must be 'voigt' or 'flat'")
        P[k] = np.diff(cdf)
        P[k] /= P[k].sum()
    return P


def line_cross_sections(group_edges, P):
    """Group-averaged line absorption cross sections of the ground states [cm^2], shape (2, G)."""
    return _LINE_STRENGTH*F_LINE[:, None]*P/np.diff(group_edges)[None, :]
