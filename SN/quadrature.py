"""Angular quadrature sets for 1D slab S_N. Weights sum to 2 over mu in [-1, 1]."""
import numpy as np


def gauss_legendre(n):
    if n % 2:
        raise ValueError("Use an even number of directions so no direction has mu = 0.")
    mu, w = np.polynomial.legendre.leggauss(n)
    return mu, w


def beam():
    """Single normally incident direction (mu = 1); scalar flux equals current."""
    return np.array([1.0]), np.array([1.0])
