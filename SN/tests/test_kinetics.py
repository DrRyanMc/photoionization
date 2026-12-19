import numpy as np
import pytest
from scipy.linalg import expm

from SN.kinetics import (
    absorption_coefficient,
    backward_euler_step,
    electron_density,
    generator,
    mean_charge,
    photoionization_rates,
)


def test_generator_columns_sum_to_zero():
    rng = np.random.default_rng(1)
    Z, M = 7, 5
    ion = rng.uniform(0.0, 5.0, size=(M, Z))
    rec = rng.uniform(0.0, 5.0, size=(M, Z))
    K = generator(ion, rec)
    assert K.shape == (M, Z + 1, Z + 1)

    scale = max(ion.max(), rec.max())
    np.testing.assert_allclose(K.sum(axis=1), 0.0, atol=1e-12 * scale)

    off = ~np.eye(Z + 1, dtype=bool)
    assert np.all(K[:, off] >= 0)
    assert np.all(np.diagonal(K, axis1=1, axis2=2) <= 0)

    i, j = np.indices((Z + 1, Z + 1))
    assert np.all(K[:, np.abs(i - j) > 1] == 0)


def test_two_state_exact_convergence():
    I = 3.0
    ion = np.full((1, 1), I)
    rec = np.zeros((1, 1))
    errors = []
    for nsteps in (10, 20, 40, 80):
        dt = 1.0 / nsteps
        n = np.array([[1.0, 0.0]])
        for k in range(1, nsteps + 1):
            n = backward_euler_step(n, ion, rec, dt)
            np.testing.assert_allclose(n[0, 0], (1.0 + I * dt) ** (-k), rtol=0, atol=1e-13)
        errors.append(abs(n[0, 1] - (1.0 - np.exp(-I))))

    order = np.log2(errors[-2] / errors[-1])
    assert 0.9 <= order <= 1.1


def test_chain_matches_matrix_exponential():
    rng = np.random.default_rng(3)
    Z, M = 7, 3
    ion = rng.uniform(0.5, 5.0, size=(M, Z))
    rec = rng.uniform(0.0, 2.0, size=(M, Z))
    K = generator(ion, rec)

    n0 = np.zeros((M, Z + 1))
    n0[:, 0] = 1.0
    exact = np.stack([expm(K[i] * 1.0) @ n0[i] for i in range(M)])

    def max_error(dt):
        n = n0.copy()
        for _ in range(round(1.0 / dt)):
            n = backward_euler_step(n, ion, rec, dt)
        return np.max(np.abs(n - exact))

    err_coarse = max_error(1e-3)
    err_fine = max_error(5e-4)
    assert err_coarse < 5e-3
    assert 1.8 <= err_coarse / err_fine <= 2.2


@pytest.mark.parametrize("dt", [1e-6, 1e-2, 1e3])
def test_positivity_stiff(dt):
    rng = np.random.default_rng(4)
    Z, M = 7, 50
    ion = 10 ** rng.uniform(-3, 6, size=(M, Z))
    rec = 10 ** rng.uniform(-3, 6, size=(M, Z))
    n0 = rng.uniform(0.1, 1.0, size=(M, Z + 1))

    n1 = backward_euler_step(n0, ion, rec, dt)

    total = n0.sum(axis=1)
    assert np.all(n1 >= -1e-12 * total[:, None])


@pytest.mark.parametrize("dt", [1e-6, 1e-2, 1e3])
def test_conservation_stiff(dt):
    rng = np.random.default_rng(4)
    Z, M = 7, 50
    ion = 10 ** rng.uniform(-3, 6, size=(M, Z))
    rec = 10 ** rng.uniform(-3, 6, size=(M, Z))
    n0 = rng.uniform(0.1, 1.0, size=(M, Z + 1))

    n1 = backward_euler_step(n0, ion, rec, dt)

    np.testing.assert_allclose(n1.sum(axis=1), n0.sum(axis=1), rtol=1e-12, atol=0)


def test_equilibrium_limit():
    rng = np.random.default_rng(5)
    Z, M = 7, 4
    ion = rng.uniform(0.5, 5.0, size=(M, Z))
    rec = rng.uniform(0.5, 5.0, size=(M, Z))
    n0 = rng.uniform(0.1, 1.0, size=(M, Z + 1))

    n1 = backward_euler_step(n0, ion, rec, 1e12)

    K = generator(ion, rec)
    residual = np.einsum('mij,mj->mi', K, n1)
    scale = (ion + rec).max(axis=1)[:, None] * n1.max(axis=1)[:, None]
    assert np.all(np.abs(residual) <= 1e-9 * scale)

    np.testing.assert_allclose(n1[:, 1:] / n1[:, :-1], ion / rec, rtol=1e-8, atol=0)


def test_equilibrium_conserves_total():
    rng = np.random.default_rng(5)
    Z, M = 7, 4
    ion = rng.uniform(0.5, 5.0, size=(M, Z))
    rec = rng.uniform(0.5, 5.0, size=(M, Z))
    n0 = rng.uniform(0.1, 1.0, size=(M, Z + 1))

    n1 = backward_euler_step(n0, ion, rec, 1e12)

    np.testing.assert_allclose(n1.sum(axis=1), n0.sum(axis=1), rtol=1e-12, atol=0)


def test_photoionization_rates_and_absorption():
    rng = np.random.default_rng(6)
    Z, G, M = 7, 4, 3
    sigma_pi = rng.uniform(0.1, 2.0, size=(Z, G))
    phi = rng.uniform(0.1, 3.0, size=(G, M))
    n = rng.uniform(0.0, 1.0, size=(M, Z + 1))

    rate_ref = np.zeros((M, Z))
    for i in range(M):
        for m in range(Z):
            for g in range(G):
                rate_ref[i, m] += sigma_pi[m, g] * phi[g, i]
    rate = photoionization_rates(sigma_pi, phi)
    np.testing.assert_allclose(rate, rate_ref, rtol=1e-13, atol=0)

    kappa_ref = np.zeros((G, M))
    for i in range(M):
        for g in range(G):
            for m in range(Z):
                kappa_ref[g, i] += sigma_pi[m, g] * n[i, m]
    kappa = absorption_coefficient(n, sigma_pi)
    np.testing.assert_allclose(kappa, kappa_ref, rtol=1e-13, atol=0)

    # Fully stripped state (m = Z) must not contribute to absorption.
    n_stripped = n.copy()
    n_stripped[:, -1] *= 5.0
    np.testing.assert_allclose(absorption_coefficient(n_stripped, sigma_pi), kappa, rtol=1e-13, atol=0)

    # Photon/ionization consistency: photon absorption equals ionization rate of bound states.
    lhs = np.einsum('gi,gi->i', kappa, phi)
    rhs = np.sum(rate * n[:, :-1], axis=1)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-13, atol=0)


def test_electron_density_and_mean_charge():
    n = np.array([
        [0.5, 0.3, 0.2],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 2.0],
    ])
    np.testing.assert_allclose(electron_density(n), [0.7, 1.0, 4.0], rtol=1e-14, atol=0)
    np.testing.assert_allclose(mean_charge(n), [0.7, 0.5, 2.0], rtol=1e-14, atol=0)
