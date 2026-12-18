"""Verification tests for SN/transport.py (1D slab LD S_N absorber solver)."""
import numpy as np
import pytest
from scipy.special import expn

from SN import transport as T
from SN import quadrature as Q


# ---------------------------------------------------------------------------
# 1. Vacuum streaming: sigma = 0, so mu > 0 directions just carry the inflow
#    value unchanged and mu < 0 directions (vacuum on the right) stay at 0.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("lumped", [True, False], ids=["lumped", "consistent"])
def test_vacuum_streaming(lumped):
    mu, w = Q.gauss_legendre(8)
    psi_left = T.isotropic_inflow(mu, w, np.array([3.0]))
    edges = np.linspace(0.0, 1.0, 6)
    sigma = np.zeros((1, 5))

    psi = T.sweep(edges, mu, sigma, psi_left, lumped=lumped)

    pos = mu > 0.0
    expected = np.broadcast_to(psi_left[0, pos][:, None, None], psi[0, pos].shape)
    np.testing.assert_allclose(psi[0, pos], expected, atol=1e-13)
    assert np.all(psi[0, ~pos] == 0.0)


# ---------------------------------------------------------------------------
# 2. Pure absorber, single direction: exact exponential attenuation, both the
#    forward sweep (inflow from the left) and the reverse sweep (inflow from
#    the right, mirrored exact solution).
# ---------------------------------------------------------------------------
def _exact_avg(psi_in, sigma, m, a, b):
    """Exact cell average of psi_in*exp(-sigma*x/m) over [a, b]."""
    h = b - a
    return psi_in * m / (sigma * h) * (np.exp(-sigma * a / m) - np.exp(-sigma * b / m))


@pytest.mark.parametrize("mu_val", [0.3, 1.0])
@pytest.mark.parametrize("direction", ["forward", "reverse"])
@pytest.mark.parametrize("lumped", [True, False], ids=["lumped", "consistent"])
def test_absorber_exact_single_direction(mu_val, direction, lumped):
    sigma_val = 2.0
    psi_in = 1.0
    Ms = (10, 20, 40, 80)
    errs_out = []
    errs_avg = []
    for M in Ms:
        edges = np.linspace(0.0, 1.0, M + 1)
        sigma = np.full((1, M), sigma_val)
        h = np.diff(edges)
        if direction == "forward":
            psi = T.sweep(edges, np.array([mu_val]), sigma, np.array([[psi_in]]), lumped=lumped)
            out_num = psi[0, 0, -1, 1]
            out_exact = psi_in * np.exp(-sigma_val * 1.0 / mu_val)
            avg_exact = _exact_avg(psi_in, sigma_val, mu_val, edges[:-1], edges[1:])
        else:
            psi = T.sweep(edges, np.array([-mu_val]), sigma, np.zeros((1, 1)),
                           psi_right=np.array([[psi_in]]), lumped=lumped)
            out_num = psi[0, 0, 0, 0]
            out_exact = psi_in * np.exp(-sigma_val * 1.0 / mu_val)
            avg_exact = _exact_avg(psi_in, sigma_val, mu_val, 1.0 - edges[1:], 1.0 - edges[:-1])
        errs_out.append(abs(out_num - out_exact))
        avg_num = T.cell_average(psi[0, 0])
        errs_avg.append(np.sqrt(np.sum(h * (avg_num - avg_exact) ** 2)))

    order_out = np.log2(errs_out[-2] / errs_out[-1])
    order_avg = np.log2(errs_avg[-2] / errs_avg[-1])
    print(f"mu={mu_val} dir={direction} lumped={lumped}: outflow order={order_out:.2f}, "
          f"avg L2 order={order_avg:.2f}")

    thresh = 1.8 if lumped else 2.8
    assert order_out >= thresh
    assert order_avg >= thresh


# ---------------------------------------------------------------------------
# 3. Positivity under very thick cells: lumped stays non-negative, consistent
#    (the non-default scheme) goes negative -- this is why lumped is the
#    default.
# ---------------------------------------------------------------------------
def test_positivity_thick_cells():
    edges = np.array([0.0, 0.5, 1.0])
    mu = np.array([0.1])
    sigma = np.full((1, 2), 2000.0)  # sigma*h/mu = 1e4
    psi_left = np.array([[1.0]])

    psi_lumped = T.sweep(edges, mu, sigma, psi_left, lumped=True)
    assert np.all(psi_lumped >= -1e-12)

    psi_consistent = T.sweep(edges, mu, sigma, psi_left, lumped=False)
    assert np.any(psi_consistent < 0.0)


# ---------------------------------------------------------------------------
# 4. Isotropic (Lambertian) half-range inflow into a pure-absorber half space:
#    compare against the classical exponential-integral solution.
# ---------------------------------------------------------------------------
def test_isotropic_inflow_half_space():
    sigma_val = 1.0
    L = 5.0
    M = 400
    J = 1.0
    edges = np.linspace(0.0, L, M + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    h = np.diff(edges)
    idx1 = np.argmin(np.abs(centers - 1.0))
    mask = (centers >= 0.5) & (centers <= 3.0)
    exact = 2 * J * expn(2, sigma_val * centers)

    # isotropic_inflow normalization: half-range current of the BC itself is J.
    mu_check, w_check = Q.gauss_legendre(8)
    psi_bc = T.isotropic_inflow(mu_check, w_check, np.array([J]))
    cur_bc = np.sum(w_check * mu_check * psi_bc[0])
    assert abs(cur_bc - J) < 1e-12

    pt_errs = []
    int_errs = []
    for N in (8, 16, 32):
        mu, w = Q.gauss_legendre(N)
        psi_left = T.isotropic_inflow(mu, w, np.array([J]))
        sigma = np.full((1, M), sigma_val)
        psi = T.sweep(edges, mu, sigma, psi_left, lumped=True)

        assert np.max(np.abs(psi[0, mu < 0])) == 0.0

        phi = T.cell_average(T.scalar_flux(psi, w))[0]
        pt_errs.append(abs(phi[idx1] - exact[idx1]) / exact[idx1])
        int_errs.append(np.sum(h[mask] * np.abs(phi[mask] - exact[mask])) / np.sum(h[mask] * exact[mask]))

    assert pt_errs[1] < pt_errs[0] and pt_errs[2] < pt_errs[1]
    assert int_errs[1] < int_errs[0] and int_errs[2] < int_errs[1]
    assert pt_errs[-1] < 0.01
    assert int_errs[-1] < 0.01


# ---------------------------------------------------------------------------
# 5. Beam quadrature: scalar flux equals psi equals the exact exponential.
# ---------------------------------------------------------------------------
def test_beam_matches_exponential():
    mu, w = Q.beam()
    sigma_val = 3.0
    J = 2.0
    M = 200
    edges = np.linspace(0.0, 1.0, M + 1)
    sigma = np.full((1, M), sigma_val)
    psi_left = T.isotropic_inflow(mu, w, np.array([J]))

    psi = T.sweep(edges, mu, sigma, psi_left, lumped=True)
    phi = T.scalar_flux(psi, w)
    np.testing.assert_array_equal(phi, psi[:, 0])

    out_exact = J * np.exp(-sigma_val)
    rel_err = abs(phi[0, -1, 1] - out_exact) / out_exact
    assert rel_err < 2e-4


# ---------------------------------------------------------------------------
# 6. Particle balance: inflow + source = outflow + absorption (+ time term).
# ---------------------------------------------------------------------------
def _balance_setup():
    rng = np.random.default_rng(42)
    G, M = 3, 15
    edges = np.concatenate(([0.0], np.cumsum(rng.uniform(0.1, 1.0, M))))
    edges /= edges[-1]
    sigma = 10 ** rng.uniform(-2, 3, size=(G, M))
    mu, w = Q.gauss_legendre(8)
    psi_left = rng.uniform(0.1, 1.0, size=(G, 8))
    psi_right = rng.uniform(0.1, 1.0, size=(G, 8))
    q = rng.uniform(0.0, 1.0, size=(G, 8, M, 2))
    return edges, sigma, mu, w, psi_left, psi_right, q


def _balance_residual(lumped, inv_cdt=0.0, psi_old=None):
    edges, sigma, mu, w, psi_left, psi_right, q = _balance_setup()
    G, M = sigma.shape
    h = np.diff(edges)

    psi = T.sweep(edges, mu, sigma, psi_left, psi_right=psi_right, q=q,
                   psi_old=psi_old, inv_cdt=inv_cdt, lumped=lumped)
    phi_avg = T.cell_average(T.scalar_flux(psi, w))
    q_avg = T.cell_average(T.scalar_flux(np.broadcast_to(q, (G, 8, M, 2)), w))

    pos, neg = mu > 0.0, mu < 0.0
    inflow_left = np.sum(w[pos] * mu[pos] * psi_left[:, pos], axis=1)
    inflow_right = np.sum(w[neg] * np.abs(mu[neg]) * psi_right[:, neg], axis=1)
    outflow_left = np.sum(w[neg] * np.abs(mu[neg]) * psi[:, neg, 0, 0], axis=1)
    outflow_right = np.sum(w[pos] * mu[pos] * psi[:, pos, -1, 1], axis=1)

    lhs = inflow_left + inflow_right + np.sum(h[None, :] * q_avg, axis=1)
    rhs = outflow_right + outflow_left + np.sum(sigma * h[None, :] * phi_avg, axis=1)
    if inv_cdt > 0.0:
        phi_old = T.cell_average(T.scalar_flux(psi_old, w))
        rhs = rhs + np.sum(h[None, :] * inv_cdt * (phi_avg - phi_old), axis=1)
    return np.abs(lhs - rhs) / np.abs(rhs)


@pytest.mark.parametrize("lumped", [True, False], ids=["lumped", "consistent"])
def test_particle_balance_steady(lumped):
    rel = _balance_residual(lumped)
    assert np.all(rel < 1e-12)


@pytest.mark.parametrize("lumped", [True, False], ids=["lumped", "consistent"])
def test_particle_balance_time_dependent(lumped):
    _, sigma, mu, _, _, _, _ = _balance_setup()
    G, M = sigma.shape
    rng = np.random.default_rng(43)
    psi_old = rng.uniform(0.1, 1.0, size=(G, mu.size, M, 2))
    c = 29.97925
    dt = 1e-3
    inv_cdt = 1.0 / (c * dt)
    rel = _balance_residual(lumped, inv_cdt=inv_cdt, psi_old=psi_old)
    assert np.all(rel < 1e-12)


# ---------------------------------------------------------------------------
# 7. Method of manufactured solutions, steady-state, spatially varying sigma.
# ---------------------------------------------------------------------------
def _mms_psi(x, mu):
    return (1 + mu ** 2) * (1 + 0.5 * np.sin(np.pi * x))


def _mms_dpsidx(x, mu):
    return (1 + mu ** 2) * 0.5 * np.pi * np.cos(np.pi * x)


def _mms_avg(a, b, mu):
    base = (b - a) + (np.cos(np.pi * a) - np.cos(np.pi * b)) / (2 * np.pi)
    return (1 + mu ** 2) * base / (b - a)


@pytest.mark.parametrize("lumped", [True, False], ids=["lumped", "consistent"])
def test_mms_space_order(lumped):
    mu2, _ = Q.gauss_legendre(2)
    mu_test = np.concatenate([mu2, [0.2, -0.9]])  # S2 plus a non-symmetric pair
    N = mu_test.size
    Ms = (10, 20, 40, 80)
    errs_avg = []
    for M in Ms:
        edges = np.linspace(0.0, 1.0, M + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        sigma_cell = 1 + centers
        sigma = sigma_cell[None, :]
        xL, xR = edges[:-1], edges[1:]
        h = np.diff(edges)

        q = np.empty((1, N, M, 2))
        psi_left = np.zeros((1, N))
        psi_right = np.zeros((1, N))
        for n, mu in enumerate(mu_test):
            q[0, n, :, 0] = mu * _mms_dpsidx(xL, mu) + sigma_cell * _mms_psi(xL, mu)
            q[0, n, :, 1] = mu * _mms_dpsidx(xR, mu) + sigma_cell * _mms_psi(xR, mu)
            if mu > 0:
                psi_left[0, n] = _mms_psi(0.0, mu)
            else:
                psi_right[0, n] = _mms_psi(1.0, mu)

        psi = T.sweep(edges, mu_test, sigma, psi_left, psi_right=psi_right, q=q, lumped=lumped)
        avg_num = T.cell_average(psi)
        err2 = 0.0
        for n, mu in enumerate(mu_test):
            err2 += np.sum(h * (avg_num[0, n] - _mms_avg(xL, xR, mu)) ** 2)
        errs_avg.append(np.sqrt(err2))

    order = np.log2(errs_avg[-2] / errs_avg[-1])
    print(f"mms space order (lumped={lumped}): {order:.2f}")
    assert order >= 1.8


# ---------------------------------------------------------------------------
# 8. Method of manufactured solutions, time-dependent, backward Euler.
# ---------------------------------------------------------------------------
def test_mms_time_order():
    c = 1.0
    sigma_val = 2.0
    M = 4
    edges = np.linspace(0.0, 1.0, M + 1)
    xL, xR = edges[:-1], edges[1:]
    mu4, _ = Q.gauss_legendre(4)
    N = mu4.size
    G = 1
    sigma = np.full((G, M), sigma_val)

    def psi_exact(x, mu, t):
        return (1 + mu ** 2) * (1 + x) * np.exp(-t)

    def q_func(x, mu, t):
        return (1 + mu ** 2) * np.exp(-t) * (mu + (sigma_val - 1) * (1 + x))

    dts = (0.1, 0.05, 0.025, 0.0125)
    errs = []
    for dt in dts:
        nsteps = round(1.0 / dt)
        psi_old = np.empty((G, N, M, 2))
        for n, mu in enumerate(mu4):
            psi_old[0, n, :, 0] = psi_exact(xL, mu, 0.0)
            psi_old[0, n, :, 1] = psi_exact(xR, mu, 0.0)
        inv_cdt = 1.0 / (c * dt)
        t = 0.0
        for _ in range(nsteps):
            t_new = t + dt
            q = np.empty((G, N, M, 2))
            psi_left = np.zeros((G, N))
            psi_right = np.zeros((G, N))
            for n, mu in enumerate(mu4):
                q[0, n, :, 0] = q_func(xL, mu, t_new)
                q[0, n, :, 1] = q_func(xR, mu, t_new)
                if mu > 0:
                    psi_left[0, n] = psi_exact(0.0, mu, t_new)
                else:
                    psi_right[0, n] = psi_exact(1.0, mu, t_new)
            psi_old = T.sweep(edges, mu4, sigma, psi_left, psi_right=psi_right, q=q,
                               psi_old=psi_old, inv_cdt=inv_cdt, lumped=False)
            t = t_new

        exact_final = np.empty((G, N, M, 2))
        for n, mu in enumerate(mu4):
            exact_final[0, n, :, 0] = psi_exact(xL, mu, 1.0)
            exact_final[0, n, :, 1] = psi_exact(xR, mu, 1.0)
        errs.append(np.max(np.abs(psi_old - exact_final)))

    order = np.log2(errs[-2] / errs[-1])
    print(f"mms time order: {order:.2f}")
    assert 0.9 <= order <= 1.1

    # dt -> 0 limit: consistent LD is spatially exact for this linear-in-x solution.
    q = np.empty((G, N, M, 2))
    psi_left = np.zeros((G, N))
    psi_right = np.zeros((G, N))
    for n, mu in enumerate(mu4):
        q[0, n, :, 0] = mu * (1 + mu ** 2) + sigma_val * (1 + mu ** 2) * (1 + xL)
        q[0, n, :, 1] = mu * (1 + mu ** 2) + sigma_val * (1 + mu ** 2) * (1 + xR)
        if mu > 0:
            psi_left[0, n] = (1 + mu ** 2)
        else:
            psi_right[0, n] = (1 + mu ** 2) * 2.0
    psi = T.sweep(edges, mu4, sigma, psi_left, psi_right=psi_right, q=q, lumped=False)
    exact = np.empty((G, N, M, 2))
    for n, mu in enumerate(mu4):
        exact[0, n, :, 0] = (1 + mu ** 2) * (1 + xL)
        exact[0, n, :, 1] = (1 + mu ** 2) * (1 + xR)
    assert np.max(np.abs(psi - exact)) < 1e-10


# ---------------------------------------------------------------------------
# 9. Groups are solved independently: multigroup result equals per-group calls.
# ---------------------------------------------------------------------------
def test_groups_independent():
    rng = np.random.default_rng(1)
    G, M = 3, 6
    edges = np.linspace(0.0, 1.0, M + 1)
    sigma = rng.uniform(0.1, 5.0, size=(G, M))
    mu, w = Q.gauss_legendre(4)
    psi_left = rng.uniform(0.0, 1.0, size=(G, 4))
    psi_right = rng.uniform(0.0, 1.0, size=(G, 4))
    q = rng.uniform(0.0, 1.0, size=(G, 4, M, 2))

    psi_all = T.sweep(edges, mu, sigma, psi_left, psi_right=psi_right, q=q, lumped=True)
    for g in range(G):
        psi_g = T.sweep(edges, mu, sigma[g:g + 1], psi_left[g:g + 1],
                         psi_right=psi_right[g:g + 1], q=q[g:g + 1], lumped=True)
        np.testing.assert_allclose(psi_all[g], psi_g[0], rtol=1e-15, atol=1e-15)
