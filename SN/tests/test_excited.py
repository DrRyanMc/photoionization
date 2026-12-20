"""
Excited n=2 levels of He-/H-like nitrogen (SN.excited, SN.level_solve) and their coupling in PIFrontSolver:
compiled vs numpy rates, the generic level kernel vs SN.local_solve, Jacobian vs finite differences,
collisional LTE (Boltzmann + Saha) as the steady state, line data normalization, and photon/energy
conservation of a coupled run with transported lines.
"""
import numpy as np
import pytest

import Utils.CrossSectionFunctions as xsf
from SN import atomic, eos, excited, level_solve, local_solve, multigroup, quadrature
from SN.photoionization import PIFrontSolver

FLAGS = np.array([1.0, 1.0, 1.0])
NO_EOS = np.zeros(0)


def test_compiled_excited_rates_match_numpy():
    T = np.geomspace(2e-3, 0.5, 40)
    ref = (excited.deexcitation_coeff(T), excited.excitation_coeff(T), excited.ionization_coeff(T),
           excited.tbr_coeff(T))
    got = [np.empty((T.size, 2)) for _ in range(4)]
    for i, Ti in enumerate(T):
        out = [np.empty(2) for _ in range(4)]
        level_solve.excited_rates(Ti, FLAGS, *out)
        for g, o in zip(got, out):
            g[i] = o
    for g, r in zip(got, ref):
        np.testing.assert_allclose(g, r, rtol=2e-6, atol=0)


def test_line_data_normalization():
    edges = multigroup.insert_line_edges(np.linspace(0.001, 5.0, 341), excited.E_LINE, 1e-4, 0.03, 14)
    assert np.all(np.diff(edges) > 0)
    P = excited.line_profile_fractions(edges)
    np.testing.assert_allclose(P.sum(axis=1), 1.0, rtol=1e-12)
    sigma = excited.line_cross_sections(edges, P)
    # Integral of the line cross section over energy = (pi e^2/m c) h f.
    np.testing.assert_allclose(sigma @ np.diff(edges), excited._LINE_STRENGTH*excited.F_LINE, rtol=1e-12)
    # The profile is resolved: the core group holds most of the Doppler core, wings fall off.
    core = np.argmax(P, axis=1)
    assert np.all(np.diff(edges)[core] < 3e-4)
    # A from f: He-alpha 1P A = 1.81e12 s^-1 times the 3/16 statistical share of the lumped level.
    np.testing.assert_allclose(excited.einstein_a()[0], 1e-9*1.81e12*3/16, rtol=0.02)


def _random_inputs(rng, L, K, M=4):
    N = 1e20
    n = rng.dirichlet(np.ones(L), size=M)*N
    return dict(
        n=n, T=rng.uniform(0.02, 0.15, M), n_old=rng.dirichlet(np.ones(L), size=M)*N,
        U_old=rng.uniform(0.5, 2.0, M)*N, N=np.full(M, N),
        a=rng.uniform(1.0, 100.0, (M, K)), ag_frac=rng.uniform(0.1, 0.9, (M, atomic.Z)),
        agE_frac=rng.uniform(0.05, 0.7, (M, atomic.Z)), eabs=rng.uniform(0.1, 10.0, (M, L)))


def test_ground_network_matches_local_solve():
    """With only the ground chain, the generic kernel reproduces SN.local_solve's residual and Jacobian."""
    rng = np.random.default_rng(3)
    L, Z = atomic.Z + 1, atomic.Z
    lo, hi, kind, idx = level_solve.ground_network()
    inp = _random_inputs(rng, L, Z)
    f = np.array([0.3, 0.05, 0.25])
    q, B = np.arange(L, dtype=float), atomic.B_CUM
    for i in range(inp['T'].size):
        n, T = inp['n'][i], inp['T'][i]
        eii, rr, tbr = np.empty(Z), np.empty(Z), np.empty(Z)
        local_solve.cell_rates(T, FLAGS, eii, rr, tbr)
        ag, agE = inp['ag_frac'][i]*rr, inp['agE_frac'][i]*rr
        I, e = inp['a'][i], inp['eabs'][i][:Z]
        F_ref, J_ref = np.empty(L + 1), np.empty((L + 1, L + 1))
        local_solve.cell_residual(n, T, inp['n_old'][i], inp['U_old'][i], inp['N'][i], I, e, ag, agE, f, 1e-3,
                                  True, eii, rr, tbr, F_ref)
        local_solve.cell_jacobian(n, T, inp['n_old'][i], inp['U_old'][i], inp['N'][i], I, e, ag, agE, f, 1e-3,
                                  True, FLAGS, eii, rr, tbr, F_ref, J_ref)

        eabs = np.zeros(L)
        eabs[:Z] = e
        zeros = np.zeros(Z)
        b, d, e2, lam = (np.empty(Z) for _ in range(4))
        level_solve.cell_coeffs(T, FLAGS, lo, kind, idx, False, ag, agE, f, b, d, e2, lam)
        F, J = np.empty(L + 1), np.empty((L + 1, L + 1))
        args = (n, T, inp['n_old'][i], inp['U_old'][i], inp['N'][i], q, B, lo, hi)
        level_solve.cell_residual(*args, I, zeros, zeros, eabs, 1e-3, True, -1.0, NO_EOS, NO_EOS, b, d, e2, lam, F)
        level_solve.cell_jacobian(*args, kind, idx, False, I, zeros, zeros, eabs, ag, agE, f, 1e-3, True, -1.0,
                                  NO_EOS, NO_EOS, FLAGS,
                                  b, d, e2, lam, F, J)
        np.testing.assert_allclose(F, F_ref, rtol=1e-12, atol=1e-14*np.abs(F_ref).max())
        np.testing.assert_allclose(J, J_ref, rtol=1e-9, atol=1e-12*np.abs(J_ref).max())


def _excited_setup(rng):
    L = atomic.Z + 3
    lo, hi, kind, idx = level_solve.excited_network()
    K = lo.size
    inp = _random_inputs(rng, L, K)
    q = np.concatenate((np.arange(atomic.Z + 1.0), excited.CHARGE))
    B = np.concatenate((atomic.B_CUM, atomic.B_CUM[excited.LOWER] + excited.E_EXC))
    c = np.zeros(K)
    erad = np.zeros(K)
    c[atomic.Z:atomic.Z + 2] = excited.einstein_a()
    erad[atomic.Z:atomic.Z + 2] = excited.E_LINE
    return L, (lo, hi, kind, idx), inp, q, B, c, erad


@pytest.mark.parametrize('mode', ['populations', 'two_temperature', 'lte_eos'])
def test_excited_jacobian_matches_finite_difference(mode):
    Ti_old = 0.03 if mode == 'two_temperature' else -1.0
    eos_logT, eos_logU = (eos.energy_table([1e20]) if mode == 'lte_eos' else (NO_EOS, NO_EOS[None, :]))
    eos_logU = eos_logU[0]
    rng = np.random.default_rng(11)
    L, (lo, hi, kind, idx), inp, q, B, c, erad = _excited_setup(rng)
    K = lo.size
    f = np.array([0.4, 0.0, 0.25])
    dt = 1e-3

    for i in range(inp['T'].size):
        n, T, N = inp['n'][i], inp['T'][i], inp['N'][i]
        rr = atomic.rr_coeff(T)[0]
        ag, agE = inp['ag_frac'][i]*rr, inp['agE_frac'][i]*rr
        a, eabs = inp['a'][i], inp['eabs'][i]

        def residual(n_, T_):
            b, d, e2, lam = (np.empty(K) for _ in range(4))
            level_solve.cell_coeffs(T_, FLAGS, lo, kind, idx, True, ag, agE, f, b, d, e2, lam)
            F = np.empty(L + 1)
            level_solve.cell_residual(n_, T_, inp['n_old'][i], inp['U_old'][i], N, q, B, lo, hi, a, c, erad, eabs,
                                      dt, True, Ti_old, eos_logT, eos_logU, b, d, e2, lam, F)
            return F, (b, d, e2, lam)

        F, coeffs = residual(n, T)
        J = np.empty((L + 1, L + 1))
        level_solve.cell_jacobian(n, T, inp['n_old'][i], inp['U_old'][i], N, q, B, lo, hi, kind, idx, True, a, c,
                                  erad, eabs, ag, agE, f, dt, True, Ti_old, eos_logT, eos_logU, FLAGS, *coeffs, F, J)
        J_fd = np.empty_like(J)
        dn = 1e-6*N
        for j in range(L):
            n_p, n_m = n.copy(), n.copy()
            n_p[j] += dn
            n_m[j] -= dn
            J_fd[:, j] = (residual(n_p, T)[0] - residual(n_m, T)[0])/(2*dn/N)
        dT = 1e-6*T
        J_fd[:, L] = (residual(n, T + dT)[0] - residual(n, T - dT)[0])/(2*dT)
        np.testing.assert_allclose(J, J_fd, rtol=1e-5, atol=1e-7*np.abs(J_fd).max())


def test_collisional_steady_state_is_lte():
    """No radiation, no radiative recombination or decay: steady state is Boltzmann (n=2) + Saha."""
    rng = np.random.default_rng(5)
    L, (lo, hi, kind, idx), _, q, B, _, erad = _excited_setup(rng)
    K, Z = lo.size, atomic.Z
    T, N = 0.08, 1e20
    flags = np.array([1.0, 0.0, 1.0])
    zK, zZ = np.zeros(K), np.zeros(Z)
    n = np.zeros(L)
    n[5:8] = N/3
    for _ in range(40):
        n, T_out, _, ok = level_solve.cell_solve(n, T, n, T, 0.0, N, q, B, lo, hi, kind, idx, True, zK, zK, erad,
                                                 np.zeros(L), zZ, zZ, np.zeros(3), 1e3, False, -1.0, NO_EOS, NO_EOS,
                                                 flags, 1e-13, 50)
        assert ok
    ne = n @ q
    boltz = excited.G_EXC/excited.G_LOWER*np.exp(-excited.E_EXC/T)
    np.testing.assert_allclose(n[excited.EXCITED]/n[excited.LOWER], boltz, rtol=1e-7)
    saha_exc = excited.saha_factor(T)[0]*np.exp(-excited.I2/T)
    np.testing.assert_allclose(n[excited.NEXT_ION]*ne/n[excited.EXCITED], saha_exc, rtol=1e-7)
    saha = atomic.saha_ratio(T, ne)[0]
    np.testing.assert_allclose(n[6:8]/n[5:7], saha[5:7], rtol=1e-7)


@pytest.fixture(scope='module')
def line_grid():
    edges = multigroup.insert_line_edges(np.linspace(0.001, 1.5, 61), excited.E_LINE, 1e-4, 0.02, 6)
    return edges, multigroup.group_cross_sections(edges, xsf.Nitrogen()), 0.5*(edges[:-1] + edges[1:])


@pytest.mark.parametrize('transport_fb', [False, True])
def test_excited_run_conserves_photons_and_energy(line_grid, transport_fb):
    edges_E, sigma_pi, E = line_grid
    G = E.size
    J0 = multigroup.incident_group_current(edges_E, 0.1)
    M = 24
    edges = np.linspace(0.0, 0.06, M + 1)
    # Pre-ionized to He-like and warm so that the lines and n=2 levels are active from the start.
    n_init = np.zeros((M, atomic.Z + 1))
    n_init[:, 5] = 4.3e20
    solver = PIFrontSolver(edges, sigma_pi, 4.3e20, lambda t: J0, *quadrature.gauss_legendre(4), dt=2e-4,
                           group_energy=E, Te0=0.06, processes=('rr', 'eii', 'tbr'), n_init=n_init,
                           recombination='split', excited_escape=0.5, line_escape=0.0, group_edges=edges_E,
                           emission_sn=4, excited=True, transport_free_bound=transport_fb, tol=1e-11)
    U0 = np.sum(solver.U*solver.h)
    solver.run(0.02)
    h = solver.history
    assert solver.n.shape == (M, atomic.Z + 3)
    assert np.sum(h['photoexcitations']) > 0.01*np.sum(h['photons_in'])
    assert solver.n[:, 8].max() > 1e-4*4.3e20

    absorbed = np.sum(h['photons_in']) + np.sum(h['photons_emitted']) - np.sum(h['photons_out']) \
        - h['radiation_content'][-1]
    np.testing.assert_allclose(absorbed, np.sum(h['photons_absorbed']), rtol=1e-9)
    np.testing.assert_allclose(np.sum(h['photons_absorbed']),
                               np.sum(h['photoionizations']) + np.sum(h['photoexcitations']), rtol=1e-8)
    balance = (np.sum(h['energy_in']) - np.sum(h['energy_out']) - h['radiation_energy'][-1]
               - (h['material_energy'][-1] - U0) - np.sum(h['energy_rr']))
    assert abs(balance) < 1e-8*np.sum(h['energy_in'])
    electrons = np.sum(solver.h*(solver.n @ solver.charge))
    np.testing.assert_allclose(np.sum(h['electrons_created']), electrons - np.sum(solver.h*5*n_init[:, 5]),
                               rtol=1e-10)


def test_two_temperature_relaxation():
    """Frozen kinetics, no radiation: Te and Ti relax to (n_e Te0 + N Ti0)/(n_e + N), conserving energy."""
    G = 4
    edges_E = np.linspace(0.001, 1.0, G + 1)
    E = 0.5*(edges_E[:-1] + edges_E[1:])
    n_init = np.zeros((1, atomic.Z + 1))
    n_init[0, 5] = 4.3e20
    solver = PIFrontSolver(np.array([0.0, 1e-3]), np.zeros((atomic.Z, G)), 4.3e20, lambda t: np.zeros(G),
                           *quadrature.beam(), dt=1e-3, group_energy=E, Te0=0.05, n_init=n_init,
                           two_temperature=True)
    solver.Ti[:] = 0.005
    solver.U = solver._material_energy(solver.n, solver.T)
    U0 = solver.U.copy()
    kappa = level_solve.exchange_coeff(solver.n[0], solver.charge, solver.T[0])
    tau = 1.0/(kappa*(1/(1.5*5*4.3e20) + 1/(1.5*4.3e20)))  # ns, e-folding of Te - Ti
    assert 1e-4 < tau < 0.1
    solver.run(40*tau)
    np.testing.assert_allclose(solver.U, U0, rtol=1e-9)
    Ce = 5 + level_solve.CE_FLOOR
    T_eq = (Ce*0.05 + 0.005)/(Ce + 1)
    np.testing.assert_allclose([solver.T[0], solver.Ti[0]], T_eq, rtol=1e-6)


def test_two_temperature_run_conserves_energy(line_grid):
    edges_E, sigma_pi, E = line_grid
    J0 = multigroup.incident_group_current(edges_E, 0.1)
    M = 16
    solver = PIFrontSolver(np.linspace(0.0, 0.04, M + 1), sigma_pi, 4.3e20, lambda t: J0, *quadrature.beam(),
                           dt=2e-4, group_energy=E, Te0=1e-3, processes=('rr', 'eii', 'tbr'), recombination='split',
                           line_escape=0.0, transport_free_bound=True, group_edges=edges_E, emission_sn=4,
                           two_temperature=True, tol=1e-11)
    U0 = np.sum(solver.U*solver.h)
    solver.run(0.02)
    h = solver.history
    balance = (np.sum(h['energy_in']) - np.sum(h['energy_out']) - h['radiation_energy'][-1]
               - (h['material_energy'][-1] - U0) - np.sum(h['energy_rr']))
    assert abs(balance) < 1e-8*np.sum(h['energy_in'])
    ionized = solver.n @ solver.charge > 0.5*solver.n_atom
    assert ionized.any() and np.all(solver.Ti <= solver.T*(1 + 1e-9))


def test_saha_eos():
    N = 5e20
    T = np.array([1e-4, 0.003, 0.03, 0.1, 2.0])
    f, Z = eos.saha_fractions(N, T)
    np.testing.assert_allclose(f.sum(axis=1), 1.0, rtol=1e-12)
    np.testing.assert_allclose(Z, f @ np.arange(atomic.Z + 1), rtol=1e-12)
    assert Z[0] < 1e-6 and Z[-1] > 6.99
    for i in range(1, 4):
        populated = f[i, :-1] > 1e-12
        np.testing.assert_allclose((f[i, 1:]/f[i, :-1])[populated],
                                   atomic.saha_ratio(T[i], Z[i]*N)[0][populated], rtol=1e-10)
    logT, logU = eos.energy_table([N, 2*N])
    Tq = np.array([0.0423, 0.077])
    np.testing.assert_allclose(eos.interpolate(logT, logU, Tq), eos.internal_energy([N, 2*N], Tq), rtol=2e-4)


@pytest.mark.parametrize('energy_model', ['lte_eos', 'no_ionization'])
def test_energy_models_conserve_energy(line_grid, energy_model):
    edges_E, sigma_pi, E = line_grid
    J0 = multigroup.incident_group_current(edges_E, 0.1)
    M = 16
    solver = PIFrontSolver(np.linspace(0.0, 0.04, M + 1), sigma_pi, 4.3e20, lambda t: J0, *quadrature.beam(),
                           dt=2e-4, group_energy=E, Te0=1e-3, processes=('rr', 'eii', 'tbr'), recombination='split',
                           line_escape=0.0, transport_free_bound=True, group_edges=edges_E, emission_sn=4,
                           energy_model=energy_model, tol=1e-11)
    U0 = np.sum(solver.U*solver.h)
    solver.run(0.02)
    h = solver.history
    balance = (np.sum(h['energy_in']) - np.sum(h['energy_out']) - h['radiation_energy'][-1]
               - (h['material_energy'][-1] - U0) - np.sum(h['energy_rr']))
    assert abs(balance) < 1e-8*np.sum(h['energy_in'])
    assert (solver.n @ solver.charge > 0.5*solver.n_atom).any()
    if energy_model == 'lte_eos':
        np.testing.assert_allclose(solver.U, eos.internal_energy(solver.n_atom, solver.T), rtol=2e-4)
