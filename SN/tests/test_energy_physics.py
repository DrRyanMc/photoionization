"""Energy-equation verification tests for SN/photoionization.py (Henis & Salzmann Te physics).

Covers: full-physics photon/energy balance, 0D Saha-equilibrium limits of EII/TBR and RR,
the analytic Newton Jacobian vs. finite differences, and temporal convergence with the
energy equation on.
"""
import numpy as np
import pytest

from SN import atomic, kinetics, local_solve, multigroup, quadrature
from SN.photoionization import PIFrontSolver
from Utils.CrossSectionFunctions import Nitrogen

T_SOURCE = 0.1            # keV, blackbody source temperature for the nitrogen setup
N_ATOM_NITROGEN = 4.3e20  # 1/cm^3


@pytest.fixture(scope="module")
def nitrogen_energy_xs():
    """Flat-weighted nitrogen group cross sections, group midpoint energies, and the
    constant incident current for G=20 log-spaced groups over 0.01-2 keV at T=0.1 keV."""
    edges_E = multigroup.make_group_edges(0.01, 2.0, 20, spacing='log')
    sigma_pi = multigroup.group_cross_sections(edges_E, Nitrogen(), weight='flat')
    group_energy = 0.5*(edges_E[:-1] + edges_E[1:])
    J = multigroup.incident_group_current(edges_E, T_SOURCE)
    incident_current = lambda t: J
    return sigma_pi, group_energy, incident_current


# ---------------------------------------------------------------------------
# 1. Full nitrogen multigroup problem: photon and energy balance with all
#    collisional processes and the energy equation on.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("quad_name", ["beam", "gauss_legendre_4"])
def test_energy_conservation_full_physics(nitrogen_energy_xs, quad_name):
    sigma_pi, group_energy, incident_current = nitrogen_energy_xs
    mu, w = quadrature.beam() if quad_name == "beam" else quadrature.gauss_legendre(4)

    edges = np.linspace(0.0, 0.05, 51)
    h = np.diff(edges)
    n_atom = N_ATOM_NITROGEN
    dt = 1e-4
    n_steps = 100

    solver = PIFrontSolver(edges, sigma_pi, n_atom, incident_current, mu, w, dt,
                            group_energy=group_energy, processes=('rr', 'eii', 'tbr'),
                            tol=1e-10)
    U0_total = np.sum(solver.U*h)
    solver.run(n_steps*dt)

    hist = solver.history
    assert len(hist['t']) == n_steps

    energy_in = float(np.sum(hist['energy_in']))
    energy_out = float(np.sum(hist['energy_out']))
    energy_rr = float(np.sum(hist['energy_rr']))
    radiation_final = hist['radiation_energy'][-1]
    material_final = hist['material_energy'][-1]

    balance = energy_in - energy_out - radiation_final - (material_final - U0_total) - energy_rr
    print(f"[{quad_name}] energy balance residual = {balance:.6e}, "
          f"energy_in = {energy_in:.6e}, relative = {balance/energy_in:.3e}")
    assert abs(balance) <= 1e-7*energy_in

    photons_absorbed = float(np.sum(hist['photons_absorbed']))
    photoionizations = float(np.sum(hist['photoionizations']))
    print(f"[{quad_name}] photons_absorbed = {photons_absorbed:.6e}, "
          f"photoionizations = {photoionizations:.6e}, "
          f"relative = {(photons_absorbed - photoionizations)/photons_absorbed:.3e}")
    assert abs(photons_absorbed - photoionizations) <= 1e-7*photons_absorbed

    iters = np.array(hist['iterations'])
    newton = np.array(hist['newton_iterations'])
    print(f"[{quad_name}] outer iterations mean/max = {iters.mean():.2f}/{iters.max()}; "
          f"newton iterations mean/max = {newton.mean():.2f}/{newton.max()}")


# ---------------------------------------------------------------------------
# 2. 0D charge-state kinetics (EII + TBR, no energy equation): final state is
#    Saha-LTE at the fixed temperature. dt = 1e3 ns exercises the dt-continuation
#    fallback in _local_solve (plain Newton overshoots from the old state).
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("Te0", [0.01, 0.03])
def test_0d_saha_fixed_temperature(Te0):
    mu, w = quadrature.beam()
    edges = np.array([0.0, 1.0])
    sigma_pi = np.zeros((atomic.Z, 1))
    incident_current = lambda t: np.zeros(1)
    n_atom = 1e21

    n_init = np.zeros((1, atomic.Z + 1))
    n_init[0, 0] = 0.5*n_atom
    n_init[0, 1] = 0.5*n_atom

    solver = PIFrontSolver(edges, sigma_pi, n_atom, incident_current, mu, w, dt=1e3,
                            group_energy=None, Te0=Te0, processes=('eii', 'tbr'),
                            n_init=n_init, tol=1e-12, newton_tol=1e-13)
    for _ in range(5):
        solver.step()

    n = solver.n[0]
    total = n.sum()
    np.testing.assert_allclose(total, n_atom, rtol=1e-10)

    ne = kinetics.electron_density(solver.n)
    ratio_eq = atomic.saha_ratio(np.array([Te0]), ne)[0]

    checked = 0
    for m in range(atomic.Z):
        if n[m] > 1e-8*total and n[m + 1] > 1e-8*total:
            ratio = n[m + 1]/n[m]
            print(f"Te0={Te0} m={m}: ratio={ratio:.8e} saha={ratio_eq[m]:.8e}")
            assert abs(ratio - ratio_eq[m]) <= 1e-6*ratio_eq[m]
            checked += 1
    assert checked > 0


# ---------------------------------------------------------------------------
# 3. 0D collisional (EII/TBR) kinetics with the energy equation on: material
#    energy is exactly conserved (no radiative losses) and T cools as it
#    ionizes; a long run relaxes to Saha-LTE at the final (T, ne).
# ---------------------------------------------------------------------------
def _collisional_setup(n_atom=4.3e20, Te0=0.05, dt=1e-5):
    mu, w = quadrature.beam()
    edges = np.array([0.0, 1.0])
    sigma_pi = np.zeros((atomic.Z, 1))
    group_energy = np.array([0.1])
    incident_current = lambda t: np.zeros(1)

    n_init = np.zeros((1, atomic.Z + 1))
    n_init[0, 0] = 0.9*n_atom
    n_init[0, 1] = 0.1*n_atom

    return PIFrontSolver(edges, sigma_pi, n_atom, incident_current, mu, w, dt,
                          group_energy=group_energy, Te0=Te0, processes=('eii', 'tbr'),
                          n_init=n_init, tol=1e-12, newton_tol=1e-13)


def test_0d_collisional_energy_conservation():
    n_atom = 4.3e20
    solver = _collisional_setup(n_atom=n_atom, Te0=0.05, dt=1e-5)
    h = solver.h[0]
    U0_total = solver.U[0]*h
    T_hist = [solver.T[0]]
    for _ in range(200):
        solver.step()
        T_hist.append(solver.T[0])

    material_energy = np.array(solver.history['material_energy'])
    rel_dev = np.abs(material_energy - U0_total)/abs(U0_total)
    print(f"collisional-only U: max relative deviation over 200 steps = {rel_dev.max():.3e}")
    assert rel_dev.max() <= 1e-10

    T_hist = np.array(T_hist)
    print(f"T: start={T_hist[0]:.8e} end={T_hist[-1]:.8e}")
    assert T_hist[-1] < T_hist[0]
    assert np.all(np.diff(T_hist) <= 1e-12*T_hist[0])


def test_0d_collisional_saha_equilibrium():
    n_atom = 4.3e20
    solver = _collisional_setup(n_atom=n_atom, Te0=0.05, dt=1e-5)
    for _ in range(200):
        solver.step()

    # Long run with a large time step to relax to collisional (Saha) equilibrium.
    solver.dt = 1e2
    for _ in range(50):
        solver.step()

    n = solver.n[0]
    total = n.sum()
    np.testing.assert_allclose(total, n_atom, rtol=1e-10)
    ne = kinetics.electron_density(solver.n)
    ratio_eq = atomic.saha_ratio(solver.T, ne)[0]

    checked = 0
    for m in range(atomic.Z):
        if n[m] > 1e-8*total and n[m + 1] > 1e-8*total:
            ratio = n[m + 1]/n[m]
            print(f"equilibrium m={m}: ratio={ratio:.8e} saha={ratio_eq[m]:.8e}")
            assert abs(ratio - ratio_eq[m]) <= 1e-6*ratio_eq[m]
            checked += 1
    assert checked > 0


@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_rate_scale_reaches_compiled_solve(scale):
    """rate_scale must change the compiled local solve: early RR recombination scales linearly."""
    mu, w = quadrature.beam()
    n_init = np.zeros((1, atomic.Z + 1))
    n_init[0, 1] = 4.3e20

    def recombined(rr_scale):
        solver = PIFrontSolver(np.array([0.0, 1.0]), np.zeros((atomic.Z, 1)), 4.3e20, lambda t: np.zeros(1),
                               mu, w, 1e-7, group_energy=np.array([0.1]), Te0=0.02, processes=('rr',),
                               n_init=n_init, rate_scale=(1.0, rr_scale, 1.0))
        solver.step()
        return solver.n[0, 0]

    np.testing.assert_allclose(recombined(scale)/recombined(1.0), scale, rtol=1e-4)


# ---------------------------------------------------------------------------
# 4. 0D radiative recombination only: material-energy loss matches the
#    recorded RR energy exactly, m=0 grows monotonically, and the scheme
#    converges (first order) to a fine-dt reference as dt is refined.
# ---------------------------------------------------------------------------
def test_0d_radiative_recombination_cooling():
    mu, w = quadrature.beam()
    edges = np.array([0.0, 1.0])
    h = np.diff(edges)[0]
    sigma_pi = np.zeros((atomic.Z, 1))
    group_energy = np.array([0.1])
    incident_current = lambda t: np.zeros(1)
    n_atom = 4.3e20
    Te0 = 0.02
    duration = 50*1e-4  # ns, fixed physical duration shared by all dt refinements

    def run_case(dt, n_steps):
        n_init = np.zeros((1, atomic.Z + 1))
        n_init[0, 1] = n_atom
        solver = PIFrontSolver(edges, sigma_pi, n_atom, incident_current, mu, w, dt,
                                group_energy=group_energy, Te0=Te0, processes=('rr',),
                                n_init=n_init, tol=1e-12, newton_tol=1e-13)
        U0 = solver.U[0]
        n0_hist = [solver.n[0, 0]]
        for _ in range(n_steps):
            solver.step()
            n0_hist.append(solver.n[0, 0])
        return solver, U0, np.array(n0_hist)

    solver_c, U0_c, n0_hist_c = run_case(1e-4, 50)

    energy_rr_total = float(np.sum(solver_c.history['energy_rr']))
    U_final_c = solver_c.U[0]
    lhs = U0_c - U_final_c
    rhs = energy_rr_total/h
    print(f"RR cooling: U0-Ufinal={lhs:.8e}, energy_rr/h={rhs:.8e}, "
          f"relative={(lhs - rhs)/rhs:.3e}")
    assert abs(lhs - rhs) <= 1e-10*abs(rhs)

    assert np.all(np.diff(n0_hist_c) > 0.0)

    solver_f, _, _ = run_case(1e-5, round(duration/1e-5))
    solver_h, _, _ = run_case(5e-5, round(duration/5e-5))

    n0_fine, n0_coarse, n0_half = solver_f.n[0, 0], solver_c.n[0, 0], solver_h.n[0, 0]
    T_fine, T_coarse, T_half = solver_f.T[0], solver_c.T[0], solver_h.T[0]

    n0_change = n0_fine - 0.0
    err_n_coarse, err_n_half = abs(n0_coarse - n0_fine), abs(n0_half - n0_fine)

    print(f"n[0]: fine={n0_fine:.8e} coarse_err={err_n_coarse:.3e} half_err={err_n_half:.3e} "
          f"(change={n0_change:.3e})")
    print(f"T: fine={T_fine:.8e} coarse={T_coarse:.8e} half={T_half:.8e} (Te0={Te0:.8e})")

    assert err_n_coarse < 0.05*abs(n0_change)

    ratio_n = err_n_coarse/err_n_half
    print(f"error ratio (coarse/half-dt), n[0]: {ratio_n:.3f}")
    assert 1.6 <= ratio_n <= 2.4

    # T is mathematically invariant under pure RR here: a recombining electron
    # carries away exactly its mean thermal energy (1.5*T) plus the ionization
    # energy, so removing it leaves the remaining Maxwellian population's T
    # unchanged, for any dt. Confirmed numerically (T constant to ~1e-14
    # relative across dt = 1e-4, 1e-5, 5e-5), so this is not an integration
    # error -- there is no "T change" to converge at any order here.
    np.testing.assert_allclose([T_coarse, T_half], T_fine, rtol=1e-10)


# ---------------------------------------------------------------------------
# 5. Compiled per-cell residual and Jacobian (SN.local_solve) vs. the independent
#    Python residual (PIFrontSolver._residual) and its central finite differences.
# ---------------------------------------------------------------------------
def test_newton_jacobian_matches_finite_difference():
    rng = np.random.default_rng(42)
    M, G, L = 5, 3, atomic.Z + 1

    edges = np.linspace(0.0, 1.0, M + 1)
    sigma_pi = rng.uniform(1e-19, 1e-18, size=(atomic.Z, G))
    group_energy = np.array([0.05, 0.2, 0.6])
    incident_current = lambda t: np.zeros(G)
    mu, w = quadrature.beam()
    n_atom = 1e20

    def random_state():
        fracs = rng.dirichlet(np.ones(L), size=M)
        return fracs*n_atom

    solver = PIFrontSolver(edges, sigma_pi, n_atom, incident_current, mu, w, dt=1e-3,
                            group_energy=group_energy, processes=('rr', 'eii', 'tbr'),
                            n_init=random_state(), Te0=0.05)

    n_eval = random_state()
    T_eval = rng.uniform(0.01, 0.1, size=M)

    # Old time level ("self.n", "self.U") set to other, independent random states.
    solver.n = random_state()
    n_for_U = random_state()
    T_for_U = rng.uniform(0.01, 0.1, size=M)
    solver.U = solver._material_energy(n_for_U, T_for_U)

    I_pi = rng.uniform(10.0, 100.0, size=(M, atomic.Z))
    e_pi = 0.1*I_pi
    # Split-recombination energy terms: ground capture coefficients and a partial excited escape.
    rr_ref = atomic.rr_coeff(T_eval)
    ag = rng.uniform(0.1, 0.9, size=(M, atomic.Z))*rr_ref
    agE = ag*rng.uniform(0.05, 0.7, size=(M, atomic.Z))
    solver._escape = np.array([0.3, 0.05, 0.25])

    J = np.zeros((M, L + 1, L + 1))
    F_compiled = np.zeros((M, L + 1))
    flags = np.array([1.0, 1.0, 1.0])
    for i in range(M):
        eii, rr, tbr = np.empty(atomic.Z), np.empty(atomic.Z), np.empty(atomic.Z)
        local_solve.cell_rates(T_eval[i], flags, eii, rr, tbr)
        local_solve.cell_residual(n_eval[i], T_eval[i], solver.n[i], solver.U[i], solver.n_atom[i],
                                  I_pi[i], e_pi[i], ag[i], agE[i], solver._escape, solver.dt, True, eii, rr, tbr,
                                  F_compiled[i])
        local_solve.cell_jacobian(n_eval[i], T_eval[i], solver.n[i], solver.U[i], solver.n_atom[i],
                                  I_pi[i], e_pi[i], ag[i], agE[i], solver._escape, solver.dt, True, flags, eii, rr, tbr,
                                  F_compiled[i], J[i])

    def residual_vec(n, T):
        Rn, RT = solver._residual(n, T, solver._coefficients(T), I_pi, e_pi, ag=ag, agE=agE)
        return np.concatenate([Rn, RT[:, None]], axis=1)

    F_python = residual_vec(n_eval, T_eval)
    np.testing.assert_allclose(F_compiled, F_python, rtol=1e-10, atol=1e-12*np.abs(F_python).max())

    # Jacobian is w.r.t. (n/n_atom, T), so the n finite differences divide by 2*dn/n_atom.
    J_fd = np.zeros((M, L + 1, L + 1))
    dn = 1e-6*n_atom
    for j in range(L):
        n_plus, n_minus = n_eval.copy(), n_eval.copy()
        n_plus[:, j] += dn
        n_minus[:, j] -= dn
        d_scaled = (2*dn/solver.n_atom)[:, None]
        J_fd[:, :, j] = (residual_vec(n_plus, T_eval) - residual_vec(n_minus, T_eval))/d_scaled

    dT = 1e-6*T_eval
    F_plus = residual_vec(n_eval, T_eval + dT)
    F_minus = residual_vec(n_eval, T_eval - dT)
    J_fd[:, :, L] = (F_plus - F_minus)/(2*dT)[:, None]

    diff_n = np.abs(J[:, :, :L] - J_fd[:, :, :L])
    scale_n = np.max(np.abs(J[:, :, :L]))
    rel_n = diff_n.max()/scale_n
    print(f"n-column Jacobian: max abs diff / max abs J = {rel_n:.3e}")
    assert rel_n < 1e-6

    diff_T = np.abs(J[:, :, L] - J_fd[:, :, L])
    scale_T = np.max(np.abs(J[:, :, L]))
    rel_T = diff_T.max()/scale_T
    print(f"T-column Jacobian: max abs diff / max abs J = {rel_T:.3e}")
    assert rel_T < 1e-6


# ---------------------------------------------------------------------------
# 6. Optically thin single cell, photoionization heating only (no RR, no
#    collisional processes): material-energy gain matches absorbed energy.
# ---------------------------------------------------------------------------
def test_photoionization_heating_matches_absorbed_energy(nitrogen_energy_xs):
    sigma_pi, group_energy, incident_current = nitrogen_energy_xs
    mu, w = quadrature.beam()
    edges = np.array([0.0, 1e-4])
    h = np.diff(edges)[0]
    n_atom = N_ATOM_NITROGEN
    dt = 1e-4

    solver = PIFrontSolver(edges, sigma_pi, n_atom, incident_current, mu, w, dt,
                            group_energy=group_energy, processes=(), tol=1e-12,
                            newton_tol=1e-13)
    U0 = solver.U[0]
    for _ in range(10):
        solver.step()
    U1 = solver.U[0]

    energy_absorbed = float(np.sum(solver.history['energy_absorbed']))
    dU = U1 - U0
    rhs = energy_absorbed/h
    print(f"optically thin heating: dU={dU:.8e}, energy_absorbed/h={rhs:.8e}, "
          f"relative={(dU - rhs)/rhs:.3e}")
    assert abs(dU - rhs) <= 1e-8*abs(rhs)


# ---------------------------------------------------------------------------
# 7. Temporal convergence of the fully coupled (transport + kinetics +
#    energy) solve, backward Euler -> order 1 in both T and mean charge.
# ---------------------------------------------------------------------------
def test_time_convergence_full_physics(nitrogen_energy_xs):
    sigma_pi, group_energy, incident_current = nitrogen_energy_xs
    mu, w = quadrature.beam()
    edges = np.linspace(0.0, 0.02, 21)
    h = np.diff(edges)
    n_atom = N_ATOM_NITROGEN
    t_end = 0.005

    def state_at(dt):
        solver = PIFrontSolver(edges, sigma_pi, n_atom, incident_current, mu, w, dt,
                                group_energy=group_energy, processes=('rr', 'eii', 'tbr'),
                                tol=1e-10)
        solver.run(t_end)
        return solver.T.copy(), kinetics.mean_charge(solver.n), solver.history

    dts = [2e-4, 1e-4, 5e-5]
    T_ref, Z_ref, _ = state_at(1.25e-5)

    errors_T, errors_Z, iter_stats = [], [], []
    for dt in dts:
        T, Z, hist = state_at(dt)
        errors_T.append(np.sum(h*np.abs(T - T_ref)))
        errors_Z.append(np.sum(h*np.abs(Z - Z_ref)))
        iters, newton = np.array(hist['iterations']), np.array(hist['newton_iterations'])
        iter_stats.append((iters.mean(), iters.max(), newton.mean(), newton.max()))

    order_T = np.log2(errors_T[-2]/errors_T[-1])
    order_Z = np.log2(errors_Z[-2]/errors_Z[-1])
    print(f"dts={dts}")
    print(f"T errors={errors_T}, last-pair order={order_T:.3f}")
    print(f"mean-charge errors={errors_Z}, last-pair order={order_Z:.3f}")
    print(f"iteration stats (mean_outer, max_outer, mean_newton, max_newton) per dt: {iter_stats}")

    assert 0.7 <= order_T <= 1.4
    assert 0.7 <= order_Z <= 1.4
