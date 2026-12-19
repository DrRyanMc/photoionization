"""Verification tests for SN/photoionization.py (coupled transport + kinetics front solver)."""
import numpy as np
import pytest

from SN import kinetics, quadrature, multigroup
from SN.photoionization import PIFrontSolver
from Utils.CrossSectionFunctions import Nitrogen

T_SOURCE = 0.1       # keV, blackbody source temperature for the nitrogen setup
N_ATOM_NITROGEN = 4.3e20  # 1/cm^3


@pytest.fixture(scope="module")
def nitrogen_xs():
    """Flat-weighted nitrogen group cross sections and the constant incident current
    for G=20 log-spaced groups over 0.01-2 keV at T=0.1 keV (computed once per module)."""
    edges_E = multigroup.make_group_edges(0.01, 2.0, 20, spacing='log')
    sigma_pi = multigroup.group_cross_sections(edges_E, Nitrogen(), weight='flat')
    J = multigroup.incident_group_current(edges_E, T_SOURCE)
    incident_current = lambda t: J
    return sigma_pi, incident_current


def _front_crossing(centers, values, level=0.5):
    """Position where `values` first crosses below `level` as `centers` increase,
    linearly interpolated between the bracketing cell centers."""
    above = values >= level
    idx = np.where(above[:-1] & ~above[1:])[0]
    assert idx.size > 0, "no crossing of the threshold found in the profile"
    i = idx[0]
    x0, x1 = centers[i], centers[i + 1]
    v0, v1 = values[i], values[i + 1]
    return x0 + (level - v0) * (x1 - x0) / (v1 - v0)


# ---------------------------------------------------------------------------
# 1. Photon/electron balance for the full nitrogen multigroup problem.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("quad_name", ["beam", "gauss_legendre_4"])
def test_photon_conservation(nitrogen_xs, quad_name):
    sigma_pi, incident_current = nitrogen_xs
    mu, w = quadrature.beam() if quad_name == "beam" else quadrature.gauss_legendre(4)

    edges = np.linspace(0.0, 0.2, 101)
    dt = 1e-4
    n_steps = 200
    n_atom = N_ATOM_NITROGEN

    solver = PIFrontSolver(edges, sigma_pi, n_atom, incident_current, mu, w, dt, tol=1e-10)
    solver.run(n_steps * dt)

    hist = solver.history
    photons_in = np.array(hist['photons_in'])
    photons_out = np.array(hist['photons_out'])
    photons_absorbed = np.array(hist['photons_absorbed'])
    electrons_created = np.array(hist['electrons_created'])
    iterations = np.array(hist['iterations'])

    assert len(hist['t']) == n_steps

    total_in = photons_in.sum()
    balance = total_in - photons_out.sum() - hist['radiation_content'][-1]
    assert abs(balance - electrons_created.sum()) <= 1e-8 * total_in

    assert np.all(np.abs(electrons_created - photons_absorbed) <= 1e-7 * photons_in)

    assert np.all(iterations < solver.max_iter)
    assert np.all(solver.n >= 0.0)

    totals = solver.n.sum(axis=1)
    np.testing.assert_allclose(totals, n_atom, rtol=1e-12)


# ---------------------------------------------------------------------------
# 2-3. Toy single-transition model: photon-counting front position with and
#      without radiation-transit-time retardation (beam quadrature).
# ---------------------------------------------------------------------------
def test_front_position_beam_retardation():
    mu, w = quadrature.beam()
    n_atom = 1.0
    sigma_pi = np.array([[1e3]])  # n_atom * s = 1e3 /cm
    incident_current = lambda t: np.array([1.0])  # F = 1
    c = 1.0
    edges = np.linspace(0.0, 1.0, 2001)
    centers = 0.5 * (edges[:-1] + edges[1:])
    dt = 1e-3

    solver = PIFrontSolver(edges, sigma_pi, n_atom, incident_current, mu, w, dt, c=c)
    snapshots = solver.run(0.8, output_times=(0.4, 0.8))

    for t, expected in ((0.4, 0.2), (0.8, 0.4)):
        n, _, _ = snapshots[t]
        x_f = _front_crossing(centers, n[:, 1] / n_atom, 0.5)
        print(f"beam retardation t={t}: x_f={x_f:.6f}, expected={expected}")
        assert abs(x_f - expected) < 0.01 * expected


def test_front_position_beam_no_retardation():
    mu, w = quadrature.beam()
    n_atom = 1.0
    sigma_pi = np.array([[1e3]])
    incident_current = lambda t: np.array([1.0])
    c = 1e8  # effectively infinite -> no retardation
    edges = np.linspace(0.0, 1.0, 2001)
    centers = 0.5 * (edges[:-1] + edges[1:])
    dt = 1e-3

    solver = PIFrontSolver(edges, sigma_pi, n_atom, incident_current, mu, w, dt, c=c)
    solver.run(0.8)

    x_f = _front_crossing(centers, solver.n[:, 1] / n_atom, 0.5)
    print(f"beam no-retardation t=0.8: x_f={x_f:.6f}, expected=0.8")
    assert abs(x_f - 0.8) < 0.01 * 0.8


# ---------------------------------------------------------------------------
# 4. Isotropic (Lambertian) inflow: radiation behind the front has density
#    phi/c = 2F/c, giving a larger retardation shift than the beam case.
# ---------------------------------------------------------------------------
def test_front_position_isotropic():
    mu, w = quadrature.gauss_legendre(8)
    n_atom = 1.0
    sigma_pi = np.array([[1e3]])
    F = 1.0
    incident_current = lambda t: np.array([F])
    c = 100.0
    edges = np.linspace(0.0, 1.0, 1001)
    centers = 0.5 * (edges[:-1] + edges[1:])
    dt = 1e-3

    solver = PIFrontSolver(edges, sigma_pi, n_atom, incident_current, mu, w, dt, c=c)
    solver.run(0.5)

    x_f = _front_crossing(centers, solver.n[:, 1] / n_atom, 0.5)
    expected = 0.5 / (n_atom + 2.0 * F / c)  # 0.5/1.02 = 0.49019...
    tol = 0.005 * expected
    print(f"isotropic t=0.5: x_f={x_f:.6f}, expected={expected:.6f}, tol={tol:.2e}")
    assert abs(x_f - expected) < tol
    # retardation must be resolved, not just within-noise of the c -> inf value (0.5)
    assert abs(x_f - 0.5) > tol


# ---------------------------------------------------------------------------
# 5. Temporal convergence of the coupled solve (backward Euler -> order 1).
# ---------------------------------------------------------------------------
def test_time_convergence(nitrogen_xs):
    sigma_pi, incident_current = nitrogen_xs
    mu, w = quadrature.beam()
    edges = np.linspace(0.0, 0.05, 51)
    h = np.diff(edges)
    n_atom = N_ATOM_NITROGEN
    t_end = 0.01

    def mean_charge_at(dt):
        solver = PIFrontSolver(edges, sigma_pi, n_atom, incident_current, mu, w, dt, tol=1e-10)
        solver.run(t_end)
        return kinetics.mean_charge(solver.n)

    dts = [4e-4, 2e-4, 1e-4, 5e-5]
    ref = mean_charge_at(1.25e-5)
    errors = [np.sum(h * np.abs(mean_charge_at(dt) - ref)) for dt in dts]
    orders = [np.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)]

    print(f"time convergence dts={dts} errors={errors}")
    print(f"time convergence orders={orders}")
    for order in orders[-2:]:
        assert 0.8 <= order <= 1.3


# ---------------------------------------------------------------------------
# 6. Spatial (mesh) convergence of the coupled solve, nested uniform meshes.
# ---------------------------------------------------------------------------
def test_mesh_convergence(nitrogen_xs):
    sigma_pi, incident_current = nitrogen_xs
    mu, w = quadrature.beam()
    n_atom = N_ATOM_NITROGEN
    dt = 1e-4
    t_end = 0.01

    def mean_charge_at(M):
        edges = np.linspace(0.0, 0.05, M + 1)
        solver = PIFrontSolver(edges, sigma_pi, n_atom, incident_current, mu, w, dt, tol=1e-10)
        solver.run(t_end)
        return kinetics.mean_charge(solver.n)

    Ms = [25, 50, 100, 200]
    M_ref = 800
    ref = mean_charge_at(M_ref)

    errors = []
    for M in Ms:
        values = mean_charge_at(M)
        ratio = M_ref // M
        projected = ref.reshape(M, ratio).mean(axis=1)
        h = 0.05 / M
        errors.append(h * np.sum(np.abs(values - projected)))

    orders = [np.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)]
    print(f"mesh convergence Ms={Ms} errors={errors}")
    print(f"mesh convergence orders={orders}")

    assert all(errors[i] > errors[i + 1] for i in range(len(errors) - 1))
    assert orders[-1] >= 0.9


# ---------------------------------------------------------------------------
# 7. Beam (normal incidence) penetrates further than isotropic (Lambertian)
#    inflow, though both absorb nearly all incident photons.
# ---------------------------------------------------------------------------
def test_beam_penetrates_further_than_isotropic(nitrogen_xs):
    sigma_pi, incident_current = nitrogen_xs
    n_atom = N_ATOM_NITROGEN
    edges = np.linspace(0.0, 0.1, 101)
    centers = 0.5 * (edges[:-1] + edges[1:])
    h = np.diff(edges)
    dt = 1e-4
    t_end = 0.02

    def run_with(mu, w):
        solver = PIFrontSolver(edges, sigma_pi, n_atom, incident_current, mu, w, dt, tol=1e-10)
        solver.run(t_end)
        return solver

    beam_solver = run_with(*quadrature.beam())
    s8_solver = run_with(*quadrature.gauss_legendre(8))

    e_beam = np.sum(h * kinetics.electron_density(beam_solver.n))
    e_s8 = np.sum(h * kinetics.electron_density(s8_solver.n))
    print(f"electrons/area: beam={e_beam:.6e} s8={e_s8:.6e}")
    assert abs(e_beam - e_s8) <= 0.05 * max(e_beam, e_s8)

    x_beam = _front_crossing(centers, kinetics.mean_charge(beam_solver.n), 0.5)
    x_s8 = _front_crossing(centers, kinetics.mean_charge(s8_solver.n), 0.5)
    print(f"front depth (mean charge = 0.5): beam={x_beam:.5f} s8={x_s8:.5f}")
    assert x_beam > x_s8
