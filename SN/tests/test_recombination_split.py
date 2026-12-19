"""Verification tests for the recombination='split' model (SN/photoionization.py, SN/atomic.py).

Covers: the Milne ground-recombination spectrum vs. independent pointwise quadrature, the
detailed-balance identity used to derive it, physical bounds on the ground-capture fraction,
the optically-thin limit (split with excited_escape=1 must reduce to 'escape'), full
photon/energy conservation in a transporting split run, on-the-spot reabsorption in an
optically thick slab, monotonicity in excited_escape, and constructor validation.
"""
import numpy as np
import pytest
from scipy import integrate

import Utils.Constants as Constants
from SN import atomic, multigroup, quadrature
from SN.photoionization import PIFrontSolver
from Utils.CrossSectionFunctions import Nitrogen

_PREF = 8.0*np.pi/(Constants.h**3*Constants.c**2)  # 8 pi/(h^3 c^2), Milne/Planck prefactor


def _quad_pieces(integrand, edges_list):
    """Sum scipy.integrate.quad over consecutive [edges_list[i], edges_list[i+1]] pieces."""
    total = 0.0
    for a, b in zip(edges_list[:-1], edges_list[1:]):
        val, _ = integrate.quad(integrand, a, b, epsabs=0, epsrel=1e-10, limit=200)
        total += val
    return total


def _split_edges(lo, hi, breakpoints):
    interior = np.sort(breakpoints[(breakpoints > lo) & (breakpoints < hi)])
    return np.concatenate(([lo], interior, [hi]))


def _milne_alpha_quad(T, m, nitrogen, breakpoints, hi_cap):
    """Independent pointwise quadrature of the Milne ground-recombination integral for level m."""
    eth = atomic.ETH[m]
    hi = min(atomic.EMAX[m], eth + 60*T, hi_cap)
    edges_list = _split_edges(eth, hi, breakpoints)

    def integrand(E):
        return _PREF*E**2*nitrogen.pi_n(E, m)*np.exp(-(E - eth)/T)

    raw = _quad_pieces(integrand, edges_list)
    return raw/atomic.saha_factor(np.array([T]))[0, m]


# ---------------------------------------------------------------------------
# Module fixtures (cross sections computed once per module).
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def fine_xs():
    """4000 log-spaced groups, 1e-3 to 5 keV, flat-weighted nitrogen cross sections."""
    edges = np.logspace(np.log10(1e-3), np.log10(5.0), 4001)
    sigma = multigroup.group_cross_sections(edges, Nitrogen(), weight='flat')
    return edges, sigma


@pytest.fixture(scope="module")
def paper_flat_xs():
    """Henis & Salzmann (2022) 340-group grid, flat-weighted cross sections and midpoints."""
    edges = multigroup.paper_group_edges()
    sigma = multigroup.group_cross_sections(edges, Nitrogen(), weight='flat')
    group_energy = 0.5*(edges[:-1] + edges[1:])
    return edges, sigma, group_energy


@pytest.fixture(scope="module")
def linear30_xs():
    """30 linear groups, 0.001-2 keV, flat-weighted cross sections, midpoints and a 100 eV
    blackbody incident current."""
    edges = multigroup.make_group_edges(0.001, 2.0, 30, spacing='linear')
    sigma = multigroup.group_cross_sections(edges, Nitrogen(), weight='flat')
    group_energy = 0.5*(edges[:-1] + edges[1:])
    J = multigroup.incident_group_current(edges, 0.1)
    return edges, sigma, group_energy, J


# ---------------------------------------------------------------------------
# 1. Milne ground-recombination spectrum vs. independent pointwise quadrature.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("T", [0.01, 0.05, 0.1])
@pytest.mark.parametrize("m", [0, 4, 5, 6])
def test_milne_matches_quadrature(fine_xs, m, T):
    edges, sigma = fine_xs
    nitrogen = Nitrogen()
    breakpoints = multigroup.cross_section_breakpoints(nitrogen)

    alpha_fine = atomic.ground_recombination_spectrum(np.array([T]), edges, sigma)[0, m, :].sum()
    alpha_quad = _milne_alpha_quad(T, m, nitrogen, breakpoints, hi_cap=edges[-1])

    rel = abs(alpha_fine - alpha_quad)/alpha_quad
    print(f"m={m} T={T}: fine-group={alpha_fine:.6e}, quad={alpha_quad:.6e}, rel diff={rel:.3e}")
    assert rel < 0.01


# ---------------------------------------------------------------------------
# 2. Detailed-balance (LTE) identity behind the Milne relation: checks the
#    constants/units of c*n_Planck(E) independently of atomic.py.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("T", [0.01, 0.05, 0.1])
@pytest.mark.parametrize("m", [0, 4, 5, 6])
def test_detailed_balance_identity(m, T):
    nitrogen = Nitrogen()
    breakpoints = multigroup.cross_section_breakpoints(nitrogen)
    eth = atomic.ETH[m]
    hi = min(atomic.EMAX[m], eth + 60*T)
    edges_list = _split_edges(eth, hi, breakpoints)

    def lhs_integrand(E):
        """c*n_Planck(E)*(1 - exp(-E/T))*sigma_m(E), photons/(cm^2 ns keV) * cross section."""
        c_n_planck = _PREF*E**2/np.expm1(E/T)
        return c_n_planck*(1.0 - np.exp(-E/T))*nitrogen.pi_n(E, m)

    lhs = _quad_pieces(lhs_integrand, edges_list)

    alpha_ground = _milne_alpha_quad(T, m, nitrogen, breakpoints, hi_cap=hi)
    saha = atomic.saha_factor(np.array([T]))[0, m]
    rhs = saha*np.exp(-eth/T)*alpha_ground

    rel = abs(lhs - rhs)/abs(rhs)
    print(f"m={m} T={T}: LTE identity lhs={lhs:.6e}, rhs={rhs:.6e}, rel diff={rel:.3e}")
    assert rel < 1e-6


# ---------------------------------------------------------------------------
# 3. Ground-capture fraction is physical: capped rate never exceeds the total
#    RR rate, and the uncapped hydrogenic-channel fraction is in a sane range.
# ---------------------------------------------------------------------------
def test_ground_fraction_physical(paper_flat_xs):
    group_edges, sigma_pi, group_energy = paper_flat_xs
    mu, w = quadrature.beam()
    # A 1-cell split solver; _ground_coefficients derives M from T.size, so the T array below
    # (12 temperatures) need not match the solver's own single spatial cell.
    solver = PIFrontSolver(np.array([0.0, 1.0]), sigma_pi, 1.0, lambda t: np.zeros(sigma_pi.shape[1]),
                            mu, w, dt=1e-4, group_energy=group_energy, processes=('rr',),
                            recombination='split', excited_escape=1.0, group_edges=group_edges,
                            emission_sn=2)

    T = np.logspace(-3, np.log10(0.2), 12)
    _, ag, _ = solver._ground_coefficients(T)
    rr = atomic.rr_coeff(T)

    assert np.all(ag >= 0.0)
    assert np.all(ag <= rr*(1.0 + 1e-9))

    uncapped = atomic.ground_recombination_spectrum(T, group_edges, sigma_pi).sum(axis=2)
    ratio = uncapped/rr
    print("uncapped ground-fraction ratio (rows T, cols m=0..6):")
    for i, Ti in enumerate(T):
        print(f"  T={Ti:.4e}: " + " ".join(f"{ratio[i, m]:.4f}" for m in range(7)))

    for m in (5, 6):
        print(f"m={m}: ratio range [{ratio[:, m].min():.4f}, {ratio[:, m].max():.4f}]")
        assert np.all(ratio[:, m] >= 0.05)
        assert np.all(ratio[:, m] <= 0.6)


def test_compiled_ground_capture_matches_reference(paper_flat_xs):
    """SN.recombination.ground_capture (used in the solver) vs the numpy reference, incl. the emission source."""
    from SN import recombination
    group_edges, sigma_pi, group_energy = paper_flat_xs
    rng = np.random.default_rng(7)
    M = 60
    T = 10**rng.uniform(-5, np.log10(0.3), M)
    n = rng.dirichlet(np.ones(atomic.Z + 1), size=M)*4.3e20
    solver = PIFrontSolver(np.linspace(0.0, 1.0, M + 1), sigma_pi, 4.3e20, lambda t: np.zeros(sigma_pi.shape[1]),
                           *quadrature.beam(), dt=1e-4, group_energy=group_energy, processes=('rr',),
                           recombination='split', group_edges=group_edges, emission_sn=2)
    spectrum, ag_ref, agE_ref = solver._ground_coefficients(T)
    emission_ref = (n @ np.arange(atomic.Z + 1))[None, :]*np.einsum('im,img->gi', n[:, 1:], spectrum)

    ag, agE = np.zeros((M, atomic.Z)), np.zeros((M, atomic.Z))
    emission = np.empty((sigma_pi.shape[1], M))
    recombination.ground_capture(T, n, n @ np.arange(atomic.Z + 1.0), atomic.rr_coeff(T), *solver._milne,
                                 group_energy, ag, agE, emission)
    for got, ref in ((ag, ag_ref), (agE, agE_ref), (emission, emission_ref)):
        np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12*np.abs(ref).max())


# ---------------------------------------------------------------------------
# 4. Optically thin, no source: split with excited_escape=1 must reproduce
#    'escape' populations (same total RR rate) and nearly all emitted photons
#    must leave the thin cell.
# ---------------------------------------------------------------------------
def test_split_f1_thin_matches_escape(paper_flat_xs):
    group_edges, sigma_pi, group_energy = paper_flat_xs
    mu, w = quadrature.beam()
    n_atom = 4.3e20
    edges = np.array([0.0, 1e-6])
    n_init = np.zeros((1, atomic.Z + 1))
    n_init[0, 6] = n_atom
    incident_current = lambda t: np.zeros(sigma_pi.shape[1])

    def run(recombination, **kw):
        solver = PIFrontSolver(edges, sigma_pi, n_atom, incident_current, mu, w, dt=1e-4,
                                group_energy=group_energy, Te0=0.05, processes=('rr',),
                                n_init=n_init, recombination=recombination, group_edges=group_edges,
                                emission_sn=2, **kw)
        for _ in range(20):
            solver.step()
        return solver

    solver_escape = run('escape')
    solver_split = run('split', excited_escape=1.0)

    rel_n = np.max(np.abs(solver_split.n - solver_escape.n))/n_atom
    print(f"population max abs diff / n_atom (split f=1 vs escape): {rel_n:.3e}")
    assert rel_n < 1e-6

    T_escape, T_split = solver_escape.T[0], solver_split.T[0]
    rel_T = abs(T_split - T_escape)/T_escape
    print(f"T: escape={T_escape:.6e} keV, split(f=1)={T_split:.6e} keV, rel diff={rel_T:.3e}")
    assert rel_T < 0.02

    photons_out = np.sum(solver_split.history['photons_out'])
    photons_emitted = np.sum(solver_split.history['photons_emitted'])
    frac = photons_out/photons_emitted
    print(f"split f=1 thin-limit escape fraction photons_out/photons_emitted = {frac:.6f}")
    assert frac > 0.99


# ---------------------------------------------------------------------------
# 5. Full transporting split run: photon and energy conservation and nuclei
#    conservation hold to the Newton/iteration tolerance.
# ---------------------------------------------------------------------------
def test_split_conservation(linear30_xs):
    edges_E, sigma_pi, group_energy, J = linear30_xs
    mu, w = quadrature.beam()
    n_atom = 4.3e20
    edges = np.linspace(0.0, 0.02, 11)
    h = np.diff(edges)

    solver = PIFrontSolver(edges, sigma_pi, n_atom, lambda t: J, mu, w, dt=1e-4,
                            group_energy=group_energy, processes=('rr', 'eii', 'tbr'),
                            recombination='split', excited_escape=0.3, group_edges=edges_E,
                            emission_sn=4, tol=1e-10)
    U0_total = np.sum(solver.U*h)
    for _ in range(50):
        solver.step()

    hist = solver.history
    energy_in = float(np.sum(hist['energy_in']))
    energy_out = float(np.sum(hist['energy_out']))
    energy_rr = float(np.sum(hist['energy_rr']))
    radiation_final = hist['radiation_energy'][-1]
    material_final = hist['material_energy'][-1]

    balance_e = energy_in - energy_out - radiation_final - (material_final - U0_total) - energy_rr
    print(f"(a) energy balance residual / energy_in = {balance_e/energy_in:.3e}")
    assert abs(balance_e) <= 1e-8*energy_in

    photons_in = float(np.sum(hist['photons_in']))
    photons_emitted = float(np.sum(hist['photons_emitted']))
    photons_out = float(np.sum(hist['photons_out']))
    radiation_content_final = hist['radiation_content'][-1]
    photoionizations = float(np.sum(hist['photoionizations']))

    balance_p = photons_in + photons_emitted - photons_out - radiation_content_final - photoionizations
    print(f"(b) photon balance residual / photons_in = {balance_p/photons_in:.3e}")
    assert abs(balance_p) <= 1e-8*photons_in

    photons_absorbed = float(np.sum(hist['photons_absorbed']))
    rel_absorb = (photons_absorbed - photoionizations)/photons_absorbed
    print(f"(c) photons_absorbed vs photoionizations rel diff = {rel_absorb:.3e}")
    assert abs(photons_absorbed - photoionizations) <= 1e-8*photons_absorbed

    totals = solver.n.sum(axis=1)
    print(f"(d) nuclei conservation: max rel diff = {np.max(np.abs(totals - n_atom))/n_atom:.3e}")
    np.testing.assert_allclose(totals, n_atom, rtol=1e-10)


# ---------------------------------------------------------------------------
# Transported free-bound emission of excited captures (transport_free_bound=True).
# ---------------------------------------------------------------------------
def test_excited_capture_kernel():
    """Photon count = excited captures, energy added to agE = emitted energy, Milne-Kramers mean energy."""
    from scipy import special
    from SN import recombination
    rng = np.random.default_rng(2)
    M, Z = 8, atomic.Z
    edges = np.linspace(1e-3, 5.0, 20001)
    E = 0.5*(edges[:-1] + edges[1:])
    T = rng.uniform(0.01, 0.1, M)
    n = rng.dirichlet(np.ones(Z + 1), size=M)*1e20
    ne = n @ np.arange(Z + 1.0)
    rr = atomic.rr_coeff(T)
    ag = rng.uniform(0.2, 0.8, (M, Z))*rr
    threshold = atomic.ETH/4
    agE0 = rng.uniform(0.0, 0.05, (M, Z))*rr
    agE = agE0.copy()
    emission = np.zeros((E.size, M))
    recombination.excited_capture(T, n, ne, rr, ag, threshold, edges, E, agE, emission)

    captures = ne[:, None]*n[:, 1:]*(rr - ag)
    np.testing.assert_allclose(emission.sum(axis=0), captures.sum(axis=1), rtol=1e-12)
    np.testing.assert_allclose(emission.T @ E, np.sum(ne[:, None]*n[:, 1:]*(agE - agE0), axis=1), rtol=1e-12)
    # Mean photon energy of exp(-(E-I)/T)/E above I: T/(e^x E1(x)), x = I/T.
    x = threshold[None, :]/T[:, None]
    mean_exact = T[:, None]/(np.exp(x)*special.exp1(x))
    np.testing.assert_allclose((agE - agE0)/(rr - ag), mean_exact, rtol=2e-3)


def test_transported_free_bound_conservation(linear30_xs):
    edges_E, sigma_pi, group_energy, J = linear30_xs
    edges = np.linspace(0.0, 0.02, 11)
    solver = PIFrontSolver(edges, sigma_pi, 4.3e20, lambda t: J, *quadrature.beam(), dt=1e-4,
                           group_energy=group_energy, processes=('rr', 'eii', 'tbr'), recombination='split',
                           line_escape=0.0, transport_free_bound=True, group_edges=edges_E, emission_sn=4,
                           tol=1e-10)
    U0 = np.sum(solver.U*solver.h)
    solver.run(5e-3)
    h = solver.history
    assert np.sum(h['energy_rr']) == pytest.approx(0.0, abs=1e-14*np.sum(h['energy_in']))
    balance = (np.sum(h['energy_in']) - np.sum(h['energy_out']) - h['radiation_energy'][-1]
               - (h['material_energy'][-1] - U0) - np.sum(h['energy_rr']))
    assert abs(balance) <= 1e-8*np.sum(h['energy_in'])
    photons = (np.sum(h['photons_in']) + np.sum(h['photons_emitted']) - np.sum(h['photons_out'])
               - h['radiation_content'][-1] - np.sum(h['photoionizations']))
    assert abs(photons) <= 1e-8*np.sum(h['photons_in'])


# ---------------------------------------------------------------------------
# 6. On-the-spot reabsorption: in an optically thick, uniform, source-free
#    slab, ground-capture photons are reabsorbed nearby, so very little
#    recombination energy escapes and interior cells stay hotter than 'escape'.
# ---------------------------------------------------------------------------
def test_on_the_spot_retention(paper_flat_xs):
    group_edges, sigma_pi, group_energy = paper_flat_xs
    mu, w = quadrature.beam()
    n_atom = 4.3e20
    edges = np.linspace(0.0, 0.5, 21)
    n_init = np.zeros((20, atomic.Z + 1))
    n_init[:, 6] = n_atom
    incident_current = lambda t: np.zeros(sigma_pi.shape[1])

    def run(recombination, **kw):
        solver = PIFrontSolver(edges, sigma_pi, n_atom, incident_current, mu, w, dt=1e-4,
                                group_energy=group_energy, Te0=0.08, processes=('rr',),
                                n_init=n_init, recombination=recombination, group_edges=group_edges,
                                **kw)
        for _ in range(30):
            solver.step()
        return solver

    solver_split = run('split', excited_escape=0.0, emission_sn=8)
    solver_escape = run('escape')

    energy_out = np.sum(solver_split.history['energy_out'])
    energy_removed = np.sum(solver_split.history['energy_emitted']) + np.sum(solver_split.history['energy_rr'])
    leak_frac = energy_out/energy_removed
    print(f"on-the-spot leak fraction: energy_out={energy_out:.6e}, "
          f"energy_emitted+energy_rr={energy_removed:.6e}, fraction={leak_frac:.4f}")
    assert leak_frac < 0.05

    mid = solver_split.T.size//2
    print(f"interior cell (#{mid}) T: split={solver_split.T[mid]:.6e} keV, "
          f"escape={solver_escape.T[mid]:.6e} keV")
    assert solver_split.T[mid] > solver_escape.T[mid]


# ---------------------------------------------------------------------------
# 7. Final mean temperature increases monotonically as excited_escape
#    decreases (less excited-capture energy escaping -> more heat retained).
# ---------------------------------------------------------------------------
def test_excited_escape_monotone(paper_flat_xs):
    """Hot, fully H-like thin cell recombining with no source: retained excited-capture energy heats it."""
    edges_E, sigma_pi, group_energy = paper_flat_xs
    mu, w = quadrature.beam()
    n_atom = 4.3e20
    n_init = np.zeros((1, atomic.Z + 1))
    n_init[0, 6] = n_atom

    def final_T(excited_escape):
        solver = PIFrontSolver(np.array([0.0, 1e-4]), sigma_pi, n_atom, lambda t: np.zeros(sigma_pi.shape[1]),
                               mu, w, dt=1e-3, group_energy=group_energy, processes=('rr',), n_init=n_init,
                               Te0=0.08, recombination='split', excited_escape=excited_escape,
                               group_edges=edges_E, emission_sn=4)
        for _ in range(20):
            solver.step()
        return float(solver.T[0])

    excited_escapes = (1.0, 0.5, 0.0)
    Ts = [final_T(f) for f in excited_escapes]
    print(f"final T vs excited_escape {excited_escapes}: {Ts}")
    assert Ts[0] < Ts[1] < Ts[2]
    assert Ts[2] - Ts[0] > 0.01*Ts[0]


# ---------------------------------------------------------------------------
# 8. Constructor validation for recombination='split' and unknown models.
# ---------------------------------------------------------------------------
def test_split_validation():
    mu, w = quadrature.beam()
    edges = np.array([0.0, 1.0])
    sigma_pi = np.zeros((atomic.Z, 1))
    incident_current = lambda t: np.zeros(1)
    group_energy = np.array([0.1])
    group_edges = np.array([0.0, 1.0])

    with pytest.raises(ValueError):  # split without group_edges
        PIFrontSolver(edges, sigma_pi, 1.0, incident_current, mu, w, dt=1.0,
                      group_energy=group_energy, processes=('rr',), recombination='split')

    with pytest.raises(ValueError):  # split without group_energy (self.energy False)
        PIFrontSolver(edges, sigma_pi, 1.0, incident_current, mu, w, dt=1.0,
                      processes=('rr',), recombination='split', group_edges=group_edges)

    with pytest.raises(ValueError):  # split without 'rr' in processes
        PIFrontSolver(edges, sigma_pi, 1.0, incident_current, mu, w, dt=1.0,
                      group_energy=group_energy, processes=(), recombination='split',
                      group_edges=group_edges)

    with pytest.raises(ValueError):  # unknown recombination string
        PIFrontSolver(edges, sigma_pi, 1.0, incident_current, mu, w, dt=1.0,
                      group_energy=group_energy, processes=('rr',), recombination='bogus',
                      group_edges=group_edges)
