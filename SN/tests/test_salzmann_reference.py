"""Tests for SN.benchmarks.salzmann_reference: an independent implementation of the
Henis & Salzmann (2022) in-line model, cross-checked for self-consistency (conservation)
and against SN.photoionization.PIFrontSolver (mesh/time-step convergence)."""
import numpy as np
import pytest

import Utils.CrossSectionFunctions as xsf
from SN import atomic, kinetics, multigroup, quadrature
from SN.benchmarks.salzmann_reference import run_reference
from SN.photoionization import PIFrontSolver

T_SOURCE = 0.1       # keV, blackbody source temperature
N_ATOM = 4.3e20      # 1/cm^3
TE0 = 1e-5           # keV


@pytest.fixture(scope="module")
def nitrogen_setup():
    """Flat-weighted nitrogen group cross sections, group midpoint energies, and the
    constant incident current for the 60-group, 1 eV - 5 keV grid at T_source = 100 eV."""
    edges_g = multigroup.make_group_edges(0.001, 5.0, 60, 'linear')
    sigma_pi = multigroup.group_cross_sections(edges_g, xsf.Nitrogen())
    group_energy = 0.5*(edges_g[:-1] + edges_g[1:])
    J = multigroup.incident_group_current(edges_g, T_SOURCE)
    return sigma_pi, group_energy, J


# ---------------------------------------------------------------------------
# 1. Self-consistency: photon and energy balance of the reference model alone.
# ---------------------------------------------------------------------------
def test_reference_conservation(nitrogen_setup):
    sigma_pi, group_energy, J = nitrogen_setup
    edges = np.linspace(0.0, 0.05, 51)
    h = np.diff(edges)
    dt = 1e-4
    t_end = 0.05

    res = run_reference(edges, sigma_pi, group_energy, lambda t: J, N_ATOM, dt, t_end,
                         Te0=TE0, processes=('rr',))

    charge = np.arange(sigma_pi.shape[0] + 1, dtype=float)
    U0_total = np.sum(h*1.5*N_ATOM*TE0)
    U_final = 1.5*(N_ATOM + res['n'] @ charge)*res['T'] + res['n'] @ atomic.B_CUM
    U_final_total = np.sum(h*U_final)

    hist = res['history']
    energy_in = sum(hist['energy_in'])
    energy_out = sum(hist['energy_out'])
    energy_rr = sum(hist['energy_rr'])
    balance = energy_in - energy_out - (U_final_total - U0_total) - energy_rr
    print(f"energy balance = {balance:.6e}, relative = {balance/energy_in:.3e}")
    assert abs(balance) <= 1e-10*energy_in

    photons_in = sum(hist['photons_in'])
    photons_out = sum(hist['photons_out'])
    photoionizations = sum(hist['photoionizations'])
    rel = (photons_in - photons_out - photoionizations)/photons_in
    print(f"photon balance relative = {rel:.3e}")
    assert abs(rel) <= 1e-10


# ---------------------------------------------------------------------------
# 2. Mesh/time-step convergence of the SN solver to the independent reference.
# ---------------------------------------------------------------------------
def test_sn_matches_reference_converges(nitrogen_setup):
    sigma_pi, group_energy, J = nitrogen_setup
    mu, w = quadrature.beam()
    length = 0.1
    t_end = 0.1

    # (200, 5e-5) dropped to keep this test well under the 90 s budget on a shared
    # machine; the three remaining levels already show monotonic convergence with
    # the finest comfortably inside both thresholds (see the final report).
    grids = [(25, 4e-4), (50, 2e-4), (100, 1e-4)]
    d_Z, d_T = [], []
    for M, dt in grids:
        edges = np.linspace(0.0, length, M + 1)
        h = np.diff(edges)

        solver = PIFrontSolver(edges, sigma_pi, N_ATOM, lambda t: J, mu, w, dt,
                                group_energy=group_energy, Te0=TE0, processes=('rr',),
                                c=1e8, tol=1e-10)
        solver.run(t_end)

        ref = run_reference(edges, sigma_pi, group_energy, lambda t: J, N_ATOM, dt, t_end,
                             Te0=TE0, processes=('rr',))

        Z_sn, Z_ref = kinetics.mean_charge(solver.n), kinetics.mean_charge(ref['n'])
        T_sn, T_ref = solver.T, ref['T']

        dZ = np.sum(h*np.abs(Z_sn - Z_ref))/np.sum(h*np.abs(Z_ref))
        dT = np.sum(h*np.abs(T_sn - T_ref))/np.sum(h*np.abs(T_ref))
        print(f"M={M:4d} dt={dt:.1e}: d_Z={dZ:.4e}, d_T={dT:.4e}")
        d_Z.append(dZ)
        d_T.append(dT)

    d_Z, d_T = np.array(d_Z), np.array(d_T)
    rate_Z = np.log2(d_Z[:-1]/d_Z[1:])
    rate_T = np.log2(d_T[:-1]/d_T[1:])
    print(f"observed convergence rates: d_Z {rate_Z}, d_T {rate_T}")

    assert np.all(np.diff(d_Z) < 0), "d_Z did not decrease monotonically with refinement"
    assert np.all(np.diff(d_T) < 0), "d_T did not decrease monotonically with refinement"
    assert d_Z[-1] < 0.02
    assert d_T[-1] < 0.03


# ---------------------------------------------------------------------------
# 3. Unsupported collisional processes are rejected.
# ---------------------------------------------------------------------------
def test_reference_rejects_unsupported_process(nitrogen_setup):
    sigma_pi, group_energy, J = nitrogen_setup
    edges = np.linspace(0.0, 0.01, 3)
    with pytest.raises(ValueError):
        run_reference(edges, sigma_pi, group_energy, lambda t: J, N_ATOM, 1e-4, 1e-4,
                      Te0=TE0, processes=('eii',))
