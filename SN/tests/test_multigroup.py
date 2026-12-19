"""Tests for SN.multigroup."""
import numpy as np
import pytest
from scipy import integrate

from Utils.CrossSectionFunctions import Nitrogen
from SN.multigroup import (
    paper_group_edges,
    make_group_edges,
    planck_number_fraction,
    planck_energy_fraction,
    blackbody_energy_current,
    blackbody_photon_current,
    incident_group_current,
    group_cross_sections,
)


@pytest.fixture(scope="module")
def material():
    return Nitrogen()


@pytest.mark.parametrize("T", [0.01, 0.1, 1.0])
def test_planck_number_fraction_total(T):
    assert planck_number_fraction(0.0, np.inf, T) == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("T", [0.01, 0.1, 1.0])
def test_planck_energy_fraction_total(T):
    assert planck_energy_fraction(0.0, np.inf, T) == pytest.approx(1.0, abs=1e-10)


def test_fractions_partition_sum_to_one():
    edges = np.array([0.0, 0.01, 0.05, 0.3, 1.0, np.inf])
    T = 0.1
    num = planck_number_fraction(edges[:-1], edges[1:], T)
    en = planck_energy_fraction(edges[:-1], edges[1:], T)
    assert np.sum(num) == pytest.approx(1.0, abs=1e-10)
    assert np.sum(en) == pytest.approx(1.0, abs=1e-10)


def test_blackbody_currents():
    T = 0.1
    assert blackbody_photon_current(T) == pytest.approx(2.376e20, rel=1e-3)

    energy_current_cgs = 1.028e20  # erg/(cm^2 s)
    energy_current_keV_ns = energy_current_cgs*6.2415e8/1e9
    assert blackbody_energy_current(T) == pytest.approx(energy_current_keV_ns, rel=1e-3)


def test_incident_current_matches_blackbody_energy_current():
    T = 0.1
    edges = make_group_edges(1e-5, 5.0, 2000, spacing='log')
    currents = incident_group_current(edges, T)
    mean_photon_energy = blackbody_energy_current(T)/blackbody_photon_current(T)
    fraction_ratio = (planck_energy_fraction(edges[:-1], edges[1:], T) /
                       planck_number_fraction(edges[:-1], edges[1:], T))
    mean_E = mean_photon_energy*fraction_ratio
    total_energy_current = np.sum(currents*mean_E)
    assert total_energy_current == pytest.approx(blackbody_energy_current(T), rel=1e-3)


def test_narrow_group_matches_pointwise_flat(material):
    E0 = 0.2
    edges = np.array([E0 - 1e-7, E0 + 1e-7])
    xs = group_cross_sections(edges, material, weight='flat')
    for level in range(7):
        expected = material.pi_n(E0, level)
        assert xs[level, 0] == pytest.approx(expected, rel=1e-6, abs=1e-30)


def test_group_below_threshold_is_zero(material):
    level = 4
    eth = material.Eth[level]
    edges = np.array([eth*0.1, eth*0.9])
    xs = group_cross_sections(edges, material, weight='flat')
    assert xs[level, 0] == 0.0


def test_threshold_straddling_group(material):
    level = 0
    eth0 = material.Eth[level]
    d = 1e-3
    edges = np.array([eth0 - d, eth0 + d])
    xs = group_cross_sections(edges, material, weight='flat')[level, 0]

    def sigma(E):
        return material.pi_n(float(E), level)

    integral, _ = integrate.quad(sigma, eth0, eth0 + d, epsabs=0, epsrel=1e-10, limit=200)
    expected = integral/(2*d)
    assert xs == pytest.approx(expected, rel=1e-8)

    just_above = material.pi_n(eth0 + d, level)
    assert xs == pytest.approx(0.5*just_above, rel=0.1)


def test_planck_weighted_mean_independent_of_grouping(material):
    T = 0.1
    level = 0
    edges_coarse = make_group_edges(0.001, 5.0, 34, spacing='linear')
    edges_fine = paper_group_edges()

    def planck_mean(edges, weight):
        xs = group_cross_sections(edges, material, weight=weight, T=T)[level]
        frac = planck_number_fraction(edges[:-1], edges[1:], T)
        return np.sum(xs*frac)

    mean_planck_coarse = planck_mean(edges_coarse, 'planck')
    mean_planck_fine = planck_mean(edges_fine, 'planck')
    assert mean_planck_coarse == pytest.approx(mean_planck_fine, rel=1e-8)

    mean_flat_coarse = planck_mean(edges_coarse, 'flat')
    mean_flat_fine = planck_mean(edges_fine, 'flat')

    err_coarse = abs(mean_flat_coarse - mean_planck_fine)
    err_fine = abs(mean_flat_fine - mean_planck_fine)
    assert err_fine < err_coarse


def test_without_inner_shell_removes_only_the_k_shell(material):
    from SN.multigroup import WithoutInnerShell
    w = WithoutInnerShell(material)
    for m in range(4):
        Em = material.Emax[m]
        # Below the K edge nothing changes; just above it only the (smooth) L shell remains.
        assert w.pi_n(0.9*Em, m) == material.pi_n(0.9*Em, m)
        assert abs(w.pi_n(Em*(1 + 1e-9), m)/material.pi_n(Em*(1 - 1e-9), m) - 1) < 0.02
        assert 0 < w.pi_n(0.6, m) < 0.1*material.pi_n(0.6, m)
    for m in (4, 5, 6):
        assert w.pi_n(0.6, m) == material.pi_n(0.6, m)
