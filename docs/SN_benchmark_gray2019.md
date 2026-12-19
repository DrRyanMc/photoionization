# SN Benchmark Target 2: Gray et al. (2019), nominal HELIOS run

**Reference:** W. J. Gray, P. A. Keiter, H. Lefevre, C. R. Patterson, J. S. Davis, K. G. Powell,
C. C. Kuranz, R. P. Drake, "Atomic modeling of photoionization fronts in nitrogen gas,"
*Phys. Plasmas* **26**, 052901 (2019). doi:10.1063/1.5090803

**Target:** Fig. 2, the nominal run "Sn-nLTE" (HELIOS v7.4.0): electron temperature, radiation
temperature and ⟨Z⟩ vs. position at 0.5, 1.0, 1.5, 2.0, 2.5, 3.0 ns. Secondary: the dimensionless
rate ratios α, β, γ (Eqs. 4–6; Figs. 6 and 8) and ionization-state fractions at 2 ns (Fig. 7).

## 1. Problem specification

| Quantity | Value | Source / note |
|---|---|---|
| Geometry | 1D planar slab, source at x = 0, 7 mm long | Sec. II, Fig. 1 |
| Material | Nitrogen, 10 atm | Table I. Atom density not stated: 10 atm N₂ at 293 K is 5.0×10²⁰ atoms/cm³; Henis & Salzmann (2022) quote 4.3×10²⁰ cm⁻³ "to enable comparison" with this work |
| Hydrodynamics | HELIOS Lagrangian; density changes ≤ 10% | Fig. 2; we use fixed density |
| Source | Radiation-temperature boundary, T_R ramped linearly 0 → 100 eV over 1 ns, then constant | Sec. II |
| Run time | 3 ns | Sec. III.A |
| Radiation transport | Multi-angle long characteristics (Sn), 30 groups (85% in 0.1 eV–3 keV) | Sec. II |
| Atomic physics | In-line collisional-radiative (ATBASE "CR" model): excited states, line transport | Sec. II |
| Resolution | 200 Lagrangian zones (100 and 300 give "negligible" differences) | Sec. III.C |

Incident field: a radiation-temperature boundary is an isotropic (Lambertian) inflow, so the SN
comparison uses Gauss–Legendre S_N inflow, not the normal beam used for Henis & Salzmann.
The paper's photon-flux estimate F_γ = 2.36×10²³ T_R³ cm⁻² s⁻¹ (T_R in eV) equals σ_SB T⁴/(2.70 T),
i.e. the σ_SB T⁴ convention.

## 2. Model differences to expect

- HELIOS carries excited states and transports line and continuum emission; our model has ground
  states only, with recombination emission either escaping (`recombination='escape'`) or split into
  transported ground-capture photons plus partially retained excited-capture energy (`'split'`).
- 30 HELIOS groups vs. our 340 (1–5000 eV); HELIOS includes hydrodynamics and thermal conduction.
- Dielectronic recombination: included in HELIOS but strongly suppressed at these densities (Sec. IV.A).

## 3. Digitized target data

`docs/data/gray2019_fig2_{Te,TR,Z}.csv` (columns `t_ns, x_mm, value`), read by eye from the PDF page
render: uncertainty about ±0.3 mm in x, ±10 eV in Te, ±8 eV in T_R, ±0.3 in ⟨Z⟩.

Main features: ⟨Z⟩ plateaus near N VI (5) behind the front with ⟨Z⟩ ≈ 6 at the boundary; the ⟨Z⟩ = 2.5
point reaches ≈1.2 mm at 1 ns, ≈3.6 mm at 2 ns and ≈5.6 mm at 3 ns (≈0.2 cm/ns after the ramp);
Te at the boundary ≈90–95 eV from 1 ns on, decreasing roughly linearly into the gas; T_R at the
boundary ≈85 eV, below the 100 eV drive (absorption at the opening, Sec. III.B).

**Energy check of the digitized profiles.** Material energy (ionization + 1.5 (n_i + n_e) T_e) divided
by the energy a σ_SB T⁴ source with this ramp delivers, and electrons divided by photons delivered:

| t (ns) | 1.0 | 2.0 | 3.0 |
|---|---|---|---|
| energy ratio, n = 4.3×10²⁰ | 2.8 | 1.7 | 1.4 |
| electron/photon ratio, n = 4.3×10²⁰ | 4.3 | 2.7 | 2.3 |

An energy ratio above 1 is impossible for a σ_SB T⁴ drive, so either the HELIOS boundary injects
more (≈2σ_SB T⁴, the convention in `MonteCarlo/Sources.py`), the ramp delivers more early energy than
T ∝ t, or the digitized curves are biased high. Runs at 1× and 2× source flux will discriminate.
Electron/photon ratios above 1 are expected: photoelectrons cause collisional ionization, making the
front energy-limited rather than photon-limited, as in our full-physics model.

## 4. Planned comparisons

1. Fig. 2 profiles (Te, T_R, ⟨Z⟩) for `escape` and `split` (free-bound escapes, lines trapped)
   recombination, source scale 1 and 2, density 4.3×10²⁰ (5.0×10²⁰ as sensitivity).
2. α, β, γ at the peak of each ionization state at 0.5–3 ns (Fig. 8) using our rates:
   α_i = (n_{i+1}/n_i) n_e R_{i+1,i}/Γ_{i,i+1}, β_i = (n_i/n_{i+1}) σ_{i,i+1}/R_{i+1,i} + 1,
   γ_i = n_e σ_{i,i+1}/Γ_{i,i+1}, with R = radiative + n_e × three-body recombination.
3. Front speed after the ramp vs. the energy-limited estimate.
