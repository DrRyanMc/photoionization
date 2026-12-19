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

## 5. Results (density 4.3×10²⁰ cm⁻³, S8 inflow, 280 cells, 340 groups)

Photon and energy balance close to ≲3×10⁻¹⁰ in all runs. `split` = ground-capture photons
transported, excited-capture free-bound photons escape, cascade lines retained.

| Run | x(⟨Z⟩=2.5) at 1 / 2 / 3 ns [mm] | Te(0), 3 ns | T_R(0), 3 ns | ⟨Z⟩(0), 3 ns |
|---|---|---|---|---|
| escape, 1× σT⁴ | 0.56 / 2.14 / 3.16 | 56 eV | 83 eV | 5.74 |
| escape, 2× | 0.99 / 3.86 / 5.81 | 64 eV | 99 eV | 6.02 |
| split, 1× | 0.56 / 2.33 / 3.71 | 116 eV | 84 eV | 6.09 |
| split, 2× | 1.01 / 4.19 / 6.66 | 130 eV | 100 eV | 6.37 |
| Gray Fig. 2 | ≈1.2 / 3.6 / 5.6 | ≈90 eV | ≈85 eV | ≈6.0 |

- **Source normalization:** T_R(0) ≈ 84 eV at 1× matches the paper's ≈85 eV (2× gives 100 eV), so
  HELIOS's radiation-temperature boundary corresponds to σ_SB T⁴; the energy excess in §3 is not a
  2× boundary.
- **Agreement:** ⟨Z⟩ plateau at N VI with ⟨Z⟩ ≈ 6 at the boundary; T_R at the boundary; with `split`,
  Te at the boundary of order 100 eV.
- **Differences:** our front is ≈1.5× slower at 1× (3.7 vs 5.6 mm at 3 ns); our T_R and Te fall
  steeply at the front, while HELIOS radiation penetrates the whole cell (T_R ≈ 30 eV at 7 mm) and Te
  ramps roughly linearly. Our α, β, γ at the N II–N V peaks are collisional-ionization dominated
  (γ ≈ 10^0.7–10^2.2) where the paper reports γ ≈ 0.1; only N VI→N VII and N VII→N VIII have γ ≈ 0.15.
  The paper's Γ is a post-processed estimate (Eq. 16: source-temperature Planck shape scaled by
  the local T_R), which overestimates photoionization of low charge states where the real spectrum
  is hardened, so γ is not strictly comparable.
- **Density hypothesis:** 10 atm N₂ at 293 K is 2.5×10²⁰ molecules/cm³ (5.0×10²⁰ atoms). An
  effective 2.5×10²⁰ nuclei/cm³ would speed the front ≈1.7× and bring the §3 energy ratio to ≈0.8 at
  3 ns. Results (`split`, 1× σT⁴):

| Density [cm⁻³] | x(⟨Z⟩=2.5) at 1 / 2 / 3 ns [mm] | front speed 2–3 ns | Te(0), 3 ns |
|---|---|---|---|
| 2.5×10²⁰ | 0.99 / 4.26 / 6.94 | 2.7 mm/ns | 113 eV |
| 4.3×10²⁰ | 0.56 / 2.33 / 3.71 | 1.4 mm/ns | 116 eV |
| 5.0×10²⁰ | 0.49 / 1.99 / 3.11 | 1.1 mm/ns | 115 eV |
| Gray Fig. 2 | ≈1.2 / 3.6 / 5.6 | ≈2.0 mm/ns | ≈90 eV |

  At 2.5×10²⁰ the ⟨Z⟩ profiles nearly overlay the paper's at 1.0 and 2.5 ns but run ahead at 2–3 ns.
  Front speed scales roughly as n^-1.2, giving an effective density ≈3.2×10²⁰ cm⁻³ for the paper's
  front speed. The paper's density (molecules vs. atoms, gas temperature) should be confirmed with
  the authors.
- **Remaining shape difference:** HELIOS T_R decreases steadily through the N VI plateau and Te
  decreases roughly linearly with depth; ours keeps T_R ≈ 75–80 eV through the plateau and drops
  sharply at the front, with Te ≈ 40 eV in the plateau and a thin hot layer at the boundary. In
  our ground-state-only model He-like nitrogen is transparent below its 552 eV K edge, so the
  plateau does not absorb; HELIOS's collisional-radiative model adds excited-state and
  bound–bound (line) opacity there. Electron heat conduction (diffusion length ≈7 µm/ns at
  100 eV, n_e ≈ 1.5×10²¹ cm⁻³) cannot explain it. The α, β, γ discrepancy (γ ≈ 10^0.4–10^1.9 for
  N II–N V at 2.5×10²⁰) persists.
