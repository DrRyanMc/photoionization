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
- **Remaining shape difference:** within the N VI plateau our T_R (78 / 73 / 67 eV at 1 / 2 / 3 mm,
  3 ns) already matches Gray's (78 / 72 / 68 eV); the T_R difference is beyond our front, which lags.
  Our Te is lower in the plateau (≈40–45 eV vs. 58–75 eV) and has a thin hot layer at the boundary.
  Excited levels and line transport (§6) were tested as the explanation. Electron heat conduction
  (diffusion length ≈7 µm/ns at 100 eV, n_e ≈ 1.5×10²¹ cm⁻³) cannot explain it. The α, β, γ
  discrepancy (γ ≈ 10^0.4–10^1.9 for N II–N V at 2.5×10²⁰) persists.

## 6. Excited levels and line transport for He-like and H-like N

`PIFrontSolver(excited=True)` (requires `recombination='split'`; driver flag `--excited`) adds a lumped
n = 2 level for N VI (1s2l, g = 16, 425.9 eV above ground, ionization energy I₂ = 126.2 eV) and N VII
(2l, g = 8, 500.3 eV, I₂ = 166.8 eV) — `SN/excited.py`, kinetics in `SN/level_solve.py`:

| Process | Model |
|---|---|
| Resonance lines | He-α (1s² ¹S–1s2p ¹P, 430.69 eV, f = 0.675) and Ly-α (500.3 eV, f = 0.416); A of the lumped level from f (statistical sublevels) |
| Line absorption / emission | Group cross sections from the profile fraction in each group (∫σ dE = πe²h f/m c); emission by complete redistribution into the diffuse S_N field, so trapping and escape come from the transport |
| Line profile | Voigt: Doppler at T_ion (default 50 eV) and Lorentz FWHM (default 0.1 eV, electron-impact estimate at n_e ≈ 10²¹ cm⁻³); or `flat` over a chosen width (mimics a group-mean line opacity) |
| Collisional excitation | van Regemorter (ḡ = max(0.2, 0.276 e^y E₁(y))); de-excitation by detailed balance |
| Ionization from n = 2 | Photo: Kramers, g_bf = 1; electron impact: Lotz (a = 4.5×10⁻¹⁴ cm² eV², q = 1) |
| Recombination into n = 2 | Three-body by detailed balance with Lotz; radiative: the excited part of the total RR rate (total − Milne ground capture) populates n = 2 instead of cascading instantly |

`multigroup.insert_line_edges` resolves each line with a 0.1 eV core group and log-spaced wing groups
(driver `--line-subgroups N --line-window-ev W`, default ±35 eV). At the N VI column of the plateau
(≈10²⁰ cm⁻²) the He-α Lorentz wings are optically thick to ≈±12 eV (equivalent width ≈ 29 eV for a
0.1 eV Lorentz width), so resolved line absorption is not negligible; a 15 eV base group would also
smear it. A 30-group HELIOS-like grid puts the line in a ≈170 eV group, which as a group-mean opacity
makes the whole group opaque (345–515 eV holds 28% of the energy of a 100 eV Planckian).

Verification (`SN/tests/test_excited.py`): compiled vs. numpy rates; the generic kernel with no excited
levels reproduces `SN.local_solve` residual and Jacobian to round-off; Jacobian vs. finite differences;
collisional steady state = Boltzmann (n = 2) + Saha (ground and n = 2) to 10⁻⁷; photon balance
(absorbed = photoionizations + photoexcitations) and energy balance to ≲10⁻⁹ in a coupled run.

**Results** (nominal problem, 4.3×10²⁰ cm⁻³, `split`, 280 cells, S8; photon balance ≲2×10⁻⁹, energy
≲2×10⁻⁷ of the input — the line scattering makes the coupling iteration converge to tol = 10⁻⁸ less
tightly). Values at 3 ns:

| Run | x(⟨Z⟩=2.5) 1/2/3 ns [mm] | T_R at 0/1/2/3 mm [eV] | Te at 0/1/2/3 mm [eV] | ⟨Z⟩(0) |
|---|---|---|---|---|
| ground states only (§5) | 0.56 / 2.34 / 3.71 | 84 / 78 / 73 / 67 | 116 / 45 / 38 / 29 | 6.09 |
| n = 2 levels, resolved Voigt lines (394 groups) | 0.56 / 2.21 / 3.41 | 85 / 75 / 70 / 61 | 86 / 47 / 38 / 24 | 6.16 |
| n = 2 levels, lines flat over 170 eV | 0.46 / 1.59 / 2.41 | 88 / 66 / 58 / 18 | 88 / 40 / 27 / 2 | 6.26 |
| Gray Fig. 2 | ≈1.2 / 3.6 / 5.6 | 85 / 78 / 72 / 68 | 90 / ≈75 / ≈58 / 50 | ≈6.0 |

- **Boundary temperature:** with the lines transported, Te(0) drops from 116 to 86 eV, matching
  Gray's ≈90 eV. The hot boundary layer of the ground-state model came from retaining the cascade-line
  energy (`line_escape=0`); explicitly transported He-α / Ly-α photons escape back through the source
  face. Near the boundary 12–14% of He-like ions are in n = 2.
- **Plateau:** T_R in the N VI plateau was already close to Gray's in the ground-state model; line
  absorption lowers it by a few eV. In the plateau the n = 2 fraction is only ≈10⁻³ (Te ≈ 40 eV), so
  excited-state photoabsorption is small there. Plateau Te (≈40–47 eV) stays well below Gray's
  (58–75 eV), also at 2.5×10²⁰ cm⁻³ (43–49 eV). A single-temperature heat capacity 1.5 (n_i + n_e) T
  instead of electrons only (cold ions) accounts for at most a factor 1.2.
- **Front:** line absorption takes energy from the drive and slows the front (3.71 → 3.41 mm at 3 ns),
  away from Gray's 5.6 mm. A HELIOS-like group-mean line opacity (flat over 170 eV) slows it much
  more (2.41 mm) and makes T_R fall steeply, so coarse-group line smearing does not explain the
  HELIOS profiles either.
- Conclusion: excited levels and line transport fix the boundary temperature but not the front speed
  or the plateau electron temperature; the density convention (§5) remains the largest single lever on
  the front speed.

## 7. Parameter studies (Gray Table I, Figs. 9 and 10)

Gray's Figs. 9 (peak drive 80–140 eV at 10 atm) and 10 (2.5–40 atm at 100 eV) show α, β, γ for
N III→N II, N V→N IV and N VI→N V at 0.5, 1, 2, 3 ns as 5-level colour bins (log α, log γ: bins of 0.8
decades from 10⁻² to 10²; β: bins of 0.4 from 1 to 3; unpopulated states plotted as large).
Digitized: `docs/data/gray2019_fig{9,10}_rates.csv` (every cell checked against the PDF).
Our runs: ground-state `split` model (as §5), density 4.3×10²⁰ × (P / 10 atm) cm⁻³, 280 cells, S8;
photon and energy balance ≲10⁻⁹. Comparison: `python -m SN.benchmarks.gray2019_params --fig all`
(`docs/figures/gray2019_fig{9,10}_comparison.png`; front metrics in
`docs/data/gray2019_param_front_metrics_sn.csv`).

| Case | n [cm⁻³] | x(⟨Z⟩=2.5) 1/2/3 ns [mm] | speed 2–3 ns [mm/ns] | speed / (F_γ/n) | Te(0), 3 ns |
|---|---|---|---|---|---|
| 80 eV | 4.3×10²⁰ | 0.26 / 1.18 / 1.87 | 0.69 | 0.25 | 73 eV |
| 90 eV | 4.3×10²⁰ | 0.40 / 1.71 / 2.71 | 1.00 | 0.25 | 99 eV |
| 100 eV, 10 atm | 4.3×10²⁰ | 0.56 / 2.34 / 3.71 | 1.37 | 0.25 | 116 eV |
| 120 eV | 4.3×10²⁰ | 0.96 / 3.87 / 6.16 | 2.29 | 0.24 | 143 eV |
| 140 eV | 4.3×10²⁰ | 1.47 / 5.74 / >7 | — | — | 167 eV |
| 2.5 atm | 1.1×10²⁰ | 2.27 / >7 / >7 | — | — | 90 eV |
| 5 atm | 2.2×10²⁰ | 1.15 / 5.02 / >7 | — | — | 110 eV |
| 20 atm | 8.6×10²⁰ | 0.27 / 1.06 / 1.59 | 0.54 | 0.20 | 109 eV |
| 40 atm | 1.7×10²¹ | 0.13 / 0.46 / 0.63 | 0.17 | 0.13 | 94 eV |

F_γ = 2.36×10²³ T_R³ cm⁻² s⁻¹ (Gray's/Drake's photon flux estimate).

- **Front-speed trends:** after the ramp the front speed is a constant fraction (0.25) of F_γ/n from
  80 to 120 eV, i.e. v ∝ T_R³/n, and falls below it at high pressure (0.20 at 20 atm, 0.13 at 40 atm)
  as recombination (three-body) losses grow — the trend Gray describe qualitatively ("at very high
  pressures three-body recombinations dominate"). At 2.5 and 5 atm the front leaves the 7 mm cell by
  2 and 3 ns, as in Gray ("the front quickly moves through the gas cell"). Gray do not give front
  positions for these runs.
- **Rate ratios:** bin-level agreement is poor (exact bin 7–15%, within one bin 25–53%). The
  differences are systematic and the same as for the nominal run (§5): our α and γ are 1–2 bins higher
  for N V→N IV and N VI→N V (electron-impact ionization dominates at the state peaks, γ ≈ 10¹), and
  N III→N II is collision-dominated (γ > 10^1.2) where Gray find γ ≈ 10⁻²–10^-0.4. Gray's Γ is a
  post-processed Planckian estimate (Eq. 16), which overestimates photoionization of low charge states
  where the spectrum is hardened, so these bins are not strictly comparable.
- **Low pressure:** Gray's 2.5 and 5 atm panels are "unpopulated" (blue) at 2–3 ns for all three
  transitions, i.e. the gas is ionized beyond N VI. Ours remains mostly N VI (mean fractions at 3 ns:
  N VI 0.76 / N VII 0.19 / N VIII 0.04 at 2.5 atm), so HELIOS ionizes past the He-like shell far more
  readily at low density — consistent with the higher plateau Te in HELIOS (§5–6).

## 8. Plateau energy budget, transported free-bound emission, two temperatures

**Energy budget** (`python -m SN.benchmarks.energy_budget RUN.npz`; electron thermal power by process,
N VI plateau x = 1–3 mm, ground-state `split` run at 4.3×10²⁰ cm⁻³, 3 ns, keV cm⁻³ ns⁻¹):
photoelectron heating 5.2×10¹⁹, electron-impact ionization −3.5×10²⁰ and three-body recombination
+3.2×10²⁰ (nearly cancelling), and escaping free-bound emission of captures into excited levels
5.5×10¹⁹ — larger than all photoionization heating. `excited_escape = 1` therefore dominated the plateau
cooling, although at n_e ≈ 2×10²¹ cm⁻³ these 10–200 eV photons are mostly reabsorbed nearby.

**Transported free-bound emission** (`transport_free_bound=True`, driver `--transport-free-bound`): the
excited-capture photons are emitted into the diffuse S_N field with a Milne–Kramers spectrum
α(E) ∝ e^{−(E−I)/T}/E above the binding energy I of the capturing level (Eth/n² with n = 2, or the
actual I₂ for He-/H-like with `excited=True`); the gas loses exactly the emitted energy. This removes
the last tunable escape fraction. Verified: photon count = excited captures and emitted energy =
energy removed (round-off), mean photon energy = T/(e^x E₁(x)) to 0.2%, coupled photon and energy
balance ≲10⁻⁸.

**Two temperatures** (`two_temperature=True`, driver `--two-temperature`): ions at Ti (heat capacity
1.5 N) exchange energy with electrons at the NRL Coulomb rate; the ion equation is eliminated exactly
in the per-cell backward-Euler solve (energy conserved exactly; electron heat capacity floor 10⁻⁶ N for
neutral cells). Motivation: ions equilibrate in 4–15 ps behind the front but 0.1–5 ns in the
weakly ionized foot (⟨Z⟩ < 0.5). Verified: relaxation to the mixed temperature, Jacobian vs. finite
differences, coupled energy conservation.

**Results** (S8, 280 cells; balances ≲2×10⁻⁷; values at 3 ns unless noted):

| Run | front 1/2/3 ns [mm] | Te at 0/1/2/3 mm [eV] | T_R at 0/1/2/3 mm [eV] |
|---|---|---|---|
| ground, free-bound escapes (§5) | 0.56 / 2.34 / 3.71 | 116 / 45 / 38 / 29 | 84 / 78 / 73 / 67 |
| ground, free-bound transported | 0.57 / 2.50 / 4.16 | 123 / 51 / 44 / 36 | 87 / 82 / 79 / 75 |
| ground, transported, two temperatures | 0.57 / 2.50 / 4.16 | 123 / 51 / 44 / 36 | 87 / 82 / 79 / 75 |
| n = 2 levels, free-bound escapes (§6) | 0.55 / 2.19 / 3.41 | 86 / 47 / 38 / 24 | 85 / 75 / 70 / 61 |
| n = 2 levels, free-bound transported | 0.56 / 2.34 / 3.80 | 89 / 52 / 44 / 33 | 88 / 79 / 75 / 70 |
| n = 2 levels, transported, two temperatures | 0.56 / 2.34 / 3.81 | 89 / 52 / 44 / 33 | 88 / 79 / 75 / 70 |
| 2.5×10²⁰, ground, free-bound escapes | 0.98 / 4.26 / 6.92 | 113 / 49 / 43 / 40 | 84 / 80 / 78 / 76 |
| 2.5×10²⁰, ground, transported (± 2T) | 0.99 / 4.44 / >7 | 119 / 53 / 47 / 44 | 86 / 82 / 80 / 79 |
| Gray Fig. 2 | ≈1.2 / 3.6 / 5.6 | 90 / ≈75 / ≈58 / 50 | 85 / 78 / 72 / 68 |

- **Free-bound transport** raises the plateau Te by 5–7 eV and T_R by 4–7 eV and speeds the front by
  ≈12% (3.71 → 4.16 mm; with n = 2 levels 3.41 → 3.80 mm). With it, the plateau budget at 3 ns is
  photoelectron heating 4.0×10¹⁹ (including reabsorbed free-bound photons) against 5.5×10¹⁹ of local
  free-bound emission. Best physical model (n = 2 levels + transported free-bound): Te(0) = 89 eV
  (Gray 90), plateau T_R within 1–3 eV of Gray, front 3.8 mm (Gray 5.6), plateau Te 44–52 eV
  (Gray 58–75).
- **Two temperatures** change Te by ≤ 3 eV anywhere and the front not at all. Te − Ti reaches ≈2 eV
  only where ⟨Z⟩ ≈ 0.01, where the energy content is negligible. The single-temperature model is
  adequate for this problem.
- **2.5 atm** still stays mostly He-like (N VI 0.76 / N VII 0.19 / N VIII 0.04 at 3 ns, with or without
  either change), unlike Gray's.
- **Remaining:** the plateau Te deficit (≈15–25 eV) and the front speed. With free-bound transport the
  front at 2.5×10²⁰ overshoots Gray at 2 ns (4.4 vs 3.6 mm) while 4.3×10²⁰ lags (2.5 mm), so a density
  near 3.5×10²⁰ would match. In our plateau electron-impact ionization and three-body recombination
  each exchange ≈7× more energy than photoheating supplies, so the plateau Te is sensitive to the
  electron-impact rate data and to physics we omit (e.g. continuum lowering, which shifts both rates);
  HELIOS's choices for these are not stated in the paper.

## 9. What the literature says about HELIOS-CR

Sources: MacFarlane, Golovkin & Woodruff, JQSRT 99, 381 (2006) (the HELIOS-CR model paper);
Prism's HELIOS radiation-transport benchmark memo
(prism-cs.com/Software/Helios/HELIOS_radiation_transport_benchmarks.pdf); LeFevre et al., Phys. Plasmas
28, 093304 (2021) (same group, HELIOS-CR on nitrogen PI fronts); Gray et al., ApJ (2018) and Drake et al.,
ApJ 833, 249 (2016) (the design studies Gray 2019 builds on).

| Item | HELIOS-CR (source) | Our model / implication |
|---|---|---|
| Density | Gray 2018 and Drake 2016 state 10 atm = 5.0×10²⁰ N atoms/cm³. HELIOS cannot dissociate N₂, so LeFevre 2021 simulates atomic N and doubles the input pressure | Gray 2019 most likely used 5.0×10²⁰ (not 2.5×10²⁰); this makes our front lag (3.1 mm at 3 ns, §5) worse, not better |
| Boundary source | Isotropic Planckian drive at T_R(t); T_R = (cE/4σ_SB)^{1/4} (benchmark memo) | Same as ours (σT⁴ inflow, same T_R definition) |
| Radiation transport (CR mode) | Adaptive frequency grid resolving bound–bound profiles and bound–free edges; short characteristics (MacFarlane 2006; Gray Sec. II) | Lines are resolved, not group-smeared — consistent with our resolved-line runs (§6), rules out the 170 eV smear |
| Atomic model | ATBASE, configuration-interaction HF; LeFevre's nominal N model: 1168 levels, n ≤ 10, term/fine-structure split, no autoionizing states | Many excited levels in every ion (we have n = 2 for He-/H-like only) → stepwise collisional ionization and excited-state photoabsorption in all ions |
| Inner-shell photoionization | LeFevre 2021: that model "does not account for core electron photoionization of nitrogen ions with four or more electrons" | We include K-shell absorption for N I–N V; if Gray's "CR" model also omits it for N I–N IV, hard photons penetrate further in HELIOS (testable) |
| Collisional rates | Distorted-wave excitation and ionization, complete collisional coupling of all levels | We use Voronov (ground) + van Regemorter/Lotz (n = 2) |
| Continuum lowering | Occupation probability (Hummer–Mihalas) + More ionization-potential depression; "enhancement of ionization rates" | Not in our model |
| Dielectronic recombination | Effective DR rates for low ions (Gray: suppressed at these densities) | Not in our model |
| Energy equation | Separate Te, Ti equations (Eqs. 3–4) with C_v and internal energy from the EOS (SESAME, PROPACEOS, or ideal gas); radiation absorption/emission from the CR populations | We charge ionization energy per event from the populations. If HELIOS takes ionization energy from an (LTE) EOS table, its energy bookkeeping of non-LTE ionization differs from ours — to confirm with Prism/the authors |
| Two-temperature | Optional; thermal conduction Spitzer, flux limited | We find Te ≈ Ti (§8) and conduction negligible (§5) |
| Diagnostics | HELIOS outputs only boundary fluxes; Γ for α, β, γ is post-processed (Gray Eq. 16; LeFevre Eq. 3) | Confirms α, β, γ are not directly comparable (§7) |

Testable next steps from this list: (1) drop K-shell photoabsorption for N I–N IV; (2) More-model
ionization-potential depression; (3) excited levels for all ions (stepwise ionization); (4) an EOS-based
energy equation as a sensitivity test.

## 10. Test: no K-shell photoionization for N I–N IV

`multigroup.WithoutInnerShell` (driver `--no-inner-shell`) removes the Verner 1s term above the K edge for
N I–N IV; the remaining L-shell cross section is continuous across the old edge (within 1.5%), and the
K shell is ≈20× the L shell just above it. Free-bound emission transported in all runs; values at 3 ns.

| Run | front 1/2/3 ns [mm] | Te at 0/1/2/3 mm [eV] | T_R at 0/1/2/3 mm [eV] |
|---|---|---|---|
| 4.3×10²⁰, ground, with K | 0.57 / 2.50 / 4.16 | 123 / 51 / 44 / 36 | 87 / 82 / 79 / 75 |
| 4.3×10²⁰, ground, no K | 0.55 / 2.52 / 4.19 | 123 / 51 / 44 / 35 | 87 / 81 / 79 / 74 |
| 5.0×10²⁰, ground, with K | 0.49 / 2.12 / 3.53 | 122 / 50 / 42 / 29 | 87 / 81 / 78 / 71 |
| 5.0×10²⁰, ground, no K | 0.47 / 2.14 / 3.56 | 122 / 50 / 41 / 27 | 87 / 81 / 77 / 70 |
| 5.0×10²⁰, n = 2 levels, no K | 0.46 / 2.01 / 3.26 | 89 / 51 / 41 / 21 | 88 / 79 / 74 / 62 |
| Gray Fig. 2 | ≈1.2 / 3.6 / 5.6 | 90 / ≈75 / ≈58 / 50 | 85 / 78 / 72 / 68 |

The K shell changes the front by ≤1% and Te by ≤1 eV, although 20% of the drive photons (40% of its
energy) lie above 400 eV: without it those photons are absorbed slightly further ahead by the L shell, and
the energy-limited front speed is set by the total absorbed energy. Not the explanation.

At Gray's stated density (5.0×10²⁰) our best physical model (n = 2 levels, transported free-bound
emission) puts the front at 3.3 mm vs. 5.6 mm, i.e. HELIOS ionizes ≈1.7× more gas per unit absorbed energy
while also keeping the plateau hotter. Together with the §3 finding that Gray's profiles hold
1.4–2.8× the energy a σT⁴ drive supplies (1.6× at 3 ns for 5.0×10²⁰), this points to a difference in
energy accounting rather than opacity: test (4) above (EOS-based energy) is the most direct check.

## 11. Test: energy accounting (EOS vs. populations)

`PIFrontSolver(energy_model=...)` (driver `--energy-model`): `'populations'` (default; ionization and
excitation energy charged from the level populations), `'lte_eos'` (internal energy from the Saha LTE EOS
of `SN/eos.py` while kinetics and opacities stay non-LTE — the structure of an EOS-table code such as
HELIOS, Eqs. 3–4 of MacFarlane 2006), and `'no_ionization'` (thermal energy 1.5 (N + n_e) T only; a bound).
`SN/sesame.py` optionally reads SESAME 601 (mean ionization) from `SESAME_PATH` as a cross-check of the Saha
EOS (nitrogen 25004: |Δ⟨Z⟩| < 0.35 for T ≥ 30 eV at 5.0×10²⁰ cm⁻³); the SESAME nitrogen EOS tables (5000,
5001) contain no ionization terms. Licensed data are not in the repository; those tests skip without it.

Results (free-bound transported; balances ≲2×10⁻⁷):

| Run | front 1/2/3 ns [mm] | Te at 0/1/2/3 mm, 3 ns [eV] | T_R at 0/1/2/3 mm, 3 ns [eV] |
|---|---|---|---|
| 5.0×10²⁰, ground, populations | 0.49 / 2.12 / 3.53 | 122 / 50 / 42 / 29 | 87 / 81 / 78 / 71 |
| 5.0×10²⁰, ground, LTE EOS | 0.46 / 2.09 / 3.48 | 108 / 49 / 42 / 29 | 87 / 81 / 77 / 71 |
| 5.0×10²⁰, n = 2 levels, LTE EOS | 0.45 / 1.95 / 3.20 | 88 / 52 / 41 / 22 | 88 / 79 / 74 / 64 |
| 5.0×10²⁰, ground, no ionization energy | 0.87 / 3.60 / 5.90 | 128 / 53 / 47 / 41 | 89 / 84 / 81 / 77 |
| 4.3×10²⁰, ground, populations | 0.57 / 2.50 / 4.16 | 123 / 51 / 44 / 36 | 87 / 82 / 79 / 75 |
| 4.3×10²⁰, ground, LTE EOS | 0.53 / 2.45 / 4.09 | 106 / 50 / 44 / 36 | 87 / 81 / 78 / 74 |
| Gray Fig. 2 (5.0×10²⁰ per Gray 2018) | ≈1.2 / 3.6 / 5.6 | 90 / ≈75 / ≈58 / 50 | 85 / 78 / 72 / 68 |

- **LTE EOS ≈ populations** (front within 2%): in the N VI plateau the LTE ⟨Z⟩ at the local Te (30–50 eV)
  is already ≈5, so both charge nearly the same ionization energy. An LTE EOS table alone does not explain
  the difference; it only lowers Te at the boundary.
- **No ionization energy reproduces Gray's front at Gray's stated density**: 3.60 vs 3.6 mm at 2 ns and
  5.9 vs 5.6 mm at 3 ns (1.0 ns: 0.87 vs ≈1.2 during the ramp), and its plateau T_R (84/81/77 eV) is a few
  eV above Gray's.
- **Gray's own profiles are consistent with this.** Counting thermal plus ionization energy, the digitized
  Fig. 2 profiles at 5.0×10²⁰ hold 3.3 / 2.0 / 1.6× the energy a σT⁴ drive supplies by 1 / 2 / 3 ns, which
  violates energy conservation. Counting thermal energy only, 1.8 / 1.09 / 0.94× — consistent with
  conservation after the ramp. (At 4.3×10²⁰: 2.8 / 1.7 / 1.4× vs. 1.5 / 0.94 / 0.80×.)
- Interpretation: the Gray 2019 HELIOS run behaves as if the energy spent ionizing nitrogen was not
  charged to the plasma energy equation, e.g. an EOS whose internal energy lacks ionization terms (as the
  SESAME nitrogen tables 5000/5001 do) combined with in-line non-LTE kinetics. This is an inference from
  energy bookkeeping, not a documented fact, and should be confirmed with the authors / Prism. If correct,
  their front speed overstates the physical one (≈1.7× at 5.0×10²⁰), and our population-based energy
  accounting is the physically consistent choice.
