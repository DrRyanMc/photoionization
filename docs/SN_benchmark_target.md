# SN Benchmark Target: Henis & Salzmann (2022), Fig. 10

**Reference:** Z. Henis and D. Salzmann, "Time-dependent modeling of photoionization
wave propagation in nitrogen," *High Energy Density Physics* **45**, 100999 (2022).
doi:10.1016/j.hedp.2022.100999

**Target figure:** Fig. 10 — spatial electron temperature $T_e(x)$ and average ionization
$\langle Z\rangle(x)$ at $t = 0.2, 0.4, 0.6, 0.8, 1.0$ ns for nitrogen irradiated by a
constant 100 eV blackbody, computed with the paper's *in-line* model (Sec. 2).

Secondary checks from the same paper (not primary targets):
- Case 3 (constant 139 eV blackbody, 1 ns): reported photon flux $\approx 10^{30}$ cm⁻² s⁻¹,
  kinematic front speed $v = F/n_e \approx 3\times10^{8}$ cm/s, fitted wave speed
  $(2.1\pm0.1)\times10^{8}$ cm/s (linear fit of $\langle Z\rangle = 4.5$–$6.5$ positions).
- Figs. 7–8 (blackbody with $T_\text{eff}(t)$ from Fig. 5).

The rad-hydro / flux-limited-diffusion results (Figs. 9, 11) use tabulated non-LTE
opacities and a different physics model; they are **not** targets.

---

## 1. Problem specification

| Quantity | Value | Source / note |
|---|---|---|
| Geometry | 1D planar slab, source at $x=0$ | Sec. 2.1 |
| Material | Nitrogen, ground-state ions $N^{0+}\ldots N^{7+}$ | Sec. 2.1, Sec. 4 |
| Density | $n_0 = 4.3\times10^{20}$ cm⁻³, constant in time (no hydro) | Sec. 2.3 |
| Initial state | Neutral, cold | $T_e(0)$ not stated; existing scripts use $10^{-5}$ keV |
| Source spectrum | Planckian, $T_r = 100$ eV, constant in time | Sec. 2.3 / Fig. 10 |
| Source duration | 1 ns (results shown to 1 ns) | Sec. 3 states 1 ns for the BB cases |
| Source normalization | Incident energy current $F = \sigma_{SB}T_r^4 = acT_r^4/4$ | From $T_\text{eff} = (F/\sigma_{SB})^{1/4}$, Sec. 2.3; see §3 |
| Spectral range | 1–5000 eV, 340 bins | Sec. 2.2 |
| Time step (paper) | $\delta t \approx 10^{-13}$ s $= 10^{-4}$ ns | Sec. 2.2 |
| Mesh (paper) | First layer 5 µm, geometric growth 7% | Sec. 2.2; see §4 for inconsistency |
| Domain | ≈ 1 cm (Fig. 10 plots to 0.4 cm) | Sec. 2.2 |

## 2. Paper's model equations (in-line model)

**Ionization balance** (Eq. 1): photoionization $\alpha^{(r)}_m$, collisional ionization
$\alpha^{(e)}_m$, radiative recombination $\beta^{(r)}_m$, three-body recombination
$\beta^{(e)}_m$, coupling neighboring charge states only. Dielectronic recombination omitted.

**Transport** (Eq. 4): pure absorption, no local emission, planar, single forward direction:

$$\frac{1}{c}\frac{\partial J_{h\nu}}{\partial t} + \frac{\partial J_{h\nu}}{\partial x}
  = -\sum_i n_i\,\sigma_i(h\nu)\,J_{h\nu}.$$

The numerical method (Eq. 5) actually drops the time derivative and uses
$J(i+1) = J(i)\,e^{-\tau}$ per layer each step (quasi-static, $c\to\infty$). Light-crossing
time of 1 cm is 33 ps, so this is negligible at the 1 ns scale.

**Electron temperature** (Eq. 3), ideal gas, $T_e = T_i$:

$$\delta T = \frac{2}{3(n_i+n_e)k_B}\Big(\delta E_\text{abs} - \delta E_\text{int}
  - \delta E_{RR} - \delta E_{sp} - \tfrac{3}{2}k_B T\,\delta n_e\Big)$$

with $\delta E_\text{abs} = \delta t\int I_{h\nu}k_{h\nu}\,d(h\nu)$ (A2),
$\delta E_\text{int} = \sum_i \delta N_i B_i$ (A3), and
$\delta E_{RR} = \delta t\sum_i n_e N_i R_{i\to i-1}\big(\tfrac32 k_BT + B_{i-1}\big)$ (A4).
$\delta E_{sp}$ is the He-/H-like line emission loss (no reabsorption).

## 3. Source normalization (important)

The paper's convention is a Lambertian blackbody: incident energy current
$F = \sigma_{SB}T^4 = acT^4/4$. Check: Fig. 6 peak spectral flux ≈ $1.1\times10^{18}$
erg cm⁻² s⁻¹ eV⁻¹ at $T_\text{eff}\approx165$ eV; the Planck prediction with this
convention is $\approx 1.0\times10^{18}$. ✔

| $T_r$ | Energy current $F$ | Photon current $F/(2.701\,T_r)$ | $v \approx F_N/(n_0\langle Z\rangle)$ |
|---|---|---|---|
| 100 eV | $1.03\times10^{20}$ erg cm⁻² s⁻¹ | $2.4\times10^{29}$ cm⁻² s⁻¹ | ≈ 0.11 cm/ns ($\langle Z\rangle=5$) |
| 139 eV | $3.84\times10^{20}$ erg cm⁻² s⁻¹ | $6.4\times10^{29}$ cm⁻² s⁻¹ | ≈ 0.21 cm/ns ($\langle Z\rangle=7$) |

Existing codes in this repo use **different** normalizations relative to $\sigma_{SB}T^4$:

| Code | Incident current / $\sigma_{SB}T^4$ |
|---|---|
| `DiscreteOrdinates/PI_Nonlinear_PDE_SourceIteration.py` | 0.5 |
| Henis & Salzmann (target) | 1 |
| `MonteCarlo/Sources.py` (plane source, $2\pi\cdot ac/4\pi$) | 2 |
| `Verification/SalzmannMethod.py` ($4\pi\times$ per-sr photon intensity) | 4 |

The SN code will take the incident current as an explicit input, defaulting to
$\sigma_{SB}T^4$ for this benchmark.

## 4. Known ambiguities / inconsistencies in the reference

1. **Mesh length.** 40 layers starting at 5 µm with 7% growth sum to ≈ 0.10 cm, not
   "~1 cm" (≈ 73 layers are needed for 1 cm). `Verification/SalzmannMethod.py` grows the
   cell *edges* (not widths) by 7% from 5 µm, so its domain is only ≈ 0.007 cm with a 5 µm
   first cell followed by a 0.35 µm cell. We will use a ≥ 1 cm domain and do our own mesh
   convergence.
2. **Fig. 5 flux axis** peaks near $9\times10^{19}$ erg cm⁻² s⁻¹ while $T_\text{eff}\approx175$
   eV implies $\approx 9.6\times10^{20}$ and the stated total (7.59×10¹¹ erg/cm² by 2 ns)
   implies an average of $\sim 4\times10^{20}$. Likely a ×10 axis label issue. Affects only
   the secondary Fig. 7–8 case.
3. **Line emission $\delta E_{sp}$** is not specified well enough to reproduce. We omit it
   initially; expected effect is a somewhat hotter plasma than the paper.
4. **Initial temperature** not given.
5. **Atomic data.** The paper uses Salzmann's ground-state rates [refs 13, 17]. This repo uses
   Verner photoionization fits (subshells summed; K-shell ionization treated as single
   ionization, no Auger), Verner–Ferland RR fits, and Voronov EII fits. Differences of tens
   of percent in rates are expected.
6. **Eq. (A1)** writes $k_{h\nu} = \sum_i i\,N_i\sigma_i$ with an ambiguous factor $i$ ("number
   of electrons in shells"). We use per-ion total cross sections, $k = \sum_i N_i\sigma_i$.
7. **Angular treatment.** Eq. (4) is a normally incident beam ($\mu = 1$). A Lambertian
   blackbody source in an $S_N$ calculation will penetrate less (mean path per unit depth is
   longer). The SN code will support both:
   - *beam mode*: single direction $\mu=1$ carrying current $F$ (matches the paper);
   - *isotropic mode*: Lambertian inflow on a Gauss–Legendre $S_N$ set.

## 5. Digitized target data

`docs/data/henis2022_fig10_Te.csv` and `docs/data/henis2022_fig10_Z.csv` (columns
`t_ns, x_cm, value`), digitized by eye from the PDF page render. Uncertainty roughly
±0.01 cm in x, ±10 eV in Te, ±0.3 in ⟨Z⟩. The 0.2–0.6 ns curves are nearly vertical within
0.02 cm of the source and are only coarsely resolved.

Main features at 1 ns: $T_e(0)\approx 120$ eV, $\langle Z\rangle(0)\approx 5$, ionization
falls roughly linearly to zero by $x\approx 0.15$ cm.

**Photon-count check of the digitized curves.** Free electrons per area
$n_0\int\langle Z\rangle dx$ divided by photons delivered by a constant $\sigma_{SB}T^4$
source ($2.38\times10^{20}$ cm⁻² ns⁻¹):

| t (ns) | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|
| electrons / photons | 0.01 | 0.06 | 0.15 | 0.67 | 0.71 |

With photoionization as the only ionization source each absorbed photon frees at least one
electron, and recombination at these temperatures cannot remove 85–99 % of them, so the
early-time curves are inconsistent with a constant 100 eV, $\sigma_{SB}T^4$ drive. Likely
explanations: a source that ramps up over the first ~0.7 ns (e.g. the Fig. 5 effective
temperature history), or a different normalization. The 0.8–1.0 ns curves are consistent
with a constant drive.

## 6. Acceptance criteria

This is a *validation-style* comparison with a different code and different atomic data,
so agreement is judged semi-quantitatively:

- **Tight (code-to-code):** with beam mode, identical atomic data, and the same physics
  switches, the SN code must converge to `Verification/SalzmannMethod.py` (after fixing its
  normalization, mesh, and `max_it = 1000` cap, which stops it at 0.1 ns) to within
  discretization error.
- **Loose (vs paper):** front position (e.g. $\langle Z\rangle = 2.5$ crossing) at 0.6–1.0 ns
  within ~25%, and $T_e(0)$, $\langle Z\rangle(0)$ at 1 ns within ~20%, with discrepancies
  attributable to items in §4.

Correctness of the SN solver itself is established separately by the verification suite
(analytic, manufactured-solution, and conservation tests), not by this benchmark.

## 7. Results (Dec 2026, branch `sn-deterministic`)

**Code-to-code (tight criterion): passed.** `SN/benchmarks/salzmann_reference.py` is an
independent implementation of the paper's Sec. 2.2 algorithm (quasi-static beam attenuation,
explicit material update) with the same atomic data. Physics: photoionization + RR + Te.
On the full Fig. 10 problem (340 groups, 400 cells, dt = 1e-4 ns, beam, c → ∞) the SN solver
agrees to relative L1 differences of 0.07–0.37 % in ⟨Z⟩ and 0.08–0.22 % in Te over 0.2–1 ns
(`SN/benchmarks/compare_salzmann.py`), and the difference converges at rate ≈1.5 under
refinement (`SN/tests/test_salzmann_reference.py`).

**Vs. the paper (loose criterion): not met with the full model.** At 1 ns:

| Model (beam, 340 groups) | Te(0) [eV] | ⟨Z⟩(0) | x(⟨Z⟩=2.5) [cm] |
|---|---|---|---|
| Photoionization only | – | 6.20 | 0.099 |
| + RR + Te (no EII/TBR) | 86 (≈115 peak) | 5.64 | 0.094 |
| + EII + TBR, rates × 0.001 | 79 | 5.61 | 0.141 |
| + EII + TBR, rates × 0.01 | 60 | 5.54 | 0.181 |
| + EII + TBR, rates × 0.1–3 | 43–46 | 5.46–5.48 | 0.204–0.209 |
| Paper Fig. 10 (digitized) | ≈120 | ≈5.0 | ≈0.08 |

- With Voronov EII the front is energy-limited (≈0.23 cm/ns estimated from delivered energy /
  (ionization + thermal cost per atom)) and insensitive to the collision rate within ×0.1–3.
- The paper's 0.8–1.0 ns curves are closest to the model *without* collisional ionization,
  except that the paper's ⟨Z⟩ falls roughly linearly instead of showing a plateau and sharp
  drop. Coarse layers in the paper's mesh (§4 item 1) would smear the front this way.
- The 0.2–0.6 ns paper curves are inconsistent with a constant drive (§5).

Conclusion: the numerics are verified; remaining differences from Fig. 10 come from the
physics/data inputs (collisional rates, source history, line emission, mesh) that the paper
does not specify well enough to reproduce.

**Numerical uncertainty of the benchmark runs** (`SN/benchmarks/convergence_study.py`, escape
model, constant source, outputs 0.2–1 ns; relative L1 differences of ⟨Z⟩ and Te profiles
against the finest run, and the shift of the ⟨Z⟩ = 2.5 point):

| Discretization (production value vs. finest) | ⟨Z⟩ | Te | Front shift |
|---|---|---|---|
| Mesh: 400 vs. 800 cells (observed order ≈ 1.8–2.2) | 0.02–0.08% | 0.02–0.08% | ≈1 µm |
| Time step: 1e-4 vs. 5e-5 ns (order ≈ 1.2–1.6) | ≈1e-5 | ≈3e-5 | < 0.1 µm |
| Energy groups: 340 vs. 680 (1–5000 eV, linear) | 0.5–0.6% | 0.5–0.6% | ≤ 6 µm |
| Angles, isotropic inflow: S8 vs. S16 | 0.2–0.3% | 0.4% | ≈4 µm |

Energy groups dominate (≈0.5%); all are far below the digitization uncertainty and the
model differences discussed above. Beam vs. isotropic S16 differ by 10–15% (beam front 0.17 mm
deeper at 1 ns), which is a modelling choice, not a discretization error.

**Ramped-source test.** Using the Fig. 5 forward-radiator $T_\text{eff}(t)$ history
(`docs/data/henis2022_fig5_Teff.csv`, digitized) rescaled to a 100 eV peak
(`--source-history ... --source-peak-ev 100`):

| t (ns) | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|
| ⟨Z⟩(0), full physics | 2.66 | 4.50 | 5.02 | 5.21 | 5.33 |
| ⟨Z⟩(0), no EII/TBR | 1.85 | 4.31 | 5.05 | 5.25 | 5.38 |
| ⟨Z⟩(0), paper | ≈0.3 | ≈2.5 | ≈4.0 | ≈4.8 | ≈5.0 |
| x(⟨Z⟩=2.5) [cm], full physics | 0.004 | 0.019 | 0.054 | 0.091 | 0.126 |
| x(⟨Z⟩=2.5) [cm], paper | – | ≈0.00 | ≈0.01 | ≈0.06 | ≈0.08 |

A rising source reproduces the paper's slow early ionization much better than a constant
one (full physics, front 0.126 cm vs ≈0.08 cm at 1 ns), supporting the explanation in §5.
It does not fix the temperature: $T_e(0)$ is 37 eV (full physics) and 51 eV (no EII/TBR,
which peaks at ≈110 eV at the front rather than at the source) vs ≈120 eV in the paper.

**Recombination-energy retention (`recombination='split'`).** Ground-state captures (Milne
relation) are transported; for excited captures (n = 2) the free-bound photon escapes with
fraction `excited_escape` and the cascade lines with `line_escape`. Estimates for the dominant
H-like → He-like channel near the source: He-α line-centre optical depth ≈ 300 within 12 µm
and ≈10⁴ over 1 mm, and collisional de-excitation of 1s2p ¹P comparable to radiative decay at
$n_e \approx 2\times10^{21}$ cm⁻³, so the lines are effectively trapped (`line_escape` ≈ 0).
Constant 100 eV source, full physics, 1 ns:

| Model | Te(0) at 0.2 / 0.6 / 1.0 ns [eV] | ⟨Z⟩(0) | x(⟨Z⟩=2.5) [cm] |
|---|---|---|---|
| escape (paper's assumption) | 32 / 39 / 42 | 5.46 | 0.206 |
| split, free-bound 1, lines 1 | 32 / 40 / 43 | 5.50 | 0.211 |
| split, free-bound 0.5, lines 0.5 | 35 / 55 / 71 | 5.62 | 0.221 |
| split, free-bound 1, lines 0 (physical estimate) | 36 / 59 / 77 | 5.64 | 0.224 |
| split, free-bound 0, lines 0 | 38 / 71 / 96 | 5.72 | 0.234 |
| Paper Fig. 10 | ≈2 / ≈70 / ≈120 | ≈5.0 | ≈0.08 |

Retaining recombination energy reproduces the level and rising time trend of the source
temperature but heats only a thin (≲0.05 cm) layer and moves the front further, not closer.
The paper's broad temperature ramp and short front still point to collisional ionization
being much less effective in its model; our Voronov rates agree with the Lotz formula within
a factor 0.4–3, and scaling them by 0.1–3 changes little, so rate uncertainty alone does
not explain it.
