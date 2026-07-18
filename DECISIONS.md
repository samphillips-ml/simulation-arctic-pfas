# Simulation Design Decisions
# Arctic PFOA Transport Simulation -- Methods Reference
# Updated: June 2026

---

## 1. Southern Boundary Concentrations (60N)

**Decision:** Atlantic sector 0.032 ng/L, Pacific sector 0.025 ng/L, zero below 200m.

**Previous values:** Atlantic 0.093 ng/L, Pacific 0.083 ng/L (Benskin 2012, Li 2018).
Those were point measurements not representative of the full 60N boundary, and produced
boundary inflow of ~45,000 kg/yr PFOA -- 3x the riverine total and inconsistent with
the Joerss 2020 Fram Strait export budget.

**Justification:** Yeung et al. 2017 (doi:10.1021/acs.est.7b00788) report mean PFOA
concentration in the Arctic polar mixed layer of 32 +/- 15 pg/L (0.032 ng/L).
This represents the interior Arctic concentration set by Atlantic inflow, and is used
here as the Atlantic boundary value. Pacific sector set slightly lower (0.025 ng/L)
consistent with Bering Strait observations being somewhat lower than Atlantic corridor.
Boundary applied as static climatology (no temporal variation); temporal variability
delegated to GNN bias correction.

**Limitation:** Boundary concentration varies spatially and temporally along 60N.
Applying a uniform sector-mean underrepresents the Norwegian Atlantic Current inflow
pathway and overrepresents low-concentration regions. A time-varying spatially resolved
boundary from a global PFAS model (e.g. Zhang et al. 2017) would be preferable but
is not available operationally for PFOA.

---

## 2. Riverine Injection Box Size

**Decision:** BOX_HALF = 16 (33x33 cell injection box, ~4 deg x 4 deg).

**Previous value:** BOX_HALF = 2 (5x5 box, ~0.6 deg x 0.6 deg).

**Justification:** At 0.125 deg resolution the Ob and Yenisei deltas are effectively
single cells. The 5x5 box produced peak mouth concentrations of ~11 ng/L/month at
the Ob (June peak), ~200x observed values, causing numerical blowup by year 2.
A 33x33 box (~400km x 400km) represents the coastal mixing zone across the broad
Kara Sea shelf and brings peak injection to ~0.37 ng/L/month, consistent with
near-mouth observations. This is standard practice in coarse-resolution ocean tracer
models where river plume mixing is sub-grid scale.

**Limitation:** The 33x33 box spreads riverine signal further than the actual mixing
zone, potentially diluting near-mouth signal. No direct PFOA measurements exist at
Ob, Yenisei, Lena, or Mackenzie river mouths to constrain this parameter.

---

## 3. Riverine Flux Magnitude

**Decision:** 14,800 kg/yr total pan-Arctic PFOA, partitioned by ArcticGRO discharge
fraction, with ArcticGRO monthly seasonal scaling.

**Source:** Stemmler & Lammel 2010 (doi:10.5194/acp-10-9965-2010).

**Justification:** No direct mainstem measurements exist for PFOA flux from Mackenzie,
Ob, Yenisei, or Lena. Stemmler & Lammel 2010 provides the only pan-Arctic modeled
estimate. Yeung et al. 2017 suggests the lower bound of riverine estimates fits Arctic
observations better; 14,800 kg/yr is treated as an upper bound. Sensitivity to this
parameter is high and should be reported.

**Limitation:** Modeled estimate with large uncertainty. No validation data available
at river mouths. Seasonal scaling via ArcticGRO discharge fractions assumes PFOA
concentration is uniform year-round (only discharge varies seasonally).

---

## 4. Sink Terms -- None Applied (Conservative Tracer)

**Decision:** No sink terms applied. PFOA treated as a fully conservative tracer
(HALF_LIFE_YR = 94.0, effectively no decay).

**Previous approach (superseded):** First-order decay with a 5-year half-life applied
as a "numerical stabilization term."

**Justification:** PFOA does not measurably degrade in seawater (hydrolysis half-life
>92 years; Scheringer et al. 2012), consistent with treating it as conservative. Real
removal mechanisms (sediment burial, sea ice partitioning, advective export) lack
Arctic-specific rate constants and are not parameterized. Rather than impose an
arbitrary numerical decay term to mask this, all sink processes are omitted entirely
and delegated to GNN bias correction -- following the Ice-BCNet approach (Yuan et al.
2024, doi:10.1016/j.ocemod.2024.102326) of delegating unresolved processes to the
learned correction, applied here as a clean omission rather than a placeholder decay
rate.

**Limitation:** Simulation will tend to overestimate concentrations relative to
observations in regions/depths where real removal processes are significant, since
nothing in the model removes mass except advective export at boundaries. This is
expected and intentional; the bias correction is responsible for learning the
spatial/temporal pattern of this overestimation. Fram Strait net export of 6.4 +/- 1.0
t/yr PFOA (Joerss et al. 2020) remains the Phase 3 validation target for simulated
advective export (see Section 8), computed diagnostically rather than prescribed --
though see Section 8 for an important caveat on what this comparison can and cannot
establish given this decision.

The largest single omitted sink -- shelf sediment sorption/burial -- would be spatially
concentrated on the same Arctic shelves (Kara, Laptev, East Siberian, Beaufort) where
riverine injection occurs and where in-situ observational coverage is weakest (the
Russian-sector data gap). The spatial pattern of this omission is therefore plausibly
correlated with the spatial pattern of the training data gap, which may limit the
bias correction's ability to learn this term even where it matters most.

**Note on offsetting biases:** Sections 4 and 7 pull in opposite directions on the
basin-mean bias. No sink terms pushes toward overestimation; no atmospheric deposition
pushes toward underestimation (especially surface layer). These partially offset in
their net effect on the mean while operating through different mechanisms at different
depths -- worth stating explicitly in methods/limitations.

---

## 5. Polar Cap Mask

**Decision:** Grid cells above 89N treated as land (land_mask = True).

**Previous value:** 88N. Raised to 89N after confirming the Transpolar Drift signal
was largely absent from the tracer field at 88N -- the mask was removing too much of
the polar cap and blocking a major Arctic transport pathway.

**Justification:** Regular lat/lon grids have a coordinate singularity at 90N where
zonal cell width dx -> 0. Despite velocity capping (CFL <= 1), tracer accumulates
in the polar convergence zone. Masking above 89N removes the singularity while
preserving the TPD pathway.

**Limitation:** Removes <0.5% of domain area. No training observations exist above
89N. Tipton 2025 expedition includes North Pole depth profiles; if any are above 89N
they cannot be used for validation.

---

## 6. Vertical Structure -- Two-Layer Scheme

**Decision:** Layer 1: 0-200m (depth-weighted mean velocity). Layer 2: 200-4000m
(depth-weighted mean velocity). Vertical exchange via diapycnal diffusion kappa_v
= 1e-5 m2/s.

**Justification:** Yeung et al. 2017 report PFOA detectable only above 150m depth
in the Arctic polar mixed layer. A two-layer split at 200m captures the primary
transport layer while allowing vertical exchange with the deep reservoir. Full 3D
output avoided (~270GB storage) in favor of monthly layer-mean 2D fields sufficient
for GNN training against sparse observations.

**GNN scope:** GNN bias correction applied to both layers jointly (layer as a node
feature). Layer 2 flagged as low-confidence throughout -- very few observations,
~50x smaller magnitude than Layer 1 consistent with documented diapycnal diffusion
timescale (kappa_v = 1e-5 m2/s, O(years-centuries) exchange). Layer 2 uncertainty
must be visible in ensemble outputs, not just stated in text.

---

## 7. Atmospheric Deposition -- Not Represented

**Decision:** No atmospheric deposition term included.

**Previous approach (superseded):** MacInnis et al. 2017 Devon Ice Cap values,
characterized as "minor relative to riverine (~14.8 t/yr)."

**Justification:** A single ice core record (Devon) extrapolated pan-Arctic and held
constant for ~18 years is not a defensible flux estimate. Yeung et al. 2017
(doi:10.1021/acs.est.7b00788) modeled atmospheric inputs as accounting for 34-59%
(~11-19 pg/L) of measured PFOA concentration in the polar mixed layer (mean 32 +/-
15 pg/L). This is a substantial fraction of surface-layer PFOA, not a second-order
term. Atmospheric deposition is therefore omitted entirely, consistent with the
Section 4 sink-term philosophy: processes lacking a defensible flux estimate are
delegated to bias correction rather than included as placeholders.

**Limitation:** Known, literature-supported, currently unquantifiable input. Expected
to contribute to the observed ~2-2.5x basin-mean underestimate. If GNN residuals show
depth- or season-structured patterns consistent with atmospheric input (e.g.
concentrated in the surface layer, correlated with sea-ice/precipitation seasonality),
this would be indirect evidence the omission matters -- a citable finding in its own
right.

---

## 8. Fram Strait Export -- Validation Target Only

**Decision:** Joerss et al. 2020 net PFOA export through Fram Strait (6.4 +/- 1.0
t/yr) used as Phase 3 validation target, not prescribed as a sink.

**Justification:** Joerss 2020 is a single-year point measurement (2018), not a
climatological constraint. Prescribing it as a boundary condition would be circular.
Simulated PFOA flux through Fram Strait cells (78-80N, 10W-10E) will be computed
diagnostically and compared to 6.4 t/yr.

**Caveat:** With no sink terms, the basin-wide inventory is expected to be
systematically high. Agreement with the Joerss target should be interpreted as a
check on transport pathway/timing fidelity conditional on the no-sink inventory bias
-- not as independent validation of absolute accuracy. Additionally, Joerss 2020
measures total (dissolved + ice-associated) export; the simulation is dissolved-phase
only.

---

## 9a. River Mouth Coordinates and TOPAZ4 Mask Verification

All ten river injection coordinates were checked against the TOPAZ4 land mask
(0.125 deg resolution). Where the natural delta coordinate fell on land, the nearest
wet cell was used. All shifts are within the BOX_HALF=16 (~2 deg) injection box
half-width.

| River          | Coordinate used      | Notes                                          | Shift  |
|----------------|----------------------|------------------------------------------------|--------|
| Lena           | 74.000N, 126.500E    | Laptev Sea outlet (original config)            | --     |
| Yenisei        | 73.750N,  82.000E    | Kara Sea outlet (original config)              | --     |
| Ob             | 72.500N,  73.625E    | Kara Sea outlet (original config)              | --     |
| Mackenzie      | 70.000N, 134.000W    | Beaufort Sea outlet (original config)          | --     |
| Pechora        | 69.125N,  54.000E    | Pechora Sea, Barents                           | 0.13°  |
| Yana           | 71.750N, 136.500E    | Yana Bay, Laptev Sea                           | 0.25°  |
| Olenek         | 73.500N, 122.500E    | Olenek Bay, Laptev (west of Lena delta)        | 0.71°  |
| Kolyma         | 70.000N, 162.125E    | Kolyma Gulf, East Siberian Sea                 | 0.80°  |
| Indigirka      | 71.750N, 151.750E    | East Siberian Sea, off delta                   | 1.21°  |
| NorthernDvina  | 70.500N,  38.250E    | Southernmost Barents cell; White Sea masked    | n/a    |

---

## 10. Advection Scheme -- First-Order Upwind

**Decision:** First-order upwind finite-difference advection with velocity capping
for CFL <= 1.

**Justification:** First-order upwind is numerically diffusive but unconditionally
monotonic -- it cannot produce negative concentrations or spurious overshoots near
sharp gradients. This matters specifically because PFOA concentration is physically
non-negative and is expected to be log-transformed for GNN training. Higher-order TVD
schemes (MUSCL, Superbee, van Leer) were considered but not adopted: the injection box
size (BOX_HALF=16) was tuned against upwind's diffusive behavior, and switching schemes
would require rerunning the full 264-month simulation and re-verifying stability.

**Limitation:** Numerical diffusion smears sharp tracer features over a wider area
than physically realistic, lowering peak concentrations and broadening gradients.
Treated as part of the systematic error the bias correction is designed to absorb.
TVD schemes flagged as future work.

---

## 10b. Bering Strait Boundary Condition

**Decision:** Land-mask the Bering Sea south of 65.5N. Pacific inflow driven by a
velocity-weighted source term at the strait throat cells at 0.05 ng/L.

**Previous approach:** A flat concentration (0.025 ng/L) applied to all inflow cells
along the 60N Pacific edge -- diffuse, geographically arbitrary, no link to actual
strait transport.

**Justification:** Strait volume transport is well constrained by the Woodgate mooring
record (0.7-1.1 Sv, consistently northward). Concentration (0.05 ng/L) anchored by
Cai et al. 2012 (North Pacific PFOA ~56 pg/L) and Yamazaki et al. 2021 (western
Arctic PFOA 48-87 pg/L). Sensitivity bounds: 0.02 / 0.09 ng/L.

**Limitation:** No PFOA measurement from within the strait throat itself. Both anchors
are regional proxies. Both datasets are 2010-2021 era; present-day inflow may be
somewhat lower given the EPA PFOA Stewardship Program phase-down (2006-2015).

---

## 11. Phase D Feature Engineering Decisions

### 11a. river_count_active -- Dropped

**Decision:** river_count_active dropped as a GNN feature.

**Rationale:** Computed as the number of rivers with nonzero pfoa_flux_kg_month at
each observation's sim_step. Distribution was binary: 8 rivers (sim_step < 144) or
10 rivers (sim_step >= 144). sim_step 144 = January 2016, when Olenek and Indigirka
were phased into the simulation. river_count_active is therefore collinear with
years_since_spinup for all observations in the dataset and carries no independent
information.

### 11b. D_num (Numerical Diffusion Estimate) -- Computed, Dropped

**Decision:** D_num computed but dropped as a GNN feature.

**Rationale:** Formula: D_num = 0.5 * |u| * dx * (1 - C), where C = |u| * dt / dx.
With DT = 30 days and dx ~13,875m, typical Arctic current speeds (0.01-0.1 m/s) yield
C >> 1 for all observations. Result: 94% of D_num values were exactly zero (Courant
clamped to 1.0). The formula assumes the scheme operates near its stability limit;
our sub-stepped simulation does not. Feature is degenerate at monthly timestep
resolution.

### 11c. Land-Mask Filter -- 18 Events Dropped

**Decision:** 18 observation events dropped where matched TOPAZ4 grid cell is
flagged as land.

**Rationale:** All 18 are geographically plausible as grid-resolution artifacts:
coastal stations, narrow fjords, or strait locations the 0.125° grid cannot resolve.
Same category as the Bering Strait throat resolution issue (Section 10b). Dropped
rather than snapped to nearest ocean cell to avoid introducing spatial mismatch error
into the residual.

### 11d. GNN Scope -- Both Layers Jointly; Temporal Bias Correction Ruled Out

**Decision:** GNN bias correction applied to both layers jointly, with layer as a
node feature. Temporal bias correction ruled out.

**Rationale (joint layers):** Layer 2 has very few observations and ~50x smaller
magnitude than Layer 1. A separate Layer 2 model would be severely data-limited.
Layer (0/1 flag) included as a node feature, allowing the GNN to learn layer-specific
behavior while sharing structural information across layers. Layer 2 predictions
flagged as low-confidence; uncertainty must be visible in ensemble outputs.

**Rationale (no temporal correction):** Zero stations were sampled in more than one
year (177 observations across 383 unique stations, all single-year visits, 27 distinct
year-months out of 264). No within-station time series exists to support temporal
bias correction.

---

## 12. Phase E -- Transport Connectivity

**Result:** r = -0.114 (6-month horizon), r = -0.112 (12-month horizon), linear
connectivity vs. geographic distance. On log10(connectivity)-transformed values,
r = -0.325 (6-month) and r = -0.410 (12-month). Connectivity matrices are heavily
zero-inflated: 92.9% (6-month) and 86.2% (12-month) of station pairs show
~zero transport connectivity.

*Note: an earlier version of this document reported r = -0.031 / -0.053. Those
values could not be reproduced from the saved connectivity matrices and are
superseded by the figures above, computed directly from
validation/transport_connectivity_{6,12}mo.npz.*

**Method:** For each of 123 unique observation stations, a unit tracer pulse (1.0 ng/L)
was seeded at that station's grid cell and advected forward 6 and 12 months through
the TOPAZ4 velocity field using the same upwind scheme as the forward simulation
(DT=3600s, 730 substeps per month, START_STEP=150). The resulting 123x123 connectivity
matrix was compared against pairwise geographic distances, both as raw (linear)
values and log10-transformed.

**Interpretation:** Geographic distance is a weak predictor of raw connectivity
magnitude (linear r ~ -0.11, ~1% of variance) but a moderate predictor of
log-connectivity (r ~ -0.33 to -0.41). Given the strong zero-inflation, this
pattern is consistent with distance partially predicting *whether* two stations
are transport-connected at all, while connectivity *strength* among already-connected
pairs is close to distance-independent. Some nearby station pairs are weakly
connected (separated by gyre boundaries); some distant pairs are strongly connected
(downstream along fast boundary currents).

This provides partial empirical justification for graph edges defined by advective
transport rather than spatial proximity: kriging's implicit assumption (nearby =
similarly biased) is undermined by the fact that connectivity strength, not just
presence, is what should govern how bias information propagates between stations,
and that quantity is only weakly explained by distance. The connectivity-vs-distance
relationship is more nuanced than originally documented, but the core structural
argument for GNN over kriging still holds: distance does not substitute for a
transport-informed graph.
**Figures:** validation/figures/transport_connectivity_6mo.png,
transport_connectivity_12mo.png

**Data:** validation/transport_connectivity_6mo.npz,
validation/transport_connectivity_12mo.npz