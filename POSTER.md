# How wrong is an Arctic PFOA model, and where?

Supplementary material for the AGU 2026 poster. Samuel B. Phillips, Md. Shah Nawaz Arafin, Roger Tipton. University of North Carolina at Charlotte.

![hero](poster/hero.png)

Simulated PFOA, 2015 to 2020 mean, with the 123 PFOA test stations coloured by sign of the residual. Hatching marks where a Gaussian process on the residuals is not constrained by any observation. Arrows are the standard surface circulation schematic (Atlantic inflow, Transpolar Drift, Beaufort Gyre), after Timmermans and Marshall (2020, J. Geophys. Res. Oceans).

## Dataset

5,004 PFAS measurements at 383 ocean stations from nine published studies, compiled with depth, detection limit and source DOI on every row. 26 compounds, 2005 to 2018, 37% below detection. 146 stations lie north of 60N.

Columns: lat, lon, depth_m, date, concentration (ng/L), compound, detection_limit, below_detection, region, source_doi, notes.

Release planned for early 2027 in this repository, with a DOI.

![stations](poster/dataset_stations_global.png)

![compounds](poster/dataset_compounds.png)

![years](poster/dataset_years.png)

### Source studies

- Ahrens et al. 2009, Environ. Sci. Technol. https://doi.org/10.1021/es803507p
- Zhao et al. 2012, Environ. Pollut. https://doi.org/10.1016/j.envpol.2012.06.004
- Benskin et al. 2012, Environ. Sci. Technol. https://doi.org/10.1021/es300578x
- Cai et al. 2012, Environ. Sci. Technol. https://doi.org/10.1021/es2026278
- Gonzalez-Gaya et al. 2014, Environ. Sci. Technol. https://doi.org/10.1021/es503490z
- Yeung et al. 2017, Environ. Sci. Technol. https://doi.org/10.1021/acs.est.7b00788
- Li et al. 2018, Environ. Pollut. https://doi.org/10.1016/j.envpol.2018.03.018
- Joerss et al. 2020, Environ. Sci. Technol. https://doi.org/10.1021/acs.est.0c00228
- Yamazaki et al. 2021, Chemosphere. https://doi.org/10.1016/j.chemosphere.2021.129869

## Model

![setup](poster/setup_map_lean.png)

Two-layer (0 to 200 m, 200 m to bottom) upwind advection-diffusion of PFOA on the TOPAZ4 0.125 degree grid, 2004 to 2025, forced by TOPAZ4 reanalysis currents (Copernicus Marine, ARCTIC_MULTIYEAR_PHY_002_003). Conservative tracer, 94-year half-life.

Sources

- Ten rivers, 14.7 t/yr in total, loads from ArcticGRO discharge. Marker area in the map scales with load.
- Atlantic water at 0.032 ng/L prescribed along 60N between 80W and 40E. The upwind scheme reads the boundary value only where TOPAZ4 flow is northward, which is 57% of the wet boundary cells in that range; elsewhere the boundary is a free outflow.
- Bering Strait inflow at 0.05 ng/L, scaled by the northward volume flux through a box at 66.4 to 67N.

Known limitations

- The advection scheme is advective form with clipping and does not conserve mass on layer-averaged velocities. Inventories, budgets and boundary fluxes from this run are not quantitative. The fix is a flux-form scheme on the parent model's transports, in progress.
- River loads repeat one seasonal cycle with no interannual variability, and the load schedule changes in 2016.
- The Bering source is added in each of six grid rows and is over-counted.
- Cells north of 87.5N show a cap-edge artefact after 2021 and are masked.

## Validation

![scatter](poster/scatter_bare.png)

177 PFOA sampling events at 123 stations inside the domain, 2005 to 2018. The model is too low at 152 events (107 of 123 stations); median observed is 6.8 times simulated. The 25 events where it is too high are almost all in the Chukchi Sea and the Mackenzie plume. 38 events have simulated values below 0.0003 ng/L and are drawn at the left edge.

Residuals correlate only weakly with local velocity divergence (rho = -0.2), so the scheme's conservation error does not explain the spatial pattern on its own. This is a local test; the error accumulates along trajectories and a Lagrangian test is still to do.

## The Mackenzie plume

![zoom](poster/mackenzie_zoom_bare.png)

![series](poster/mackenzie_series_bare.png)

Stations 29 and 32, sampled July 2005, observed 0.026 and 0.029 ng/L. The model holds 0.2 to 0.5 ng/L at those cells for the entire run (0.34 at the sampled month), so this is a persistent source problem, not a transient: the Mackenzie load is too strong, too concentrated near the mouth, or both.

## Bias correction

Test RMSE of the residual in ng/L, 20 station-level splits, fit on train and validation stations.

| model | all | Mackenzie area | elsewhere |
|---|---|---|---|
| mean offset | 0.058 | 0.090 | 0.040 |
| kriging, lon/lat degrees | 0.043 | 0.068 | 0.028 |
| MLP | 0.037 | 0.052 | 0.030 |
| GCN on transport graph | 0.040 | 0.054 | 0.033 |
| kriging, polar stereographic km | 0.028 | 0.042 | 0.024 |
| distance GP | 0.027 | 0.041 | 0.023 |
| distance + transport GP | 0.033 | 0.055 | 0.023 |

A distance Gaussian process (exponential kernel, length scale fitted at 404 km) beats the MLP and GCN. Kriging in raw lon/lat degrees adds about 50% error over the same model in projected coordinates. Transport-connectivity kernels (snapshot and time-integrated, 6 and 12 months) added no skill over distance in any pre-registered test.

## Acknowledgements

Supported by NSF grant 2444939. Computing on the UNC Charlotte Starlight cluster (University Research Computing). TOPAZ4 reanalysis from Copernicus Marine Service; river discharge from ArcticGRO. We thank the authors of the nine source studies for publishing their station data.

## Contact

Samuel B. Phillips, sphill86@charlotte.edu
