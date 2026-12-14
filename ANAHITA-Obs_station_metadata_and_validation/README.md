# ANAHITA-Obs station metadata and per-station validation

Station metadata and validation scores of ANAHITA-Obs, 1985–2020. No daily station observations are included; they are owned by TAMAB and IRIMO and are not redistributed. Station identifiers are neutral sequential IDs (`P0001`–`P2687` for precipitation, `T0001`–`T0766` for temperature), used consistently across the files of this folder. Coordinates are rounded to 0.01°.

## precipitation_stations.csv (2,687 stations)

| Column | Definition |
|---|---|
| `station_id` | neutral station ID |
| `network` | `TAMAB_rain_gauge` (2,335) or `IRIMO_synoptic` (352); for co-located sites, the network of the primary series |
| `site_type` | `single_station`, or `colocated_gauge_and_synoptic` (40 sites where a TAMAB gauge and an IRIMO synoptic station less than 1 km apart were merged into one site) |
| `latitude`, `longitude` | degrees, WGS84, rounded to 0.01° |
| `elevation_reported_m` | elevation in the station metadata (m; empty if not reported) |
| `elevation_dem_m` | DEM elevation at the station (m), as used by the interpolation |
| `first_valid_date`, `last_valid_date`, `valid_days` | record after quality control, 1985–2020 (total 23,321,139 station-days) |

## precipitation_validation_per_station_1985_2020.csv

Daily scores at each withheld station, on station-days valid in both validation designs (23,311,041 station-days). `loo_*`: leave-one-out of the complete production chain; `block_*`: spatial-block cross-validation (150-km blocks, 5 folds, 50-km buffer).

| Column | Definition |
|---|---|
| `n_days_scored` | scored station-days |
| `loo_kge`, `loo_r`, `loo_alpha`, `loo_beta` | daily Kling–Gupta efficiency and its components (r; α = σp/σo; β = μp/μo), leave-one-out |
| `block_kge`, `block_r`, `block_alpha`, `block_beta` | the same for spatial-block CV |
| `block_fold` | spatial-block fold (0–4) |
| `block_nearest_training_station_km` | distance to the nearest training station in the block design (km) |
| `loo_kge_monthly`, `loo_r_monthly` | KGE and r of monthly totals (months with ≥ 27 valid days; ≥ 25 such months) |
| `loo_volume_bias_ratio` | Σ predicted / Σ observed |
| `loo_freq_bias_ratio_0p1mm`, `loo_pod_0p1mm`, `loo_far_0p1mm`, `loo_csi_0p1mm` | wet-day frequency-bias ratio, probability of detection, false-alarm ratio and critical success index at the 0.1 mm wet-day threshold |
| `loo_p95_ratio`, `loo_p99_ratio` | ratio of predicted to observed 95th / 99th percentile of wet-day (≥ 0.1 mm) amounts |
| `loo_annual_max_ratio` | ratio of the mean annual maximum daily precipitation |
| `loo_obs_total_mm`, `loo_pred_total_mm` | observed and predicted totals over the scored days |

The `loo_kge` … `block_*` columns are available for all 2,687 stations. The extended leave-one-out columns (`loo_kge_monthly` onward) are given for the 2,654 stations with at least 1,000 valid days; they are empty otherwise. Station medians: LOO daily KGE 0.692, block-CV daily KGE 0.537.

## temperature_stations.csv (766 stations)

| Column | Definition |
|---|---|
| `station_id` | neutral station ID |
| `network` | `IRIMO_synoptic` (397) or `IRIMO_climatological` (369) |
| `latitude`, `longitude` | degrees, WGS84, rounded to 0.01° |
| `elevation_reported_m` | station elevation in the IRIMO metadata (m) |
| `spatial_cv_fold` | fold (0–4) of the five-fold spatial cross-validation |
| `site_group` | stations sharing a site group (a synoptic and a climatological station at the same site) were kept in the same fold |
| `tmax_/tmin_first_valid_date`, `_last_valid_date`, `_valid_days` | record after quality control, 1985–2020; three stations have no valid Tmin record |

## temperature_validation_per_station_1985_2020.csv

Withheld-station scores, 1985–2020: regression stage by five-fold spatial CV, final product with the station-anomaly kriging computed from the other stations only (leave-one-out). One row per station and variable (766 Tmax, 763 Tmin). Errors in °C; bias = predicted − observed.

| Column | Definition |
|---|---|
| `variable` | `tmax` or `tmin` |
| `n_days_scored` | scored station-days (4,959,755 Tmax; 4,902,563 Tmin in total) |
| `bias_era5land_c`, `bias_anahita_c` | mean error of raw ERA5-Land and of ANAHITA-Obs |
| `rmse_era5land_c` | RMSE of raw ERA5-Land (daily extremes over the D−1 16:00 to D 15:00 UTC window) |
| `rmse_lapse_rate_baseline_c` | RMSE of ERA5-Land adjusted by 6.5 °C km⁻¹ for the station–ERA5-Land elevation difference |
| `rmse_regression_stage_c` | RMSE of the regression stage alone (before station-anomaly kriging) |
| `rmse_anahita_c` | RMSE of the final ANAHITA-Obs estimate |
| `rmse_reduction_vs_era5land_pct` | 100 × (1 − rmse_anahita / rmse_era5land) |
| `rmse_cpc_c`, `rmse_merra2_c` | RMSE of CPC Global Unified Temperature and MERRA-2 at the station, on matched station-days |
| `n_days_benchmark` | station-days of the benchmark comparison |

Licence: CC BY 4.0. Definitions and headline results: `VALIDATION_SUMMARY.md` in `ANAHITA-Obs_docs/`.
