# ANAHITA-Obs code and models

Production and validation code of ANAHITA-Obs (daily precipitation, Tmax and Tmin for Iran, 0.04°, 1985–2020), the fitted temperature models, and the station-anomaly kriging variograms. Code: MIT licence; model and table files: CC BY 4.0 (see `LICENSE.txt` of the record).

All scripts read one configurable root folder: set the environment variable `ANAHITA_DATA_ROOT` (default `/path/to/ANAHITA_inputs`). Below it, the scripts expect the station inputs, ERA5-Land hourly GRIB files, DEM and intermediate folders named in each script (`precipitation_work/`, `temperature/`, `benchmark/`, `dem/`). Station observations (TAMAB, IRIMO) and ERA5-Land are not redistributed and must be obtained from their providers. Python packages: `python_requirements.txt` (CatBoost 1.2.7, scikit-learn 1.9.1; random seed 42).

## Folder layout

| Folder | Content |
|---|---|
| `precipitation/` | precipitation production chain |
| `temperature/` | temperature station QC, ERA5-Land predictors, model fitting, regression-stage grid, station-anomaly kriging and final grid |
| `validation/precipitation/` | leave-one-out of the full chain, spatial-block CV, scoring, global-product benchmark |
| `validation/temperature/` | leave-one-out metrics, withheld-station table, Table 4 and benchmark (Table 6) |
| `models/` | fitted models, predictor order, Tmin constraint bounds, anomaly variograms |

## Precipitation pipeline (run in this order)

| Step | Script | Product |
|---|---|---|
| 1 | `precipitation/precipitation_baseline_kriging.py` | monthly variogram library (50 neighbours ≤ 500 km, ≥ 45 pair-days, 12 lag classes) and leave-one-out ordinary-kriging baseline; arguments as in Table 2 of the paper (`--variogram-neighbours 50 --interpolation-neighbours 7 --minimum-interpolation-neighbours 3 --minimum-pair-days 45 --variogram-bins 12 --maximum-variogram-distance-km 500 --maximum-interpolation-distance-km 300 --wet-day-threshold-mm 0.1 --minimum-active-months 18`) |
| 2 | `precipitation/precipitation_occurrence_intensity.py` | station and target climatology, occurrence anomalies, variance-restored normal-score intensity (LOO) |
| 3 | `precipitation/precipitation_crossfitted_hybrid.py` | cross-fitted occurrence threshold, blend weight and tail factor (six 6-year blocks) |
| 4 | `precipitation/precipitation_grid_support.py --dem <DEM GeoTIFF>` | static support of the 0.04° grid (anchors, neighbours, kriging weights, cell climatology) |
| 5 | `precipitation/precipitation_grid_workspace.py` | normal-score and hybrid-parameter arrays of the grid |
| 6 | `precipitation/produce_precipitation_grid.py` (uses `precipitation_hybrid_grid.py`) | 36 annual NetCDF files and the monthly mass-constraint file (environment variable `PRECIP_WORKERS` = number of processes) |

## Temperature pipeline (run in this order)

| Step | Script | Product |
|---|---|---|
| 1 | `temperature/temperature_station_qc.py` | quality-controlled daily Tmax/Tmin of the station network |
| 2 | `temperature/extract_station_predictors.py` (uses `temperature_era5land_predictors.py`) | 60 dynamic ERA5-Land predictors at the stations, observation day D−1 16:00 UTC to D 15:00 UTC |
| 3 | `temperature/train_temperature_models.py tmax tmin` | five-fold spatial CV and production models (`models/tmax_catboost_1990_2020.cbm`, `models/tmin_ridge_1990_2020.joblib`) |
| 4 | `temperature/train_spatial_cv_fold_models.py`; `temperature/fold_model_predictions_1985_1989.py tmax\|tmin OUTDIR` | out-of-fold station predictions 1990–2020 and 1985–1989 |
| 5 | `temperature/produce_temperature_regression_grid.py` (years via `START_YEAR`, `END_YEAR`) | regression-stage 0.04° Tmax/Tmin with the terrain-based Tmin constraint and taper |
| 6 | `temperature/temperature_anomaly_variograms_unscreened.py`, then `temperature/temperature_anomaly_variograms.py` | monthly anomaly semivariograms (unscreened, used for screening; final) and leave-one-out kriging |
| 7 | `temperature/temperature_anomaly_screen_loo.py tmax\|tmin` (uses `temperature_residual_kriging.py`) | screened station anomalies 1985–2020, leave-one-out kriging, minimum-record test |
| 8 | `temperature/produce_temperature_grid_1990_2019.py`; `temperature/produce_temperature_grid_1985_1989_2020.py` | final Tmax/Tmin grids (regression stage + station-anomaly kriging; Tmin ≤ Tmax) |

The final annual files were then written with the CF-1.8/ACDD-1.3 global attributes described in `FILE_FORMAT.md`; this packaging step changes metadata only.

## Validation

| Script | Product |
|---|---|
| `validation/precipitation/precipitation_loo_full_chain.py` | leave-one-out of the complete chain; per-station scores (Table 3, LOO column) |
| `validation/precipitation/precipitation_spatial_block_cv.py` | spatial-block CV (150-km blocks, 5 folds, 50-km buffer) |
| `validation/precipitation/precipitation_score_block_cv.py` (uses `precipitation_scoring.py`) | Table 3 block-CV columns; per-station block-CV scores |
| `validation/precipitation/precipitation_global_benchmark.py` (uses `benchmark_score_functions.py`, `benchmark_components_extremes.py`, `benchmark_extreme_events.py`) | Table 5, Fig. 8, Fig. S5. Set `GAUGE_ID_PREFIX` to the identifier prefix of the TAMAB gauges in your station input. |
| `validation/temperature/temperature_loo_metrics.py` | whole-record and 1985–1989 leave-one-out metrics, minimum-record test (Table S5) |
| `validation/temperature/temperature_withheld_station_table.py` | withheld-station table (observation, regression stage, final, ERA5-Land, lapse-rate baseline) |
| `validation/temperature/temperature_validation_tables.py` | Table 4 and Fig. 7 inputs |
| `validation/temperature/temperature_benchmark.py` | Table 6 and Fig. 9 (ERA5-Land, lapse-rate baseline, CPC, MERRA-2, HCX-IR) |

## models/

| File | Content |
|---|---|
| `tmax_catboost_1990_2020.cbm` | Tmax residual model (CatBoost, 1,184 trees, depth 8, learning rate 0.03), fitted on 766 stations, 1990–2020. SHA-256 5a30cf5cb9ad46a36653c3188c45f969d8dc16abbde18fb48d8dc66189e6ea4d (= `tmax_model_sha256` in the Tmax files) |
| `tmin_ridge_1990_2020.joblib` | Tmin residual model (scikit-learn pipeline: median imputation, standardisation, ridge α = 1). SHA-256 de1a3463eb810db93ee201744c2aab322f1bd5efe58a3a72e7c0e5609453369e (= `tmin_model_sha256` in the Tmin files) |
| `predictor_order.txt` | the 75 predictors in model order |
| `tmax_feature_importance.csv` | CatBoost feature importance |
| `tmin_terrain_constraint_bounds.csv` | minimum and maximum of each terrain predictor over the 766 training stations (Tmin constraint; plus the |z| > 3 rule with the ridge scaler) |
| `anomaly_variograms.csv`, `anomaly_variograms.json` | monthly exponential semivariograms (nugget, partial sill, range km) of the screened station anomalies; set `main` is used in production and validation, set `sens80` (fitted without a random 20 % of the stations) only for the sensitivity test |
| `anomaly_variograms_unscreened.csv`, `anomaly_variograms_unscreened.json` | the same for the unscreened anomalies (used only to screen inconsistent station-days) |

The `.joblib` file is a Python pickle; load it only from a trusted copy (`joblib.load`). The precipitation variogram library is regenerated by step 1 from the station data and is not included.
