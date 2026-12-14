# ANAHITA-Obs file format

All data files are NetCDF-4 (HDF5) with CF-1.8 and ACDD-1.3 metadata, DEFLATE compression with shuffle, and chunks of one day (one month for the monthly file) × 370 × 484.

## Grid

| Item | Value |
|---|---|
| Coordinate reference system | EPSG:4326 (WGS84 latitude–longitude); scalar variable `crs` with `grid_mapping_name = latitude_longitude` |
| Spacing | 0.04° (grid of the PERSIANN Dynamic Infrared–Rain Rate product, PDIR-Now) |
| Dimensions | `latitude` = 370, `longitude` = 484 (179,080 cells) |
| Cell centres | latitude 39.82 to 25.06° N (stored north to south), longitude 44.02 to 63.34° E |
| Iran mask | 97,569 cells; mean cell area 16.63 km² |
| Value type | point estimate at the cell centre (not a cell-area average) |
| Time | `time` (int32), `days since 1970-01-01`, proleptic Gregorian calendar, daily steps; one file per year (365 or 366 steps) |

## Daily precipitation — `ANAHITA-Obs_precipitation_0p04deg_YYYY.nc`

| Variable | Dimensions | Type | Attributes |
|---|---|---|---|
| `precip` | time, latitude, longitude | uint16 | `scale_factor` 0.01, `add_offset` 0, `_FillValue` 65535, `valid_min` 0, `valid_max` 65534, `units` mm, `standard_name` precipitation_amount, `cell_methods` time: sum (interval: 1 day); DEFLATE level 4 |

Decoded value = stored value × 0.01 mm. Cells outside Iran are 65535 (missing). Every cell inside the mask has a value on every day. Day definition: station observation day (IRIMO synoptic archive definition for 1985–2018; for 2019–2020, the sum of the 00, 06, 12 and 18 UTC reports of day D).

## Monthly mass-constraint fields — `ANAHITA-Obs_precipitation_monthly_mass_constraint_1985_2020.nc`

432 months (`time` = first day of the month).

| Variable | Type | Meaning |
|---|---|---|
| `baseline_monthly_mm` | float32, fill −9999 | monthly total of the daily ordinary-kriging baseline (mass reference), mm |
| `hybrid_unscaled_monthly_mm` | float32, fill −9999 | monthly total of the occurrence–intensity field before the mass constraint, mm |
| `scale_factor` | float32, fill −9999 | factor applied to all days of the cell-month, limited to [0.3, 3] |
| `flag` | uint8, fill 255 | 0 normal scaling or dry in both fields; 1 factor limited at 0.3; 2 factor limited at 3; 3 occurrence–intensity month dry while the baseline is wet (month left dry) |

The data variable named `scale_factor` is a field of this file, not the CF packing attribute. Shares over all cell-months: flag 0 78.1 %, flag 1 0.2 %, flag 2 2.1 %, flag 3 19.6 % (flag-3 months hold 1.76 % of the baseline precipitation).

## Daily maximum and minimum temperature — `ANAHITA-Obs_tmax_0p04deg_YYYY.nc`, `ANAHITA-Obs_tmin_0p04deg_YYYY.nc`

Distributed in `ANAHITA-Obs_temperature_YYYY.zip` (one zip per year holding both files).

| Variable | Dimensions | Type | Attributes / meaning |
|---|---|---|---|
| `tmax` / `tmin` | time, latitude, longitude | int16 | `scale_factor` 0.01, `add_offset` 0, `_FillValue` −32768, `units` degree_Celsius, `standard_name` air_temperature, `cell_methods` time: maximum / minimum (interval: 1 day); DEFLATE level 6 |
| `iran_mask` | latitude, longitude | uint8 | 0 outside, 1 inside Iran |
| `tmin_terrain_constraint_flag` (Tmin files) | latitude, longitude | uint8 | 0 in domain; 1 taper zone (partial regression residual); 2 core cell (no regression residual: ERA5-Land Tmin plus the station-anomaly correction); 255 outside the supported mask |
| `tmin_residual_weight` (Tmin files) | latitude, longitude | uint8 | × 0.01: 1 in domain, 0.75–0.10 in the taper, 0 in the core; fill 255 |

Decoded value = stored value × 0.01 °C. Observation day: D−1 16:00 UTC to D 15:00 UTC. 97,557 cells are supported every day; 12 disconnected mask cells without ERA5-Land support are missing on every day. Tmin ≤ Tmax on every cell-day. The constraint flag and weight refer to the regression residual only; the station-anomaly correction is applied in all supported cells. Affected area: 13.4 % of Iran (12.4 % taper, 1.0 % core).

## Global attributes

All files: `title`, `summary`, `source`, `product_name` (ANAHITA-Obs), `project`, `creator_name`, `creator_email`, `creator_type`, `institution`, `contributor_name`, `contributor_role`, `license` (CC BY 4.0), `doi` (10.5281/zenodo.24401198), `id`, `naming_authority`, `references`, `keywords`, `product_time_coverage`, `time_coverage_start`, `time_coverage_end`, `spatial_resolution`, `temporal_resolution`, `cdm_data_type`, `standard_name_vocabulary`, `date_created`, `Conventions`, `geospatial_lat_units`, `geospatial_lon_units`, `geospatial_lat_resolution`, `geospatial_lon_resolution`. Daily files also carry `geospatial_lat/lon_min/max`, `processing_level`, `observation_day`, `precision` and `year`.

Temperature files add `tmax_model` / `tmin_model` (model description) and `tmax_model_sha256` / `tmin_model_sha256`, the SHA-256 of the model file in `ANAHITA-Obs_code_and_models/`:

- Tmax: CatBoost, 75 predictors, 1,184 trees, fitted on 766 stations, 1990–2020 — `5a30cf5cb9ad46a36653c3188c45f969d8dc16abbde18fb48d8dc66189e6ea4d`
- Tmin: ridge (α = 1), 75 predictors, fitted on 766 stations, 1990–2020 — `de1a3463eb810db93ee201744c2aab322f1bd5efe58a3a72e7c0e5609453369e`

Tmin files also carry `tmin_terrain_constraint` (rule of the Tmin constraint and taper).

## Ancillary terrain fields

See `README.md` in `ANAHITA-Obs_ancillary_terrain/`: `ANAHITA-Obs_elevation_and_static_fields_0p04deg.nc` (same grid; SRTM elevation statistics, Iran mask, cell area, Tmin constraint fields) and `ANAHITA-Obs_terrain_predictors_1km_LCC.tif` (13 terrain predictors, 1 km, Lambert conformal conic).
