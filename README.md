# ANAHITA-Obs: daily precipitation, Tmax and Tmin for Iran on a 0.04° grid, 1985–2020

ANAHITA (A Nationwide Archive of Hydroclimatic Information, Tools and Applications) is a family of hydroclimatic data products for Iran. ANAHITA-Obs is its observational component: daily precipitation, daily maximum temperature (Tmax) and daily minimum temperature (Tmin) on a common 0.04° latitude–longitude grid, 1 January 1985 to 31 December 2020.

- **Precipitation** is interpolated from 2,687 quality-controlled stations (2,335 TAMAB rain gauges and 352 IRIMO synoptic stations). Local monthly ordinary kriging provides the baseline; wet-day occurrence and intensity are adjusted separately and each cell-month is rescaled toward the kriging total (mass constraint).
- **Temperature** is ERA5-Land corrected by residual models trained on 766 IRIMO stations (397 synoptic, 369 climatological; 763 with a valid Tmin record): CatBoost for Tmax, ridge regression for Tmin, both using 60 dynamic and 15 terrain predictors, followed by daily simple kriging of out-of-fold station anomalies.
- **Grid**: 370 × 484 cells, 0.04°, cell centres 25.06–39.82° N and 44.02–63.34° E (EPSG:4326); 97,569 cells inside Iran. Values are point estimates at cell centres, not cell-area averages.

Dataset DOI: [10.5281/zenodo.24401198](https://doi.org/10.5281/zenodo.24401198) · Data licence CC BY 4.0 · Code licence MIT (see `LICENSE.txt`).

## 1. Files in this record

All supporting files (the four folders below, the notebook, this README, LICENSE.txt and CHECKSUMS_SHA256.txt) are packaged in one archive, `ANAHITA-Obs_supporting.zip`.

| File | Content |
|---|---|
| `ANAHITA-Obs_precipitation_0p04deg_YYYY.nc` (36 files, 1985–2020) | daily precipitation, variable `precip` (mm) |
| `ANAHITA-Obs_temperature_YYYY.zip` (36 files, 1985–2020) | each holds `ANAHITA-Obs_tmax_0p04deg_YYYY.nc` and `ANAHITA-Obs_tmin_0p04deg_YYYY.nc` (variables `tmax`, `tmin`, °C) |
| `ANAHITA-Obs_precipitation_monthly_mass_constraint_1985_2020.nc` | monthly kriging-baseline total, unscaled occurrence–intensity total, applied scaling factor and flag for every cell and month |
| `ANAHITA-Obs_ancillary_terrain/` | elevation statistics and static fields on the 0.04° grid; 1-km terrain predictors of the temperature model |
| `ANAHITA-Obs_code_and_models/` | production and validation code; fitted Tmax (CatBoost) and Tmin (ridge) models; kriging variograms; terrain bounds of the Tmin constraint; requirements |
| `ANAHITA-Obs_station_metadata_and_validation/` | station lists (coordinates rounded to 0.01°) and per-station validation scores; no daily observations |
| `ANAHITA-Obs_docs/` | `FILE_FORMAT.md`, `QC_SUMMARY.md`, `VALIDATION_SUMMARY.md`, `example_points.csv` |
| `ANAHITA-Obs_data_access.ipynb` | notebook: point series, multi-point CSV export, maps, NetCDF subsets |
| `README.md`, `LICENSE.txt`, `CHECKSUMS_SHA256.txt` | this file, licences, SHA-256 checksums of every file |

Size: about 233 MB for precipitation (36 files), about 3.1 GB for temperature (36 zips; about 43 MB per variable and year), 272 MB for the monthly mass-constraint file.

## 2. Variables, units and encoding

| Variable | File | Type | Decoding | Fill value | Units |
|---|---|---|---|---|---|
| `precip(time, latitude, longitude)` | precipitation | uint16 | value × 0.01 | 65535 | mm day⁻¹ (daily total) |
| `tmax(time, latitude, longitude)` | Tmax | int16 | value × 0.01 | −32768 | °C |
| `tmin(time, latitude, longitude)` | Tmin | int16 | value × 0.01 | −32768 | °C |
| `iran_mask(latitude, longitude)` | Tmax, Tmin | uint8 | 0 outside, 1 inside Iran | – | – |
| `tmin_terrain_constraint_flag(latitude, longitude)` | Tmin | uint8 | 0 in domain; 1 taper zone; 2 core cell (no regression residual); 255 outside the supported mask | – | – |
| `tmin_residual_weight(latitude, longitude)` | Tmin | uint8 | value × 0.01: 1 in domain, 0.75–0.10 in the taper, 0 in the core | 255 | – |

- `scale_factor`/`add_offset`/`_FillValue` are set in the files, so xarray, netCDF4, CDO, NCO and R (`terra`, `ncdf4`) unpack values automatically.
- Time: daily steps, `days since 1970-01-01`, proleptic Gregorian calendar; one file per year. Latitude is stored north to south.
- Cells outside Iran are missing. In the temperature files, 12 disconnected cells without ERA5-Land support are missing on every day (97,557 supported cells). Every cell inside the Iran mask has a precipitation value on every day.
- Tmin ≤ Tmax holds on every cell-day.
- Metadata follow CF-1.8 and ACDD-1.3. Temperature files record the model description and its SHA-256 checksum (`tmax_model_sha256`, `tmin_model_sha256`), which match the model files in `ANAHITA-Obs_code_and_models/`.
- Full description: `FILE_FORMAT.md` in `ANAHITA-Obs_docs/`.

### Observation day

- **Precipitation**: daily totals follow the station observation day. For IRIMO synoptic stations in 1985–2018 this is the observation-day definition of the IRIMO synoptic archive; for 2019–2020 the value for day D is the sum of the amounts reported at 00, 06, 12 and 18 UTC on day D.
- **Temperature**: Tmax and Tmin refer to the window from 16:00 UTC on the preceding day to 15:00 UTC on the labelled day (D−1 16:00 UTC to D 15:00 UTC). Their arithmetic average is not necessarily the mean of the 24 hourly temperatures.

## 3. How to read the data

Unzip the temperature archives you need (each holds Tmax and Tmin of one year):

```bash
unzip ANAHITA-Obs_temperature_2010.zip -d temperature/
```

**Python (xarray)**

```python
import xarray as xr
p = xr.open_dataset("ANAHITA-Obs_precipitation_0p04deg_2010.nc")
tx = xr.open_dataset("temperature/ANAHITA-Obs_tmax_0p04deg_2010.nc")
p.precip.sel(latitude=35.69, longitude=51.39, method="nearest").plot()       # Tehran, daily mm
annual = p.precip.sum("time", min_count=1)                                    # annual total map
# several years
ds = xr.open_mfdataset("ANAHITA-Obs_precipitation_0p04deg_20*.nc", combine="by_coords")
```

**Python (netCDF4)**

```python
from netCDF4 import Dataset
d = Dataset("temperature/ANAHITA-Obs_tmin_0p04deg_2010.nc")
tmin = d["tmin"][:]                 # masked array, already scaled to degC
flag = d["tmin_terrain_constraint_flag"][:]
```

**R (terra / ncdf4)**

```r
library(terra)
r <- rast("ANAHITA-Obs_precipitation_0p04deg_2010.nc", subds = "precip")
extract(r, cbind(51.39, 35.69))      # point series (mm)

library(ncdf4)
nc <- nc_open("temperature/ANAHITA-Obs_tmax_0p04deg_2010.nc")
tx <- ncvar_get(nc, "tmax")          # scaled to degC, dims lon x lat x time
nc_close(nc)
```

**CDO**

```bash
cdo mergetime ANAHITA-Obs_precipitation_0p04deg_*.nc precip_1985_2020.nc        # one file
cdo yearsum ANAHITA-Obs_precipitation_0p04deg_2010.nc precip_2010_total.nc      # annual total
cdo remapnn,lon=51.39_lat=35.69 temperature/ANAHITA-Obs_tmax_0p04deg_2010.nc tehran_tmax.nc
cdo sellonlatbox,46,52,30,35 ANAHITA-Obs_precipitation_0p04deg_2010.nc box.nc
```

The notebook `ANAHITA-Obs_data_access.ipynb` does point extraction, multi-point CSV export, maps and NetCDF subsets for all three variables.

## 4. Usage notes and limitations

- **Spatial resolution and observational support.** The 0.04° spacing is not the scale of independently resolved variability. Precipitation skill depends on gauge density; the median distance from a cell centre to the nearest precipitation station is 14.2 km. Rain at a single gauge with dry surroundings is often smoothed out. Values are cell-centre estimates; consider this when comparing with area-averaged products or forcing hydrological models.
- **Changing station coverage and trends.** Station numbers change over time and the original series were not homogenised. Coverage is lowest at the start of the record (on average 910 precipitation stations per day in 1985 against 2,302 in 2013). **Skill is lower in 1985–1989**: station-median daily KGE of precipitation 0.59 (leave-one-out) and 0.45 (spatial-block CV), against 0.69 and 0.54 for 1985–2020; temperature RMSE 2.19 °C (Tmax) and 2.82 °C (Tmin), against 1.88 and 2.51 °C for 1985–2020. Interpret trends with caution. The temperature models were fitted on 1990–2020 and applied to 1985–1989 under a stationarity assumption.
- **Heavy precipitation and mountains.** Under spatial-block CV the wet-day 99th percentile and the mean annual maximum are underestimated by about 12 % and 10 %. Precipitation is underestimated at high-elevation stations (above 2,000 m); the network has no gauge above 2,950 m and no gauge-undercatch correction was applied. Use particular caution in the high Alborz and Zagros, especially for extremes and snow.
- **Monthly precipitation scaling.** The mass constraint does not reproduce the kriging totals exactly. About one fifth of cell-months were dry in the occurrence–intensity field despite a positive baseline (flag 3; about 1.8 % of baseline precipitation). For dry spells, wet-day frequency or monthly water balances, consult the monthly mass-constraint file.
- **Temperature.** Tmin errors exceed Tmax errors, and errors are larger at climatological than at synoptic stations. Some low-lying Persian Gulf coastal sites keep a warm Tmax bias (median +0.53 °C at 16 stations). In 13.4 % of Iran the terrain predictors lie outside the station-supported Tmin domain: the regression correction is tapered in 12.4 % and absent in 1.0 % of the area (`tmin_terrain_constraint_flag`); validation scores from the supported domain cannot be assumed there. Gridded warming trends are slightly weaker than station trends (median deficit about 0.06 °C decade⁻¹ for Tmax and 0.05 °C decade⁻¹ for Tmin).
- **Station-anomaly correction.** It is strongest near stations, weakens with distance and is zero more than 300 km from any station. It can carry undetected daily station errors to nearby cells, changes with the number of reporting stations, and helps least at sites well above surrounding stations.
- **Raw ERA5-Land homogeneity.** Raw ERA5-Land Tmax contains a cold-season shift at 1990/1991 (about 0.5 °C relative to stations, concentrated in December–May and on snow-covered days), consistent with the ERA5 snow-analysis discontinuity of 1991–1992. The station-anomaly correction removes it from ANAHITA-Obs. Users who combine ANAHITA-Obs with raw ERA5-Land, or train models on raw ERA5-Land, should take it into account.
- **Validation tables.** Per-station validation scores and station metadata are supplied in `ANAHITA-Obs_station_metadata_and_validation/`; they are not homogenised station time series.

## 5. What is not included

- Daily station observations of TAMAB and IRIMO. They are owned by the providers and cannot be redistributed; request them from the Iran Water Resources Management Company (TAMAB) and the Iran Meteorological Organization (IRIMO).
- ERA5-Land and the global products used for benchmarking (GPCC, MSWEP, CPC, CHIRPS, MERRA-2) and the national products (HCX-IR, Asfazari). Obtain them from their providers.

The code is complete, but reproducing the dataset requires these inputs.

## 6. Citation

Please cite the data paper and the dataset:

- Salehi, H., Pourinezhad, M. S., Soheili, M., Razeghi Haghighi, A., Fakour, P., Ghazi, B., Pirasteh, S., and Tabari, H.: A high-resolution daily precipitation and temperature dataset for Iran, 1985–2020, submitted.
- Salehi, H., Pourinezhad, M. S., Soheili, M., Razeghi Haghighi, A., Fakour, P., Ghazi, B., Pirasteh, S., and Tabari, H.: ANAHITA-Obs: daily precipitation, maximum and minimum temperature for Iran on a 0.04-degree grid, 1985–2020, Zenodo, https://doi.org/10.5281/zenodo.24401198, 2026.

## 7. Licences

- Data (NetCDF, CSV, documentation): Creative Commons Attribution 4.0 International (CC BY 4.0).
- Code and notebook: MIT licence.
- Terrain predictors derive from the Copernicus DEM GLO-90 (© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA). Temperature fields derive from ERA5-Land (Muñoz-Sabater et al., 2021; Copernicus Climate Change Service).

Full texts in `LICENSE.txt`.

## 8. Contact

Hossein Salehi, University of Trento, Italy — hossein.salehi@unitn.it

## 9. Acknowledgements

We thank IRIMO and TAMAB for the station observations, the Copernicus Climate Change Service and ECMWF for ERA5-Land, and the producers of the benchmark datasets.
