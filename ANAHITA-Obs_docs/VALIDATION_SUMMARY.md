# ANAHITA-Obs validation summary (1985–2020)

Headline results of the data paper (Salehi et al., submitted). Per-station scores are in `ANAHITA-Obs_station_metadata_and_validation/`. All scores use withheld-station predictions over the whole record, 1985–2020.

## Validation designs

- **Precipitation, leave-one-out (LOO):** each station is removed in turn and the complete chain (climatology, occurrence, intensity, monthly scaling) is rebuilt from the remaining stations.
- **Precipitation, spatial-block CV:** 150 × 150 km blocks (93 occupied) in five geographic folds; the whole fold and all stations within a 50-km buffer are withheld, and variograms, climatology, occurrence, intensity and scaling are recomputed from the training stations. Median distance to the nearest training station: 52.8 km (8.4 km under LOO). Some fixed choices were made with the full network, so the design is not fully nested.
- **Temperature:** regression stage by five-fold spatial CV (geographically compact folds of 144–158 stations; co-located stations in the same fold); station-anomaly kriging computed from the other stations only (LOO). The two stages are not fully nested; scores describe skill at the present station density.
- Station scores require at least 365 valid days; monthly and annual totals require at least 80 % daily coverage. Wet-day statistics use 1 mm. KGE after Gupta et al. (2009).

## Precipitation: LOO and spatial-block CV (Table 3)

| Metric (daily unless stated) | LOO, complete chain | Block CV, complete chain | Block CV, kriging only | Block CV, no mass constraint |
|---|---|---|---|---|
| Station-median KGE | 0.692 | 0.537 | 0.501 | 0.504 |
| Station KGE, 25th–75th percentile | 0.567–0.789 | 0.347–0.661 | 0.324–0.632 | 0.322–0.636 |
| Pooled KGE | 0.814 | 0.669 | 0.626 | 0.573 |
| Pooled r | 0.819 | 0.686 | 0.675 | 0.688 |
| Pooled α (σp/σo) | 0.957 | 0.900 | 0.816 | 0.830 |
| Pooled β (μp/μo) | 1.002 | 0.969 | 0.997 | 0.762 |
| Station-median monthly KGE | 0.781 | 0.637 | 0.624 | 0.584 |
| Station-median annual KGE | 0.701 | 0.541 | 0.525 | 0.503 |
| Wet-day frequency bias at 0.1 mm (%) | −2.8 | −5.2 | +106.5 | −35.5 |
| Wet-day frequency bias at 1 mm (%) | +1.1 | −0.2 | +40.4 | −30.4 |
| POD at 1 mm | 0.731 | 0.657 | 0.742 | 0.510 |
| FAR at 1 mm | 0.277 | 0.342 | 0.472 | 0.267 |
| CSI at 1 mm | 0.571 | 0.490 | 0.446 | 0.430 |
| Wet-day P99 ratio (≥ 1 mm) | 0.950 | 0.881 | 0.699 | 0.959 |
| Mean annual-maximum ratio | 0.947 | 0.898 | 0.791 | 0.848 |
| Stations with KGE < 0 | 60 | 223 | 213 | 149 |

2,687 stations, identical station-days for all columns. Station-median β under LOO is 1.00–1.05 below 2,000 m, 0.93 at 2,000–2,500 m (340 stations) and 0.86 above 2,500 m (29 stations); 0.82 and 0.87 under block CV.

## Precipitation: comparison with global and national products (Table 5)

Station medians on matched station-days, 1985–2020 (22,927,171 station-days, 2,681 stations; October 1998 – March 1999 excluded; six island stations excluded). HCX-IR and Asfazari on the same station-days within their records (1985–2012; 1 January 1985 – 19 March 2016).

| Product | Daily KGE | r | α | β | PBias (%) | Wet-day freq. bias (%) | PBias on ≥ P95 days (%) | Rx1day PBias (%) | Rx1day r |
|---|---|---|---|---|---|---|---|---|---|
| ANAHITA-Obs, LOO | 0.69 | 0.80 | 0.98 | 1.03 | +3.1 | +1.9 | −25.0 | −4.9 | 0.62 |
| ANAHITA-Obs, block CV | 0.54 | 0.69 | 0.95 | 1.01 | +1.2 | +0.8 | −39.5 | −9.0 | 0.45 |
| GPCC (1°) | 0.47 | 0.61 | 0.86 | 0.98 | −2.1 | +17.9 | −51.6 | −16.9 | 0.45 |
| MSWEP (0.1°) | 0.46 | 0.61 | 0.83 | 1.01 | +0.9 | +34.1 | −54.7 | −19.9 | 0.40 |
| ERA5-Land (0.1°) | 0.40 | 0.55 | 0.87 | 1.19 | +18.6 | +59.8 | −57.3 | −17.6 | 0.36 |
| CPC (0.5°) | 0.36 | 0.58 | 0.71 | 0.74 | −26.2 | −0.8 | −62.1 | −26.6 | 0.28 |
| CHIRPS (0.05°) | 0.23 | 0.33 | 0.91 | 0.98 | −2.4 | −1.1 | −71.4 | −10.3 | 0.15 |
| HCX-IR (0.125°) | 0.56 | 0.71 | 0.91 | 0.99 | −1.1 | +11.0 | −38.6 | −7.1 | 0.49 |
| Asfazari (10 km) | 0.59 | 0.70 | 0.89 | 1.03 | +2.6 | +24.5 | −41.4 | −13.1 | 0.51 |

Products used: GPCC Full Data Daily v2022, CPC Unified, CHIRPS v2.0, ERA5-Land (06–06 UTC totals), MSWEP V2.8, HCX-IR (observational component), Asfazari version 3. Block-CV KGE exceeds GPCC by 0.062 (95 % interval 0.052–0.074) and MSWEP by 0.078 (0.068–0.090).

## Temperature: withheld-station validation (Table 4)

Pooled bias and RMSE (°C); bias = predicted − observed. Lapse-rate baseline: ERA5-Land adjusted by 6.5 °C km⁻¹.

| Variable | Station type | Stations | Bias ERA5-Land | Bias corrected | RMSE ERA5-Land | RMSE lapse-rate baseline | RMSE corrected | RMSE reduction (%) |
|---|---|---|---|---|---|---|---|---|
| Tmax | All | 766 | −1.98 | +0.07 | 3.11 | 2.53 | 1.88 | 39.6 |
| Tmax | Synoptic | 397 | −1.96 | +0.13 | 2.93 | 2.28 | 1.63 | 44.3 |
| Tmax | Climatological | 369 | −2.01 | −0.03 | 3.41 | 2.92 | 2.25 | 34.2 |
| Tmin | All | 763 | −0.05 | +0.03 | 3.43 | 3.44 | 2.51 | 27.0 |
| Tmin | Synoptic | 397 | −0.39 | −0.29 | 3.32 | 3.25 | 2.29 | 30.9 |
| Tmin | Climatological | 366 | +0.54 | +0.61 | 3.63 | 3.74 | 2.85 | 21.5 |

Regression stage alone: RMSE 2.09 °C (Tmax) and 2.74 °C (Tmin). RMSE improved over ERA5-Land at 92 % (Tmax) and 89 % (Tmin) of stations. Station-median trend error (Theil–Sen, stations with ≥ 15 complete years): −0.06 °C decade⁻¹ (Tmax, 394 stations) and −0.05 °C decade⁻¹ (Tmin, 379 stations).

## Temperature: comparison with other products (Table 6)

RMSE (bias) in °C on matched station-days: 4.93 million Tmax station-days (766 stations) and 4.88 million Tmin station-days (763 stations). HCX-IR on 1985–2012 only; CPC Tmin below −40 °C removed (12 station-days).

| Variable | ANAHITA-Obs | ERA5-Land | ERA5-Land + lapse rate | CPC | MERRA-2 | HCX-IR |
|---|---|---|---|---|---|---|
| Tmax | 1.88 (+0.07) | 3.12 (−1.98) | 2.53 (−1.31) | 3.06 (−0.41) | 3.14 (−0.58) | 2.70 (+0.14) |
| Tmin | 2.51 (+0.04) | 3.44 (−0.05) | 3.44 (+0.62) | 3.63 (+0.53) | 3.68 (−0.46) | 2.96 (+0.55) |

CPC contains almost no Iranian reports in 1985–1988 and should not be used for temperature trends over Iran in that period.

## Comparison with national datasets (Tables 7 and 8)

| Variable | Station group | Stations | Metric | ANAHITA-Obs, LOO | ANAHITA-Obs, block CV | HCX-IR | ERA5-Land |
|---|---|---|---|---|---|---|---|
| Precipitation | TAMAB (independent of HCX-IR) | 2,260 | Daily KGE | 0.674 | 0.514 | 0.547 | – |
| Precipitation | TAMAB (independent) | 2,260 | Wet-day freq. bias (%) | +1.7 | +0.3 | +13.0 | – |
| Precipitation | Synoptic (used by HCX-IR) | 345 | Daily KGE | 0.624 | 0.487 | 0.610 | – |
| Tmax | Climatological (independent) | 289 | RMSE (°C) | 2.27 | – | 3.49 | 3.45 |
| Tmax | Synoptic (used by HCX-IR) | 350 | RMSE (°C) | 1.66 | – | 2.00 | 2.86 |
| Tmin | Climatological (independent) | 291 | RMSE (°C) | 2.88 | – | 3.83 | 3.66 |
| Tmin | Synoptic (used by HCX-IR) | 350 | RMSE (°C) | 2.32 | – | 2.22 | 3.34 |

Common period 1985–2012. Asfazari (version 3; 1 January 1985 – 19 March 2016): station-median daily KGE at 2,281 TAMAB gauges 0.684 (ANAHITA-Obs LOO) against 0.575 (Asfazari); at 360 synoptic stations, which Asfazari uses, 0.815 (ANAHITA-Obs final grid, in-sample) against 0.720. Wet-day frequency bias (all 2,641 stations): +0.8 % (LOO) against +25.9 % (Asfazari).

## Skill in 1985–1989 (Table S5)

| Variable | Validation | Period | Active (scored) stations | Station-days | KGE pooled | KGE station median | RMSE (°C) |
|---|---|---|---|---|---|---|---|
| Precipitation | LOO | 1985–2020 | 2,687 (2,687) | 23,311,041 | 0.81 | 0.69 | – |
| Precipitation | Spatial-block CV | 1985–2020 | 2,687 (2,687) | 23,311,041 | 0.67 | 0.54 | – |
| Precipitation | LOO | 1985–1989 | 1,279 (1,195) | 1,894,129 | 0.76 | 0.59 | – |
| Precipitation | Spatial-block CV | 1985–1989 | 1,279 (1,195) | 1,894,129 | 0.61 | 0.45 | – |
| Tmax | Spatial CV + LOO kriging | 1985–2020 | 766 (766) | 4,959,755 | 0.98 | 0.96 | 1.88 |
| Tmax | Spatial CV + LOO kriging | 1985–1989 | 290 (266) | 380,394 | 0.98 | 0.95 | 2.19 |
| Tmin | Spatial CV + LOO kriging | 1985–2020 | 763 (757) | 4,902,563 | 0.95 | 0.88 | 2.51 |
| Tmin | Spatial CV + LOO kriging | 1985–1989 | 290 (265) | 370,995 | 0.94 | 0.85 | 2.82 |

Active stations have at least one valid day in the period; scored stations have at least 365 valid scored days. Fewer stations reported in 1985–1989, and the temperature models (fitted 1990–2020) are applied to these years under a stationarity assumption.

## Station-anomaly correction

Over 1985–2020 the correction lowered RMSE from 2.09 to 1.88 °C (Tmax) and from 2.74 to 2.51 °C (Tmin). Removing stations with fewer than 1, 3 or 5 years of valid reference-period data from the kriging input made the leave-one-out RMSE slightly worse in every case (at most 0.0023 °C pooled), so all stations are kept. Standardised errors have a standard deviation of 1.37 (Tmax) and 1.33 (Tmin); the kriging variance is therefore not released as an uncertainty estimate.
