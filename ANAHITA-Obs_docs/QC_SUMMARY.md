# ANAHITA-Obs quality control of station data

Station observations come from the Iran Water Resources Management Company (TAMAB; rain gauges) and the Iran Meteorological Organization (IRIMO; synoptic and climatological stations). Quality control (QC) marks doubtful values as missing; it does not change the remaining values. The same QC was applied to the whole record, 1985–2020. The station observations themselves are not redistributed.

## Precipitation (2,687 stations: 2,335 TAMAB gauges, 352 IRIMO synoptic stations; 23,321,139 valid station-days)

- **Co-located sites.** A TAMAB gauge and an IRIMO synoptic station less than 1 km apart form one site (40 sites). The primary series is the member with the most valid days (ties: the gauge); the other member fills only days on which the primary series is missing, and only if the two series agree closely on their common days. Values of the same day are never averaged. Exact duplicate records within one network are reduced to the most complete record.
- **Coordinates.** Station coordinates are checked against DEM elevation and against the agreement of each series with its neighbours.
- **Dates.** Each series is checked for date alignment against neighbouring stations and independent IRIMO sub-daily reports, including day–month transpositions and one-day shifts.
- **Neighbour tests.** Months of zeros while neighbours are wet, zeros on regionally wet days, and multi-day totals reported on a single day.
- **Value tests.** Isolated spikes, implausibly high values, accumulations, anomalous zeros, duplicated series, and annual totals inconsistent with neighbouring stations.
- **Ambiguous records** are set to missing.
- **Minimum record.** At least 18 months of valid data. Neighbour statistics use the whole record.
- **Daily totals of synoptic stations.** 1985–2018: observation-day definition of the IRIMO synoptic archive. 2019–2020: sum of the amounts reported at 00, 06, 12 and 18 UTC on day D, accepted when the 06 and 12 UTC reports exist. Where both sources exist (2014–2018), totals built this way equal the archive totals (volume ratio 1.004; 99.3 % of wet days identical within 0.05 mm).
- **Recording resolution.** TAMAB gauges report in steps of about 0.5 mm; synoptic values are stored to 0.01 mm. The production wet/dry threshold is 0.1 mm; all wet-day statistics use 1 mm.

## Temperature (766 stations: 397 IRIMO synoptic, 369 IRIMO climatological; 763 with a valid Tmin record)

- **Daily extremes.** For the stations of the harmonised synoptic archive, Tmax is the higher of the maximum temperatures reported at 03:00 and 15:00 UTC, and Tmin the lower of the minimum temperatures at those times (one report used when only one is valid). Other stations use daily extremes of the IRIMO provincial archive (to June 2017) and the national daily archive (afterwards); the two archives agree on 99–100 % of overlapping days.
- **Co-located stations.** Where a climatological and a synoptic station share a site (within 1.5 km, or the same name within 5 km), the synoptic record is used.
- **Value tests.** Physically implausible values; Tmin above Tmax; diurnal range above 35 °C; runs of seven or more identical values.
- **Neighbour tests.** Values departing strongly from up to 10 neighbours within 150 km (residual > 8 °C, or z > 5 with residual > 5 °C); station-months with a mean neighbour residual above 3 °C; station-years that match their neighbours best at a one-day lag. Climatological stations follow the same daily alignment as synoptic stations.
- **Station tests.** At least 365 valid days; stations whose reported elevation differs from the DEM by more than 300 m are not used; stations without an ERA5-Land value (islands and two coastal sites) are not used.
- **Kriging input.** Station-days whose anomaly differs from its leave-one-out kriging estimate by more than four kriging standard deviations are excluded from the station-anomaly kriging input (not from evaluation).

## Gridded products

- Precipitation: independent decoding of all 36 files with netCDF4 and xarray gives identical values; time coordinates, dimensions, masks and value ranges pass checks; every mask cell has a value on every day.
- Temperature: 97,557 supported cells every day, 12 permanently unsupported mask cells, no missing supported cell-day, and no Tmin > Tmax after the consistency rule. Production stops when required hourly ERA5-Land inputs are missing or annual checks fail. Model and output files are tracked with SHA-256 checksums.

The original series were not homogenised for long-term trend analysis.
