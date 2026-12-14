"""Station-point ERA5-Land predictors for the temperature stations, built with the functions of temperature_era5land_predictors.py
(same sampler and observation-day window as the gridded production). One parquet file per month; finished months are skipped.
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import os, sys, gc, json, time, shutil, tempfile, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr

ROOT = Path(DATA_ROOT + '')
EXP = ROOT / 'temperature' / 'stations'
OUT = EXP / 'station_predictors'                       # predictors_YYYY_MM.parquet
GRIB = ROOT / 'ERA5_Land' / 'hourly_predictors_grib_1990_2025'
PROD = EXP / 'temperature_era5land_predictors.py'
YEARS = range(1990, 2021)                                # 1990-2020
OUT.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location('prod', str(PROD)); prod = importlib.util.module_from_spec(spec); spec.loader.exec_module(prod)
print('production module loaded; dynamic features:', len(prod.DYNAMIC_FEATURES))

st = pd.read_csv(EXP / 'canonical_temperature_stations_expanded_1990_2020.csv')
st = st[st.canonical_ok].reset_index(drop=True)
LAT = st.lat.values.astype('float64'); LON = st.lon.values.astype('float64'); SID = st.station_id.values
print('stations:', len(st))

# ---------- static: ERA5-Land elevation at stations with the production sampler and geopotential file
topo_out = EXP / 'station_terrain_predictors.parquet'
if not topo_out.exists():
    geo = ROOT / 'ERA5_Land' / 'statics' / 'geo.area-subset.43.65.24.40.nc'
    z = xr.open_dataset(geo)
    zz = np.asarray(z['z'].squeeze().values, dtype=np.float64)
    smp = prod.BilinearSampler(np.asarray(z['latitude'].values, 'float64'), np.asarray(z['longitude'].values, 'float64'), LAT, LON, None)
    e5 = (smp.sample(zz) / 9.80665).astype('float32')
    tp = pd.read_parquet(EXP / 'terrain_predictors_stations_buffer30km.parquet').set_index('station_id').loc[SID].reset_index()
    tp['era5land_elevation_m'] = e5
    tp['dem1km_minus_era5land_elevation_m'] = tp.elevation_1km_m - tp.era5land_elevation_m
    tp.to_parquet(topo_out, index=False)
    print('static topo saved:', topo_out, '| NaN ERA5 elevation:', int(np.isnan(e5).sum()))

def one_month(year, month):
    out = OUT / f'predictors_{year}_{month:02d}.parquet'
    if out.exists():
        return 'skip'
    dates = prod.month_dates(year, month); py, pm = prod.previous_year_month(year, month)
    files = [prod.grib_file_for(GRIB, py, pm), prod.grib_file_for(GRIB, year, month)]
    for p in files:
        if not p.exists(): raise FileNotFoundError(p)
    tmp = Path(tempfile.mkdtemp(prefix=f'stp_{year}_{month:02d}_', dir='/content'))
    try:
        tt, day_mm, valid_mm, rad = prod.build_radiation_features(files, dates, LAT, LON, None, tmp)
        hourly = prod.build_nonrad_hourly(files, tt, LAT, LON, None, tmp)
        rows = []
        for i, d in enumerate(dates):
            f = prod.build_dynamic_day(i, pd.Timestamp(d), hourly, day_mm, valid_mm, rad)
            df = pd.DataFrame({k: np.asarray(f[k], dtype='float32') for k in prod.DYNAMIC_FEATURES})
            df.insert(0, 'date', pd.Timestamp(d)); df.insert(0, 'station_id', SID)
            rows.append(df)
        m = pd.concat(rows, ignore_index=True)
        m.to_parquet(str(out) + '.tmp', index=False); os.replace(str(out) + '.tmp', out)
        return f'{len(m)} rows'
    finally:
        shutil.rmtree(tmp, ignore_errors=True); gc.collect()

# ---------- preflight: January 2010 must reproduce the existing training predictors at the 164 stations
pre = OUT / 'PREFLIGHT_2010_01_PASS.json'
if not pre.exists():
    one_month(2010, 1)
    new = pd.read_parquet(OUT / 'predictors_2010_01.parquet')
    mp = ROOT / 'temperature/downscaling_004/model_data_synoptic_canonical_qc/temperature_model_master_1990_2016_qc.parquet'
    cols = ['station_id', 'date'] + [k for k in prod.DYNAMIC_FEATURES]
    old = pd.read_parquet(mp, columns=cols)
    old['date'] = pd.to_datetime(old['date']).dt.normalize()
    old = old[(old.date >= '2010-01-01') & (old.date <= '2010-01-31')]
    j = new.merge(old, on=['station_id', 'date'], suffixes=('', '_old'))
    rep = {}
    for k in prod.DYNAMIC_FEATURES:
        if k + '_old' in j:
            d = (j[k] - j[k + '_old']).abs(); rep[k] = float(d.max())
    print('matched station-days:', len(j), '| stations:', j.station_id.nunique())
    bad = {k: v for k, v in rep.items() if v > 0.05}
    print('max |new - old| per feature (worst 10):', dict(sorted(rep.items(), key=lambda x: -x[1])[:10]))
    if len(j) == 0 or bad:
        raise SystemExit(f'PREFLIGHT FAILED - send this output. Features above 0.05: {bad}')
    pre.write_text(json.dumps({'matched_station_days': len(j), 'max_abs_diff': rep}, indent=1))
    print('PREFLIGHT PASS')

t0 = time.time()
for y in YEARS:
    for mo in range(1, 13):
        t = time.time(); r = one_month(y, mo)
        if r != 'skip': print(f'{y}-{mo:02d}: {r}, {time.time()-t:.0f} s', flush=True)
n = len(list(OUT.glob('predictors_*.parquet')))
print('ALL DONE:', n, 'of', 31 * 12, 'months in', OUT, f'({(time.time()-t0)/60:.0f} min this session)')
