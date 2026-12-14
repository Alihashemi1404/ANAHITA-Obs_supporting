"""Regression stage of the daily 0.04-degree Tmax/Tmin grid: ERA5-Land predictors with temperature_era5land_predictors.py,
frozen Tmax (CatBoost) and Tmin (ridge) models, terrain-based Tmin constraint (bounds from the 766 training stations, |z| > 3)
with a 3-cell taper (w = 1 - d/4) and Tmin <= Tmax. One int16 file per variable and year. Years: START_YEAR..END_YEAR.
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import os, sys, json, gc, time, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
from netCDF4 import Dataset

EXP = Path(DATA_ROOT + '/temperature/stations')
spec = importlib.util.spec_from_file_location('prod', str(EXP / 'temperature_era5land_predictors.py'))
prod = importlib.util.module_from_spec(spec); spec.loader.exec_module(prod)
import joblib
from catboost import CatBoostRegressor

START_YEAR, END_YEAR = int(os.environ.get('START_YEAR', 1990)), int(os.environ.get('END_YEAR', 2019))
L_TAPER = 3
OUTPUT_NAME = 'regression_grid_0p04deg'
SCALE = 0.01; FILL = np.int16(-32768)

# ---------------------------------------------------------------- 1. models
def load_models_final(root):
    prod.H('LOAD MODELS')
    md = EXP / 'models'
    tmax_file = md / 'tmax_catboost_1990_2020.cbm'; tmin_file = md / 'tmin_ridge_1990_2020.joblib'
    for f in (tmax_file, tmin_file):
        if not f.exists(): raise FileNotFoundError(f)
    tmax = CatBoostRegressor(); tmax.load_model(str(tmax_file))
    if list(tmax.feature_names_) != prod.FEATURES: raise RuntimeError('CatBoost feature order != locked 75-feature order')
    pipe = joblib.load(tmin_file)
    steps = dict(pipe.named_steps)
    bundle = {'features': list(prod.FEATURES), 'imputer': steps['simpleimputer'], 'scaler': steps['standardscaler'], 'model': steps['ridge']}
    imp = bundle['imputer']
    if not hasattr(imp, '_fill_dtype') and hasattr(imp, '_fit_dtype'): imp._fill_dtype = imp._fit_dtype
    if list(getattr(bundle['imputer'], 'feature_names_in_', prod.FEATURES)) != prod.FEATURES:
        raise RuntimeError('Ridge feature order != locked 75-feature order')
    print('Tmax:', tmax_file); print('Tmin:', tmin_file); print('Feature order: PASS (75 predictors)')
    return tmax, bundle, tmax_file, tmin_file, {'tmax_model_sha256': prod.sha256_file(tmax_file), 'tmin_model_sha256': prod.sha256_file(tmin_file)}

# ---------------------------------------------------------------- 2. OOD bounds from the 766 training stations
def load_bounds_final(root):
    prod.H('TMIN TOPOGRAPHIC GUARDRAIL (766 TRAINING STATIONS)')
    src = EXP / 'tmin_terrain_constraint_bounds.csv'; b = pd.read_csv(src)
    bounds = {r.feature: (float(r.station_min), float(r.station_max)) for r in b.itertuples()}
    assert list(b.feature) == list(prod.TOPO_FEATURES)
    print(b.to_string(index=False)); return bounds, b, src

# ---------------------------------------------------------------- 3. integrated taper
_E5 = []; GEO = {}
_orig_bdd = prod.build_dynamic_day
def _bdd(*a, **k):
    d = _orig_bdd(*a, **k); _E5.append(np.asarray(d['era5_tmin'], np.float32).copy()); return d
prod.build_dynamic_day = _bdd

def taper_geometry(shape, rr, cc, ood_vec):
    IN = np.zeros(shape, bool); OOD = np.zeros(shape, bool)
    IN[rr, cc] = ~ood_vec; OOD[rr, cc] = ood_vec
    dist, (NI, NJ) = ndimage.distance_transform_edt(~IN, return_indices=True)
    W = np.where(OOD, np.clip(1 - dist / (L_TAPER + 1), 0, 1), np.where(IN, 1.0, 0.0)).astype('float32')
    TAPER = OOD & (W > 0); CORE = OOD & (W == 0)
    FLAG = np.full(shape, 255, np.uint8); FLAG[IN] = 0; FLAG[TAPER] = 1; FLAG[CORE] = 2
    return dict(IN=IN, TAPER=TAPER, W=W, NI=NI, NJ=NJ, FLAG=FLAG)

_orig_pm = prod.predict_month
def _pm(dates, lat, lon, rr, cc, static_valid, static_guarded_tmin, ood, *args, **kw):
    if not GEO: GEO.update(taper_geometry((len(lat), len(lon)), rr, cc, np.asarray(ood, bool)))
    _E5.clear()
    tmax, tmin, qc = _orig_pm(dates, lat, lon, rr, cc, static_valid, static_guarded_tmin, ood, *args, **kw)
    assert len(_E5) == len(dates), 'ERA5 Tmin capture mismatch'
    IN, TAPER, W, NI, NJ = GEO['IN'], GEO['TAPER'], GEO['W'], GEO['NI'], GEO['NJ']
    caps = 0
    for k in range(len(dates)):
        e5 = np.full(tmin.shape[1:], np.nan, np.float32); e5[rr, cc] = _E5[k]
        tp, tx = tmin[k], tmax[k]
        r = np.where(IN & np.isfinite(tp) & np.isfinite(e5) & (tp < tx - 1e-6), tp - e5, 0.0)
        r = np.nan_to_num(r).astype(np.float32)
        new = np.where(TAPER & np.isfinite(e5), e5 + W * r[NI, NJ], tp)
        capped = TAPER & np.isfinite(tx) & (new > tx); caps += int(capped.sum())
        tmin[k] = np.where(capped, tx, new).astype(np.float32)
    qc['taper_tmin_capped_celldays'] = caps / max(len(dates), 1)
    return tmax, tmin, qc

prod.load_models = load_models_final
prod.load_topographic_guardrail_bounds = load_bounds_final
prod.predict_month = _pm

# ---------------------------------------------------------------- 4. light separate output files
def create_file(path, var, year, lat, lon, mask, attrs):
    dates = pd.date_range(f'{year}-01-01', f'{year}-12-31', freq='D')
    nc = Dataset(path, 'w', format='NETCDF4')
    nc.createDimension('time', len(dates)); nc.createDimension('latitude', len(lat)); nc.createDimension('longitude', len(lon))
    tv = nc.createVariable('time', 'i4', ('time',)); tv[:] = (dates - pd.Timestamp('1970-01-01')).days.values
    tv.units = 'days since 1970-01-01'; tv.calendar = 'proleptic_gregorian'; tv.standard_name = 'time'; tv.axis = 'T'
    la = nc.createVariable('latitude', 'f4', ('latitude',)); la[:] = lat; la.units = 'degrees_north'; la.standard_name = 'latitude'; la.axis = 'Y'
    lo = nc.createVariable('longitude', 'f4', ('longitude',)); lo[:] = lon; lo.units = 'degrees_east'; lo.standard_name = 'longitude'; lo.axis = 'X'
    crs = nc.createVariable('crs', 'i1'); crs.grid_mapping_name = 'latitude_longitude'; crs.epsg_code = 'EPSG:4326'
    m = nc.createVariable('iran_mask', 'u1', ('latitude', 'longitude'), zlib=True, complevel=6); m[:] = mask.astype(np.uint8)
    m.flag_values = np.array([0, 1], np.uint8); m.flag_meanings = 'outside_iran inside_iran'
    v = nc.createVariable(var, 'i2', ('time', 'latitude', 'longitude'), fill_value=FILL, zlib=True, complevel=6, shuffle=True,
                          chunksizes=(1, len(lat), len(lon)))
    v.set_auto_maskandscale(False)
    v.scale_factor = np.float32(SCALE); v.add_offset = np.float32(0.0); v.units = 'degree_Celsius'
    v.standard_name = 'air_temperature'; v.grid_mapping = 'crs'; v.coordinates = 'latitude longitude'
    v.long_name = 'daily maximum near-surface air temperature' if var == 'tmax' else 'daily minimum near-surface air temperature'
    v.cell_methods = 'time: maximum (interval: 1 day)' if var == 'tmax' else 'time: minimum (interval: 1 day)'
    v.comment = 'stored as int16 with scale_factor 0.01 (0.01 degC precision); standard readers unpack automatically'
    if var == 'tmin':
        f = nc.createVariable('tmin_guardrail_flag', 'u1', ('latitude', 'longitude'), zlib=True, complevel=6)
        f[:] = GEO['FLAG']; f.flag_values = np.array([0, 1, 2, 255], np.uint8)
        f.flag_meanings = 'in_domain taper_zone_partial_residual out_of_domain_raw_era5land outside_supported_mask'
        w = nc.createVariable('tmin_residual_weight', 'u1', ('latitude', 'longitude'), zlib=True, complevel=6, fill_value=np.uint8(255))
        w.set_auto_maskandscale(False); w.scale_factor = np.float32(0.01)
        ww = np.where(GEO['FLAG'] == 255, 255, np.round(GEO['W'] * 100)).astype(np.uint8); w[:] = ww
        w.long_name = 'weight applied to the Tmin residual (1 in domain, 0.75-0.10 in taper, 0 in core)'
    for k, val in attrs.items():
        try: setattr(nc, k, val)
        except TypeError: setattr(nc, k, str(val))
    return nc, v

def pack(a):
    out = np.full(a.shape, FILL, np.int16); ok = np.isfinite(a)
    out[ok] = np.round(a[ok] / SCALE).astype(np.int16); return out

# ---------------------------------------------------------------- main
def main():
    root = prod.detect_root(); template = prod.locate_grid_template(root, None)
    grib_dir = root / 'ERA5_Land' / 'hourly_predictors_grib_1990_2025'
    prod.audit_required_gribs(grib_dir, START_YEAR, END_YEAR)
    out = root / 'temperature' / 'downscaling_004' / OUTPUT_NAME
    for sub in ('tmax', 'tmin', 'qc'): (out / sub).mkdir(parents=True, exist_ok=True)
    lat, lon, mask, rr, cc, vlat, vlon = prod.load_canonical_grid(template)
    comp, _ = prod.connected_component_label(mask, structure=np.ones((3, 3), np.int8))
    labels = comp[rr, cc].astype(np.int32)
    tmax_model, bundle, f1, f2, hashes = prod.load_models(root)
    static_full, static_valid, terrain_file, geo_file = prod.build_static_predictors(root, lat, lon, mask, rr, cc, vlat, vlon)
    bounds, bdf, bsrc = prod.load_topographic_guardrail_bounds(root)
    sg, ood, gdf = prod.apply_static_topographic_guardrail(static_valid, bounds, bundle, z_threshold=3.0)
    GEO.update(taper_geometry(mask.shape, rr, cc, np.asarray(ood, bool)))
    shares = {k: int((GEO['FLAG'] == v).sum()) for k, v in [('in_domain', 0), ('taper', 1), ('core', 2)]}
    print('Tmin terrain domain cells:', shares); gdf.to_csv(out / 'qc' / 'tmin_guardrail_diagnostics.csv', index=False)
    pre = out / 'qc' / 'PREFLIGHT_JAN2010_PASS.json'
    if not pre.exists():
        q = prod.run_preflight_jan2010(root, grib_dir, lat, lon, rr, cc, vlat, vlon, labels, static_valid, sg, ood,
                                       tmax_model, bundle, 0.30)
        q.to_csv(out / 'qc' / 'preflight_jan2010_daily_qc.csv', index=False)
        pre.write_text(json.dumps({'status': 'PASS', **shares}))
    attrs = {
        'title': 'Iran daily 0.04-degree station-constrained Tmax/Tmin (ERA5-Land residual downscaling)',
        'Conventions': 'CF-1.8', 'spatial_resolution': '0.04 degree', 'temporal_resolution': 'daily',
        'observation_day': 'D-1 16:00 UTC to D 15:00 UTC', 'correction': 'ERA5-Land + predicted residual (obs - ERA5-Land)',
        'tmax_model': 'CatBoost, 75 predictors, 1184 trees, fitted on 766 stations 1990-2020',
        'tmin_model': 'Ridge (alpha=1), 75 predictors, fitted on 766 stations 1990-2020',
        'tmin_terrain_safeguard': 'Tmin residual not applied where terrain predictors lie outside the 766 training-station range or |z|>3; '
                                  'linear taper over 3 cells (w = 1 - d/4) from the nearest in-domain residual; Tmin <= Tmax enforced',
        'precision': '0.01 degC (int16, scale_factor 0.01)', **hashes}
    for year in range(START_YEAR, END_YEAR + 1):
        fx = out / 'tmax' / f'Iran_Tmax_0p04deg_{year}.nc'; fn = out / 'tmin' / f'Iran_Tmin_0p04deg_{year}.nc'
        if fx.exists() and fn.exists(): print('skip', year); continue
        px, pn = fx.with_suffix('.partial.nc'), fn.with_suffix('.partial.nc')
        for p in (px, pn):
            if p.exists(): p.unlink()
        t0 = time.time(); a = dict(attrs, year=year)
        ncx, vx = create_file(px, 'tmax', year, lat, lon, mask, a); ncn, vn = create_file(pn, 'tmin', year, lat, lon, mask, a)
        qcs = []
        try:
            for month in range(1, 13):
                dates, tx, tn, qc = prod.process_one_month(root, grib_dir, year, month, lat, lon, rr, cc, vlat, vlon, labels,
                                                           static_valid, sg, ood, tmax_model, bundle)
                i0 = int((dates[0] - pd.Timestamp(year=year, month=1, day=1)).days); i1 = i0 + len(dates)
                vx[i0:i1] = pack(tx); vn[i0:i1] = pack(tn); ncx.sync(); ncn.sync(); qcs.append(qc)
                del tx, tn; gc.collect()
            dq = pd.concat(qcs, ignore_index=True)
            s = prod.annual_qc_summary(year, dq); prod.validate_temperature_ranges(s)
            ncx.close(); ncn.close(); px.replace(fx); pn.replace(fn)
            dq.to_csv(out / 'qc' / f'daily_qc_{year}.csv', index=False)
            s.update(tmax_mb=fx.stat().st_size / 1e6, tmin_mb=fn.stat().st_size / 1e6, minutes=(time.time() - t0) / 60)
            (out / 'qc' / f'annual_qc_{year}.json').write_text(json.dumps(s, indent=1, default=str))
            print(f'YEAR {year} DONE: tmax {s["tmax_mb"]:.0f} MB, tmin {s["tmin_mb"]:.0f} MB, {s["minutes"]:.0f} min', flush=True)
        except Exception:
            for n in (ncx, ncn):
                try: n.close()
                except Exception: pass
            for p in (px, pn):
                if p.exists(): p.unlink()
            raise
    print('ALL DONE:', out)

if __name__ == '__main__' or os.environ.get('RUN_PRODUCTION', '1') == '1':
    main()
