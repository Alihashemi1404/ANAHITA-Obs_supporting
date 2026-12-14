"""Fits the temperature residual models (Tmax: CatBoost, 1,184 trees, depth 8, learning rate 0.03; Tmin: ridge, alpha = 1,
median imputation + standardisation) with 75 predictors and equal weight per station, 1990-2020:
five-fold spatial CV (out-of-fold predictions) and the production fit on all 766 stations.
Run:  python train_temperature_models.py tmax tmin   (EXP = folder of the inputs)
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import os, sys, json, time, glob
from pathlib import Path
import numpy as np, pandas as pd

EXP = Path(os.environ.get('EXP', DATA_ROOT + '/temperature/stations'))
FITS = EXP / 'fits'; MODELS = EXP / 'models'
FITS.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
THREADS = int(os.environ.get('THREADS', os.cpu_count()))
WEIGHT = os.environ.get('WEIGHT', 'station_equal')          # 'station_equal' or 'none'
PROD_Y0, PROD_Y1 = 1990, 2020

DYN = """doy_sin doy_cos daylight_hours night_hours era5_tmax era5_tmin era5_tmean era5_dtr t2m_day_mean t2m_night_mean dewpoint_mean dewpoint_min dewpoint_max dewpoint_day_mean dewpoint_night_mean dewpoint_depression_mean dewpoint_depression_day_mean dewpoint_depression_night_mean rh_mean rh_min rh_max rh_day_mean rh_night_mean vpd_mean vpd_max vpd_day_mean vpd_night_mean skin_tmax skin_tmin skin_tmean skin_dtr skin_day_mean skin_night_mean wind_mean wind_max wind_day_mean wind_night_mean u10_mean v10_mean solar_daily_mj solar_day_mj solar_day_mean_wm2 solar_peak_wm2 thermal_daily_mj thermal_mean_wm2 thermal_day_mj thermal_night_mj thermal_day_mean_wm2 thermal_night_mean_wm2 soil_moisture_mean soil_moisture_min soil_moisture_max snow_cover_mean snow_cover_max swe_mean swe_max albedo_mean albedo_day_mean pressure_mean_pa pressure_range_pa""".split()
TOPO = "elevation_1km_m era5land_elevation_m dem1km_minus_era5land_elevation_m slope_deg northness eastness tpi_5km_m relief_5km_m elev_sd_5km_m tpi_15km_m relief_15km_m elev_sd_15km_m tpi_30km_m relief_30km_m elev_sd_30km_m".split()
FEAT = DYN + TOPO; assert len(FEAT) == 75   # same order as the 164-station models

def load():
    files = sorted(glob.glob(str(EXP / 'station_predictors' / 'predictors_*.parquet')))
    assert len(files) == int(os.environ.get('NFILES', 372)), f'expected NFILES monthly predictor files, found {len(files)}'
    X = pd.concat([pd.read_parquet(f, columns=['station_id', 'date'] + DYN) for f in files], ignore_index=True)
    X['date'] = pd.to_datetime(X['date']).dt.normalize()
    st = pd.read_csv(EXP / 'canonical_temperature_stations_expanded_1990_2020.csv')
    st = st[st.canonical_ok][['station_id', 'station_type', 'cv_group', 'ground_elevation', 'in_original_164']]
    fo = pd.read_csv(EXP / 'spatial_cv_folds.csv')[['station_id', 'spatial_fold']]
    tp = pd.read_parquet(EXP / 'station_terrain_predictors.parquet')[['station_id'] + TOPO]
    ob = pd.read_parquet(EXP / 'temperature_daily_obs_expanded_1990_2020_qc.parquet', columns=['station_id', 'date', 'obs_tmax', 'obs_tmin'])
    ob['date'] = pd.to_datetime(ob['date']).dt.normalize()
    d = (ob.merge(st, on='station_id', how='inner').merge(fo, on='station_id', how='left', validate='m:1')
           .merge(tp, on='station_id', how='left', validate='m:1').merge(X, on=['station_id', 'date'], how='inner', validate='1:1'))
    assert d.spatial_fold.notna().all() and d[TOPO].notna().all().all(), 'missing folds/topo'
    d['year'] = d.date.dt.year; d['month'] = d.date.dt.month
    d['split'] = np.select([d.year <= 2004, d.year <= 2009, d.year <= 2016], ['TRAIN', 'VALIDATION', 'TEST'], 'POST2016')
    for c in FEAT: d[c] = d[c].astype('float32')
    print('rows', len(d), '| stations', d.station_id.nunique(), '| by split', d.split.value_counts().to_dict(), flush=True)
    return d

def model(v):
    if v == 'tmax':
        from catboost import CatBoostRegressor
        return CatBoostRegressor(loss_function='RMSE', learning_rate=0.03, depth=8, l2_leaf_reg=5, bootstrap_type='Bernoulli',
                                 subsample=0.85, rsm=0.85, iterations=1184, random_seed=42, thread_count=THREADS,
                                 verbose=0, allow_writing_files=False)
    from sklearn.pipeline import make_pipeline; from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import Ridge
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=1.0))

def weights(sid):
    if WEIGHT == 'none': return None
    n = sid.map(sid.value_counts()).to_numpy('float64'); w = 1.0 / n
    return w / w.mean()                                   # each station carries equal total weight

def fit(v, m, Xtr, ytr, w):
    if w is None: m.fit(Xtr, ytr)
    elif v == 'tmax': m.fit(Xtr, ytr, sample_weight=w)
    else: m.fit(Xtr, ytr, ridge__sample_weight=w)
    return m

def jobs(d):
    yr = d.year; sp = d.split; f = d.spatial_fold
    J = [('PRODUCTION', (yr >= PROD_Y0) & (yr <= PROD_Y1), None, None)]
    J += [(f'CV{k}', (sp == 'TRAIN') & (f != k), (sp == 'TRAIN') & (f == k), 'SPATIAL_CV_TRAIN') for k in range(1, 6)]
    J += [('VALIDATION', sp == 'TRAIN', sp == 'VALIDATION', 'VALIDATION'),
          ('TEST', sp.isin(['TRAIN', 'VALIDATION']), sp == 'TEST', 'TEST'),
          ('POST2016', yr <= 2016, yr >= 2017, 'POST2016')]
    J += [(f'CVALL{k}', f != k, f == k, 'SPATIAL_CV_ALL') for k in range(1, 6)]   # unseen stations, all years
    return J

def score(o):
    e0 = o.era5 - o.obs; e1 = o['corr'] - o.obs
    return pd.Series(dict(n=len(o), stations=o.station_id.nunique(),
        rmse_era5=np.sqrt((e0**2).mean()), rmse=np.sqrt((e1**2).mean()), mae=e1.abs().mean(), bias=e1.mean(),
        r=np.corrcoef(o['corr'], o.obs)[0, 1], bias_era5=e0.mean()))

def main(vars_):
    d = load(); log = {}
    for v in vars_:
        y = f'obs_{v}'; ok = d[y].notna() & d[f'era5_{v}'].notna(); print(v, 'obs rows', int(d[y].notna().sum()), '| dropped (no ERA5 value)', int((d[y].notna() & ~ok).sum()), flush=True)
        dv = d[ok].copy(); dv['resid'] = dv[y] - dv[f'era5_{v}']
        for name, tr, te, es in jobs(dv):
            out = FITS / f'{v}_{name}.parquet'; mfile = MODELS / ('tmax_catboost_1990_2020.cbm' if v == 'tmax' else 'tmin_ridge_1990_2020.joblib')
            if (te is not None and out.exists()) or (te is None and mfile.exists()):
                print('skip', v, name, flush=True); continue
            if te is not None and int(te.sum()) == 0:
                print('skip (empty eval set)', v, name, flush=True); continue
            t0 = time.time(); trd = dv[tr]
            m = fit(v, model(v), trd[FEAT], trd.resid, weights(trd.station_id))
            info = dict(n_train=len(trd), n_train_stations=int(trd.station_id.nunique()), weight=WEIGHT)
            if te is None:
                if v == 'tmax': m.save_model(str(mfile))
                else:
                    import joblib; joblib.dump(m, mfile)
                if v == 'tmax':
                    pd.DataFrame({'feature': FEAT, 'importance': m.get_feature_importance()}).to_csv(MODELS / 'tmax_feature_importance.csv', index=False)
            else:
                ted = dv[te]; p = m.predict(ted[FEAT])
                o = ted[['station_id', 'date', 'year', 'month', 'split', 'station_type', 'in_original_164', 'ground_elevation',
                         'elevation_1km_m', 'dem1km_minus_era5land_elevation_m', y, f'era5_{v}']].copy()
                o.columns = ['station_id', 'date', 'year', 'month', 'split', 'station_type', 'in_original_164', 'ground_elevation',
                             'elevation_1km_m', 'delev_dem_minus_era5', 'obs', 'era5']
                o['resid_hat'] = p.astype('float32'); o['corr'] = o.era5 + o.resid_hat
                o['station_in_train'] = o.station_id.isin(set(trd.station_id)); o['eval_set'] = es; o['fit'] = name
                o.to_parquet(str(out) + '.tmp', index=False); os.replace(str(out) + '.tmp', out)
                info['n_eval'] = len(o)
            info['sec'] = round(time.time() - t0, 1); log[f'{v}_{name}'] = info; print(v, name, info, flush=True)
        # scorecard from whatever fits exist
        P = pd.concat([pd.read_parquet(f) for f in sorted(FITS.glob(f'{v}_*.parquet'))], ignore_index=True)
        sc = [P.groupby('eval_set').apply(score).assign(group='all')]
        sc.append(P.groupby(['eval_set', 'station_type']).apply(score).reset_index(1).rename(columns={'station_type': 'group'}))
        sc.append(P.groupby(['eval_set', 'station_in_train']).apply(score).reset_index(1)
                  .assign(group=lambda x: np.where(x.station_in_train, 'station_seen', 'station_unseen')).drop(columns='station_in_train'))
        sc.append(P[P.in_original_164].groupby('eval_set').apply(score).assign(group='original_164'))
        pd.concat(sc).reset_index().round(4).to_csv(EXP / f'scorecard_{v}.csv', index=False)
        print(pd.read_csv(EXP / f'scorecard_{v}.csv').to_string(), flush=True)
    json.dump(log, open(EXP / f'fit_log_{"_".join(vars_)}_{int(time.time())}.json', 'w'), indent=1)

if __name__ == '__main__':
    main(sys.argv[1:] or ['tmin', 'tmax'])
