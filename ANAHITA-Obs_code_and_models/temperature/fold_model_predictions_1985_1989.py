"""Out-of-fold predictions for 1985-1989: fits the five spatial-fold models exactly as train_spatial_cv_fold_models.py
(1990-2020 training rows, fold k withheld), checks that the 1990-2020 withheld rows are reproduced, and predicts the
1985-1989 station-days of the fold-k stations. Usage: python fold_model_predictions_1985_1989.py tmax|tmin OUTDIR
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import os, sys, glob, time, importlib.util
import numpy as np, pandas as pd
T = DATA_ROOT + '/temperature'
EXP = f'{T}/stations'; os.environ['EXP'] = EXP; os.environ.setdefault('NFILES', '372')
RK = f'{T}/residual_kriging_test/fits_all'
spec = importlib.util.spec_from_file_location('tr', f'{EXP}/train_temperature_models.py'); tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
v, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)

def load_new():
    files = sorted(glob.glob(f'{T}/station_predictors_1985_1989/predictors_*.parquet')); assert len(files) == 60
    X = pd.concat([pd.read_parquet(f, columns=['station_id', 'date'] + tr.DYN) for f in files], ignore_index=True)
    X['date'] = pd.to_datetime(X['date']).dt.normalize()
    st = pd.read_csv(f'{EXP}/canonical_temperature_stations_expanded_1990_2020.csv')
    st = st[st.canonical_ok][['station_id', 'station_type', 'cv_group', 'ground_elevation', 'in_original_164']]
    fo = pd.read_csv(f'{EXP}/spatial_cv_folds.csv')[['station_id', 'spatial_fold']]
    tp = pd.read_parquet(f'{EXP}/station_terrain_predictors.parquet')[['station_id'] + tr.TOPO]
    ob = pd.read_parquet(f'{T}/stations/temperature_daily_obs_expanded_1985_2020_qc.parquet', columns=['station_id', 'date', 'obs_tmax', 'obs_tmin'])
    ob['date'] = pd.to_datetime(ob['date']).dt.normalize(); ob = ob[ob.date <= '1989-12-31']
    d = (ob.merge(st, on='station_id', how='inner').merge(fo, on='station_id', how='left', validate='m:1')
           .merge(tp, on='station_id', how='left', validate='m:1').merge(X, on=['station_id', 'date'], how='inner', validate='1:1'))
    for c in tr.FEAT: d[c] = d[c].astype('float32')
    return d

d = tr.load(); y = f'obs_{v}'
dv = d[d[y].notna() & d[f'era5_{v}'].notna()].copy(); dv['resid'] = dv[y] - dv[f'era5_{v}']
dn = load_new(); dn = dn[dn[y].notna() & dn[f'era5_{v}'].notna()].copy()
print(v, 'train rows', len(dv), 'new rows 1985-89', len(dn), 'stations', dn.station_id.nunique(), flush=True)
for k in range(1, 6):
    out = f'{OUT}/{v}_fold{k}_oof.parquet'
    if os.path.exists(out): print('skip', out, flush=True); continue
    t0 = time.time(); tr_ = dv[dv.spatial_fold != k]
    m = tr.fit(v, tr.model(v), tr_[tr.FEAT], tr_.resid, tr.weights(tr_.station_id))
    # (1) reproducibility on the withheld 1990-2020 rows
    w = dv[dv.spatial_fold == k]; p = (w[f'era5_{v}'].values + m.predict(w[tr.FEAT])).astype('float32')
    ref = pd.read_parquet(f'{RK}/{v}_fold{k}.parquet'); ref = ref[ref.withheld]
    a = pd.DataFrame(dict(station_id=w.station_id.values, date=w.date.values, pred_new=p)).merge(ref[['station_id', 'date', 'pred']], on=['station_id', 'date'])
    dd = np.abs(a.pred_new - a.pred)
    # (2) OOF for 1985-89
    nw = dn[dn.spatial_fold == k]; pn = (nw[f'era5_{v}'].values + m.predict(nw[tr.FEAT])).astype('float32')
    o = pd.DataFrame(dict(station_id=nw.station_id.values, date=nw.date.values, station_type=nw.station_type.values,
                          obs=nw[y].values.astype('float32'), pred=pn, withheld=True))
    o.to_parquet(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    pd.DataFrame([dict(variable=v, fold=k, n_rows_check=len(a), max_abs_diff=float(dd.max()), mean_abs_diff=float(dd.mean()),
                       rmse_diff=float(np.sqrt((dd ** 2).mean())), n_oof_1985_1989=len(o), sec=round(time.time() - t0))]).to_csv(f'{OUT}/{v}_fold{k}_check.csv', index=False)
    print(v, k, 'check n', len(a), 'max|diff|', float(dd.max()), 'mean', float(dd.mean()), 'oof rows', len(o), round(time.time() - t0), 's', flush=True)
