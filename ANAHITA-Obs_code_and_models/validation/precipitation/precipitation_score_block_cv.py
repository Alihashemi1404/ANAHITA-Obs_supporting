"""Precipitation validation: scores the spatial-block CV predictions of the complete chain (A x monthly mass constraint)
with precipitation_scoring.py, on the station-days where both the block-CV and the leave-one-out predictions are finite.
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import sys, json
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, pandas as pd, h5py
R = Path(DATA_ROOT + '/precipitation_work'); B = R / 'BLOCK_CV'
sys.path.insert(0, str(R / 'code/eval_lib')); import precipitation_scoring as S
WET = 0.1
with h5py.File(B / 'spatial_block_cv_predictions.h5') as h:
    sid = h['station_id'][:].astype(str); dates = pd.DatetimeIndex(pd.to_datetime(h['date'][:].astype(str)))
    base = h['baseline_block_cv_mm'][:]; qmvr = h['qm_vr_block_cv_mm'][:]; wetc = h['predicted_wet_block_cv'][:]
    hyb = h['hybrid_block_cv_mm'][:]; fold = h['spatial_fold'][:].astype(int); ntd = h['nearest_training_distance_km'][:]
with h5py.File(R / 'inputs/precipitation_station_daily_1985_2020.h5') as f:
    d0 = pd.to_datetime(np.char.strip(f['date'][:].astype(str))); assert list(f['station_id'][:].astype(str)) == list(sid)
    k = (d0 >= '1985-01-01') & (d0 <= '2020-12-31'); obs = f['precipitation_mm'][:][k]; assert (d0[k] == dates).all()
with h5py.File(R / 'eval/loo_full_chain_daily_1985_2020.h5') as f:
    assert list(f['station_id'][:].astype(str)) == list(sid); loo = f['pred_full_chain_mm'][:]; loo_base = f['pred_baseline_ok_mm'][:]
year = dates.year.to_numpy(); month = dates.month.to_numpy(); tblk = np.digitize(year, [1991, 1997, 2003, 2009, 2015])
nym = 432; ym = (year - 1985) * 12 + month - 1
par = pd.read_csv(B / 'spatial_block_cv_nested_parameters.csv')
assert len(par) == fold.max() * 0 + 5 * 6 * 12, len(par)
def grid(col):
    g = np.full((5, 6, 12), np.nan); g[par.spatial_fold, par.temporal_block, par.month - 1] = par[col]; return g
BW, TF, Q0, Q1 = (grid(c)[fold[None, :], tblk[:, None], month[:, None] - 1] for c in ('blend_weight', 'tail_factor', 'tail_q_start_mm', 'tail_q_full_mm'))
def tail(x):
    ramp = np.clip((x - Q0) / np.where(Q1 > Q0, Q1 - Q0, np.inf), 0, 1); return x * (1 + ramp * (TF - 1))
def log_blend(b, vr, w):
    b = np.maximum(b, WET); vr = np.where(vr >= WET, vr, b)
    return np.maximum(np.expm1((1 - w) * np.log1p(b) + w * np.log1p(vr)), WET)
wet = wetc == 1
with np.errstate(invalid='ignore'):
    A = np.where(wet, tail(log_blend(base, qmvr, BW)), 0.0).astype(np.float32)
A[~np.isfinite(base) | (wetc == 255)] = np.nan
valid = np.isfinite(obs) & np.isfinite(base) & np.isfinite(A) & np.isfinite(hyb)
def msum(a, m):
    out = np.zeros((nym, a.shape[1])); np.add.at(out, ym, np.where(m, a, 0.0)); return out
mb = msum(base, valid); ma = msum(A, valid)
ratio = mb / np.where(ma > 0, ma, 1)
f = np.where(ma > 0, np.clip(ratio, 0.3, 3.0), 1.0)
blk = (A * f[ym]).astype(np.float32); blk[~valid] = np.nan
flag = np.zeros((nym, len(sid)), np.uint8); flag[(ma > 0) & (ratio < 0.3)] = 1; flag[(ma > 0) & (ratio > 3)] = 2; flag[(ma <= 0) & (mb > 0)] = 3
has = (ma > 0) | (mb > 0)
diag = dict(unplaced_mass_pct=float(100 * mb[(ma <= 0) & (mb > 0)].sum() / mb.sum()),
            flag_pct_of_wet_cell_months={int(k): float(100 * ((flag == k) & has).sum() / has.sum()) for k in range(4)},
            median_nearest_training_distance_km=float(np.nanmedian(ntd)), n_stations=int(len(sid)))
# scoring frame, 1990-2018, common station-days
ok = np.isfinite(obs) & np.isfinite(loo) & np.isfinite(blk) & np.isfinite(base) 
T, J = np.nonzero(ok)
df = pd.DataFrame(dict(station_id=sid[J], date=dates[T], obs=obs[T, J].astype(float), loo_full=loo[T, J].astype(float),
                       block_full=blk[T, J].astype(float), block_baseline=base[T, J].astype(float), block_unconstrained=hyb[T, J].astype(float)))
df['year'] = df.date.dt.year; df['month'] = df.date.dt.month
M = ['loo_full', 'block_full', 'block_baseline', 'block_unconstrained']
def extra(g, m):
    st = S.station_kge(g.station_id.to_numpy(), g.obs.to_numpy(float), g[m].to_numpy(float), 365)
    return dict(n_stations_kge_lt0=int((st.kge < 0).sum()), total_ratio=float(g[m].sum() / g.obs.sum()))
rows = [dict(subset='all', **S.core(df, m), **extra(df, m)) for m in M]
dc = pd.cut(pd.Series(ntd, index=sid), [50, 75, 100, 150, np.inf], right=False, labels=['50-75 km', '75-100 km', '100-150 km', '>=150 km'])
df['dist_class'] = dc.reindex(df.station_id).to_numpy()
for lev, g in df.groupby('dist_class', observed=True):
    for m in ('loo_full', 'block_full'): rows.append(dict(subset=f'nearest_training {lev}', **S.core(g, m, full=False), **extra(g, m)))
sc = pd.DataFrame(rows); sc.to_csv(B / 'block_cv_designB_scorecard_1985_2020.csv', index=False)
Kl = S.station_kge(df.station_id.to_numpy(), df.obs.to_numpy(float), df.loo_full.to_numpy(float), 365)
Kb = S.station_kge(df.station_id.to_numpy(), df.obs.to_numpy(float), df.block_full.to_numpy(float), 365)
pst = Kb.join(Kl, rsuffix='_loo'); pst['nearest_training_km'] = pd.Series(ntd, index=sid).reindex(pst.index); pst['fold'] = pd.Series(fold, index=sid).reindex(pst.index)
pst.to_csv(B / 'block_cv_designB_per_station_1985_2020.csv')
diag['n_station_days_scored'] = int(len(df)); diag['n_stations_scored'] = int(df.station_id.nunique())
dk = (pst.kge - pst.kge_loo).dropna(); diag['paired_dKGE_block_minus_loo'] = dict(median=float(dk.median()), p05=float(dk.quantile(.05)), p95=float(dk.quantile(.95)), share_block_better_pct=float(100 * (dk > 0).mean()))
json.dump(diag, open(B / 'block_cv_designB_diagnostics.json', 'w'), indent=2)
with h5py.File(B / 'block_cv_designB_daily_1985_2020.h5', 'w') as h:
    h['date'] = np.array([x.strftime('%Y-%m-%d') for x in dates], dtype='S10'); h['station_id'] = sid.astype('S40')
    h.create_dataset('pred_full_chain_block_cv_mm', data=blk, compression='gzip', compression_opts=4, chunks=(13149, 16))
    h['monthly_scale_factor'] = f.astype(np.float32); h['monthly_flag'] = flag; h['valid'] = valid.astype(np.uint8)
pd.set_option('display.width', 250)
print(sc[['subset', 'method'] + [c for c in ['n_stations_kge', 'kge_st_median', 'kge_pooled', 'r_pooled', 'alpha_pooled', 'beta_pooled', 'monthly_kge_st_median', 'annual_kge_st_median', 'freq_bias_1_pct', 'csi_1', 'p99_ratio_wet1', 'n_stations_kge_lt0', 'total_ratio'] if c in sc]].round(4).to_string())
print(json.dumps(diag, indent=1))
