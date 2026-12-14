"""Precipitation validation: leave-one-out of the complete chain (baseline, occurrence-intensity hybrid and monthly mass constraint),
per-station scores (KGE, detection at 0.1 mm, quantile ratios), 1985-2020.
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import json
from pathlib import Path
import numpy as np, pandas as pd, h5py

NET = Path(DATA_ROOT + '/precip/FINAL_PRODUCTION_PRECIPITATION_NETWORK')
import os
R = Path(DATA_ROOT + '/precipitation_work')
WS = R / 'STATIC_SUPPORT/workspace'
RUN = Path(os.environ.get('LOO_RUN_DIR', str(R)))
INH5 = Path(os.environ.get('LOO_INPUT_H5', str(R / 'inputs/precipitation_station_daily_1985_2020.h5')))
LOO = RUN / 'LOO_BASELINE'
TS = RUN / 'TWO_STAGE'
VAL = NET / 'reference_validation'
OUT = Path(os.environ.get('LOO_OUT_DIR', str(R / 'eval')))

with h5py.File(TS / 'two_stage_loo_predictions.h5', 'r') as _h:
    sid = [s.decode() for s in _h['station_id'][:]]; dates = pd.DatetimeIndex(pd.to_datetime([s.decode() if isinstance(s, bytes) else s for s in _h['date'][:]]))
if (WS / 'station_ids.json').exists() and RUN == R:
    assert json.load(open(WS / 'station_ids.json')) == sid and (pd.DatetimeIndex(np.load(WS / 'dates_1985_2020.npy')) == dates).all()
year = dates.year.to_numpy(); month = dates.month.to_numpy()
blocks = np.digitize(year, [1991, 1997, 2003, 2009, 2015])
WET = 0.1; nym = 432; ym = (year - 1985) * 12 + month - 1

with h5py.File(INH5, 'r') as h5:
    src_dates = pd.DatetimeIndex(pd.to_datetime([s.decode().strip() for s in h5['date'][:]]))
    src_obs = np.asarray(h5['precipitation_mm'][:], np.float32)
    assert [s.decode() if isinstance(s, bytes) else s for s in h5['station_id'][:]] == sid
dm = (src_dates >= '1985-01-01') & (src_dates <= '2020-12-31'); obs = src_obs[dm]; del src_obs
assert (src_dates[dm] == dates).all()
with h5py.File(LOO / 'LOO_predictions_and_diagnostics.h5', 'r') as h5:
    ld = pd.DatetimeIndex(pd.to_datetime([s.decode().strip() for s in h5['date'][:]]))
    lo = np.asarray(h5['predicted_mm'][:], np.float32)
lp = lo[(ld >= '1985-01-01') & (ld <= '2020-12-31')]; del lo
with h5py.File(TS / 'two_stage_loo_predictions.h5', 'r') as h5:
    qmvr = h5['predicted_two_stage_qm_vr'][:]; wet = h5['predicted_wet'][:].astype(bool)
    assert [s.decode() for s in h5['station_id'][:]] == sid
with h5py.File(RUN / 'CROSSFIT/hybrid_crossfitted_predictions.h5', 'r') as h5:
    hyb = h5['predicted_hybrid_mm'][:]
    assert [s.decode() for s in h5['station_id'][:]] == sid

with h5py.File(RUN / 'CROSSFIT/hybrid_crossfitted_predictions.h5', 'r') as _h:
    tf = _h['tail_factor'][:]; q0 = _h['tail_q_start_mm'][:]; q1 = _h['tail_q_full_mm'][:]; bwa = _h['blend_weight'][:]
if RUN == R and (WS / 'hybrid_blend_weight.npy').exists():
    assert np.array_equal(np.load(WS / 'hybrid_blend_weight.npy'), bwa) and np.array_equal(np.load(WS / 'hybrid_tail_factor.npy'), tf)
TF = tf[blocks, month - 1][:, None]; Q0 = q0[blocks, month - 1][:, None]
Q1 = q1[blocks, month - 1][:, None]; BW = bwa[blocks, month - 1][:, None]

def tail(x):
    ramp = np.clip((x - Q0) / np.where(Q1 > Q0, Q1 - Q0, np.inf), 0, 1)
    return x * (1 + ramp * (TF - 1))
def log_blend(b, vr, w):
    b = np.maximum(b, WET); vr = np.where(vr >= WET, vr, b)
    return np.maximum(np.expm1((1 - w) * np.log1p(b) + w * np.log1p(vr)), WET)

base = lp.astype(np.float32); base[~np.isfinite(lp)] = np.nan
with np.errstate(invalid='ignore'):
    A = np.where(wet, tail(log_blend(base, qmvr, BW)), 0.0).astype(np.float32)
A[~np.isfinite(base)] = np.nan
valid = np.isfinite(obs) & np.isfinite(base) & np.isfinite(A) & np.isfinite(hyb)

def msum(a, m):
    out = np.zeros((nym, a.shape[1])); np.add.at(out, ym, np.where(m, a, 0.0)); return out
mb = msum(base, valid); ma = msum(A, valid)
f = np.where(ma > 0, np.clip(mb / np.where(ma > 0, ma, 1), 0.3, 3.0), 1.0)
B_final = (A * f[ym]).astype(np.float32)
flag = np.zeros((nym, len(sid)), np.uint8)
flag[(ma > 0) & (mb / np.where(ma > 0, ma, 1) < 0.3)] = 1; flag[(ma > 0) & (mb / np.where(ma > 0, ma, 1) > 3)] = 2
flag[(ma <= 0) & (mb > 0)] = 3
unplaced = 100 * mb[(ma <= 0) & (mb > 0)].sum() / mb.sum()

def kge(o, p):
    r = np.corrcoef(o, p)[0, 1]; return 1 - np.sqrt((r - 1) ** 2 + (p.std() / o.std() - 1) ** 2 + (p.mean() / o.mean() - 1) ** 2), r
def evaluate(P, name):
    rows = []
    for j in range(P.shape[1]):
        m = valid[:, j]; o = obs[m, j].astype(float); p = P[m, j].astype(float)
        if m.sum() < 1000 or o.sum() <= 0: continue
        k, r = kge(o, p); ow = o >= WET; pw = p >= WET
        h = (ow & pw).sum(); mi = (ow & ~pw).sum(); fa = (~ow & pw).sum()
        mo = pd.Series(o, index=dates[m]).resample('MS').agg(['sum', 'count']); mp = pd.Series(p, index=dates[m]).resample('MS').sum()
        ok = mo['count'] >= 27
        km, rm = kge(mo.loc[ok, 'sum'].values, mp[ok].values) if ok.sum() > 24 else (np.nan, np.nan)
        rows.append(dict(station=sid[j], bias=p.sum() / o.sum() - 1, freq_bias=pw.mean() / max(ow.mean(), 1e-9),
            pod=h / max(h + mi, 1), far=fa / max(h + fa, 1), csi=h / max(h + mi + fa, 1), r_daily=r, kge_daily=k,
            r_monthly=rm, kge_monthly=km,
            p95_ratio=np.percentile(p[pw], 95) / np.percentile(o[ow], 95) if pw.sum() > 20 else np.nan,
            p99_ratio=np.percentile(p[pw], 99) / np.percentile(o[ow], 99) if pw.sum() > 20 else np.nan,
            annmax_ratio=pd.Series(p, index=dates[m]).resample('YE').max().mean() / pd.Series(o, index=dates[m]).resample('YE').max().mean(),
            obs_total=o.sum(), pred_total=p.sum()))
    d = pd.DataFrame(rows).set_index('station'); d['variant'] = name; return d

EV = {'hybrid unscaled (LOO)': evaluate(hyb, 'hybrid unscaled (LOO)'), 'B: A + mass (LOO)': evaluate(B_final, 'B: A + mass (LOO)'),
      'baseline (LOO)': evaluate(base, 'baseline (LOO)')}
rows = []
for k, d in EV.items():
    rows.append(dict(variant=k, n_stations=len(d), national_bias_pct=100 * (d.pred_total.sum() / d.obs_total.sum() - 1),
        median_station_bias_pct=100 * d.bias.median(), median_freq_bias=d.freq_bias.median(), median_pod=d.pod.median(), median_far=d.far.median(), median_csi=d.csi.median(),
        median_r_daily=d.r_daily.median(), median_kge_daily=d.kge_daily.median(), median_r_monthly=d.r_monthly.median(), median_kge_monthly=d.kge_monthly.median(),
        median_p95_ratio=d.p95_ratio.median(), median_p99_ratio=d.p99_ratio.median(), median_annmax_ratio=d.annmax_ratio.median()))
    d.to_csv(OUT / f"strict_LOO_per_station_{k.split(' ')[0].replace(':', '')}.csv")
ver = pd.DataFrame(rows); ver.to_csv(OUT / 'loo_full_chain_summary.csv', index=False)
pd.set_option('display.width', 250); print(ver.T.to_string())
print('unplaced baseline mass % (flag 3):', unplaced, ' flag fractions:', {k: float((flag == k).mean()) for k in range(4)})
with h5py.File(OUT / 'loo_full_chain_daily_1985_2020.h5', 'w') as h5:
    h5['date'] = np.array([d.strftime('%Y-%m-%d') for d in dates], dtype='S10'); h5['station_id'] = np.array(sid, dtype='S40')
    for nm, arr in [('pred_full_chain_mm', B_final), ('pred_designA_unscaled_mm', A), ('pred_baseline_ok_mm', base), ('pred_hybrid_crossfit_unscaled_mm', hyb)]:
        h5.create_dataset(nm, data=arr, compression='gzip', compression_opts=4, chunks=(13149, 16))
    h5['valid_strict_loo'] = valid.astype(np.uint8); h5['monthly_scale_factor'] = f.astype(np.float32); h5['monthly_flag'] = flag
    h5.attrs['note'] = 'Leave-one-out of the complete chain. valid_strict_loo = finite observation & baseline & A & unscaled hybrid.'
