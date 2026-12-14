"""Shared functions of the station-anomaly kriging (simple kriging, mean 0; 20 nearest stations within 300 km; correction 0 beyond),
anomaly construction and leave-one-out evaluation.
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import numpy as np, pandas as pd, json, glob
T = DATA_ROOT + '/temperature'
KRIG = f'{T}/anomaly_kriging'; RK = f'{T}/residual_kriging_test/fits_all'; EXP = f'{T}/stations'
WS = DATA_ROOT + '/temperature_work'
NN, RMAX, NCAND = 20, 300.0, 150
st = pd.read_csv(f'{EXP}/canonical_temperature_stations_expanded_1990_2020.csv'); st = st[st.canonical_ok].set_index('station_id')
VG_SCREEN = json.load(open(f'{KRIG}/anomaly_variograms_unscreened.json'))
VG_FINAL = json.load(open(f'{KRIG}/anomaly_variograms.json'))  # final variograms (production + final LOO)
DALL = pd.date_range('1985-01-01', '2020-12-31'); D9019 = pd.date_range('1990-01-01', '2019-12-31')
def pxy(lat, lon): return np.c_[(lon - 53.5) * 111.32 * np.cos(np.radians(32.5)), (lat - 32.5) * 110.57]

def krige_day(Xt, Xn_all, an, c0, c1, a, excl=None):
    D = np.sqrt(((Xt[:, None] - Xn_all[None]) ** 2).sum(-1)); D[:, ~np.isfinite(an)] = np.inf
    if excl is not None: D[np.arange(len(Xt)), excl] = np.inf
    nb = np.argpartition(D, NN, 1)[:, :NN] if D.shape[1] > NN else np.argsort(D, 1)
    dn = np.take_along_axis(D, nb, 1); ok = dn <= RMAX
    Xn = Xn_all[nb]; Dnn = np.sqrt(((Xn[:, :, None] - Xn[:, None]) ** 2).sum(-1))
    C = c1 * np.exp(-Dnn / a); C = np.where(ok[:, :, None] & ok[:, None, :], C, 0.0)
    ii = np.arange(nb.shape[1]); C[:, ii, ii] = np.where(ok, c0 + c1, 1.0)
    c = np.where(ok, c1 * np.exp(-np.where(ok, dn, 0) / a), 0.0)
    w = np.linalg.solve(C, c[..., None])[..., 0]
    est = (w * np.where(ok, an[nb], 0)).sum(1); var = (c0 + c1) - (w * c).sum(1)
    return est.astype(np.float32), var.astype(np.float32), ok.sum(1)

def krige_cells(Xc, cand, dcand, Xs, a_day, c0, c1, a):
    av = np.isfinite(a_day)[cand] & (dcand <= RMAX)
    sel = av & (np.cumsum(av, 1) <= NN)
    order = np.argsort(~sel, axis=1, kind='stable')[:, :NN]
    ok = np.take_along_axis(sel, order, 1); nb = np.take_along_axis(cand, order, 1); dn = np.take_along_axis(dcand, order, 1)
    Xn = Xs[nb]; Dnn = np.sqrt(((Xn[:, :, None] - Xn[:, None]) ** 2).sum(-1))
    C = np.where(ok[:, :, None] & ok[:, None, :], c1 * np.exp(-Dnn / a), 0.0); ii = np.arange(NN); C[:, ii, ii] = np.where(ok, c0 + c1, 1.0)
    c = np.where(ok, c1 * np.exp(-dn / a), 0.0); w = np.linalg.solve(C, c[..., None])[..., 0]
    return (w * np.where(ok, a_day[nb], 0)).sum(1).astype(np.float32), ok.sum(1)

def loo_days(A, X, O, P, dates, vg, tidx):
    """temperature_anomaly_variograms.py day loop for day indices tidx; returns K, V, N rows for those days."""
    K = np.zeros((len(tidx), A.shape[1]), np.float32); Vv = np.full_like(K, np.nan); N = np.zeros(K.shape, np.int16)
    for r, t in enumerate(tidx):
        tg = np.flatnonzero(np.isfinite(O[t]) & np.isfinite(P[t]))
        if len(tg) == 0: continue
        c0, c1, a = vg[str(dates[t].month)]
        e, s2, n = krige_day(X[tg], X, A[t], c0, c1, a, excl=tg); K[r, tg] = e; Vv[r, tg] = s2; N[r, tg] = n
    return K, Vv, N

def build(v):
    """O, P (obs, OOF prediction) on 1985-2020 for the station network (ids of loo_{v}_arrays)."""
    z = np.load(f'{KRIG}/loo_{v}_arrays.npz', allow_pickle=True); ids = z['ids']; typ = z['typ']
    O = np.full((len(DALL), len(ids)), np.nan, np.float32); P = O.copy(); i0 = DALL.get_indexer(D9019)
    O[i0] = z['O']; P[i0] = z['P']
    new = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{WS}/oof/{v}_fold*_oof.parquet'))])
    f20 = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{RK}/{v}_fold*.parquet'))]); f20 = f20[f20.withheld & (f20.date >= '2020-01-01')]
    for d in (new, f20):
        d = d[d.station_id.isin(ids)]; si = pd.Index(ids).get_indexer(d.station_id); ti = DALL.get_indexer(pd.to_datetime(d.date))
        assert (si >= 0).all() and (ti >= 0).all() and not d.duplicated(['station_id', 'date']).any()
        O[ti, si] = d.obs.values; P[ti, si] = d.pred.values
    X = pxy(st.loc[ids, 'lat'].values, st.loc[ids, 'lon'].values)
    R = O - P; mu = np.nanmean(R[i0], 0)
    nvalid = np.isfinite(R[i0]).sum(0)
    return ids, typ, X, O, P, mu, nvalid
