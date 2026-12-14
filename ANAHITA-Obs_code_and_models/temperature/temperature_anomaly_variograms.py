"""Station-anomaly kriging: monthly exponential semivariograms (with nugget) fitted to the screened out-of-fold station anomalies
(station-days with |a - a_LOO| / sigma_K > 4 excluded), and leave-one-out kriging at all stations (20 nearest within 300 km).
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import numpy as np, pandas as pd, json, glob, time
from scipy.optimize import curve_fit
from scipy.stats import theilslopes
from concurrent.futures import ProcessPoolExecutor
import concurrent.futures.process as _p; _p._check_system_limits = lambda: None
RK = DATA_ROOT + '/temperature/residual_kriging_test/fits_all'
EXP = DATA_ROOT + '/temperature/stations'
NN, RMAX, HMAX, BIN, NDAYS = 20, 300.0, 400.0, 20.0, 240
st = pd.read_csv(f'{EXP}/canonical_temperature_stations_expanded_1990_2020.csv'); st = st[st.canonical_ok].set_index('station_id')
def expv(h, c0, c1, a): return c0 + c1 * (1 - np.exp(-h / a))
def load(v):
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{RK}/{v}_fold*.parquet'))]); d = d[d.withheld & (d.date <= '2019-12-31')]
    ids = np.array(sorted(d.station_id.unique())); dates = pd.date_range('1990-01-01', '2019-12-31')
    si = pd.Index(ids).get_indexer(d.station_id); ti = dates.get_indexer(d.date)
    O = np.full((len(dates), len(ids)), np.nan, np.float32); P = O.copy(); O[ti, si] = d.obs.values; P[ti, si] = d.pred.values
    typ = d.drop_duplicates('station_id').set_index('station_id').station_type.reindex(ids).values
    return ids, dates, O, P, typ
def fit_vg(A, X, dates, use, seed):
    rng = np.random.default_rng(seed); j = np.flatnonzero(use); iu = np.triu_indices(len(j), 1)
    Dt = np.sqrt(((X[j][:, None] - X[j][None]) ** 2).sum(-1))[iu]; sel = Dt < HMAX; b = (Dt[sel] // BIN).astype(int); nb = int(HMAX // BIN)
    out = {}
    for m in range(1, 13):
        num = np.zeros(nb); cnt = np.zeros(nb)
        for t in rng.choice(np.flatnonzero(dates.month == m), NDAYS, replace=False):
            r = A[t, j]; dif = (r[:, None] - r[None])[iu][sel]; ok = np.isfinite(dif)
            num += np.bincount(b[ok], 0.5 * dif[ok] ** 2, nb); cnt += np.bincount(b[ok], minlength=nb)
        h = (np.arange(nb) + 0.5) * BIN; g = num / np.maximum(cnt, 1); k = cnt > 50
        p, _ = curve_fit(expv, h[k], g[k], p0=[g[k][0] * 0.5, max(g[k].max() - g[k][0] * 0.5, 0.1), 100],
                         bounds=([0, 1e-6, 5], [50, 50, 2000]), sigma=1 / np.sqrt(cnt[k]))
        out[m] = p
    return out
def krige_day(Xt, Xn_all, an, c0, c1, a, excl=None):
    """targets Xt (T,2); candidate neighbours Xn_all (N,2) with anomaly an (N,) (nan = unavailable)."""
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
def run(job):
    v, tag = job; t0 = time.time(); ids, dates, O, P, typ = load(v); X = np.c_[(st.loc[ids, 'lon'].values - 53.5) * 111.32 * np.cos(np.radians(32.5)), (st.loc[ids, 'lat'].values - 32.5) * 110.57]
    R = O - P; A = R - np.nanmean(R, 0, keepdims=True)
    A = np.where(np.load(f'screen_flags_{v}.npy'), np.nan, A)
    use = np.ones(len(ids), bool)
    if tag == 'sens80': use[np.random.default_rng(2026).choice(len(ids), int(0.2 * len(ids)), replace=False)] = False
    vg = fit_vg(A, X, dates, use, seed=11)
    K = np.zeros_like(O); V = np.full_like(O, np.nan); N = np.zeros(O.shape, np.int16)
    for t in range(len(dates)):
        tg = np.flatnonzero(np.isfinite(O[t]) & np.isfinite(P[t]))
        if len(tg) == 0: continue
        c0, c1, a = vg[dates[t].month]
        e, s2, n = krige_day(X[tg], X, A[t], c0, c1, a, excl=tg); K[t, tg] = e; V[t, tg] = s2; N[t, tg] = n
    print(v, tag, 'done', round(time.time() - t0), 's', flush=True)
    return v, tag, ids, dates, O, P, K, V, N, typ, {m: vg[m].tolist() for m in vg}
def trend_err(E, dates, ok_days):
    yrs = dates.year.values; out = []
    for j in range(E.shape[1]):
        ys, ms = [], []
        for y in range(1990, 2020):
            m = (yrs == y); v = np.isfinite(E[m, j])
            if v.sum() >= 0.9 * m.sum(): ys.append(y); ms.append(np.nanmean(E[m, j]))
        out.append(theilslopes(ms, ys)[0] * 10 if len(ys) >= 15 else np.nan)
    return np.array(out)
def step_stat(series):
    y = np.array(series.index); s = series.values; sl, ic = theilslopes(s, y)[:2]; r = s - (ic + sl * y)
    return max(abs(r[(y >= t) & (y < t + 5)].mean() - r[(y >= t - 5) & (y < t)].mean()) for t in range(1995, 2016))
if __name__ == '__main__':
    jobs = [(v, tag) for v in ['tmax', 'tmin'] for tag in ['main', 'sens80']]
    with ProcessPoolExecutor(4) as ex: res = list(ex.map(run, jobs))
    rows, vgrows, trows, cal, ser = [], [], [], [], {}
    for v, tag, ids, dates, O, P, K, V, N, typ, vg in res:
        for m, (c0, c1, a) in vg.items(): vgrows.append(dict(variable=v, variogram_set=tag, month=m, nugget=c0, partial_sill=c1, range_km=a, nugget_fraction=c0 / (c0 + c1)))
        Q = P + K; M = np.isfinite(O) & np.isfinite(P); E0 = np.where(M, P - O, np.nan); E1 = np.where(M, Q - O, np.nan)
        for g, cols in [('all', np.ones(len(ids), bool)), ('synoptic', typ == 'synop'), ('climatological', typ == 'climat')]:
            e0, e1 = E0[:, cols], E1[:, cols]; s0 = np.sqrt(np.nanmean(e0 ** 2, 0)); s1 = np.sqrt(np.nanmean(e1 ** 2, 0)); okst = np.isfinite(s0)
            t0_, t1_ = trend_err(e0, dates, None), trend_err(e1, dates, None); tk = np.isfinite(t0_) & np.isfinite(t1_)
            rows.append(dict(variable=v, variogram_set=tag, group=g, n_stations=int(okst.sum()), n_station_days=int(np.isfinite(e0).sum()),
                rmse_reg=float(np.sqrt(np.nanmean(e0 ** 2))), rmse_final=float(np.sqrt(np.nanmean(e1 ** 2))),
                rmse_station_median_reg=float(np.median(s0[okst])), rmse_station_median_final=float(np.median(s1[okst])),
                bias_reg=float(np.nanmean(e0)), bias_final=float(np.nanmean(e1)), pct_stations_improved=float((s1[okst] < s0[okst]).mean() * 100),
                n_trend_stations=int(tk.sum()), trend_err_median_reg=float(np.median(t0_[tk])), trend_err_median_final=float(np.median(t1_[tk])),
                trend_err_median_abs_reg=float(np.median(np.abs(t0_[tk]))), trend_err_median_abs_final=float(np.median(np.abs(t1_[tk])))))
        z = (E1 / np.sqrt(V))[M & np.isfinite(V) & (N > 0)]
        cal.append(dict(variable=v, variogram_set=tag, n=int(z.size), sd_z=float(np.std(z)), mean_z=float(np.mean(z)), frac_abs_z_gt_1p96=float((np.abs(z) > 1.96).mean()),
                        pct_station_days_without_neighbour=float(100 * (M & (N == 0)).sum() / M.sum())))
        yrs = dates.year.values; cov = np.array([[np.isfinite(O[yrs == y, j]).mean() >= 0.9 for j in range(len(ids))] for y in range(1990, 2020)]).sum(0)
        fx = cov >= 27; Kf = np.where(M[:, fx], K[:, fx], np.nan)
        s = pd.Series([np.nanmean(Kf[yrs == y]) for y in range(1990, 2020)], index=range(1990, 2020)); ser[(v, tag)] = s
        trows.append(dict(variable=v, variogram_set=tag, n_fixed_stations=int(fx.sum()), step_stat_degC=float(step_stat(s)), max_year_to_year_change=float(s.diff().abs().max()),
                          mean_corr_1990_1994=float(s.loc[1990:1994].mean()), mean_corr_2015_2019=float(s.loc[2015:2019].mean())))
        if tag == 'main':
            np.savez_compressed(f'loo_screened_{v}_arrays.npz', ids=ids, O=O, P=P, K=K, V=V, N=N, typ=typ.astype(str))
    pd.DataFrame(rows).to_csv('anomaly_LOO_results.csv', index=False); pd.DataFrame(vgrows).to_csv('anomaly_variograms.csv', index=False)
    pd.DataFrame(cal).to_csv('anomaly_zscore_calibration.csv', index=False); pd.DataFrame(trows).to_csv('anomaly_correction_step_test.csv', index=False)
    pd.DataFrame({f'{v}_{tag}': s for (v, tag), s in ser.items()}).to_csv('anomaly_annual_correction_fixed_stations.csv')
    json.dump({f'{v}_{tag}': r[-1] for r in res for v, tag in [(r[0], r[1])]}, open('anomaly_variograms.json', 'w'), indent=1)
    pd.set_option('display.width', 250)
    print(pd.DataFrame(rows).round(3).to_string()); print(pd.DataFrame(cal).round(3).to_string()); print(pd.DataFrame(trows).round(3).to_string())
