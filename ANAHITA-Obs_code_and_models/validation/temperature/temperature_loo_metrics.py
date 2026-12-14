"""Temperature leave-one-out metrics (regression stage = out-of-fold prediction; final = out-of-fold + kriged anomaly) on identical station-days, 1985-2020.
"""
import numpy as np, pandas as pd
from scipy.stats import theilslopes
from temperature_residual_kriging import *
WEST = ['Khuzestan', 'Ilam', 'Kermanshah', 'Kordestan', 'Lorestan']
prov = pd.read_csv(f'{T}/stations/station_province.csv').set_index('station_id').province
def kge(o, p):
    r = np.corrcoef(o, p)[0, 1]; return 1 - np.sqrt((r - 1) ** 2 + (p.std() / o.std() - 1) ** 2 + (p.mean() / o.mean() - 1) ** 2), r
def metrics(O, S, M, cols, nmin=365):
    """O obs, S prediction, M mask (T,N); cols station subset. Pooled over all masked station-days; station medians over stations with >= nmin days."""
    o = O[:, cols]; s = S[:, cols]; m = M[:, cols]; e = np.where(m, s - o, np.nan)
    ov, sv = o[m], s[m]; kp, rp = kge(ov.astype('f8'), sv.astype('f8'))
    n = m.sum(0); rm = np.sqrt(np.nanmean(e ** 2, 0)); bs = np.nanmean(e, 0)
    ks, rs = [], []
    for j in np.flatnonzero(n >= nmin):
        a, b = kge(o[m[:, j], j].astype('f8'), s[m[:, j], j].astype('f8')); ks.append(a); rs.append(b)
    big = n >= nmin
    return dict(n_station_days=int(m.sum()), n_stations=int((n > 0).sum()), n_stations_ge365=int(big.sum()),
                rmse_pooled=float(np.sqrt(np.nanmean(e ** 2))), bias_pooled=float(np.nanmean(e)), r_pooled=float(rp), kge_pooled=float(kp),
                rmse_station_median_all=float(np.median(rm[n > 0])), rmse_station_median=float(np.median(rm[big])), bias_station_median=float(np.median(bs[big])),
                r_station_median=float(np.median(rs)), kge_station_median=float(np.median(ks))), rm, n
def trend_err(E, dates, y0, y1):
    yrs = dates.year.values; out = []
    for j in range(E.shape[1]):
        ys, ms = [], []
        for y in range(y0, y1 + 1):
            m = (yrs == y); v = np.isfinite(E[m, j])
            if v.sum() >= 0.9 * m.sum(): ys.append(y); ms.append(np.nanmean(E[m, j]))
        out.append(theilslopes(ms, ys)[0] * 10 if len(ys) >= 15 else np.nan)
    return np.array(out)
rows, mr, cal, ann = [], [], [], []
for v in ['tmax', 'tmin']:
    z = np.load(f'{WS}/loo_all_{v}.npz', allow_pickle=True); ids, typ, O, P = z['ids'], z['typ'], z['O'], z['P']
    M = np.isfinite(O) & np.isfinite(P); pv = prov.reindex(ids).values; west = np.isin(pv, WEST)
    per = {'1985-2020': np.ones(len(DALL), bool), '1985-1989': DALL.year < 1990, '1990-2019': (DALL.year >= 1990) & (DALL.year <= 2019)}
    groups = {'all': np.ones(len(ids), bool), 'synoptic': typ == 'synop', 'climatological': typ == 'climat', 'west': west}
    for pname, tm in per.items():
        Mp = M & tm[:, None]
        for g, cols in groups.items():
            if g == 'west' and pname != '1985-1989': continue
            for stage, S in [('regression_only', P), ('final_kriged', P + z['K0'])]:
                d, rm, n = metrics(O, S, Mp, cols); d.update(variable=v, period=pname, group=g, stage=stage); rows.append(d)
                if stage == 'regression_only': rm0 = rm
            ok = n > 0; rows[-1]['pct_stations_improved'] = float((rm[ok] < rm0[ok]).mean() * 100)
        # minimum-record-length test (all stations, identical station-days)
        for thr in [0, 365, 1095, 1826]:
            d, _, _ = metrics(O, P + z[f'K{thr}'], Mp, groups['all']); N_ = z[f'N{thr}']
            d.update(variable=v, period=pname, min_record_days=thr, min_record_years=thr / 365.25 if thr else 0,
                     n_stations_excluded_as_neighbour=int((z['nvalid'] < thr).sum()),
                     pct_station_days_no_neighbour=float(100 * (Mp & (N_ == 0)).sum() / Mp.sum())); mr.append(d)
    for y0, y1 in [(1985, 2020), (1990, 2019)]:
        tm = (DALL.year >= y0) & (DALL.year <= y1); E0 = np.where(M & tm[:, None], P - O, np.nan)[tm]; E1 = np.where(M & tm[:, None], P + z['K0'] - O, np.nan)[tm]
        t0, t1 = trend_err(E0, DALL[tm], y0, y1), trend_err(E1, DALL[tm], y0, y1); k = np.isfinite(t0) & np.isfinite(t1)
        cal.append(dict(variable=v, period=f'{y0}-{y1}', kind='trend_error', n_trend_stations=int(k.sum()),
                        trend_err_median_regression=float(np.median(t0[k])), trend_err_median_final=float(np.median(t1[k])),
                        trend_err_median_abs_regression=float(np.median(np.abs(t0[k]))), trend_err_median_abs_final=float(np.median(np.abs(t1[k])))))
    for pname, tm in per.items():
        Mp = M & tm[:, None] & np.isfinite(z['V0']) & (z['N0'] > 0); zz = ((P + z['K0'] - O) / np.sqrt(z['V0']))[Mp]
        cal.append(dict(variable=v, period=pname, kind='z_calibration', n=int(zz.size), sd_z=float(np.std(zz)), mean_z=float(np.mean(zz)),
                        pct_station_days_without_neighbour=float(100 * (M & tm[:, None] & (z['N0'] == 0)).sum() / (M & tm[:, None]).sum()),
                        screened_station_days=int(z['F'][tm].sum()), screened_pct=float(100 * z['F'][tm].sum() / (M & tm[:, None]).sum())))
    # annual mean LOO correction at stations with >= 90 % valid days in every year 1985-2020 (diagnostic of continuity)
    yrs = DALL.year.values; cov = np.array([[M[yrs == y, j].mean() >= 0.9 for j in range(len(ids))] for y in range(1985, 2021)])
    fx = cov.all(0); Kf = np.where(M[:, fx], z['K0'][:, fx], np.nan)
    for y in range(1985, 2021): ann.append(dict(variable=v, year=y, n_fixed_stations=int(fx.sum()), mean_loo_correction=float(np.nanmean(Kf[yrs == y]))))
pd.DataFrame(rows).to_csv(f'{WS}/loo_results.csv', index=False); pd.DataFrame(mr).to_csv(f'{WS}/min_record_test.csv', index=False)
pd.DataFrame(cal).to_csv(f'{WS}/loo_trend_calibration.csv', index=False); pd.DataFrame(ann).to_csv(f'{WS}/annual_loo_correction_fixed_stations.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
R = pd.DataFrame(rows); print(R[['variable', 'period', 'group', 'stage', 'n_stations', 'n_stations_ge365', 'n_station_days', 'rmse_pooled', 'bias_pooled', 'r_pooled', 'kge_pooled', 'rmse_station_median_all', 'rmse_station_median', 'kge_station_median', 'r_station_median', 'bias_station_median', 'pct_stations_improved']].round(3).to_string())
print(pd.DataFrame(mr)[['variable', 'period', 'min_record_days', 'n_stations_excluded_as_neighbour', 'rmse_pooled', 'rmse_station_median_all', 'rmse_station_median', 'bias_pooled', 'r_pooled', 'kge_pooled', 'kge_station_median', 'pct_station_days_no_neighbour']].round(4).to_string())
print(pd.DataFrame(cal).round(3).to_string()); print(pd.DataFrame(ann).pivot(index='year', columns='variable', values='mean_loo_correction').round(3).T.to_string())
