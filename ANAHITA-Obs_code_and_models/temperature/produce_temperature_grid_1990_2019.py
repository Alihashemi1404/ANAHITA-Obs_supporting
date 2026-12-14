"""Final temperature grid, 1990-2019: regression-stage grid plus daily simple kriging of the screened out-of-fold station anomalies; Tmin <= Tmax re-applied.
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import numpy as np, pandas as pd, json, os, sys, zipfile, shutil, time, netCDF4, tempfile
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
import concurrent.futures.process as _p; _p._check_system_limits = lambda: None
UP = DATA_ROOT + '/temperature/regression_grid_zips'
EXP = DATA_ROOT + '/temperature/stations'
NN, RMAX, NCAND = 20, 300.0, 150
st = pd.read_csv(f'{EXP}/canonical_temperature_stations_expanded_1990_2020.csv'); st = st[st.canonical_ok].set_index('station_id')
VG = json.load(open('anomaly_variograms.json'))
DATES = pd.date_range('1990-01-01', '2019-12-31')
def pxy(lat, lon): return np.c_[(lon - 53.5) * 111.32 * np.cos(np.radians(32.5)), (lat - 32.5) * 110.57]
def anomalies(v):
    z = np.load(f'loo_{v}_arrays.npz', allow_pickle=True); R = z['O'] - z['P']; A = R - np.nanmean(R, 0, keepdims=True)
    A = np.where(np.load(f'screen_flags_{v}.npy'), np.nan, A)
    ids = z['ids']; return A, pxy(st.loc[ids, 'lat'].values, st.loc[ids, 'lon'].values)
def krige_cells(Xc, cand, dcand, Xs, a_day, c0, c1, a):
    av = np.isfinite(a_day)[cand] & (dcand <= RMAX)
    sel = av & (np.cumsum(av, 1) <= NN)
    order = np.argsort(~sel, axis=1, kind='stable')[:, :NN]
    ok = np.take_along_axis(sel, order, 1); nb = np.take_along_axis(cand, order, 1); dn = np.take_along_axis(dcand, order, 1)
    Xn = Xs[nb]; Dnn = np.sqrt(((Xn[:, :, None] - Xn[:, None]) ** 2).sum(-1))
    C = np.where(ok[:, :, None] & ok[:, None, :], c1 * np.exp(-Dnn / a), 0.0); ii = np.arange(NN); C[:, ii, ii] = np.where(ok, c0 + c1, 1.0)
    c = np.where(ok, c1 * np.exp(-dn / a), 0.0); w = np.linalg.solve(C, c[..., None])[..., 0]
    return (w * np.where(ok, a_day[nb], 0)).sum(1).astype(np.float32), ok.sum(1)
def run(year):
    t0 = time.time(); out = {}; tmp = tempfile.mkdtemp(dir='.')
    files = {}
    for v, tag, V in [('tmax', 'tmax', 'Tmax'), ('tmin', 'tmin', 'Tmin')]:
        with zipfile.ZipFile(f'{UP}/{tag}/ANAHITA_{tag}_{year}.zip') as z:
            m = z.namelist()[0]; z.extract(m, tmp); src = os.path.join(tmp, m)
        dst = f'grid/{v}/Iran_{V}_0p04deg_{year}.nc'; shutil.copy2(src, dst + '.part'); files[v] = dst
    data = {}
    for v in ['tmax', 'tmin']:
        A, Xs = anomalies(v); ds = netCDF4.Dataset(files[v] + '.part', 'a'); ds.set_auto_maskandscale(False)
        raw = ds[v][:]; fill = ds[v].getncattr('_FillValue'); val = np.where(raw == fill, np.nan, raw * 0.01).astype(np.float32)
        lat, lon = ds['latitude'][:], ds['longitude'][:]; LA, LO = np.meshgrid(lat, lon, indexing='ij')
        cells = np.flatnonzero(np.isfinite(val[0]).ravel()); Xc = pxy(LA.ravel()[cells], LO.ravel()[cells])
        dcand, cand = cKDTree(Xs).query(Xc, NCAND)
        tt = DATES.get_indexer(pd.to_datetime(netCDF4.num2date(ds['time'][:], ds['time'].units, only_use_cftime_datetimes=False)))
        corr = np.zeros(val.shape, np.float32); nfew = 0; nzero = 0; csum = 0.0
        for k, t in enumerate(tt):
            c0, c1, a = VG[f'{v}_main'][str(DATES[t].month)]
            e, n = krige_cells(Xc, cand, dcand, Xs, A[t], c0, c1, a)
            f = corr[k].reshape(-1); f[cells] = e; nfew += int((n < NN).sum()); nzero += int((n == 0).sum()); csum += float(e.mean())
        new = val + corr; data[v] = (ds, new, fill)
        out[v] = dict(mean_correction=csum / len(tt), max_abs_correction=float(np.nanmax(np.abs(corr))), celldays_lt20_neighbours=nfew, celldays_no_neighbour=nzero,
                      n_cells=len(cells), nan_pattern_unchanged=bool((np.isnan(new) == np.isnan(val)).all()))
    (dx, tx, fx), (dn_, tn, fn) = data['tmax'], data['tmin']
    capped = np.isfinite(tx) & np.isfinite(tn) & (tn > tx); tn = np.where(capped, tx, tn); out['tmin_capped_to_tmax_celldays'] = int(capped.sum())
    for (ds, arr, fill), v in [((dx, tx, fx), 'tmax'), ((dn_, tn, fn), 'tmin')]:
        ds[v][:] = np.where(np.isfinite(arr), np.round(arr * 100), fill).astype(np.int16)
        ds.residual_kriging = ('Regression-stage field plus daily simple kriging (mean 0) of station residual anomalies. Residual = obs - out-of-fold model prediction '
            '(5 spatial folds); anomaly = residual minus the station mean residual over 1990-2019. Exponential variograms with nugget per calendar month; '
            'up to 20 nearest stations within 300 km; station-days inconsistent with their neighbours (|a - a_LOO|/sigma_K > 4) excluded; correction 0 where no station within 300 km. Tmin <= Tmax re-applied (Tmin set to Tmax).')
        ds.close()
    out['check_tmin_gt_tmax_after'] = int((np.isfinite(tx) & np.isfinite(tn) & (tn > tx + 1e-6)).sum())
    for v in files: os.replace(files[v] + '.part', files[v])
    shutil.rmtree(tmp); out['year'] = year; out['sec'] = round(time.time() - t0)
    print(json.dumps(out), flush=True); return out
if __name__ == '__main__':
    years = [int(a) for a in sys.argv[1:]] or list(range(1990, 2020))
    with ProcessPoolExecutor(10) as ex: res = list(ex.map(run, years))
    pd.json_normalize(res).to_csv('production_qa_1990_2019.csv', index=False)
