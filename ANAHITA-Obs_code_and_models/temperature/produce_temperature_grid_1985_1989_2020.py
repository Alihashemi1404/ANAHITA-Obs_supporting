"""Final temperature grid, 1985-1989 and 2020: regression-stage grid plus daily simple kriging of the screened out-of-fold station anomalies
(same functions and variograms as for 1990-2019); Tmin <= Tmax re-applied. Usage: python produce_temperature_grid_1985_1989_2020.py [years...]
"""
import sys, os, json, time, shutil, numpy as np, pandas as pd, netCDF4
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import concurrent.futures.process as _p; _p._check_system_limits = lambda: None
from temperature_residual_kriging import *
REG = f'{T}/regression_grid_0p04deg'
OUTD = f'{WS}/grid'
KRIG_TXT = ('Regression-stage field plus daily simple kriging (mean 0) of station residual anomalies. Residual = obs - out-of-fold model prediction '
            '(5 spatial folds); anomaly = residual minus the station mean residual over 1990-2019. Exponential variograms with nugget per calendar month; '
            'up to 20 nearest stations within 300 km; station-days inconsistent with their neighbours (|a - a_LOO|/sigma_K > 4) excluded; correction 0 where no station within 300 km. Tmin <= Tmax re-applied (Tmin set to Tmax).')
EXT_TXT = ('The regression models (fitted 1990-2020) and their 5 spatial-fold counterparts are applied to the 1985-1989 ERA5-Land predictors, '
           'assuming a stationary station-ERA5-Land relationship.')
def anoms(v):
    z = np.load(f'{WS}/loo_all_{v}.npz', allow_pickle=True); A = z['O'] - z['P'] - z['mu']; A = np.where(z['F'], np.nan, A)
    return A, z['X']
def run(year):
    t0 = time.time(); out = {'year': year}; data = {}
    for v, V in [('tmax', 'Tmax'), ('tmin', 'Tmin')]:
        A, Xs = anoms(v); src = f'{REG}/{v}/Iran_{V}_0p04deg_{year}.nc'; dst = f'{OUTD}/{v}/ANAHITA_{V}_0p04deg_{year}.nc'
        shutil.copy2(src, dst + '.part'); ds = netCDF4.Dataset(dst + '.part', 'a'); ds.set_auto_maskandscale(False)
        raw = ds[v][:]; fill = ds[v].getncattr('_FillValue'); val = np.where(raw == fill, np.nan, raw * 0.01).astype(np.float32)
        lat, lon = ds['latitude'][:], ds['longitude'][:]; LA, LO = np.meshgrid(lat, lon, indexing='ij')
        cells = np.flatnonzero(np.isfinite(val[0]).ravel()); Xc = pxy(LA.ravel()[cells], LO.ravel()[cells])
        dcand, cand = cKDTree(Xs).query(Xc, NCAND)
        tt = DALL.get_indexer(pd.to_datetime(netCDF4.num2date(ds['time'][:], ds['time'].units, only_use_cftime_datetimes=False))); assert (tt >= 0).all()
        corr = np.zeros(val.shape, np.float32); nfew = 0; nzero = 0; csum = 0.0
        for k, t in enumerate(tt):
            c0, c1, a = VG_FINAL[f'{v}_main'][str(DALL[t].month)]
            e, n = krige_cells(Xc, cand, dcand, Xs, A[t], c0, c1, a)
            f = corr[k].reshape(-1); f[cells] = e; nfew += int((n < NN).sum()); nzero += int((n == 0).sum()); csum += float(e.mean())
        new = val + corr; data[v] = (ds, new, fill, dst)
        out[v] = dict(mean_correction=csum / len(tt), max_abs_correction=float(np.nanmax(np.abs(corr))), celldays_lt20_neighbours=nfew, celldays_no_neighbour=nzero,
                      n_cells=len(cells), nan_pattern_unchanged=bool((np.isnan(new) == np.isnan(val)).all()),
                      stations_used_mean_per_day=float(np.mean([np.isfinite(A[t]).sum() for t in tt])))
    (dx, tx, fx, px), (dn_, tn, fn, pn) = data['tmax'], data['tmin']
    capped = np.isfinite(tx) & np.isfinite(tn) & (tn > tx); tn = np.where(capped, tx, tn); out['tmin_capped_to_tmax_celldays'] = int(capped.sum())
    for (ds, arr, fill, dst), v, V in [((dx, tx, fx, px), 'tmax', 'Tmax'), ((dn_, tn, fn, pn), 'tmin', 'Tmin')]:
        ds[v][:] = np.where(np.isfinite(arr), np.round(arr * 100), fill).astype(np.int16)
        ref = netCDF4.Dataset(f'{KRIG}/grid/{v}/ANAHITA_{V}_0p04deg_1990.nc'); ga = {k: ref.getncattr(k) for k in ref.ncattrs()}; ref.close()
        for k in list(ds.ncattrs()): ds.delncattr(k)
        for k, val_ in ga.items():
            if k == 'year': val_ = np.int64(year)
            elif k == 'residual_kriging': val_ = KRIG_TXT
            ds.setncattr(k, val_)
        ds.setncattr('temporal_extension', EXT_TXT); ds.close()
    # read back final integer values for the check
    rx = netCDF4.Dataset(px + '.part')['tmax'][:]; rn = netCDF4.Dataset(pn + '.part')['tmin'][:]
    out['check_tmin_gt_tmax_after'] = int(((rn - rx) > 1e-6).filled(False).sum())
    out['iran_mean_tmax'] = float(rx.mean()); out['iran_mean_tmin'] = float(rn.mean())
    for p in (px, pn): os.replace(p + '.part', p)
    out['sec'] = round(time.time() - t0); print(json.dumps(out), flush=True); return out
if __name__ == '__main__':
    for v in ['tmax', 'tmin']: os.makedirs(f'{OUTD}/{v}', exist_ok=True)
    years = [int(a) for a in sys.argv[1:]] or [1985, 1986, 1987, 1988, 1989, 2020]
    with ProcessPoolExecutor(6, mp_context=mp.get_context('fork')) as ex: res = list(ex.map(run, years))
    pd.json_normalize(res).to_csv(f'{WS}/production_qa_1985_1989_2020.csv', index=False)
