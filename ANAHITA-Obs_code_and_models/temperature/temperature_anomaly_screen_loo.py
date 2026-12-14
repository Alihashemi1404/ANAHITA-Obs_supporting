"""Per variable: station anomalies 1985-2020, screening of inconsistent station-days, leave-one-out kriging, and the
minimum-record-length sensitivity test. Usage: python temperature_anomaly_screen_loo.py tmax|tmin
"""
import sys, time, numpy as np
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import concurrent.futures.process as _p; _p._check_system_limits = lambda: None
from temperature_residual_kriging import *
v = sys.argv[1]
ids, typ, X, O, P, mu, nvalid = build(v)
i0 = DALL.get_indexer(D9019); inew = np.flatnonzero((DALL.year < 1990) | (DALL.year == 2020))
R = O - P; A = R - mu
F = np.zeros(A.shape, bool); F[i0] = np.load(f'{KRIG}/screen_flags_{v}.npy')
def chunks(idx, n=16): return [c for c in np.array_split(idx, n) if len(c)]
def job(args):
    which, tidx, thr = args
    if which == 'screen': return loo_days(A, X, O, P, DALL, VG_SCREEN[f'{v}_main'], tidx)
    As = np.where(F, np.nan, A)
    if thr: As[:, nvalid < thr] = np.nan
    return loo_days(As, X, O, P, DALL, VG_FINAL[f'{v}_main'], tidx)
t0 = time.time()
with ProcessPoolExecutor(16, mp_context=mp.get_context('fork')) as ex:
    res = list(ex.map(job, [('screen', c, 0) for c in chunks(inew)]))
    K0 = np.concatenate([r[0] for r in res]); V0 = np.concatenate([r[1] for r in res])
    with np.errstate(all='ignore'): F[inew] = np.abs(A[inew] - K0) / np.sqrt(V0) > 4
    print(v, 'screen new years: flagged', int(F[inew].sum()), 'of', int(np.isfinite(A[inew]).sum()), round(time.time() - t0), 's', flush=True)
    out = {}
    for thr in [0, 365, 1095, 1826]:
        idx = inew if thr == 0 else np.arange(len(DALL))
        res = list(ex.map(job, [('final', c, thr) for c in chunks(idx, 48)]))
        K = np.zeros(O.shape, np.float32); Vv = np.full(O.shape, np.nan, np.float32); N = np.zeros(O.shape, np.int16)
        K[idx] = np.concatenate([r[0] for r in res]); Vv[idx] = np.concatenate([r[1] for r in res]); N[idx] = np.concatenate([r[2] for r in res])
        if thr == 0:
            z = np.load(f'{KRIG}/loo_screened_{v}_arrays.npz'); K[i0] = z['K']; Vv[i0] = z['V']; N[i0] = z['N']
            assert (z['ids'] == ids).all()
        out[thr] = (K, Vv, N); print(v, 'LOO thr', thr, round(time.time() - t0), 's', flush=True)
np.savez_compressed(f'{WS}/loo_all_{v}.npz', ids=ids, typ=typ, X=X, O=O, P=P, mu=mu, nvalid=nvalid, F=F,
                    **{f'K{t}': out[t][0] for t in out}, **{f'V{t}': out[t][1] for t in out}, **{f'N{t}': out[t][2] for t in out})
print(v, 'saved', round(time.time() - t0), 's')
