"""Fits the five spatial-fold temperature models with train_temperature_models.py (fold k withheld, 1990-2020 training rows)
and writes the out-of-fold predictions of the withheld stations.
"""
import os, sys, time, importlib.util
import numpy as np, pandas as pd
EXP = os.environ['EXP']; OUT = sys.argv[1]
spec = importlib.util.spec_from_file_location('tr', f'{EXP}/train_temperature_models.py'); tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
d = tr.load()
for v in ['tmin', 'tmax']:
    y = f'obs_{v}'; dv = d[d[y].notna() & d[f'era5_{v}'].notna()].copy(); dv['resid'] = dv[y] - dv[f'era5_{v}']
    for k in range(1, 6):
        out = f'{OUT}/{v}_fold{k}.parquet'
        if os.path.exists(out): print('skip', out, flush=True); continue
        t0 = time.time(); tr_ = dv[dv.spatial_fold != k]
        m = tr.fit(v, tr.model(v), tr_[tr.FEAT], tr_.resid, tr.weights(tr_.station_id))
        p = m.predict(dv[tr.FEAT]).astype('float32')
        o = pd.DataFrame(dict(station_id=dv.station_id.values, date=dv.date.values, station_type=dv.station_type.values,
                              obs=dv[y].values.astype('float32'), pred=(dv[f'era5_{v}'].values + p).astype('float32'),
                              withheld=(dv.spatial_fold == k).values))
        o.to_parquet(out + '.tmp', index=False); os.replace(out + '.tmp', out); print(v, k, round(time.time() - t0), 's', flush=True)
