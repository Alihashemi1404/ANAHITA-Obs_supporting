"""Withheld-station table per variable, 1985-2020: observations, out-of-fold regression prediction, final prediction (out-of-fold +
leave-one-out kriged anomaly), raw ERA5-Land, lapse-rate baseline and station statics. Input of the validation tables.
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import numpy as np, pandas as pd, glob, sys
T=DATA_ROOT + '/temperature/'; B=DATA_ROOT + '/benchmark/EVAL_temperature_benchmark/'
DALL=pd.date_range('1985-01-01','2020-12-31')
e5=pd.read_parquet(B+'ERA5Land_station_series_1985_2020.parquet')
print(e5.columns.tolist(), e5.variant.unique() if 'variant' in e5 else '')
for v in ['tmax','tmin']:
    z=np.load(T+f'anomaly_kriging/loo_all_{v}.npz',allow_pickle=True)
    ids=z['ids']; O=z['O']; P=z['P']; K=z['K0']
    ti,si=np.nonzero(np.isfinite(O))
    d=pd.DataFrame({'station_id':ids[si],'date':DALL[ti],'obs':O[ti,si],'reg':P[ti,si],'final':P[ti,si]+K[ti,si]})
    assert np.isfinite(d.reg).all() and np.isfinite(d.final).all()
    f=pd.concat([pd.read_parquet(p,columns=['station_id','date','station_type','in_original_164','ground_elevation','elevation_1km_m','delev_dem_minus_era5','era5','corr']) for p in glob.glob(T+f'anomaly_kriging/eval/fits/{v}_CVALL*.parquet')])
    st=f.groupby('station_id')[['station_type','in_original_164','ground_elevation','elevation_1km_m','delev_dem_minus_era5']].agg(lambda x: x.iloc[0])
    nun=f.groupby('station_id')[['ground_elevation','elevation_1km_m','delev_dem_minus_era5']].nunique(dropna=False).max()
    print(v,'statics max nunique per station',nun.to_dict(), 'stations',len(st), 'npz',len(ids))
    d=d.merge(st.reset_index(),on='station_id',how='left')
    q=e5[e5.variable==v][['station_id','date','value']].rename(columns={'value':'era5'}); q['date']=pd.to_datetime(q.date)
    d=d.merge(q,on=['station_id','date'],how='left')
    chk=d[(d.date.dt.year>=1990)&(d.date.dt.year<=2019)][['station_id','date','era5','final']].merge(f[['station_id','date','era5','corr']],on=['station_id','date'],suffixes=('','_final'))
    print(v,'rows',len(d),'reference rows matched',len(chk),'era5 maxdiff',np.nanmax(np.abs(chk.era5-chk.era5_final)),'final maxdiff',np.nanmax(np.abs(chk.final-chk['corr'])),
          'era5 NaN in reference fits',chk.era5_final.isna().sum(),'era5 NaN new',d.era5.isna().sum())
    d['lapse']=d.era5-0.0065*(d.ground_elevation.fillna(d.elevation_1km_m)-(d.elevation_1km_m-d.delev_dem_minus_era5))
    d['month']=d.date.dt.month.astype('int8'); d['year']=d.date.dt.year.astype('int16')
    for c in ['obs','reg','final','era5','lapse']: d[c]=d[c].astype('float32')
    d.to_parquet(f'p2/master_{v}_1985_2020.parquet',index=False)
    print(v,'by period rows', d.groupby(pd.cut(d.year,[1984,1989,2019,2020])).size().to_dict(),'stations',d.station_id.nunique())
