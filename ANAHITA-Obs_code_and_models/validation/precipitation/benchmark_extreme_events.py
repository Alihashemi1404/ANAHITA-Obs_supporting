"""Extreme-event benchmark metrics used by precipitation_global_benchmark.py.
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import numpy as np, pandas as pd, h5py, pyarrow.parquet as pq
V=DATA_ROOT + '/precipitation_work'
B=DATA_ROOT + '/benchmark'
DATES=pd.date_range('1990-01-01','2019-12-31'); T=len(DATES)
GAUGE_ID_PREFIX = os.environ.get('GAUGE_ID_PREFIX', 'TAMAB')  # identifier prefix of the TAMAB gauges in the station input (set before running)
# ISL: the six island stations (IDs as in precipitation_stations.csv)
ISL=['P2683', 'P2684', 'P2319', 'P2300', 'P2643', 'P2680']
with h5py.File(f'{V}/inputs/precipitation_station_daily_1985_2020.h5') as f:
    d0=pd.to_datetime(np.char.strip(f['date'][:].astype(str))); sid=f['station_id'][:].astype(str); k=(d0>=DATES[0])&(d0<=DATES[-1])
    obs=f['precipitation_mm'][:][k].astype(np.float32)
with h5py.File(f'{V}/eval/loo_full_chain_daily_1985_2020.h5') as f:
    assert list(f['station_id'][:].astype(str))==list(sid); loo=f['pred_full_chain_mm'][:].astype(np.float32)
with h5py.File(f'{V}/BLOCK_CV/block_cv_designB_daily_1990_2019.h5') as f:
    assert list(f['station_id'][:].astype(str))==list(sid); blk=f['pred_full_chain_block_cv_mm'][:].astype(np.float32)
def pm(path,variant=None):
    t=pq.read_table(path).to_pandas()
    if variant: t=t[t.variant.astype(str)==variant]
    s=pd.Index(sid).get_indexer(t.station_id.astype(str)); d=DATES.get_indexer(t.date); ok=(s>=0)&(d>=0)
    M=np.full((T,len(sid)),np.nan,np.float32); M[d[ok],s[ok]]=t.value.to_numpy(np.float32)[ok]; return M
P={'Ours LOO':loo,'Ours block CV':blk,
   'GPCC':pm(f'{B}/GPCC/GPCC_station_extraction_1990_2019.parquet','precip'),
   'MSWEP':pm(f'{B}/EVAL_global_benchmark/station_extractions/MSWEP_Iran_station_extraction_1990_2019.parquet'),
   'ERA5-Land':pm(f'{B}/ERA5Land_P/ERA5Land_P_stations_0606.parquet','0606'),
   'CPC':pm(f'{B}/CPC_precip/CPC_precip_station_extraction_1990_2019.parquet','precip'),
   'CHIRPS':pm(f'{B}/CHIRPS/chirps_daily_station_extraction.parquet')}
ts=(DATES.year>=2001)&(DATES.year<=2018)
mk=np.isfinite(obs)&ts[:,None]&(~np.isin(sid,ISL))[None,:]
for M in P.values(): mk&=np.isfinite(M)
print('paired station-days',int(mk.sum()))
yrs=DATES.year.values
rows=[]; per=[]
for j in range(len(sid)):
    m=mk[:,j]
    if m.sum()<5*365: continue
    o=obs[m,j]; tt=np.nonzero(m)[0]; wo=o>=1
    if wo.sum()<50: continue
    q95o,q99o=np.percentile(o[wo],[95,99]); Eo=o>=q95o; E99=o>=q99o
    for name,M in P.items():
        p=M[m,j]; wp=p>=1
        q95p=np.percentile(p[wp],95) if wp.sum()>=20 else np.inf
        Ep_qm=p>=q95p                 # product's own top 5 % wet days (quantile-matched: timing only)
        # ±1 day tolerance for hits
        Epad=Ep_qm.copy(); Epad[1:]|=Ep_qm[:-1]; Epad[:-1]|=Ep_qm[1:]
        h=(Eo&Ep_qm).sum(); f=(Ep_qm&~Eo).sum(); mi=(Eo&~Ep_qm).sum()
        # annual maxima
        df=pd.DataFrame(dict(y=yrs[tt],o=o,p=p,t=tt)); g=df.groupby('y')
        full=g.size()>=0.8*365
        io=g.o.idxmax()[full]; ip=g.p.idxmax()[full]
        rxo=df.o.loc[io].values; rxp=df.p.loc[ip].values
        date_match=np.abs(df.t.loc[io].values-df.t.loc[ip].values)<=1
        per.append(dict(station_id=sid[j],product=name,
            pod95_qm=h/max(Eo.sum(),1), far95_qm=f/max(Ep_qm.sum(),1), csi95_qm=h/max(h+f+mi,1),
            pod95_qm_pm1=(Eo&Epad).sum()/max(Eo.sum(),1),
            pod95_abs=(Eo&(p>=q95o)).sum()/max(Eo.sum(),1),
            cond_ratio_on_obs_p99_days=np.median(p[E99])/np.median(o[E99]),
            rx1day_r=np.corrcoef(rxo,rxp)[0,1] if len(rxo)>=8 else np.nan,
            rx1day_same_day_pm1=date_match.mean() if len(rxo)>=8 else np.nan,
            p99_ratio_dist=(np.percentile(p[wp],99)/q99o) if wp.sum()>=20 else np.nan,
            rx1day_ratio_dist=rxp.mean()/rxo.mean() if len(rxo)>=8 else np.nan))
D=pd.DataFrame(per); D.to_csv('extreme_events_per_station_2001_2018.csv',index=False)
S=D.groupby('product').median(numeric_only=True)
S['n_stations']=D.groupby('product').size()
order=['Ours LOO','Ours block CV','GPCC','MSWEP','ERA5-Land','CPC','CHIRPS']
S=S.loc[order].round(3); S.to_csv('extreme_events_summary_2001_2018.csv')
pd.set_option('display.width',250); print(S.to_string())
