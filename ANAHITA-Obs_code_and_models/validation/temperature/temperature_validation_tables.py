"""Table 4, Fig. 7 inputs and in-text numbers of the temperature validation (1985-2020): raw ERA5-Land, lapse-rate baseline,
regression stage and final product at withheld stations.
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import numpy as np, pandas as pd, json
from scipy.stats import theilslopes
T=DATA_ROOT + '/temperature/'
meta=pd.read_csv(T+'stations/canonical_temperature_stations_expanded_1990_2020.csv').set_index('station_id')
SEAS={12:'DJF',1:'DJF',2:'DJF',3:'MAM',4:'MAM',5:'MAM',6:'JJA',7:'JJA',8:'JJA',9:'SON',10:'SON',11:'SON'}
rmse=lambda e: float(np.sqrt(np.mean(e**2)))
NUM=[]; T4=[]; PS=[]; SE=[]; EL=[]; PSS=[]
def put(W,k,v,src): NUM.append(dict(window=W,key=k,value=v,source=src))
D={v:pd.read_parquet(f'p2/master_{v}_1985_2020.parquet') for v in ['tmax','tmin']}
for W,(y0,y1) in {'1990-2019':(1990,2019),'1985-2020':(1985,2020)}.items():
    M={}
    for v in ['tmax','tmin']:
        d=D[v][(D[v].year>=y0)&(D[v].year<=y1)].copy(); M[v]=d
        d['dz']=d.ground_elevation-(d.elevation_1km_m-d.delev_dem_minus_era5)
        for grp,m in [('all',np.ones(len(d),bool)),('synop',(d.station_type=='synop').values),('climat',(d.station_type=='climat').values)]:
            q=d[m]; row=dict(window=W,variable=v,group=grp,n_station_days=len(q),stations=q.station_id.nunique())
            for p,c in [('ERA5L','era5'),('LAPSE','lapse'),('REG','reg'),('Ours','final')]:
                e=(q[c]-q.obs).values; row[f'bias_{p}']=e.mean(); row[f'rmse_{p}']=rmse(e)
            row['rmse_reduction_pct']=100*(1-row['rmse_Ours']/row['rmse_ERA5L']); T4.append(row)
        # per-station skill (n>=30), as analyse.py
        d['ec']=(d.final-d.obs)**2; d['ee']=(d.era5-d.obs)**2; d['el']=(d.lapse-d.obs)**2; d['er']=(d.reg-d.obs)**2
        d['bc']=d.final-d.obs; d['be']=d.era5-d.obs
        s=d.groupby('station_id').agg(n=('obs','size'),ec=('ec','mean'),ee=('ee','mean'),el=('el','mean'),er=('er','mean'),bias_c=('bc','mean'),bias_e=('be','mean'),
            station_type=('station_type','first'),orig=('in_original_164','first'),dz=('dz','median')).reset_index()
        for a,b in [('rmse_c','ec'),('rmse_e','ee'),('rmse_l','el'),('rmse_r','er')]: s[a]=np.sqrt(s[b])
        s=s.drop(columns=['ec','ee','el','er']); s['impr']=100*(s.rmse_e-s.rmse_c)/s.rmse_e; s['window']=W; s['var']=v
        s30=s[s.n>=30]; PS.append(s)
        put(W,f'{v}_n_stations_n30',int(len(s30)),'per_station'); put(W,f'{v}_pct_stations_improved_vs_ERA5L',float((s30.impr>0).mean()*100),'per_station')
        put(W,f'{v}_median_station_rmse_reduction_pct',float(s30.impr.median()),'per_station')
        put(W,f'{v}_pct_ours_better_than_lapse',float((s.rmse_c<s.rmse_l).mean()*100),'per_station (all stations, as lapse_and_distance.py)')
        o=d[d.in_original_164==True]; put(W,f'{v}_orig164_n',int(o.station_id.nunique()),'master'); put(W,f'{v}_orig164_rmse_final',rmse((o.final-o.obs).values),'master'); put(W,f'{v}_orig164_rmse_reg',rmse((o.reg-o.obs).values),'master')
        d['season']=d.month.map(SEAS)
        for sn,g in d.groupby('season'): SE.append(dict(window=W,var=v,season=sn,rmse_c=rmse((g.final-g.obs).values),rmse_e=rmse((g.era5-g.obs).values),rmse_reg=rmse((g.reg-g.obs).values)))
        g=d.groupby(['station_id','season']).agg(n=('ec','size'),ec=('ec','mean'),ee=('ee','mean')).reset_index(); g=g[g.n>=30]
        g['rmse_c']=np.sqrt(g.ec); g['rmse_e']=np.sqrt(g.ee); g['var']=v; g['window']=W; PSS.append(g.drop(columns=['ec','ee']))
        for lab,bins,labels in [('5bin',[-5000,-300,-100,100,300,5000],['<-300','-300..-100','-100..100','100..300','>300']),('fig7',[-5000,-300,-100,100,5000],['<-300','-300..-100','-100..100','>100'])]:
            d['b']=pd.cut(d.dz,bins,labels=labels)
            for b_,g in d.groupby('b',observed=True): EL.append(dict(window=W,var=v,binning=lab,dzbin=b_,rmse_c=rmse((g.final-g.obs).values),rmse_e=rmse((g.era5-g.obs).values),nst=g.station_id.nunique()))
        # Persian Gulf coast (approximation: station <= 30 m a.s.l., lat < 30.5, 48.5-57.5 E)
        mm=meta.reindex(s.station_id); pg=s[(mm.ground_elevation.values<=30)&(mm.lat.values<30.5)&(mm.lon.values>48.5)&(mm.lon.values<57.5)&(s.n.values>=365)]
        put(W,f'{v}_PGcoast_n',int(len(pg)),'per_station'); put(W,f'{v}_PGcoast_bias_final_p25',float(pg.bias_c.quantile(.25)),'per_station'); put(W,f'{v}_PGcoast_bias_final_median',float(pg.bias_c.median()),'per_station'); put(W,f'{v}_PGcoast_bias_final_p75',float(pg.bias_c.quantile(.75)),'per_station')
        put(W,f'{v}_PGcoast_bias_final_min',float(pg.bias_c.min()),'per_station'); put(W,f'{v}_PGcoast_bias_final_max',float(pg.bias_c.max()),'per_station')
    k=['station_id','date']; m=M['tmax'][k+['obs','era5','final','reg']].merge(M['tmin'][k+['obs','era5','final','reg']],on=k,suffixes=('_x','_n')).dropna()
    o=m.obs_x-m.obs_n
    put(W,'DTR_rmse_ERA5L',rmse((m.era5_x-m.era5_n-o).values),'master'); put(W,'DTR_rmse_final',rmse((m.final_x-m.final_n-o).values),'master'); put(W,'DTR_rmse_reg',rmse((m.reg_x-m.reg_n-o).values),'master')
    put(W,'cross_pct_final_tmin_gt_tmax',float((m.final_n>m.final_x).mean()*100),'master'); put(W,'cross_pct_reg_tmin_gt_tmax',float((m.reg_n>m.reg_x).mean()*100),'master'); put(W,'DTR_n_station_days',int(len(m)),'master')
# distance to nearest training station (fold structure; period independent except station set)
fo=pd.read_csv(T+'stations/spatial_cv_folds.csv')
for W,(y0,y1) in {'1990-2019':(1990,2019),'1985-2020':(1985,2020)}.items():
    used=set(D['tmax'][(D['tmax'].year>=y0)&(D['tmax'].year<=y1)].station_id)
    f=fo[fo.station_id.isin(used)].reset_index(drop=True); la,lo=np.radians(f.lat.values),np.radians(f.lon.values)
    Dm=6371*np.arccos(np.clip(np.sin(la)[:,None]*np.sin(la)[None]+np.cos(la)[:,None]*np.cos(la)[None]*np.cos(lo[:,None]-lo[None]),-1,1))
    same=f.spatial_fold.values[:,None]==f.spatial_fold.values[None]; nn=np.where(same,np.inf,Dm).min(1); D3=Dm.copy(); np.fill_diagonal(D3,np.inf)
    put(W,'median_km_nearest_training',float(np.median(nn)),'folds'); put(W,'p10_km_nearest_training',float(np.percentile(nn,10)),'folds'); put(W,'p90_km_nearest_training',float(np.percentile(nn,90)),'folds'); put(W,'median_km_nearest_any',float(np.median(D3.min(1))),'folds')
O='p2/out/'; import os; os.makedirs(O,exist_ok=True)
pd.DataFrame(T4).to_csv(O+'T_Table4_downscaling_1985_2020.csv',index=False); pd.concat(PS).to_csv(O+'T_per_station_skill_1985_2020.csv',index=False)
pd.DataFrame(SE).to_csv(O+'T_seasonal_skill_1985_2020.csv',index=False); pd.DataFrame(EL).to_csv(O+'T_elevation_bins_skill_1985_2020.csv',index=False)
pd.concat(PSS).to_csv(O+'T_per_station_seasonal_skill_1985_2020.csv',index=False); pd.DataFrame(NUM).to_csv(O+'T_sect4_numbers_1985_2020.csv',index=False)
pd.set_option('display.width',250)
print(pd.DataFrame(T4)[['window','variable','group','stations','bias_ERA5L','bias_Ours','rmse_ERA5L','rmse_LAPSE','rmse_REG','rmse_Ours','rmse_reduction_pct']].round(3).to_string())
print(pd.DataFrame(NUM).pivot(index='key',columns='window',values='value').to_string())
print(pd.DataFrame(SE).round(3).to_string()); print(pd.DataFrame(EL).round(3).to_string())
