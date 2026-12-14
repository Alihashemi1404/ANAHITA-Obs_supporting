"""Precipitation benchmark against GPCC, MSWEP, CPC, ERA5-Land and CHIRPS at station locations, 1985-2020 (Table 5, Fig. 8, Fig. S5).
Nearest valid product cell; identical station-days for all products; October 1998 to March 1999 removed (CPC gauge outage);
six island stations excluded. Uses benchmark_score_functions.py, benchmark_benchmark_components_extremes.py and benchmark_benchmark_extreme_events.py.
netCDF4.Dataset is used directly.
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import os, sys, types, time, numpy as np, pandas as pd, h5py, netCDF4 as nc, warnings; warnings.filterwarnings('ignore')
A=DATA_ROOT + '/precipitation_work'; B=DATA_ROOT + '/benchmark'
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import precipitation_scoring as SC
DATES=pd.date_range('1985-01-01','2020-12-31'); T=len(DATES); os.makedirs('gb',exist_ok=True)
with h5py.File(f'{A}/inputs/precipitation_station_daily_1985_2020.h5') as f:
    sid=f['station_id'][:].astype(str); assert (pd.to_datetime(np.char.strip(f['date'][:].astype(str)))==DATES).all(); obs=f['precipitation_mm'][:].astype(np.float32)
with h5py.File(f'{A}/eval/loo_full_chain_daily_1985_2020.h5') as f: assert list(f['station_id'][:].astype(str))==list(sid); loo=f['pred_full_chain_mm'][:]
with h5py.File(f'{A}/eval/block_cv_designB_daily_1985_2020.h5') as f: assert list(f['station_id'][:].astype(str))==list(sid); blk=f['pred_full_chain_block_cv_mm'][:]
meta=pd.read_csv(f'{A}/inputs/precipitation_station_metadata.csv').set_index('station_id').loc[sid]; lat=meta.latitude_current.values; lon=meta.longitude_current.values; NS=len(sid)
maps={k:pd.read_csv(v) for k,v in dict(GPCC=f'{B}/GPCC/GPCC_station_cell_map.csv',CPC=f'{B}/CPC_precip/CPC_precip_station_cell_map.csv',ERA=f'{B}/ERA5Land_P/station_cell_map_ERA5Land_P.csv',CHIRPS=f'{B}/CHIRPS/station_cell_mapping_CHIRPS.csv',MSWEP=f'{B}/EVAL_global_benchmark/station_extractions/MSWEP_Iran_station_cell_map.csv').items()}
def tdates(d):
    t=d.variables['time']; return pd.to_datetime(nc.num2date(t[:],t.units,only_use_cftime_datetimes=False,only_use_python_datetimes=True)).normalize()
def gc(la1,lo1,la2,lo2):
    la1,lo1,la2,lo2=map(np.radians,(la1,lo1,la2,lo2)); return 6371*2*np.arcsin(np.sqrt(np.sin((la2-la1)/2)**2+np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2))
CELLROWS=[]
def extract(files,var,mp,name):
    """Existing station-cell map for stations whose coordinates are unchanged; other stations get the
    nearest cell (great-circle) valid on >=50 % of days, i.e. the nearest valid/land cell rule of the original maps."""
    mp=mp.set_index('station_id'); M=np.full((T,NS),np.nan,np.float32); first=True
    if not any(c in mp.columns for c in ('st_lat','lat')):
        mp=mp.join(maps['GPCC'].set_index('station_id')[['st_lat','st_lon']])
    lac=[c for c in mp.columns if c in ('st_lat','lat')][0]; loc_=lac.replace('lat','lon')
    for p in files:
        with nc.Dataset(p) as d:
            a=np.ma.filled(d.variables[var][:].astype(np.float32),np.nan); tt=tdates(d)
            la=d.variables[[k for k in d.variables if k.startswith('lat')][0]][:]; lo=d.variables[[k for k in d.variables if k.startswith('lon')][0]][:]
        if first:
            known=np.isin(sid,mp.index); same=np.zeros(NS,bool)
            same[known]=(np.abs(mp.loc[sid[known],lac].values-lat[known])<1e-6)&(np.abs(mp.loc[sid[known],loc_].values-lon[known])<1e-6)
            iy=np.zeros(NS,int); ix=np.zeros(NS,int); iy[same]=mp.loc[sid[same],'iy'].values; ix[same]=mp.loc[sid[same],'ix'].values
            v=np.isfinite(a).mean(0)>=0.5; LA,LO=np.meshgrid(la,lo,indexing='ij')
            for j in np.flatnonzero(~same):
                dd=gc(lat[j],lon[j],LA,LO); dd[~v]=np.inf; iy[j],ix[j]=np.unravel_index(np.argmin(dd),dd.shape)
                CELLROWS.append(dict(product=name,station_id=sid[j],status='moved' if known[j] else 'new',lat=lat[j],lon=lon[j],iy=int(iy[j]),ix=int(ix[j]),cell_lat=float(la[iy[j]]),cell_lon=float(lo[ix[j]]),dist_km=float(dd[iy[j],ix[j]]),
                    old_iy=int(mp.loc[sid[j],'iy']) if known[j] else -1,old_ix=int(mp.loc[sid[j],'ix']) if known[j] else -1))
            first=False; IJ=(iy.copy(),ix.copy())
        k=DATES.get_indexer(tt); ok=k>=0; M[k[ok]]=a[ok][:,iy,ix]
    return M,IJ
Y=range(1985,2021); P={}; NEW={}
P['GPCC'],IJG=extract([f'{B}/GPCC/GPCC_Iran_daily_{y}.nc' for y in ('1985_1989','1990_2019','2020')],'precip',maps['GPCC'],'GPCC')
P['CPC'],_=extract([f'{B}/CPC_precip/CPC_precip_Iran_daily_{y}.nc' for y in ('1985_1989','1990_2019','2020')],'precip',maps['CPC'],'CPC')
P['ERA5L_0606'],_=extract([f'{B}/ERA5Land_P/ERA5Land_tp_daily_Iran_{y}.nc' for y in Y],'tp_0606',maps['ERA'],'ERA5L')
P['ERA5L_UTC'],_=extract([f'{B}/ERA5Land_P/ERA5Land_tp_daily_Iran_{y}.nc' for y in Y],'tp_utc',maps['ERA'],'ERA5L_UTC')
P['CHIRPS'],_=extract([f'{B}/CHIRPS/chirps-v2.0_daily_p05_iran_{y}.nc' for y in Y],'precip',maps['CHIRPS'],'CHIRPS')
P['MSWEP'],_=extract([f'{B}/MSWEP_Iran/MSWEP_Iran_{y}.nc' for y in Y],'precipitation',maps['MSWEP'],'MSWEP')
# ---- protocol scoring (unchanged functions)
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'benchmark_score_functions.py')).read()); L=types.SimpleNamespace(DATES=DATES); S=SC
GAUGE_ID_PREFIX = os.environ.get('GAUGE_ID_PREFIX', 'TAMAB')  # identifier prefix of the TAMAB gauges in the station input (set before running)
# ISL: the six island stations (IDs as in precipitation_stations.csv)
ISL=['P2683', 'P2684', 'P2319', 'P2300', 'P2643', 'P2680']; isl=np.isin(sid,ISL); grp=np.where(pd.Series(sid).str.startswith(GAUGE_ID_PREFIX),'gauges','synoptic'); yr=DATES.year.values
cell1=IJG[0]*100+IJG[1]
pd.DataFrame(CELLROWS).to_csv('gb/station_cell_map_updates.csv',index=False)
OURS={'Ours_LOO':loo,'Ours_blockCV':blk}; PRODS=['GPCC','CPC','CHIRPS','ERA5L_0606','ERA5L_UTC','MSWEP']
LAGT=pd.DataFrame(sum([lagtable(p_,P[p_],list(range(2005,2015))) for p_ in PRODS],[]))   # pre-registered lag window
OUT_=(DATES>=pd.Timestamp('1998-10-01'))&(DATES<=pd.Timestamp('1999-03-31'))
def build(years, prods):
    tsel=np.isin(yr,years)&~OUT_; mk=np.isfinite(obs)&np.isfinite(loo)&np.isfinite(blk)&tsel[:,None]&(~isl)[None,:]; cols=dict(OURS)
    for p_ in prods: Ms=shift(P[p_],LAG[p_]); mk&=np.isfinite(Ms); cols[p_]=Ms
    df=frame(mk,cols); df['group']=np.where(df.station_id.str.startswith('IRP'),'gauges','synoptic'); df['cell1']=pd.Series(cell1,index=sid).loc[df.station_id].values; return df
NAME={'Ours_LOO':'This product (strict LOO)','Ours_blockCV':'This product (150-km block CV)','GPCC':'GPCC FDD v2022 (1.0°)','CPC':'CPC Unified V1.0 (0.5°)','CHIRPS':'CHIRPS v2.0 (0.05°)','ERA5L_0606':'ERA5-Land 06–06 UTC (0.1°)','ERA5L_UTC':'ERA5-Land 00–24 UTC (0.1°)','MSWEP':'MSWEP V2.8 (0.1°)'}
R,PER,SUP,N=score('main',list(range(1985,2021)),PRODS); T8=t8(R)
R.assign(product_name=R['product'].map(NAME)).to_csv('gb/benchmark_scorecard_full_1985_2020.csv',index=False); T8.to_csv('gb/Table_global_benchmark_protocol_1985_2020.csv',index=False)
PER.to_csv('gb/per_station_daily_KGE_1985_2020.csv',index=False); SUP.to_csv('gb/supp_1deg_cellmean_KGE_1985_2020.csv',index=False); LAGT.to_csv('gb/lag_table_day_alignment_2005_2014.csv',index=False)
# ---- national products: HCX-IR (nearest cell valid in 1990 tasmax, as in components_hcx.py) and Asfazari (components_asf.py)
with nc.Dataset(f'{B}/HCX-IR-Obs_daily_1980-2012.nc') as d:
    th=tdates(d); hla=d.variables['lat'][:]; hlo=d.variables['lon'][:]; i90=np.flatnonzero(th.year==1990)
    valid=np.isfinite(np.ma.filled(d.variables['tasmax'][i90[0]:i90[-1]+1].astype(np.float32),np.nan)).mean(0)>0.5; LA,LO=np.meshgrid(hla,hlo,indexing='ij'); ij=[]
    for a,b in zip(lat,lon):
        dd=(LA-a)**2+((LO-b)*np.cos(np.radians(a)))**2; dd[~valid]=np.inf; ij.append(np.unravel_index(np.argmin(dd),dd.shape))
    ij=np.array(ij); sel=np.flatnonzero((th>=DATES[0])&(th<=pd.Timestamp('2012-12-31'))); H=np.full((T,NS),np.nan,np.float32)
    for c0 in range(0,len(sel),730):
        s_=sel[c0:c0+730]; H[DATES.get_indexer(th[s_])]=np.ma.filled(d.variables['pr'][s_[0]:s_[-1]+1].astype(np.float32),np.nan)[:,ij[:,0],ij[:,1]]
g_=np.load(f'{B}/EVAL_ASFEZARY/v_new/GridParameters.npz'); n_=np.load(f'{B}/EVAL_ASFEZARY/v_new/ANGDPDB.npz')
iy_,ix_=np.nonzero(g_['in_iran'].astype(bool)); la_g,lo_g=g_['latg'][iy_,ix_],g_['long'][iy_,ix_]
cc=np.array([(iy_[k],ix_[k]) for k in [np.argmin(np.hypot((lo_g-b)*np.cos(np.radians(a)),la_g-a)) for a,b in zip(lat,lon)]])
Dd=n_['Date']; ad=pd.to_datetime(dict(year=Dd[:,3].astype(int),month=Dd[:,4].astype(int),day=Dd[:,5].astype(int)))
Az=np.full((T,NS),np.nan,np.float32); ti=DATES.get_indexer(ad); ok=ti>=0; Az[ti[ok]]=(n_['p'][cc[:,0],cc[:,1],:].T.astype(np.float32)*0.1)[ok]
# ---- components / extremes (Table 5, Fig. 8): same paired set as the protocol
mk=np.isfinite(obs)&np.isfinite(loo)&np.isfinite(blk)&(~OUT_)[:,None]&(~isl)[None,:]
for p_ in PRODS: mk&=np.isfinite(P[p_])
Pc={'Ours LOO':loo,'Ours block CV':blk,'GPCC':P['GPCC'],'MSWEP':P['MSWEP'],'ERA5-Land':P['ERA5L_0606'],'CPC':P['CPC'],'CHIRPS':P['CHIRPS']}
csrc=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'benchmark_components_extremes.py')).read(); body=csrc[csrc.index('\nyrs=DATES.year.values')+1:csrc.index("D=pd.DataFrame(rows)")]
def run(Pd,M):
    gg={'np':np,'pd':pd,'DATES':DATES,'sid':sid,'obs':obs,'P':Pd,'mk':M}; exec(body,gg); return pd.DataFrame(gg['rows'])
mkH=mk&(DATES.year<=2012)[:,None]&np.isfinite(H); mkA=mk&(DATES<=pd.Timestamp('2016-03-19'))[:,None]&np.isfinite(Az)
D0=run(Pc,mk); DH=run({'HCX-IR':H},mkH); DA=run({'Asfazari':Az},mkA)
DRH=run({'Ours LOO':loo,'Ours block CV':blk},mkH); DRH['product']+=' (1985-2012)'; DRA=run({'Ours LOO':loo,'Ours block CV':blk},mkA); DRA['product']+=' (1985-2016)'
Dall=pd.concat([D0,DH,DA],ignore_index=True); order=['Ours LOO','Ours block CV','GPCC','MSWEP','ERA5-Land','CPC','CHIRPS','HCX-IR','Asfazari']
cols=['kge','r','alpha','beta','pbias','rmse','freq_bias_1mm','rmse_p95days','pbias_p95days','rmse_p99days','pbias_p99days','rmse_rx1day','pbias_rx1day','r_rx1day','pbias_gridden','pbias_gridden_p95days','pbias_gridden_rx1day']
Sm=Dall.groupby('product')[cols].median().loc[order]; Sm.insert(0,'n_stations',Dall.groupby('product').size().loc[order])
Sm.insert(1,'n_stations_heavy',Dall.groupby('product').pbias_p95days.count().loc[order]); Sm.insert(2,'n_stations_rx1day',Dall.groupby('product').pbias_rx1day.count().loc[order])
Dall.to_csv('gb/components_extremes_per_station_1985_2020_withHCX_ASF.csv',index=False); Sm.round(3).to_csv('gb/components_extremes_summary_1985_2020_withHCX_ASF.csv')
Dall.groupby(['group','product'])[cols].median().reset_index().round(3).to_csv('gb/components_extremes_by_group_1985_2020_withHCX_ASF.csv',index=False)
DR=pd.concat([DRH,DRA]); Rref=DR.groupby('product')[cols].median(); Rref.insert(0,'n_stations',DR.groupby('product').size()); Rref.round(3).to_csv('gb/components_ours_reference_HCX_1985_2012_ASF_1985_2016.csv')
pd.concat([DRH,DH,DRA,DA]).groupby(['group','product'])[['kge','freq_bias_1mm']].median().round(3).to_csv('gb/components_ours_vs_national_by_group.csv')
esrc=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'benchmark_extreme_events.py')).read(); gg={'np':np,'pd':pd,'DATES':DATES,'sid':sid,'obs':obs,'P':Pc,'mk':mk}
exec(esrc[esrc.index('yrs=DATES.year.values'):esrc.index("D=pd.DataFrame(per)")],gg); DE=pd.DataFrame(gg['per'])
SE=DE.groupby('product').median(numeric_only=True); SE['n_stations']=DE.groupby('product').size(); DE.to_csv('gb/extreme_events_per_station_1985_2020.csv',index=False); SE.loc[order[:7]].round(3).to_csv('gb/extreme_events_summary_1985_2020.csv')
# ---- Fig. S5 tables (s5_national.py logic): (a) early 1985-2000 vs late 2001-2020 segments of the paired set (homogeneity check); (b) 1-degree cell means
NAT={'HCX-IR':H,'Asfazari':Az}; keep=~isl; fbf=lambda p,o: 100*((p>=1).sum()/(o>=1).sum()-1); rows=[]
for perl,(y0,y1) in [('1985-2000',(1985,2000)),('2001-2020',(2001,2020))]:
    pm=mk&((DATES.year>=y0)&(DATES.year<=y1))[:,None]
    for name,M in list(Pc.items())+list(NAT.items()):
        q=pm&np.isfinite(M); rows.append(dict(segment=perl,product=name,n_station_days=int(q.sum()),freq_bias_1_pct=fbf(M[q],obs[q]),last_date=str(DATES[np.nonzero(q.any(1))[0][-1]].date())))
pd.DataFrame(rows).to_csv('gb/s5_segment_freq_1985_2000_vs_2001_2020.csv',index=False)
def kgef(o,p): r=np.corrcoef(o,p)[0,1]; return 1-np.sqrt((r-1)**2+(p.std()/o.std()-1)**2+(p.mean()/o.mean()-1)**2)
cell=np.floor(lat).astype(int)*1000+np.floor(lon).astype(int)
def cellscores(M,mask):
    res=[]
    for c_ in np.unique(cell[keep]):
        jj=np.flatnonzero((cell==c_)&keep)
        if len(jj)<3: continue
        m=mask[:,jj]; cnt=m.sum(1); dd=cnt>0
        if dd.sum()<365: continue
        res.append(kgef(np.where(m,obs[:,jj],0).sum(1)[dd]/cnt[dd],np.where(m,np.nan_to_num(M[:,jj]),0).sum(1)[dd]/cnt[dd]))
    return np.array(res)
rb=[dict(product=n,n_cells=len(r_),kge_cell_median=np.median(r_)) for n,r_ in [(n,cellscores(M,mk)) for n,M in Pc.items()]+[(n,cellscores(M,mk&np.isfinite(M))) for n,M in NAT.items()]]
pd.DataFrame(rb).to_csv('gb/s5_1deg_cellmean_kge_1985_2020.csv',index=False)

# ---- extra outputs
import pyarrow.parquet as pq
D9=pd.date_range('1990-01-01','2019-12-31'); tk=DATES.get_indexer(D9); unchanged=~np.isin(sid,pd.DataFrame(CELLROWS).station_id.unique()); ver=[]
for k,(p,v) in {'GPCC':(f'{B}/GPCC/GPCC_station_extraction_1990_2019.parquet','precip'),'CPC':(f'{B}/CPC_precip/CPC_precip_station_extraction_1990_2019.parquet','precip'),
     'ERA5L_0606':(f'{B}/ERA5Land_P/ERA5Land_P_stations_0606.parquet','0606'),'ERA5L_UTC':(f'{B}/ERA5Land_P/ERA5Land_P_stations_utc.parquet','utc'),
     'CHIRPS':(f'{B}/CHIRPS/chirps_daily_station_extraction.parquet',None),'MSWEP':(f'{B}/EVAL_global_benchmark/station_extractions/MSWEP_Iran_station_extraction_1990_2019.parquet',None)}.items():
    t=pq.read_table(p).to_pandas()
    if v: t=t[t.variant.astype(str)==v]
    s_=pd.Index(sid).get_indexer(t.station_id.astype(str)); d_=DATES.get_indexer(t.date); ok=(s_>=0)&(d_>=0)
    Rm=np.full((T,NS),np.nan,np.float32); Rm[d_[ok],s_[ok]]=t.value.to_numpy(np.float32)[ok]
    a_=P[k][tk][:,unchanged]; b_=Rm[tk][:,unchanged]; both=np.isfinite(a_)&np.isfinite(b_)
    ver.append(dict(product=k,n_stations=int(unchanged.sum()),n_compared=int(both.sum()),max_abs_diff=float(np.abs(a_-b_)[both].max()),nan_mismatch=int((np.isfinite(a_)!=np.isfinite(b_)).sum())))
    del Rm,t
pd.DataFrame(ver).to_csv('gb/extraction_check_1990_2019.csv',index=False)
pd.DataFrame(sum([[r for r in lagtable(p_,P[p_],list(range(1985,2021))) if r['group']=='all'] for p_ in PRODS],[])).to_csv('gb/lag_table_day_alignment_1985_2020_info.csv',index=False)
LAGN=pd.DataFrame(lagtable('HCX-IR',H,list(range(1985,2013)))+lagtable('Asfazari',Az,list(range(1985,2017))))
pd.concat([LAGT,LAGN]).to_csv('gb/lag_table_day_alignment_2005_2014.csv',index=False)
rown={'Ours LOO':'This product, LOO','Ours block CV':'This product, block CV','GPCC':'GPCC (1°)','MSWEP':'MSWEP (0.1°)','ERA5-Land':'ERA5-Land (0.1°)','CPC':'CPC (0.5°)','CHIRPS':'CHIRPS (0.05°)','HCX-IR':'HCX-IR (0.125°)','Asfazari':'Asfazari (10 km)'}
perd={'HCX-IR':'1985-01-01..2012-12-31','Asfazari':'1985-01-01..2016-03-19'}
pd.DataFrame({'Product':[rown[p] for p in order],'Daily KGE':Sm.kge.round(2).values,'r':Sm.r.round(2).values,'alpha':Sm.alpha.round(2).values,'beta':Sm.beta.round(2).values,
 'PBias (%)':Sm.pbias.round(1).values,'Wet-day freq. bias (%)':Sm.freq_bias_1mm.round(1).values,'PBias >= P95 days (%)':Sm.pbias_p95days.round(1).values,
 'Rx1day PBias (%)':Sm.pbias_rx1day.round(1).values,'Rx1day r':Sm.r_rx1day.round(2).values,'n_stations':Sm.n_stations.values,'n_stations_heavy_precip':Sm.n_stations_heavy.values,
 'paired_period':[perd.get(p,'1985-01-01..2020-12-31') for p in order]}).to_csv('gb/Table5_global_benchmark_1985_2020.csv',index=False)
fm=np.isfinite(obs)&np.isfinite(loo)&np.isfinite(blk); Ti,Ji=np.nonzero(fm); san=[]
for nm_,M_ in (('LOO',loo),('blockCV',blk)):
    K_=SC.station_kge(sid[Ji],obs[Ti,Ji].astype(float),M_[Ti,Ji].astype(float),365); san.append(dict(set='full record',method=nm_,n_station_days=int(fm.sum()),n_stations=len(K_),kge_st_median=float(K_.kge.median())))
days=mk.any(1); san.append(dict(set='paired benchmark',method='-',n_station_days=int(mk.sum()),n_stations=int(mk.any(0).sum()),n_days=int(days.sum()),first_day=str(DATES[days][0].date()),last_day=str(DATES[days][-1].date()),
    n_gauges=int((mk.any(0)&(grp=='gauges')).sum()),n_synoptic=int((mk.any(0)&(grp=='synoptic')).sum()),station_days_2019=int(mk[DATES.year==2019].sum())))
pd.DataFrame(san).to_csv('gb/sanity_and_paired_set_summary.csv',index=False)
