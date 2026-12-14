"""Temperature benchmark (Table 6, Fig. 9) against raw ERA5-Land, lapse-rate-adjusted ERA5-Land, CPC, MERRA-2 and HCX-IR on matched station-days;
CPC Tmin below -40 degC removed.
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import numpy as np, pandas as pd, os
B=DATA_ROOT + '/benchmark/EVAL_temperature_benchmark/'; O='p2/out/'
SEAS={12:'DJF',1:'DJF',2:'DJF',3:'MAM',4:'MAM',5:'MAM',6:'JJA',7:'JJA',8:'JJA',9:'SON',10:'SON',11:'SON'}
def ld(f,variant,v):
    q=pd.read_parquet(B+f,filters=[('variant','==',variant),('variable','==',v)],columns=['station_id','date','value']+(['n_reports'] if 'CPC' in f else []))
    q['date']=pd.to_datetime(q.date); return q
res=[]; seas=[]; perst=[]; t8=[]; notes=[]
for v in ['tmax','tmin']:
    m=pd.read_parquet(f'p2/master_{v}_1985_2020.parquet',columns=['station_id','date','year','month','station_type','obs','final','era5','lapse'])
    c=ld('CPC_temp_station_series_1985_2020.parquet','native',v).rename(columns={'value':'CPC'})
    if v=='tmin':
        nscr=int((c.CPC<-40).sum()); c.loc[c.CPC<-40,'CPC']=np.nan
    mr=ld('MERRA2_station_series_1985_2020.parquet','syn',v).rename(columns={'value':'MERRA2'})
    h=ld('HCX_IR_station_series_1985_2012.parquet','native',v).rename(columns={'value':'HCX'})
    d=m.merge(c,on=['station_id','date'],how='left').merge(mr,on=['station_id','date'],how='left').merge(h,on=['station_id','date'],how='left')
    if v=='tmin':
        notes.append(dict(key='cpc_tmin_lt_m40_screened_matched_rows',value=int((m.merge(ld('CPC_temp_station_series_1985_2020.parquet','native',v),on=['station_id','date']).value<-40).sum())))
    d=d.rename(columns={'final':'Ours','era5':'ERA5L','lapse':'LAPSE'}); d['season']=d.month.map(SEAS)
    for W,(y0,y1) in {'1990-2019':(1990,2019),'1985-2020':(1985,2020)}.items():
        g=d[(d.year>=y0)&(d.year<=y1)].dropna(subset=['obs','Ours','ERA5L','LAPSE','CPC','MERRA2'])
        rng=np.random.default_rng(42)
        P=['Ours','ERA5L','LAPSE','CPC','MERRA2']
        st=g.station_id.unique(); si=pd.Index(st).get_indexer(g.station_id)
        n_s=np.bincount(si,minlength=len(st)).astype(float)
        SSE={p:np.bincount(si,(g[p]-g.obs).values.astype(float)**2,minlength=len(st)) for p in P}
        boots={p:[] for p in P}; dboot={p:[] for p in P}
        for b in range(1000):
            w=np.bincount(rng.choice(len(st),len(st)),minlength=len(st)); n=(w*n_s).sum(); ro=np.sqrt((w*SSE['Ours']).sum()/n)
            for p in P: r_=np.sqrt((w*SSE[p]).sum()/n); boots[p].append(r_); dboot[p].append(r_-ro)
        ps=pd.DataFrame({p:np.sqrt(SSE[p]/n_s) for p in P}|{'n':n_s},index=st); ps=ps[ps.n>=30]
        ps.index.name='station_id'; perst.append(ps.reset_index().assign(variable=v,window=W))
        for p in P:
            e=(g[p]-g.obs).values
            res.append(dict(window=W,variable=v,product=p,n_station_days=len(g),n_stations=len(st),bias=e.mean(),rmse=np.sqrt((e**2).mean()),
                rmse_ci_lo=np.percentile(boots[p],2.5),rmse_ci_hi=np.percentile(boots[p],97.5),mae=np.abs(e).mean(),r=np.corrcoef(g[p],g.obs)[0,1],
                station_median_rmse=ps[p].median(),diff_vs_ours_ci_lo=np.percentile(dboot[p],2.5),diff_vs_ours_ci_hi=np.percentile(dboot[p],97.5),
                pct_stations_ours_better=(ps.Ours<ps[p]).mean()*100 if p!='Ours' else np.nan))
            for s_,gg in g.groupby('season'): seas.append(dict(window=W,variable=v,product=p,season=s_,rmse=np.sqrt(((gg[p]-gg.obs)**2).mean()),rmse_ours=np.sqrt(((gg.Ours-gg.obs)**2).mean())))
        # HCX on the same paired set, restricted to <=2012 and valid HCX
        gh=g[(g.year<=2012)&g.HCX.notna()]; sth=gh.station_id.unique(); sih=pd.Index(sth).get_indexer(gh.station_id); nh=np.bincount(sih).astype(float)
        eo=(gh.Ours-gh.obs).values; eh=(gh.HCX-gh.obs).values; So=np.bincount(sih,eo**2); Sh=np.bincount(sih,eh**2); bo=[]; bd=[]
        for b in range(1000):
            w=np.bincount(rng.choice(len(sth),len(sth)),minlength=len(sth)); n=(w*nh).sum(); rh=np.sqrt((w*Sh).sum()/n); bo.append(rh); bd.append(rh-np.sqrt((w*So).sum()/n))
        psh=pd.DataFrame({'Ours':np.sqrt(So/nh),'HCX':np.sqrt(Sh/nh),'n':nh},index=sth); psh=psh[psh.n>=30]
        res.append(dict(window=W,variable=v,product='HCX',n_station_days=len(gh),n_stations=len(sth),bias=eh.mean(),rmse=np.sqrt((eh**2).mean()),rmse_ci_lo=np.percentile(bo,2.5),rmse_ci_hi=np.percentile(bo,97.5),
            mae=np.abs(eh).mean(),r=np.corrcoef(gh.HCX,gh.obs)[0,1],station_median_rmse=psh.HCX.median(),diff_vs_ours_ci_lo=np.percentile(bd,2.5),diff_vs_ours_ci_hi=np.percentile(bd,97.5),
            pct_stations_ours_better=100*(psh.Ours<psh.HCX).mean(),ours_rmse_same_days=np.sqrt((eo**2).mean()),ours_bias_same_days=eo.mean()))
        for s_,gg in gh.groupby('season'): seas.append(dict(window=W,variable=v,product='HCX',season=s_,rmse=np.sqrt(((gg.HCX-gg.obs)**2).mean()),rmse_ours=np.sqrt(((gg.Ours-gg.obs)**2).mean())))
        perst[-1]=perst[-1].merge(psh[['HCX']].reset_index().rename(columns={'index':'station_id'}),on='station_id',how='left')
        # CPC sensitivity (caveat only): CPC row without 1985-1988 (no Iranian GTS reports)
        if W=='1985-2020':
            q=g[g.year>=1989]; notes.append(dict(key=f'{v}_CPC_rmse_excl_1985_1988_same_pairing',value=float(np.sqrt(((q.CPC-q.obs)**2).mean()))))
            notes.append(dict(key=f'{v}_Ours_rmse_excl_1985_1988_same_pairing',value=float(np.sqrt(((q.Ours-q.obs)**2).mean()))))
            q=g[g.year<=1988]; notes.append(dict(key=f'{v}_CPC_rmse_1985_1988_only',value=float(np.sqrt(((q.CPC-q.obs)**2).mean())))); notes.append(dict(key=f'{v}_CPC_bias_1985_1988_only',value=float((q.CPC-q.obs).mean())))
        # ---------- Table 8 (hcx_compare_final design): obs, Ours, ERA5L, HCX valid; <=2012; stations n>=365 per group
        G0=d[(d.year>=y0)&(d.year<=min(y1,2012))].dropna(subset=['obs','Ours','ERA5L','HCX']).copy()
        G0['group']=G0.station_type.map({'synop':'synoptic (used by HCX)','climat':'climatological (independent of HCX)'})
        rng2=np.random.default_rng(42)
        for gname,G in [('all',G0)]+list(G0.groupby('group')):
            s_=G.station_id.values; u,ii=np.unique(s_,return_inverse=True); nn=np.bincount(ii).astype(float)
            S={p:np.bincount(ii,(G[p]-G.obs).values.astype(float)**2) for p in ['Ours','ERA5L','HCX']}
            keep=nn>=365; G=G[keep[ii]]; u2=u[keep]; ii2=pd.Index(u2).get_indexer(G.station_id.values); n2=nn[keep]; S={p:S[p][keep] for p in S}
            bt=[]
            for _ in range(1000):
                w=np.bincount(rng2.choice(len(u2),len(u2)),minlength=len(u2)); n=(w*n2).sum(); bt.append(np.sqrt((w*S['HCX']).sum()/n)-np.sqrt((w*S['Ours']).sum()/n))
            psr={p:np.sqrt(S[p]/n2) for p in S}
            for p in ['Ours','ERA5L','HCX']:
                e=(G[p]-G.obs).values
                t8.append(dict(window=W,variable=v,group=gname,product=p,n_stations=len(u2),n_station_days=len(G),rmse_pooled=np.sqrt((e**2).mean()),bias=e.mean(),mae=np.abs(e).mean(),
                    r_pooled=np.corrcoef(G[p],G.obs)[0,1],rmse_station_median=np.median(psr[p]),pct_stations_ANAHITA_better=(psr['Ours']<psr[p]).mean()*100 if p!='Ours' else np.nan,
                    ci_lo=np.percentile(bt,2.5) if p=='HCX' else np.nan,ci_hi=np.percentile(bt,97.5) if p=='HCX' else np.nan))
    # HCX lag check on 2003-2012 (protocol: k in -1,0,1)
    Ow=d[(d.year>=2003)&(d.year<=2012)].pivot_table(index='date',columns='station_id',values='obs'); Hw=h.pivot_table(index='date',columns='station_id',values='HCX').reindex(columns=Ow.columns)
    for k in (-1,0,1):
        Q=Hw.shift(-k).reindex(Ow.index); a,b=Ow.values.ravel(),Q.values.ravel(); ok=np.isfinite(a)&np.isfinite(b); notes.append(dict(key=f'{v}_hcx_lag{k}_r_2003_2012',value=float(np.corrcoef(a[ok],b[ok])[0,1])))
    for p in ['CPC','MERRA2']:
        dd=d[(d.year>=1985)&(d.year<=2004)]
        for k in (-1,0,1):
            Pw=dd.pivot_table(index='date',columns='station_id',values=p); Ow2=dd.pivot_table(index='date',columns='station_id',values='obs').reindex(index=Pw.index,columns=Pw.columns)
            Q=Pw.shift(-k); a,b=Ow2.values.ravel(),Q.values.ravel(); ok=np.isfinite(a)&np.isfinite(b); notes.append(dict(key=f'{v}_{p}_lag{k}_r_1985_2004',value=float(np.corrcoef(a[ok],b[ok])[0,1])))
pd.DataFrame(res).to_csv(O+'T_Table6_benchmark_1985_2020.csv',index=False); pd.DataFrame(seas).to_csv(O+'T_Fig9_seasonal_benchmark_1985_2020.csv',index=False)
pd.concat(perst).to_csv(O+'T_Fig9_per_station_benchmark_1985_2020.csv',index=False); pd.DataFrame(t8).to_csv(O+'T_Table8_HCX_temperature_1985_2012.csv',index=False)
pd.DataFrame(notes).to_csv(O+'T_benchmark_notes_1985_2020.csv',index=False)
pd.set_option('display.width',250)
print(pd.DataFrame(res).round(3).to_string()); print(pd.DataFrame(t8).round(3).to_string()); print(pd.DataFrame(notes).to_string())
