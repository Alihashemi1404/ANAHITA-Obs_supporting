"""Heavy-precipitation benchmark metrics (days >= station wet-day P95, Rx1day) used by precipitation_global_benchmark.py.
"""
import numpy as np, pandas as pd
exec(open('benchmark_extreme_events.py').read().split("yrs=DATES.year.values")[0])   # loads obs, P, mk, sid, DATES
yrs=DATES.year.values; rows=[]
def pb(p,o): return 100*(p.sum()-o.sum())/o.sum() if o.sum()>0 else np.nan
def pbg(p,o): return 100*(p.sum()-o.sum())/p.sum() if p.sum()>0 else np.nan
for j in range(len(sid)):
    m=mk[:,j]
    if m.sum()<365: continue
    o=obs[m,j].astype(float); tt=np.nonzero(m)[0]; wo=o>=1
    long=(m.sum()>=5*365)&(wo.sum()>=50)
    if long:
        q95,q99=np.percentile(o[wo],[95,99]); E95=o>=q95; E99=o>=q99
        df=pd.DataFrame(dict(y=yrs[tt],o=o)); full=(df.groupby('y').size()>=0.8*365)
    for name,M in P.items():
        p=M[m,j].astype(float)
        so,sp=o.std(),p.std(); r=np.corrcoef(o,p)[0,1] if so>0 and sp>0 else np.nan
        a=sp/so if so>0 else np.nan; b=p.mean()/o.mean() if o.mean()>0 else np.nan
        d=dict(station_id=sid[j],group='gauges' if sid[j].startswith('IRP') else 'synoptic',product=name,n_days=int(m.sum()),
               kge=1-np.sqrt((r-1)**2+(a-1)**2+(b-1)**2),r=r,alpha=a,beta=b,pbias=pb(p,o),pbias_gridden=pbg(p,o),
               rmse=np.sqrt(np.mean((p-o)**2)),freq_bias_1mm=100*((p>=1).sum()/max(wo.sum(),1)-1))
        if long:
            d.update(rmse_p95days=np.sqrt(np.mean((p[E95]-o[E95])**2)),pbias_p95days=pb(p[E95],o[E95]),pbias_gridden_p95days=pbg(p[E95],o[E95]),
                     rmse_p99days=np.sqrt(np.mean((p[E99]-o[E99])**2)),pbias_p99days=pb(p[E99],o[E99]))
            g=pd.DataFrame(dict(y=yrs[tt],o=o,p=p)).groupby('y').max()[full]
            if len(g)>=8:
                d.update(rmse_rx1day=np.sqrt(np.mean((g.p-g.o)**2)),pbias_rx1day=pb(g.p.values,g.o.values),pbias_gridden_rx1day=pbg(g.p.values,g.o.values),r_rx1day=np.corrcoef(g.o,g.p)[0,1])
        rows.append(d)
D=pd.DataFrame(rows); D.to_csv('components_extremes_per_station_2001_2018.csv',index=False)
order=['Ours LOO','Ours block CV','GPCC','MSWEP','ERA5-Land','CPC','CHIRPS']
cols=['kge','r','alpha','beta','pbias','rmse','freq_bias_1mm','rmse_p95days','pbias_p95days','rmse_p99days','pbias_p99days','rmse_rx1day','pbias_rx1day','r_rx1day','pbias_gridden','pbias_gridden_p95days','pbias_gridden_rx1day']
S=D.groupby('product')[cols].median().loc[order]; S.insert(0,'n_stations',D.groupby('product').size().loc[order])
G=D.groupby(['group','product'])[cols].median().reset_index()
S.round(3).to_csv('components_extremes_summary_2001_2018.csv'); G.round(3).to_csv('components_extremes_by_group_2001_2018.csv',index=False)
pd.set_option('display.width',300); print(S.round(3).to_string())
