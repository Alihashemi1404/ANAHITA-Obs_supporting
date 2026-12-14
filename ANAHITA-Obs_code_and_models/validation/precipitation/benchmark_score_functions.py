"""Benchmark scoring functions (KGE components, PBias, RMSE, wet-day frequency bias) used by precipitation_global_benchmark.py.
"""
import numpy as np, pandas as pd
LAG={'GPCC': 0, 'CPC': 0, 'ERA5L_0606': 0, 'ERA5L_UTC': 0, 'MSWEP': 0, 'CHIRPS': 0}
KEEP=['n_station_days', 'n_stations', 'n_stations_kge', 'kge_st_median', 'kge_st_p25', 'kge_st_p75', 'r_st_median', 'alpha_st_median', 'beta_st_median', 'kge_pooled', 'r_pooled', 'alpha_pooled', 'beta_pooled', 'freq_bias_1_pct', 'pod_1', 'far_1', 'csi_1', 'wetfreq_obs_1', 'wetfreq_pred_1', 'p99_ratio_wet1', 'rx1day_ratio_pooled', 'rx1day_ratio_st_median', 'rx1day_n_station_years', 'monthly_n_stations', 'monthly_kge_st_median', 'monthly_kge_st_p25', 'monthly_kge_st_p75', 'mean_obs', 'mean_pred']

def shift(M,k):
    out=np.full_like(M,np.nan)
    if k==0: return M.copy()
    if k>0: out[:-k]=M[k:]
    else: out[-k:]=M[:k]
    return out


def lagtable(name,M,years):
    rows=[]
    tsel=np.isin(yr,years)
    for k in (-1,0,1):
        Ms=shift(M,k)
        for g,gm in (('all',~isl),('gauges',(~isl)&(grp=='gauges')),('synoptic',(~isl)&(grp=='synoptic'))):
            mk=np.isfinite(obs)&np.isfinite(Ms)&tsel[:,None]&gm[None,:]
            o=obs[mk].astype(float); p=Ms[mk].astype(float)
            rows.append(dict(product=name,lag_k=k,group=g,years=f'{years[0]}-{years[-1]}',n_station_days=int(mk.sum()),pooled_r=np.corrcoef(o,p)[0,1]))
    return rows


def frame(mask, cols):
    Ti,Ji=np.nonzero(mask)
    d=dict(station_id=sid[Ji], date=L.DATES[Ti], obs=obs[Ti,Ji].astype(float))
    for k,M in cols.items(): d[k]=M[Ti,Ji].astype(float)
    df=pd.DataFrame(d); df['year']=df.date.dt.year; df['month']=df.date.dt.month; return df


def build(years, prods):
    tsel=np.isin(yr,years)
    mk=np.isfinite(obs)&np.isfinite(loo)&np.isfinite(blk)&tsel[:,None]&(~isl)[None,:]
    cols=dict(OURS)
    for p_ in prods:
        Ms=shift(P[p_],LAG[p_]); mk&=np.isfinite(Ms); cols[p_]=Ms
    df=frame(mk,cols); df['group']=np.where(df.station_id.str.startswith('IRP'),'gauges','synoptic')
    df['cell1']=pd.Series(cell1,index=sid).loc[df.station_id].values
    return df


def st_cont(df,mth,thr=1.0):
    o=df.obs.values>=thr; p_=df[mth].values>=thr
    g=pd.DataFrame(dict(k=df.station_id.values,h=o&p_,f=p_&~o,mi=o&~p_,wo=o,wp=p_)).groupby('k').sum()
    g=g[df.groupby('station_id').size().loc[g.index]>=365]
    with np.errstate(invalid='ignore',divide='ignore'):
        return dict(csi_1_st_median=float(np.nanmedian(g.h/(g.h+g.f+g.mi).replace(0,np.nan))),
                    pod_1_st_median=float(np.nanmedian(g.h/g.wo.replace(0,np.nan))),
                    far_1_st_median=float(np.nanmedian(g.f/g.wp.replace(0,np.nan))),
                    freq_bias_1_pct_st_median=float(np.nanmedian(100*(g.wp/g.wo.replace(0,np.nan)-1))))


def boot(Ko,Kp,nb=2000,seed=1):
    j=Ko.index.intersection(Kp.index); a=Ko.loc[j].kge.values; b=Kp.loc[j].kge.values
    ok=np.isfinite(a)&np.isfinite(b); a,b=a[ok],b[ok]; rng=np.random.default_rng(seed); n=len(a)
    idx=rng.integers(0,n,(nb,n)); dm=np.median(a[idx],1)-np.median(b[idx],1); dp=np.median((a-b)[idx],1)
    return dict(n_st_paired=n, dKGE_median_diff=float(np.median(a)-np.median(b)), dKGE_ci_lo=float(np.percentile(dm,2.5)), dKGE_ci_hi=float(np.percentile(dm,97.5)),
                dKGE_paired_median=float(np.median(a-b)), dKGE_paired_ci_lo=float(np.percentile(dp,2.5)), dKGE_paired_ci_hi=float(np.percentile(dp,97.5)), share_st_ours_better_pct=float(100*(a>b).mean()))


def score(comp, years, prods):
    df=build(years,prods); rows=[]; per=[]
    for g,dg in (('all',df),('gauges',df[df.group=='gauges']),('synoptic',df[df.group=='synoptic'])):
        K={mth:S.station_kge(dg.station_id.values,dg.obs.values,dg[mth].values,365) for mth in list(OURS)+prods}
        for mth in list(OURS)+prods:
            r=S.core(dg,mth); r={k:r[k] for k in KEEP}; r.update(st_cont(dg,mth))
            row=dict(comparison=comp,period=f'{years[0]}-{years[-1]}',group=g,product=mth,lag_k=LAG.get(mth,0),**r)
            if mth not in OURS:
                for o_ in OURS: row.update({f'{k}_vs_{o_}':v for k,v in boot(K[o_],K[mth]).items()})
            rows.append(row)
            if g=='all': per.append(K[mth].assign(product=mth,comparison=comp))
    # supplementary 1-degree aggregation
    agg=df.groupby(['cell1','date']).agg(n=('obs','size'),obs=('obs','mean'),**{m_:(m_,'mean') for m_ in list(OURS)+prods}).reset_index()
    agg=agg[agg.n>=3]; nst=df.groupby('cell1').station_id.nunique(); agg=agg[agg.cell1.isin(nst[nst>=3].index)]
    sup=[]
    for mth in list(OURS)+prods:
        Kc=S.station_kge(agg.cell1.values,agg.obs.values,agg[mth].values,365)
        sup.append(dict(comparison=comp,period=f'{years[0]}-{years[-1]}',product=mth,n_cells=len(Kc),kge_cell_median=float(Kc.kge.median()),r_cell_median=float(Kc.r.median()),alpha_cell_median=float(Kc.alpha.median()),beta_cell_median=float(Kc.beta.median())))
    return pd.DataFrame(rows), pd.concat(per).reset_index().rename(columns={'k':'station_id','index':'station_id'}), pd.DataFrame(sup), len(df)


def t8(R):
    out=[]
    A=R[R.group=='all'].set_index('product'); G=R[R.group=='gauges'].set_index('product'); Sy=R[R.group=='synoptic'].set_index('product')
    for p_ in A.index:
        a=A.loc[p_]; f=lambda x:f'{x:.2f}'
        d=dict(comparison=a.comparison,period=a.period,product=NAME[p_],n_stations=int(a.n_stations_kge),n_station_days=int(a.n_station_days),
            daily_KGE_st_median=round(a.kge_st_median,3),daily_KGE_IQR=f'{a.kge_st_p25:.2f}–{a.kge_st_p75:.2f}',
            daily_KGE_gauges=round(G.loc[p_].kge_st_median,3),daily_KGE_synoptic=round(Sy.loc[p_].kge_st_median,3),daily_KGE_pooled=round(a.kge_pooled,3),
            r_st_median=round(a.r_st_median,3),alpha_st_median=round(a.alpha_st_median,3),beta_st_median=round(a.beta_st_median,3),
            freq_bias_1mm_pct=round(a.freq_bias_1_pct,1),POD_1mm=round(a.pod_1,3),FAR_1mm=round(a.far_1,3),CSI_1mm=round(a.csi_1,3),CSI_1mm_st_median=round(a.csi_1_st_median,3),
            P99_wet_ratio=round(a.p99_ratio_wet1,3),Rx1day_ratio=round(a.rx1day_ratio_pooled,3),monthly_KGE_st_median=round(a.monthly_kge_st_median,3))
        for o_,lab in (('Ours_LOO','LOO'),('Ours_blockCV','blockCV')):
            if p_ in OURS: d[f'dKGE_{lab}_minus_product']=''; continue
            d[f'dKGE_{lab}_minus_product']=f"{a[f'dKGE_median_diff_vs_{o_}']:.3f} [{a[f'dKGE_ci_lo_vs_{o_}']:.3f}, {a[f'dKGE_ci_hi_vs_{o_}']:.3f}]"
        d['share_stations_blockCV_better_pct']='' if p_ in OURS else round(a['share_st_ours_better_pct_vs_Ours_blockCV'],1)
        out.append(d)
    return pd.DataFrame(out)


def fig8(R_main,R_ms,fn):
    order=[p_ for p_ in ['Ours_LOO','Ours_blockCV','GPCC','CPC','CHIRPS','ERA5L_0606','MSWEP'] if p_ in set(R_main['product'])|{'MSWEP'}]
    def val(prod,grp,col):
        R=R_ms if prod=='MSWEP' else R_main
        return float(R[(R['product']==prod)&(R.group==grp)][col].iloc[0])
    panels=[('kge_st_median','Daily KGE',None),('monthly_kge_st_median','Monthly KGE',None),('csi_1_st_median','Critical success index (≥1 mm)',None),
            ('freq_bias_1_pct','Wet-day frequency bias (%)',0),('p99_ratio_wet1','Wet-day P99 ratio',1),('rx1day_ratio_pooled','Rx1day ratio',1)]
    fig,axs=plt.subplots(2,3,figsize=(7.2,4.9),sharex=True)
    x=np.arange(len(order))
    for ax,(col,tt,ref),let in zip(axs.ravel(),panels,'abcdef'):
        v=[val(p_,'all',col) for p_ in order]
        base=ref if ref is not None else 0
        ax.bar(x,np.array(v)-base,bottom=base,color=[COL[p_] for p_ in order],width=0.62,hatch=None,edgecolor='none',zorder=1)
        b=ax.patches[-1]; b.set_hatch('////'); b.set_edgecolor('white')  # MSWEP different window
        ax.plot(x-0.12,[val(p_,'gauges',col) for p_ in order],'o',ms=3.6,mfc='white',mec='k',mew=0.7,ls='none',zorder=3)
        ax.plot(x+0.12,[val(p_,'synoptic',col) for p_ in order],'^',ms=3.8,mfc='k',mec='k',ls='none',zorder=3)
        if ref is not None: ax.axhline(ref,color='k',lw=0.6,zorder=2)
        ax.set_title(tt,loc='left'); panel_letter(ax,let); ax.margins(y=0.06)
        ax.set_xticks(x); ax.set_xticklabels([LABEL[p_] for p_ in order],rotation=60,ha='right')
    for ax in axs[0]: ax.set_ylim(0,None)
    h=[mpl.patches.Patch(color=COL['Ours_LOO'],label='This product, strict LOO'),mpl.patches.Patch(color=COL['Ours_blockCV'],label='This product, 150-km block CV'),
       mpl.patches.Patch(color=COL['GPCC'],label='Global product (2001–2018)'),mpl.patches.Patch(facecolor=COL['MSWEP'],hatch='////',edgecolor='white',label='MSWEP (2014–2018)'),
       mpl.lines.Line2D([],[],marker='o',mfc='white',mec='k',ls='none',label='TAMAB gauges'),mpl.lines.Line2D([],[],marker='^',color='k',ls='none',label='Synoptic / co-located')]
    fig.legend(handles=h,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(0.5,-0.01))
    fig.tight_layout(rect=(0,0.09,1,1),h_pad=0.8,w_pad=1.0)
    fig.savefig(fn+'.png',dpi=300); fig.savefig(fn+'.pdf'); return fig


def fig8b(R_main,R_ms,fn):
    f=fig8(R_main,R_ms,fn+'_tmp'); 
    for ax in f.axes:
        for b in ax.patches:
            if abs(b.get_height())<0.01 and ax.get_title(loc='left') in ('Wet-day P99 ratio','Rx1day ratio'):
                x0=b.get_x(); ax.plot([x0,x0+b.get_width()],[b.get_y()+b.get_height()]*2,color=b.get_facecolor(),lw=2.2,solid_capstyle='butt',zorder=2)
    f.savefig(fn+'.png',dpi=300); f.savefig(fn+'.pdf'); plt.close(f)
    for e in ('.png','.pdf'): os.remove(fn+'_tmp'+e)
