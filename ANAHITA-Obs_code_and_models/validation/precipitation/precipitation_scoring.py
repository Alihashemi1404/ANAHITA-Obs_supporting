#!/usr/bin/env python3
"""Precipitation scoring functions: KGE (Gupta et al., 2009; r, alpha = sd_p/sd_o, beta = mean_p/mean_o), detection scores,
monthly/annual aggregates (>= 80 % coverage), quantile and annual-maximum ratios.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, h5py
import po_config as C, po_common as P

OD = C.ROOT / "loo"; LOOD = C.NET / "FINAL_LOO_CV_MONTHLY_VARIogram"; METHODS = ["twopart_new", "hybrid_crossfit", "baseline_ok"]

def load():
    L = pd.read_parquet(OD / "loo_daily_1990_2019.parquet", columns=["station_id", "date", "obs", "pred"])
    with h5py.File(C.STATION_H5) as f:
        d = f["date"][:].astype(str); ids = f["station_id"][:].astype(str); obs = f["precipitation_mm"][:]
    with h5py.File(LOOD / "LOO_predictions_and_diagnostics.h5") as f:
        d0 = f["date"][:].astype(str); b = f["predicted_mm"][:]
    with h5py.File(LOOD / "03_CROSSFITTED_HYBRID_EXPERIMENT_1990_2019/hybrid_crossfitted_predictions.h5") as f:
        d1 = f["date"][:].astype(str); h = f["predicted_hybrid_mm"][:]
    di = pd.Index(d); sidx = pd.Index(ids); t = di.get_indexer(L.date); s = sidx.get_indexer(L.station_id); assert (t >= 0).all() and (s >= 0).all()
    t0 = pd.Index(d0).get_indexer(L.date); t1 = pd.Index(d1).get_indexer(L.date); assert (t0 >= 0).all() and (t1 >= 0).all()
    o_ref = obs[t, s].astype(float); assert np.allclose(o_ref, L.obs.to_numpy(float), equal_nan=True)
    df = pd.DataFrame(dict(station_id=L.station_id.to_numpy(), date=pd.to_datetime(L.date), obs=o_ref, twopart_new=L.pred.to_numpy(float),
                           baseline_ok=b[t0, s].astype(float), hybrid_crossfit=h[t1, s].astype(float)))
    n_all = len(df); fin = np.isfinite(df[["obs"] + METHODS].to_numpy()).all(1)
    cov = dict(n_new_loo=n_all, n_common=int(fin.sum()), n_missing_hybrid=int((~np.isfinite(df.hybrid_crossfit)).sum()), n_missing_baseline=int((~np.isfinite(df.baseline_ok)).sum()))
    df = df[fin].reset_index(drop=True)
    # attributes
    sd = pd.read_csv(C.STATION_DEM); meta = pd.read_csv(C.STATION_META)
    reg = pd.Series(P.region_of(sd.longitude, sd.latitude, sd.dist_caspian_km_0p01, sd.dist_gulf_oman_km_0p01)).map(P.REGION_NAMES)
    el = sd[C.STATION_ELEV_FIELD].to_numpy(float)
    band = pd.cut(el, [-1e9, 500, 1000, 1500, 2000, 2500, 1e9], labels=["<500", "500-1000", "1000-1500", "1500-2000", "2000-2500", ">2500"], right=False)
    att = pd.DataFrame(dict(station_id=sd.station_id.astype(str), region=reg.to_numpy(), elev_band=band.astype(str), site_type=meta.site_type.astype(str).to_numpy(),
                            dem_mismatch=np.where(np.abs(sd.diff_metadata_minus_dem30_m) > 200, "mismatch_gt200m", "consistent")))
    cov["n_mismatch_stations"] = int((att.dem_mismatch == "mismatch_gt200m").sum())
    df = df.merge(att, on="station_id", how="left"); y = df.date.dt.year; mo = df.date.dt.month
    df["year"] = y; df["month"] = mo; df["decade"] = np.where(y < 2000, "1990s", np.where(y < 2010, "2000s", "2010s"))
    df["season"] = np.select([mo.isin([12, 1, 2]), mo.isin([3, 4, 5]), mo.isin([6, 7, 8])], ["DJF", "MAM", "JJA"], "SON")
    return df, cov

def kge_from(o, p):
    so, sp = o.std(), p.std(); r = np.corrcoef(o, p)[0, 1] if so > 0 and sp > 0 else np.nan
    a = sp / so if so > 0 else np.nan; b = p.mean() / o.mean() if o.mean() > 0 else np.nan
    return 1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2), r, a, b

def station_kge(key, o, p, min_n):
    """vectorised per-group KGE parts (population moments)."""
    g = pd.DataFrame(dict(k=key, o=o, p=p, oo=o * o, pp=p * p, op=o * p)).groupby("k", sort=False).agg(n=("o", "size"), o=("o", "sum"), p=("p", "sum"), oo=("oo", "sum"), pp=("pp", "sum"), op=("op", "sum"))
    g = g[g.n >= min_n]; n = g.n.to_numpy(float); mo, mp = g.o / n, g.p / n
    vo = np.maximum(g.oo / n - mo ** 2, 0); vp = np.maximum(g.pp / n - mp ** 2, 0); cov = g.op / n - mo * mp
    r = np.where((vo > 0) & (vp > 0), cov / np.sqrt(vo * vp), np.nan); a = np.where(vo > 0, np.sqrt(vp / np.where(vo > 0, vo, 1)), np.nan)
    b = np.where(mo > 0, mp / np.where(mo > 0, mo, 1), np.nan); k = 1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2)
    return pd.DataFrame(dict(n=n, kge=k, r=r, alpha=a, beta=b), index=g.index)

def q(x, p): x = np.asarray(x, float); x = x[np.isfinite(x)]; return float(np.percentile(x, p)) if len(x) else np.nan

def core(df, m, min_n=365, full=True):
    o = df.obs.to_numpy(float); p = df[m].to_numpy(float); e = p - o
    k, r, a, b = kge_from(o, p); S = station_kge(df.station_id.to_numpy(), o, p, min_n)
    res = dict(method=m, n_station_days=len(df), n_stations=int(df.station_id.nunique()), n_stations_kge=len(S),
               kge_st_median=q(S.kge, 50), kge_st_p25=q(S.kge, 25), kge_st_p75=q(S.kge, 75),
               r_st_median=q(S.r, 50), alpha_st_median=q(S.alpha, 50), beta_st_median=q(S.beta, 50),
               r_st_p25=q(S.r, 25), r_st_p75=q(S.r, 75), alpha_st_p25=q(S.alpha, 25), alpha_st_p75=q(S.alpha, 75), beta_st_p25=q(S.beta, 25), beta_st_p75=q(S.beta, 75),
               kge_pooled=k, r_pooled=r, alpha_pooled=a, beta_pooled=b, mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e * e).mean())), bias=float(e.mean()),
               mean_obs=float(o.mean()), mean_pred=float(p.mean()))
    for t, lab in ((0.1, "0p1"), (1.0, "1")):
        wo, wp = o >= t, p >= t; hit = (wo & wp).sum(); fa = (wp & ~wo).sum(); mi = (wo & ~wp).sum()
        res.update({f"pod_{lab}": hit / max(wo.sum(), 1), f"far_{lab}": fa / max(wp.sum(), 1), f"csi_{lab}": hit / max(hit + fa + mi, 1),
                    f"wetfreq_obs_{lab}": wo.mean(), f"wetfreq_pred_{lab}": wp.mean(), f"freq_bias_{lab}_pct": 100 * (wp.sum() / max(wo.sum(), 1) - 1),
                    f"int_obs_{lab}": o[wo].mean() if wo.any() else np.nan, f"int_pred_{lab}": p[wp].mean() if wp.any() else np.nan})
        res[f"int_bias_{lab}_pct"] = 100 * (res[f"int_pred_{lab}"] / res[f"int_obs_{lab}"] - 1)
    if not full: return res
    w1o, w1p = o[o >= 1], p[p >= 1]
    for qq in (95, 99):
        res[f"p{qq}_ratio_wet1"] = np.percentile(w1p, qq) / np.percentile(w1o, qq); po_ = np.percentile(o, qq)
        res[f"p{qq}_ratio_all"] = np.percentile(p, qq) / po_ if po_ > 0 else np.nan
    # Rx1day: station-years with >= 80 % of days in the common set
    g = df.assign(pp=p).groupby(["station_id", "year"]).agg(n=("obs", "size"), rxo=("obs", "max"), rxp=("pp", "max"))
    g = g[g.n >= 0.8 * 365]; res["rx1day_n_station_years"] = len(g); res["rx1day_mean_obs"] = g.rxo.mean(); res["rx1day_mean_pred"] = g.rxp.mean()
    res["rx1day_ratio_pooled"] = g.rxp.mean() / g.rxo.mean(); st = g.groupby("station_id").agg(o=("rxo", "mean"), p=("rxp", "mean"))
    res["rx1day_ratio_st_median"] = float(np.nanmedian(st.p / st.o.where(st.o > 0)))
    # monthly / annual aggregates over the same days (>= 80 % coverage)
    dim = df.date.dt.days_in_month
    for lev, keys, need, mn in (("monthly", ["station_id", "year", "month"], 0.8 * dim, 24), ("annual", ["station_id", "year"], 0.8 * 365, 5)):
        tmp = df[keys].copy(); tmp["o"] = o; tmp["p"] = p; tmp["need"] = need
        a_ = tmp.groupby(keys).agg(n=("o", "size"), o=("o", "sum"), p=("p", "sum"), need=("need", "first")).reset_index(); a_ = a_[a_.n >= a_.need]
        S2 = station_kge(a_.station_id.to_numpy(), a_.o.to_numpy(float), a_.p.to_numpy(float), mn)
        res.update({f"{lev}_n_stations": len(S2), f"{lev}_kge_st_median": q(S2.kge, 50), f"{lev}_r_st_median": q(S2.r, 50),
                    f"{lev}_alpha_st_median": q(S2.alpha, 50), f"{lev}_beta_st_median": q(S2.beta, 50), f"{lev}_kge_st_p25": q(S2.kge, 25), f"{lev}_kge_st_p75": q(S2.kge, 75)})
    return res

def main():
    df, cov = load(); print(json.dumps(cov), flush=True)
    H = df[df.year <= 2018]; Y = df[df.year == 2019]
    rows = [dict(period="1990-2018", **core(H, m)) for m in METHODS] + [dict(period="2019", **core(Y, m, min_n=180)) for m in METHODS]
    S = pd.DataFrame(rows); S.to_csv(OD / "scorecard_1990_2018.csv", index=False)
    B = []
    for col in ("decade", "season", "elev_band", "region", "site_type", "dem_mismatch"):
        for lev, g in H.groupby(col):
            for m in METHODS:
                B.append(dict(breakdown=col, level=lev, **core(g, m, min_n=90 if col == "season" else 365, full=False),
                              p99_ratio_wet1=np.percentile(g[m][g[m] >= 1], 99) / np.percentile(g.obs[g.obs >= 1], 99)))
    B = pd.DataFrame(B); B.to_csv(OD / "scorecard_breakdowns.csv", index=False)
    cov.update(n_headline=len(H), n_2019=len(Y), n_stations_headline=int(H.station_id.nunique()))
    (OD / "scorecard_coverage.json").write_text(json.dumps(cov, indent=1, default=int)); print(json.dumps(cov, default=int))
    print(S.T.to_string())

if __name__ == "__main__":
    main()
