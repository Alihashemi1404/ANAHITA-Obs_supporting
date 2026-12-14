"""Temperature station quality control: assembles IRIMO synoptic and climatological daily Tmax/Tmin and applies the QC tests
(physical limits, Tmin > Tmax, DTR > 35 degC, runs of identical values, neighbour residual tests, station-month and lag checks, elevation check).
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import json, numpy as np, pandas as pd, geopandas as gpd, netCDF4
from scipy.spatial import cKDTree
from shapely.geometry import Point
H = DATA_ROOT + '/'; O = H + 'temperature/stations/'
P0, P1 = '1990-01-01', '2020-12-31'
rep = {}
# ---------- assemble
M = pd.read_parquet(O + 'station_tmax_tmin_1990_2020_merged.parquet')
meta = pd.read_csv(O + 'station_metadata_merged.csv')
cur = pd.read_csv(H + 'temperature/cleaned/temperature_daily_station.csv', usecols=['station_id', 'date', 'tmin_daily', 'tmax_daily'], parse_dates=['date'])
cur = cur[(cur.date >= P0) & (cur.date <= P1)].rename(columns={'station_id': 'station', 'tmax_daily': 'tmax', 'tmin_daily': 'tmin'})
cur['src'] = 'IRIMO_3h_cleaned'
inv = pd.read_csv(H + 'temperature/cleaned/temperature_station_inventory.csv')
irimo = set(inv.station_id)
oth = M[['station', 'date', 'tmax', 'tmin', 'src']]
# for IRIMO stations keep cleaned values; fill only days the cleaned file lacks (e.g. merged climat years)
key = set(zip(cur.station, cur.date))
oth = oth[[(s, d) not in key for s, d in zip(oth.station, oth.date)]]
X = pd.concat([cur, oth], ignore_index=True).sort_values(['station', 'date'])
rep['assembled_rows'] = len(X); rep['assembled_stations'] = int(X.station.nunique())
# ---------- metadata QC
md = meta.set_index('station').reindex(X.station.unique())
for c in ['name', 'lon', 'lat', 'elev']:
    m2 = inv.set_index('station_id').rename(columns={'ground_elevation': 'elev'})
    md.loc[md.index.isin(m2.index), c] = m2.loc[md.index[md.index.isin(m2.index)], c].values
md['kind'] = md['kind'].fillna('synop')
iran = gpd.read_file(H + 'shapefiles/Iran_crs.shp').to_crs(4326).geometry.unary_union.buffer(0.05)
md['inside_iran'] = [iran.contains(Point(x, y)) for x, y in zip(md.lon, md.lat)]
dem = netCDF4.Dataset(H + 'precip/FINAL_PRODUCTION_PRECIPITATION_NETWORK/TWOPART_PO_0p04/inputs/dem/dem_0p01.nc')
dl = np.asarray(dem['lat'][:]); dn = np.asarray(dem['lon'][:]); de = np.ma.filled(dem['elevation'][:].astype(float), np.nan)
iy = np.abs(dl[None, :] - md.lat.values[:, None]).argmin(1); ix = np.abs(dn[None, :] - md.lon.values[:, None]).argmin(1)
md['dem_elev_0p01'] = de[iy, ix]; md['dz_station_minus_dem'] = md.elev - md.dem_elev_0p01
md['elev_suspect'] = md.dz_station_minus_dem.abs() > 300
rep['outside_iran'] = md.index[~md.inside_iran].tolist(); rep['elev_suspect'] = md.index[md.elev_suspect].tolist()
# ---------- value checks
F = pd.DataFrame(index=X.index)
for v, lo, hi in (('tmax', -35, 55), ('tmin', -45, 40)):
    F[f'{v}_range'] = X[v].notna() & ~X[v].between(lo, hi)
F['tmin_gt_tmax'] = X.tmin > X.tmax
F['dtr_gt_35'] = (X.tmax - X.tmin) > 35
for v in ('tmax', 'tmin'):  # stuck sensor: >=7 consecutive identical values
    g = (X[v] != X.groupby('station')[v].shift()).cumsum()
    run = X.groupby(['station', g])[v].transform('size')
    F[f'{v}_stuck7'] = X[v].notna() & (run >= 7)
bad_both = F.tmin_gt_tmax | F.dtr_gt_35
for v in ('tmax', 'tmin'):
    X.loc[F[f'{v}_range'] | F[f'{v}_stuck7'] | bad_both, v] = np.nan
# ---------- spatial consistency (anomaly vs neighbours)
st = md.reset_index().rename(columns={'index': 'station'})
xyz = np.c_[np.radians(st.lon) * 6371 * np.cos(np.radians(32.5)), np.radians(st.lat) * 6371]
tree = cKDTree(xyz); dist, nb = tree.query(xyz, k=11)
days = pd.date_range(P0, P1); col = {s: i for i, s in enumerate(st.station)}
X['mo'] = X.date.dt.month
for v in ('tmax', 'tmin'):
    clim = X.groupby(['station', 'mo'])[v].transform('median'); X[f'{v}_anom'] = X[v] - clim
    A = X.pivot(index='date', columns='station', values=f'{v}_anom').reindex(index=days, columns=st.station).values
    R = np.full_like(A, np.nan); NN = np.zeros_like(A)
    for j in range(len(st)):
        use = nb[j, 1:][dist[j, 1:] <= 150]
        if len(use) < 3: continue
        Bn = A[:, use]; n = np.isfinite(Bn).sum(1); med = np.nanmedian(np.where(n[:, None] >= 3, Bn, np.nan), 1)
        R[:, j] = A[:, j] - med; NN[:, j] = n
    Rdf = pd.DataFrame(R, index=days, columns=st.station)
    mad = 1.4826 * (Rdf - Rdf.median()).abs().median()
    Z = (Rdf - Rdf.median()) / mad
    out = (Rdf.abs() > 8) | ((Z.abs() > 5) & (Rdf.abs() > 5))
    # station-month bias (inhomogeneity / unit or date errors)
    mm = Rdf.groupby([Rdf.index.year, Rdf.index.month]).transform('mean'); cnt = Rdf.groupby([Rdf.index.year, Rdf.index.month]).transform('count')
    mbias = (mm.abs() > 3) & (cnt >= 10)
    # date-shift test per station-year: lag +-1 clearly better than lag 0
    Av = pd.DataFrame(A, index=days, columns=st.station); shift_flag = pd.DataFrame(False, index=days, columns=st.station)
    nbmed = Av - Rdf  # neighbour median anomaly
    nshift = 0
    for s in st.station:
        a, b = Av[s], nbmed[s]
        for y, ay in a.groupby(a.index.year):
            by = b.loc[ay.index]
            ok = ay.notna() & by.notna()
            if ok.sum() < 120: continue
            r0 = ay[ok].corr(by[ok]); rm = ay.corr(b.shift(1).loc[ay.index]); rp = ay.corr(b.shift(-1).loc[ay.index])
            if max(rm, rp) > r0 + 0.1 and max(rm, rp) > 0.6:
                shift_flag.loc[ay.index, s] = True; nshift += 1
    rep[f'{v}_date_shift_station_years'] = nshift
    flag = (out | mbias | shift_flag).stack(); flag = flag[flag]
    fk = set(zip(flag.index.get_level_values(1), flag.index.get_level_values(0)))
    fm = np.array([(s, d) in fk for s, d in zip(X.station, X.date)])
    F[f'{v}_spatial_temporal'] = fm
    rep[f'{v}_spatial_out_days'] = int(out.values.sum()); rep[f'{v}_month_bias_days'] = int(mbias.values.sum())
    X.loc[fm, v] = np.nan
# ---------- completeness and outputs
X = X.dropna(subset=['tmax', 'tmin'], how='all')
cnt = X.groupby('station')[['tmax', 'tmin']].count()
keep = cnt.index[(cnt.tmax >= 365) | (cnt.tmin >= 365)]
X = X[X.station.isin(keep)]
rep['flag_counts'] = {c: int(F[c].sum()) for c in F.columns}
rep['final_rows'] = len(X); rep['final_stations'] = len(keep)
md = md.loc[keep]
can = pd.DataFrame({'station_id': md.index.astype(int), 'name': md.name.values, 'lon': md.lon.values, 'lat': md.lat.values, 'ground_elevation': md.elev.values,
                    'first_date': X.groupby('station').date.min().reindex(md.index).values, 'last_date': X.groupby('station').date.max().reindex(md.index).values,
                    'n_records': cnt.reindex(md.index).max(1).values, 'valid_iran_coordinate': md.inside_iran.values, 'valid_elevation': ~md.elev_suspect.values,
                    'canonical_ok': (md.inside_iran & ~md.elev_suspect).values, 'station_type': md.kind.values, 'in_original_164': md.index.isin(pd.read_csv(H + 'temperature/downscaling_004/canonical_station_metadata/canonical_temperature_stations_1990_2016.csv').station_id),
                    'merged_ids': md.merged_ids.values, 'cv_group': md.cv_group.fillna(pd.Series(md.index, index=md.index)).astype(int).values,
                    'dem_elev_0p01': md.dem_elev_0p01.values, 'dz_station_minus_dem': md.dz_station_minus_dem.values})
can.to_csv(O + 'canonical_temperature_stations_expanded_1990_2020.csv', index=False)
X[['station', 'date', 'tmax', 'tmin', 'src']].rename(columns={'station': 'station_id', 'tmax': 'obs_tmax', 'tmin': 'obs_tmin'}).to_parquet(O + 'temperature_daily_obs_expanded_1990_2020_qc.parquet', index=False)
F.assign(station=X.reindex(F.index).station).to_parquet(O + 'qc_flags_station_day.parquet')
cnt.reindex(keep).join(can.set_index('station_id')[['station_type', 'in_original_164', 'canonical_ok']]).to_csv(O + 'qc_station_summary.csv')
json.dump(rep, open(O + 'qc_report_expanded.json', 'w'), indent=1, default=str)
print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in rep.items()}, indent=1, default=str))
print(can.station_type.value_counts().to_dict(), 'canonical_ok', int(can.canonical_ok.sum()), 'original164 kept', int(can.in_original_164.sum()))
