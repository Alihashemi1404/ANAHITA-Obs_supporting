"""Precipitation step 6: daily 0.04-degree precipitation grid 1985-2020 with the monthly mass constraint.
  baseline = daily ordinary kriging
  A        = occurrence-intensity (hybrid) field
  final    = A * clip(sum_month baseline / sum_month A, 0.3, 3); months with A == 0 and baseline > 0 stay dry (flag 3)
Outputs: annual NetCDF files, monthly mass-constraint fields, run report.
"""
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs
import sys, os, json, time
import importlib.util
from pathlib import Path
import multiprocessing as mp
import numpy as np, pandas as pd, h5py, netCDF4

BASE = Path(DATA_ROOT + '/precip')
NET = BASE / 'FINAL_PRODUCTION_PRECIPITATION_NETWORK'
SUP = Path(DATA_ROOT + '/precipitation_work/STATIC_SUPPORT')
WS = SUP / 'workspace'
WORK_DIR = Path(DATA_ROOT + '/precipitation_work')
ANNUAL_DIR = WORK_DIR / 'ANNUAL_NETCDF'
MONTHLY_DIR = WORK_DIR / 'MONTHLY_FIELDS'
PROD = Path(DATA_ROOT + '/precipitation_work/code/precipitation_hybrid_grid.py')
FACTOR_MIN, FACTOR_MAX = 0.3, 3.0
N_WORKERS = int(os.environ.get('PRECIP_WORKERS', 12))  # 12 workers (original 14; does not affect results)
CHUNK = 32

spec = importlib.util.spec_from_file_location('prod', PROD)
prod = importlib.util.module_from_spec(spec); spec.loader.exec_module(prod)
_P = prod._P
N_DAYS = prod.EXPECTED_DAYS; N_MONTHS = 432
CHANGE_LOG = ('Daily precipitation 1985-2020 from 2,687 quality-controlled stations: local monthly ordinary kriging baseline, occurrence-intensity adjustment with cross-fitted parameters, and monthly mass constraint to the kriging baseline.')


def variant_A_for_cell(cell, baseline):
    cfg = _P['cfg']; two = _P['two']; hybrid = _P['hybrid']
    obs = _P['observations_1985_2020']; scores = _P['normal_score_1985_2020']
    months = _P['months']; blocks = _P['blocks']
    wet_frequency = _P['wet_frequency']; qgrid = _P['quantile_grid']
    target_frequency = _P['target_wet_frequency']; target_quantiles = _P['target_wet_quantiles']
    out = np.full(N_DAYS, np.nan, np.float32)
    for month in range(1, 13):
        rows = np.where(months == month)[0]
        occ_idx, occ_dist, _ = prod.choose_month_neighbours(cell, month, cfg['occurrence_neighbours'], cfg['minimum_occurrence_neighbours'])
        if occ_idx.size == 0:
            continue
        occurrence_values = np.asarray(obs[np.ix_(rows, occ_idx)], dtype=np.float64)
        occurrence_climatology = np.asarray(wet_frequency[month - 1, occ_idx], dtype=np.float64)
        occurrence_weights = 1.0 / np.power(occ_dist + cfg['distance_offset_km'], cfg['distance_power'])
        anomaly, _, any_wet = two.weighted_row_anomaly(neighbour_values=occurrence_values, neighbour_climatology=occurrence_climatology, weights=occurrence_weights, wet_threshold_mm=cfg['wet_threshold_mm'])
        target_freq = float(target_frequency[month - 1, cell])
        probability = np.clip(target_freq + anomaly, 0.0, 1.0)
        predicted_wet, _ = two.frequency_matched_wet_selection(probability=probability, support=any_wet, target_frequency=target_freq)
        predicted_wet = np.asarray(predicted_wet, dtype=bool)
        int_idx, int_dist, _ = prod.choose_month_neighbours(cell, month, cfg['intensity_candidates'], cfg['minimum_intensity_wet_neighbours'])
        if int_idx.size:
            score_matrix = np.asarray(scores[np.ix_(rows, int_idx)], dtype=np.float64)
            _, z_vr, intensity_count = two.daily_normal_score_interpolation(score_matrix=score_matrix, distances_km=int_dist, maximum_wet_neighbours=cfg['intensity_wet_neighbours'], distance_power=cfg['distance_power'], distance_offset_km=cfg['distance_offset_km'], variance_restoration_strength=cfg['variance_restoration_strength'], variance_restoration_cap=cfg['variance_restoration_cap'])
        else:
            z_vr = np.full(len(rows), np.nan); intensity_count = np.zeros(len(rows), np.uint8)
        curve = np.asarray(target_quantiles[month - 1, cell], dtype=np.float64)
        intensity_vr = two.inverse_target_quantile(z=z_vr, target_curve_mm=curve, wet_threshold_mm=cfg['wet_threshold_mm'])
        fallback_value = float(np.interp(cfg['fallback_intensity_quantile'], qgrid, curve))
        intensity_vr[intensity_count < cfg['minimum_intensity_wet_neighbours']] = fallback_value
        qm_vr = np.where(predicted_wet, intensity_vr, 0.0)
        b = baseline[rows]
        row_blocks = blocks[rows]
        for block_id in range(6):
            local = np.where(row_blocks == block_id)[0]
            if local.size == 0:
                continue
            intensity = hybrid.log_blend_intensity(baseline=b[local], variance_restored=qm_vr[local], weight=float(_P['hybrid_blend_weight'][block_id, month - 1]), wet_threshold_mm=cfg['wet_threshold_mm'])
            intensity = hybrid.apply_smooth_tail_factor(intensity=intensity, q_start=float(_P['hybrid_tail_q_start_mm'][block_id, month - 1]), q_full=float(_P['hybrid_tail_q_full_mm'][block_id, month - 1]), factor=float(_P['hybrid_tail_factor'][block_id, month - 1]))
            pred = np.where(predicted_wet[local], intensity, 0.0)
            pred[~np.isfinite(b[local])] = np.nan
            out[rows[local]] = pred.astype(np.float32)
    return out


def mass_constrain(baseline, A, ym):
    valid = np.isfinite(baseline) & np.isfinite(A)
    mb = np.bincount(ym[valid], weights=baseline[valid], minlength=N_MONTHS)
    ma = np.bincount(ym[valid], weights=A[valid], minlength=N_MONTHS)
    factor = np.ones(N_MONTHS); flag = np.zeros(N_MONTHS, np.uint8)
    pos = ma > 0
    factor[pos] = mb[pos] / ma[pos]
    lo = pos & (factor < FACTOR_MIN); hi = pos & (factor > FACTOR_MAX)
    factor = np.clip(factor, FACTOR_MIN, FACTOR_MAX)
    flag[lo] = 1; flag[hi] = 2                     # clipped low / high
    unplaced = (~pos) & (mb > 0); flag[unplaced] = 3  # hybrid dry but baseline wet: left dry (baseline drizzle leakage; gauges ~dry too)
    final_mm = A * factor[ym].astype(np.float32)
    final_mm[~valid] = np.nan
    return final_mm, mb.astype(np.float32), ma.astype(np.float32), factor.astype(np.float32), flag


def work(task):
    start, end, ym = task
    n = end - start
    packed = np.full((N_DAYS, n), prod.PACK_FILL, np.uint16)
    mb = np.zeros((N_MONTHS, n), np.float32); ma = np.zeros_like(mb); fac = np.ones_like(mb); flg = np.zeros((N_MONTHS, n), np.uint8)
    clipped = 0; missing = 0
    for j, cell in enumerate(range(start, end)):
        base = prod.baseline_for_cell(cell)
        A = variant_A_for_cell(cell, base)
        final_mm, mb[:, j], ma[:, j], fac[:, j], flg[:, j] = mass_constrain(base, A, ym)
        packed[:, j], c, m = prod.pack_precip(final_mm)
        clipped += c; missing += m
    return start, end, packed, mb, ma, fac, flg, clipped, missing


def write_annual(year, dates, packed_all, grid, lat, lon, out_path):
    sel = np.where(dates.year == year)[0]
    rows = grid['row'].to_numpy(np.int32); cols = grid['col'].to_numpy(np.int32)
    tmp = out_path.with_suffix('.nc.tmp')
    with netCDF4.Dataset(tmp, 'w', format='NETCDF4') as ds:
        ds.createDimension('time', len(sel)); ds.createDimension('latitude', len(lat)); ds.createDimension('longitude', len(lon))
        tv = ds.createVariable('time', 'i4', ('time',)); la = ds.createVariable('latitude', 'f8', ('latitude',)); lo = ds.createVariable('longitude', 'f8', ('longitude',)); crs = ds.createVariable('crs', 'i1')
        la[:] = lat; lo[:] = lon
        tv[:] = netCDF4.date2num(dates[sel].to_pydatetime(), units='days since 1970-01-01 00:00:00', calendar='proleptic_gregorian').astype(np.int32)
        tv.standard_name = 'time'; tv.long_name = 'time'; tv.units = 'days since 1970-01-01 00:00:00'; tv.calendar = 'proleptic_gregorian'
        la.standard_name = 'latitude'; la.units = 'degrees_north'; la.axis = 'Y'; lo.standard_name = 'longitude'; lo.units = 'degrees_east'; lo.axis = 'X'
        crs.grid_mapping_name = 'latitude_longitude'; crs.epsg_code = 'EPSG:4326'; crs.semi_major_axis = 6378137.0; crs.inverse_flattening = 298.257223563
        p = ds.createVariable('precip', 'u2', ('time', 'latitude', 'longitude'), fill_value=prod.PACK_FILL, zlib=True, complevel=4, shuffle=True, chunksizes=(1, len(lat), len(lon)))
        p.set_auto_maskandscale(False)
        p.scale_factor = np.float32(prod.PACK_SCALE); p.add_offset = np.float32(0.0); p.units = 'mm'; p.standard_name = 'precipitation_amount'; p.long_name = 'daily precipitation total'
        p.cell_methods = 'time: sum (interval: 1 day)'; p.coordinates = 'latitude longitude'; p.grid_mapping = 'crs'; p.valid_min = np.uint16(0); p.valid_max = np.uint16(65534)
        p.comment = 'Packed unsigned 16-bit values. Decode as stored_value * 0.01 mm. Outside-Iran cells are missing.'
        full = np.full((len(lat), len(lon)), prod.PACK_FILL, np.uint16)
        for k, day in enumerate(sel):
            full.fill(prod.PACK_FILL); full[rows, cols] = packed_all[day, :]; p[k, :, :] = full
        ds.title = 'ANAHITA-Obs: daily precipitation for Iran on a 0.04-degree grid, 1985-2020'
        ds.summary = ('Gauge-based daily precipitation: occurrence from the cross-fitted probability threshold, intensity from the '
                      'cross-fitted log-blend of the daily ordinary-kriging baseline and the quantile-mapped variance-restored field, '
                      'and each cell-month rescaled so that its monthly total equals the monthly total of the daily ordinary-kriging baseline '
                      f'(factor clipped to [{FACTOR_MIN}, {FACTOR_MAX}]).')
        ds.Conventions = 'CF-1.8'; ds.institution = ''; ds.source = '2,687 quality-controlled precipitation stations (TAMAB rain gauges and IRIMO synoptic stations), 1985-2020'
        ds.history = 'Generated by produce_precipitation_grid.py (' + time.strftime('%Y-%m-%d') + ') on top of precipitation_hybrid_grid.py'
        ds.spatial_resolution = '0.04 degree'; ds.temporal_resolution = 'daily'
        ds.geospatial_lat_min = float(lat.min()); ds.geospatial_lat_max = float(lat.max()); ds.geospatial_lon_min = float(lon.min()); ds.geospatial_lon_max = float(lon.max())
        ds.method = 'Local monthly ordinary kriging baseline + occurrence-intensity adjustment + monthly mass constraint to the kriging baseline'
        ds.method_summary = CHANGE_LOG; ds.year = int(year)
    tmp.replace(out_path)


def write_monthly(dates, grid, lat, lon, mb, ma, fac, flg, out_path):
    rows = grid['row'].to_numpy(np.int32); cols = grid['col'].to_numpy(np.int32)
    months = pd.date_range('1985-01-01', '2020-12-01', freq='MS')
    with netCDF4.Dataset(out_path, 'w', format='NETCDF4') as ds:
        ds.createDimension('time', N_MONTHS); ds.createDimension('latitude', len(lat)); ds.createDimension('longitude', len(lon))
        tv = ds.createVariable('time', 'i4', ('time',)); la = ds.createVariable('latitude', 'f8', ('latitude',)); lo = ds.createVariable('longitude', 'f8', ('longitude',))
        la[:] = lat; lo[:] = lon; la.units = 'degrees_north'; lo.units = 'degrees_east'
        tv[:] = netCDF4.date2num(months.to_pydatetime(), units='days since 1970-01-01 00:00:00', calendar='proleptic_gregorian').astype(np.int32)
        tv.units = 'days since 1970-01-01 00:00:00'; tv.calendar = 'proleptic_gregorian'; tv.long_name = 'first day of month'
        for name, arr, dtype, fill, attrs in [
            ('baseline_monthly_mm', mb, 'f4', np.float32(-9999), dict(units='mm', long_name='monthly total of the daily ordinary-kriging baseline (mass reference)')),
            ('hybrid_unscaled_monthly_mm', ma, 'f4', np.float32(-9999), dict(units='mm', long_name='monthly total of the occurrence-intensity field before the mass constraint')),
            ('scale_factor', fac, 'f4', np.float32(-9999), dict(units='1', long_name=f'monthly mass-constraint factor applied to daily values, clipped to [{FACTOR_MIN},{FACTOR_MAX}]')),
            ('flag', flg, 'u1', np.uint8(255), dict(long_name='0 ok; 1 clipped low; 2 clipped high; 3 hybrid dry but baseline wet -> month left dry, baseline mass not placed'))]:
            v = ds.createVariable(name, dtype, ('time', 'latitude', 'longitude'), fill_value=fill, zlib=True, complevel=4, shuffle=True, chunksizes=(1, len(lat), len(lon)))
            for k, a in attrs.items(): setattr(v, k, a)
            full = np.full((len(lat), len(lon)), fill, dtype=arr.dtype if dtype != 'u1' else np.uint8)
            for t in range(N_MONTHS):
                full.fill(fill); full[rows, cols] = arr[t, :]; v[t, :, :] = full
        ds.title = 'ANAHITA-Obs: monthly mass-constraint fields of the daily precipitation, Iran, 0.04 degree, 1985-2020'


def main():
    ANNUAL_DIR.mkdir(parents=True, exist_ok=True); MONTHLY_DIR.mkdir(parents=True, exist_ok=True)
    args = prod.parse_args()
    config = {k: getattr(args, k) for k in [
        'maximum_interpolation_distance_km', 'minimum_interpolation_neighbours', 'interpolation_neighbours', 'idw_power',
        'wet_threshold_mm', 'distance_power', 'distance_offset_km', 'occurrence_neighbours', 'minimum_occurrence_neighbours',
        'intensity_candidates', 'intensity_wet_neighbours', 'minimum_intensity_wet_neighbours',
        'variance_restoration_strength', 'variance_restoration_cap', 'fallback_intensity_quantile']}
    dates = pd.DatetimeIndex(np.load(WS / 'dates_1985_2020.npy'))
    ym = ((dates.year - 1985) * 12 + dates.month - 1).to_numpy()
    grid = pd.read_csv(args.grid_cells).sort_values('grid_id', kind='stable')
    n_cells = len(grid); assert n_cells == prod.EXPECTED_CELLS
    import xarray as xr
    g = xr.open_dataset(args.grid_definition); lat = g['latitude'].values.astype(float); lon = g['longitude'].values.astype(float); g.close()
    limit = int(os.environ.get('PRECIP_CELL_LIMIT', n_cells))
    packed_all = np.full((N_DAYS, n_cells), prod.PACK_FILL, np.uint16)
    MB = np.zeros((N_MONTHS, n_cells), np.float32); MA = np.zeros_like(MB); FAC = np.ones_like(MB); FLG = np.zeros((N_MONTHS, n_cells), np.uint8)
    tasks = [(s, min(s + CHUNK, limit), ym) for s in range(0, limit, CHUNK)]
    initargs = (str(WS), str(args.baseline_script), str(args.two_stage_script), str(args.hybrid_script), json.dumps(config))
    t0 = time.time(); done = 0; clipped = 0; missing = 0
    with mp.get_context('fork').Pool(N_WORKERS, initializer=prod.init_worker, initargs=initargs) as pool:
        for start, end, packed, mb, ma, fac, flg, c, m in pool.imap_unordered(work, tasks):
            packed_all[:, start:end] = packed; MB[:, start:end] = mb; MA[:, start:end] = ma; FAC[:, start:end] = fac; FLG[:, start:end] = flg
            clipped += c; missing += m; done += end - start
            if done % (CHUNK * 100) < CHUNK:
                print(f'{done:,}/{limit:,} cells  {time.time()-t0:.0f}s', flush=True)
    print(f'grid done in {time.time()-t0:.0f}s; clipped {clipped:,} values; missing {missing:,}', flush=True)
    np.save(WORK_DIR / 'packed_daily_1985_2020.npy', packed_all) if limit < n_cells else None
    for year in prod.YEARS:
        write_annual(year, dates, packed_all, grid, lat, lon, ANNUAL_DIR / f'ANAHITA-Obs_precipitation_0p04deg_{year}.nc')
        print('wrote', year, flush=True)
    write_monthly(dates, grid, lat, lon, MB, MA, FAC, FLG, MONTHLY_DIR / 'ANAHITA-Obs_precipitation_0p04deg_monthly_mass_constraint_1985_2020.nc')
    inside = MB.sum(0) > 0
    report = dict(cells=n_cells, seconds=time.time() - t0, factor_quantiles={str(q): float(np.nanpercentile(FAC[:, inside], q)) for q in [1, 5, 25, 50, 75, 95, 99]},
                  flag_fraction={str(k): float((FLG == k).mean()) for k in range(4)}, mass_unplaced_fraction=float(MB[(MA <= 0) & (MB > 0)].sum() / MB.sum()),
                  national_mean_annual_mm_baseline=float(MB.mean(0)[inside].sum() / inside.sum() * 12), national_mean_annual_mm_hybrid_unscaled=float(MA.mean(0)[inside].sum() / inside.sum() * 12),
                  factor_min=FACTOR_MIN, factor_max=FACTOR_MAX, config=config)
    json.dump(report, open(WORK_DIR / 'production_report.json', 'w'), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
