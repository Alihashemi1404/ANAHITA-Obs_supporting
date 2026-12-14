#!/usr/bin/env python3
"""Precipitation production functions: daily baseline kriging, occurrence-intensity adjustment and cross-fitted blend on the 0.04-degree grid.
Used as a module by produce_precipitation_grid.py.
"""

from __future__ import annotations
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs

import argparse
import importlib.util
import json
import math
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import h5py
import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

BASE = Path(DATA_ROOT + "/precip")
NETWORK_DIR = BASE / "FINAL_PRODUCTION_PRECIPITATION_NETWORK"
LOO_DIR = Path(DATA_ROOT + "/precipitation_work/LOO_BASELINE")
GRID_DIR = NETWORK_DIR / "FINAL_PDIR_GRID_0p04"
SUPPORT_DIR = Path(DATA_ROOT + "/precipitation_work/STATIC_SUPPORT")
TWO_STAGE_DIR = Path(DATA_ROOT + "/precipitation_work/TWO_STAGE")
HYBRID_DIR = Path(DATA_ROOT + "/precipitation_work/CROSSFIT")
DEFAULT_OUTPUT_DIR = Path(DATA_ROOT + "/precipitation_work/ANNUAL_NETCDF_unused_writer")

EXPECTED_STATIONS = 2687
EXPECTED_DAYS = 13149
EXPECTED_CELLS = 97569
EXPECTED_START = "1985-01-01"
EXPECTED_END = "2020-12-31"
YEARS = tuple(range(1985, 2021))
TEMPORAL_BLOCKS = (
    (1985, 1990),
    (1991, 1996),
    (1997, 2002),
    (2003, 2008),
    (2009, 2014),
    (2015, 2020),
)
MODEL_NAMES = ("spherical", "exponential", "gaussian")
PACK_SCALE = 0.01
PACK_FILL = np.uint16(65535)
MAXIMUM_DAILY_MM = 500.0

_P: dict[str, Any] = {}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Produce final annual Iran 0.04-degree precipitation NetCDF files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--support-dir", type=Path, default=SUPPORT_DIR)
    p.add_argument("--grid-cells", type=Path,
                   default=GRID_DIR / "iran_pdir_0p04_grid_cells.csv")
    p.add_argument("--grid-definition", type=Path,
                   default=GRID_DIR / "iran_pdir_0p04_grid_definition.nc")
    p.add_argument("--two-stage-cache", type=Path,
                   default=TWO_STAGE_DIR / "two_stage_climatology_cache.h5")
    p.add_argument("--hybrid-h5", type=Path,
                   default=HYBRID_DIR / "hybrid_crossfitted_predictions.h5")
    p.add_argument("--baseline-script", type=Path,
                   default=Path(DATA_ROOT + "/precipitation_work/code/precipitation_baseline_kriging.py"))
    p.add_argument("--two-stage-script", type=Path,
                   default=Path(DATA_ROOT + "/precipitation_work/code/precipitation_occurrence_intensity.py"))
    p.add_argument("--hybrid-script", type=Path,
                   default=Path(DATA_ROOT + "/precipitation_work/code/precipitation_crossfitted_hybrid.py"))
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--cores", type=int, default=8)
    p.add_argument("--cell-chunk-size", type=int, default=32)
    p.add_argument("--progress-every", type=int, default=10)
    p.add_argument("--maximum-interpolation-distance-km", type=float, default=300.0)
    p.add_argument("--minimum-interpolation-neighbours", type=int, default=3)
    p.add_argument("--interpolation-neighbours", type=int, default=7)
    p.add_argument("--idw-power", type=float, default=2.0)
    p.add_argument("--wet-threshold-mm", type=float, default=0.1)
    p.add_argument("--distance-power", type=float, default=2.0)
    p.add_argument("--distance-offset-km", type=float, default=10.0)
    p.add_argument("--occurrence-neighbours", type=int, default=20)
    p.add_argument("--minimum-occurrence-neighbours", type=int, default=3)
    p.add_argument("--intensity-candidates", type=int, default=30)
    p.add_argument("--intensity-wet-neighbours", type=int, default=7)
    p.add_argument("--minimum-intensity-wet-neighbours", type=int, default=1)
    p.add_argument("--variance-restoration-strength", type=float, default=0.50)
    p.add_argument("--variance-restoration-cap", type=float, default=1.50)
    p.add_argument("--fallback-intensity-quantile", type=float, default=0.35)
    p.add_argument("--compression-level", type=int, default=4)
    p.add_argument("--restart", action="store_true")
    p.add_argument("--delete-partials-after-finalise", action="store_true")
    return p.parse_args()


def dynamic_import(path: Path, name: str):
    path = path.expanduser().resolve()
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def decode_text(values: Iterable[Any]) -> list[str]:
    result = []
    for value in values:
        if isinstance(value, (bytes, np.bytes_)):
            result.append(value.decode("utf-8"))
        else:
            result.append(str(value))
    return result


def ensure_inputs(args: argparse.Namespace):
    workspace = args.support_dir.expanduser().resolve() / "workspace"
    required = [
        workspace / "observations_1985_2020.npy",
        workspace / "dates_1985_2020.npy",
        workspace / "station_coordinates_km.npy",
        workspace / "grid_coordinates_km.npy",
        workspace / "grid_candidate_indices.npy",
        workspace / "grid_candidate_distances_km.npy",
        workspace / "grid_elevation_m.npy",
        workspace / "wet_frequency.npy",
        workspace / "quantile_grid.npy",
        workspace / "target_wet_frequency.npy",
        workspace / "target_wet_quantiles.npy",
        workspace / "target_climatology_completed.npy",
        workspace / "baseline_weights.npy",
        workspace / "baseline_weight_valid.npy",
        workspace / "baseline_idw_weights.npy",
        workspace / "baseline_default_neighbour_set_valid.npy",
        workspace / "variogram_valid.npy",
        workspace / "variogram_nugget.npy",
        workspace / "variogram_partial_sill.npy",
        workspace / "variogram_sill.npy",
        workspace / "variogram_range_km.npy",
        args.grid_cells, args.grid_definition, args.two_stage_cache, args.hybrid_h5,
        args.baseline_script, args.two_stage_script, args.hybrid_script,
    ]
    for path in required:
        path = Path(path).expanduser()
        if not path.exists():
            raise FileNotFoundError(path)
    completed = np.load(workspace / "target_climatology_completed.npy", mmap_mode="r")
    if not np.all(completed == 1):
        raise RuntimeError("Static target climatology is incomplete.")
    return workspace


def prepare_normal_score(args: argparse.Namespace, workspace: Path, dates: pd.DatetimeIndex):
    path = workspace / "normal_score_1985_2020.npy"
    if path.exists() and not args.restart:
        arr = np.load(path, mmap_mode="r")
        if arr.shape != (EXPECTED_DAYS, EXPECTED_STATIONS):
            raise ValueError("Existing normal-score workspace has incompatible shape.")
        return path

    with h5py.File(args.two_stage_cache.expanduser(), "r") as h5:
        cache_dates = pd.DatetimeIndex(
            pd.to_datetime(decode_text(h5["date"][:]), errors="raise")
        )
        cache_ids = decode_text(h5["station_id"][:])
        if len(cache_ids) != EXPECTED_STATIONS or not cache_dates.equals(dates):
            raise ValueError("Two-stage cache axes do not match final 1990-2019 data.")
        normal_score = np.asarray(h5["normal_score"][:], dtype=np.float32)
    np.save(path, normal_score)
    return path


def load_hybrid_parameters(path: Path, workspace: Path):
    names = [
        "occurrence_threshold", "blend_weight", "tail_factor",
        "tail_q_start_mm", "tail_q_full_mm",
    ]
    with h5py.File(path.expanduser(), "r") as h5:
        if "completed_block_month" in h5 and not np.all(h5["completed_block_month"][:] == 1):
            raise RuntimeError("Hybrid block-month parameter fitting is incomplete.")
        arrays = {}
        for name in names:
            if name not in h5:
                raise KeyError(f"Hybrid HDF5 lacks {name}")
            arr = np.asarray(h5[name][:], dtype=np.float64)
            if arr.shape != (6, 12):
                raise ValueError(f"Unexpected {name} shape: {arr.shape}")
            arrays[name] = arr
            np.save(workspace / f"hybrid_{name}.npy", arr)
    return arrays


def initialise_partials(
    partial_dir: Path,
    dates: pd.DatetimeIndex,
    n_cells: int,
    n_chunks: int,
    restart: bool,
):
    partial_dir.mkdir(parents=True, exist_ok=True)
    progress_path = partial_dir / "production_progress.h5"
    if restart:
        for path in partial_dir.glob("*.partial.h5"):
            path.unlink()
        if progress_path.exists():
            progress_path.unlink()

    if not progress_path.exists():
        with h5py.File(progress_path, "w") as h5:
            h5.create_dataset("completed_chunk", data=np.zeros(n_chunks, dtype=np.uint8))
            h5.attrs["period_start"] = EXPECTED_START
            h5.attrs["period_end"] = EXPECTED_END
            h5.attrs["n_cells"] = n_cells
            h5.attrs["n_chunks"] = n_chunks
    else:
        with h5py.File(progress_path, "r") as h5:
            if int(h5.attrs["n_cells"]) != n_cells or int(h5.attrs["n_chunks"]) != n_chunks:
                raise RuntimeError("Existing checkpoint is incompatible. Use --restart.")

    paths = {}
    for year in YEARS:
        year_dates = dates[dates.year == year]
        path = partial_dir / f"Iran_Precip_0p04deg_{year}.partial.h5"
        paths[year] = path
        if not path.exists():
            with h5py.File(path, "w") as h5:
                h5.create_dataset(
                    "packed_precip",
                    shape=(len(year_dates), n_cells),
                    dtype="u2",
                    chunks=(min(32, len(year_dates)), min(256, n_cells)),
                    compression="lzf",
                    shuffle=True,
                    fillvalue=PACK_FILL,
                )
                h5.create_dataset(
                    "date",
                    data=np.asarray(year_dates.strftime("%Y-%m-%d"), dtype="S10"),
                )
                h5.attrs["scale_factor"] = PACK_SCALE
                h5.attrs["fill_value"] = int(PACK_FILL)
    return progress_path, paths


def init_worker(
    workspace: str,
    baseline_script: str,
    two_stage_script: str,
    hybrid_script: str,
    config_json: str,
):
    ws = Path(workspace)
    mmap_names = [
        "observations_1985_2020", "normal_score_1985_2020",
        "station_coordinates_km", "grid_coordinates_km",
        "grid_candidate_indices", "grid_candidate_distances_km",
        "wet_frequency", "quantile_grid",
        "target_wet_frequency", "target_wet_quantiles",
        "baseline_weights", "baseline_weight_valid",
        "baseline_idw_weights", "baseline_default_neighbour_set_valid",
        "variogram_valid", "variogram_nugget", "variogram_partial_sill",
        "variogram_sill", "variogram_range_km",
        "hybrid_occurrence_threshold", "hybrid_blend_weight",
        "hybrid_tail_factor", "hybrid_tail_q_start_mm", "hybrid_tail_q_full_mm",
    ]
    for name in mmap_names:
        _P[name] = np.load(ws / f"{name}.npy", mmap_mode="r")
    _P["dates"] = pd.DatetimeIndex(np.load(ws / "dates_1985_2020.npy"))
    _P["months"] = _P["dates"].month.to_numpy(dtype=np.int8)
    years = _P["dates"].year.to_numpy(dtype=np.int16)
    blocks = np.full(len(years), -1, dtype=np.int8)
    for block_id, (start, end) in enumerate(TEMPORAL_BLOCKS):
        blocks[(years >= start) & (years <= end)] = block_id
    if np.any(blocks < 0):
        raise RuntimeError("Temporal block assignment failed.")
    _P["blocks"] = blocks
    _P["base"] = dynamic_import(Path(baseline_script), "final_grid_base_worker")
    _P["two"] = dynamic_import(Path(two_stage_script), "final_grid_two_worker")
    _P["hybrid"] = dynamic_import(Path(hybrid_script), "final_grid_hybrid_worker")
    _P["cfg"] = json.loads(config_json)


def anchor_fit(anchor: int, month_index: int, model_index: int):
    if _P["variogram_valid"][anchor, month_index, model_index] != 1:
        return None
    return {
        "model": MODEL_NAMES[model_index],
        "nugget": float(_P["variogram_nugget"][anchor, month_index, model_index]),
        "partial_sill": float(_P["variogram_partial_sill"][anchor, month_index, model_index]),
        "sill": float(_P["variogram_sill"][anchor, month_index, model_index]),
        "range_km": float(_P["variogram_range_km"][anchor, month_index, model_index]),
    }


def fallback_baseline_day(cell: int, day: int, month_index: int) -> float:
    cfg = _P["cfg"]
    base = _P["base"]
    candidates = np.asarray(_P["grid_candidate_indices"][cell], dtype=np.int64)
    distances = np.asarray(_P["grid_candidate_distances_km"][cell], dtype=np.float64)
    allowed = (
        (candidates >= 0)
        & np.isfinite(distances)
        & (distances <= cfg["maximum_interpolation_distance_km"])
    )
    idx_all = candidates[allowed]
    dist_all = distances[allowed]
    if idx_all.size == 0:
        return np.nan
    values_all = np.asarray(_P["observations_1985_2020"][day, idx_all], dtype=np.float64)
    valid = np.isfinite(values_all) & (values_all >= 0.0)
    slots = np.where(valid)[0][:cfg["interpolation_neighbours"]]
    if slots.size < cfg["minimum_interpolation_neighbours"]:
        return np.nan
    idx = idx_all[slots]
    dist = dist_all[slots]
    values = values_all[slots]
    if np.all(values <= 0.0):
        return 0.0

    anchor = int(candidates[0])
    coords = np.asarray(_P["station_coordinates_km"][idx], dtype=np.float64)
    dnn = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    for model_index in range(3):
        fit = anchor_fit(anchor, month_index, model_index)
        if fit is None:
            continue
        estimate = base.ordinary_kriging(
            values=values,
            neighbour_distance_matrix_km=dnn,
            target_distances_km=dist,
            fit=fit,
            maximum_daily_mm=MAXIMUM_DAILY_MM,
        )
        if estimate is not None:
            return float(estimate)
    estimate = base.idw(values, dist, cfg["idw_power"])
    if np.isfinite(estimate) and 0.0 <= estimate <= MAXIMUM_DAILY_MM:
        return float(estimate)
    return np.nan


def baseline_for_cell(cell: int) -> np.ndarray:
    cfg = _P["cfg"]
    obs = _P["observations_1985_2020"]
    months = _P["months"]
    candidates = np.asarray(_P["grid_candidate_indices"][cell], dtype=np.int64)
    distances = np.asarray(_P["grid_candidate_distances_km"][cell], dtype=np.float64)
    prediction = np.full(EXPECTED_DAYS, np.nan, dtype=np.float32)

    default_ok = bool(_P["baseline_default_neighbour_set_valid"][cell] == 1)
    idx7 = candidates[:7] if default_ok else np.array([], dtype=np.int64)

    for month in range(1, 13):
        rows = np.where(months == month)[0]
        if not default_ok:
            for day in rows:
                prediction[day] = fallback_baseline_day(cell, int(day), month - 1)
            continue

        values = np.asarray(obs[np.ix_(rows, idx7)], dtype=np.float64)
        complete = np.all(np.isfinite(values) & (values >= 0.0), axis=1)
        assigned = np.zeros(len(rows), dtype=bool)
        month_prediction = np.full(len(rows), np.nan, dtype=np.float64)

        if np.any(complete):
            for model_index in range(3):
                if _P["baseline_weight_valid"][month - 1, cell, model_index] != 1:
                    continue
                weights = np.asarray(
                    _P["baseline_weights"][month - 1, cell, model_index], dtype=np.float64
                )
                estimates = values @ weights
                good = complete & ~assigned & np.isfinite(estimates) & (
                    estimates >= 0.0
                ) & (estimates <= MAXIMUM_DAILY_MM)
                month_prediction[good] = estimates[good]
                assigned[good] = True

            unresolved = complete & ~assigned
            if np.any(unresolved):
                idw_weights = np.asarray(_P["baseline_idw_weights"][cell], dtype=np.float64)
                estimates = values @ idw_weights
                good = unresolved & np.isfinite(estimates) & (
                    estimates >= 0.0
                ) & (estimates <= MAXIMUM_DAILY_MM)
                month_prediction[good] = estimates[good]
                assigned[good] = True

        fallback_rows = np.where(~assigned)[0]
        for local in fallback_rows:
            month_prediction[local] = fallback_baseline_day(
                cell, int(rows[local]), month - 1
            )
        prediction[rows] = month_prediction.astype(np.float32)
    return prediction


def choose_month_neighbours(cell: int, month: int, maximum_count: int, minimum_count: int):
    two = _P["two"]
    idx = np.asarray(_P["grid_candidate_indices"][cell], dtype=np.int64)
    dist = np.asarray(_P["grid_candidate_distances_km"][cell], dtype=np.float64)
    return two.choose_neighbours(
        candidate_idx=idx,
        candidate_dist=dist,
        primary_radius_km=float(two.PRIMARY_RADIUS_KM_BY_MONTH[month]),
        fallback_radius_km=float(two.FALLBACK_RADIUS_KM_BY_MONTH[month]),
        maximum_count=maximum_count,
        minimum_count=minimum_count,
    )


def hybrid_for_cell(cell: int, baseline: np.ndarray) -> np.ndarray:
    cfg = _P["cfg"]
    two = _P["two"]
    hybrid = _P["hybrid"]
    obs = _P["observations_1985_2020"]
    scores = _P["normal_score_1985_2020"]
    months = _P["months"]
    blocks = _P["blocks"]
    wet_frequency = _P["wet_frequency"]
    qgrid = _P["quantile_grid"]
    target_frequency = _P["target_wet_frequency"]
    target_quantiles = _P["target_wet_quantiles"]

    final = np.full(EXPECTED_DAYS, np.nan, dtype=np.float32)

    for month in range(1, 13):
        rows = np.where(months == month)[0]
        occ_idx, occ_dist, _ = choose_month_neighbours(
            cell, month, cfg["occurrence_neighbours"], cfg["minimum_occurrence_neighbours"]
        )
        if occ_idx.size == 0:
            continue

        occurrence_values = np.asarray(obs[np.ix_(rows, occ_idx)], dtype=np.float64)
        occurrence_climatology = np.asarray(
            wet_frequency[month - 1, occ_idx], dtype=np.float64
        )
        occurrence_weights = 1.0 / np.power(
            occ_dist + cfg["distance_offset_km"], cfg["distance_power"]
        )
        anomaly, _, any_wet = two.weighted_row_anomaly(
            neighbour_values=occurrence_values,
            neighbour_climatology=occurrence_climatology,
            weights=occurrence_weights,
            wet_threshold_mm=cfg["wet_threshold_mm"],
        )
        target_freq = float(target_frequency[month - 1, cell])
        probability = np.clip(target_freq + anomaly, 0.0, 1.0)
        raw_predicted_wet, _ = two.frequency_matched_wet_selection(
            probability=probability,
            support=any_wet,
            target_frequency=target_freq,
        )

        int_idx, int_dist, _ = choose_month_neighbours(
            cell, month, cfg["intensity_candidates"],
            cfg["minimum_intensity_wet_neighbours"]
        )
        if int_idx.size:
            score_matrix = np.asarray(scores[np.ix_(rows, int_idx)], dtype=np.float64)
            _, z_vr, intensity_count = two.daily_normal_score_interpolation(
                score_matrix=score_matrix,
                distances_km=int_dist,
                maximum_wet_neighbours=cfg["intensity_wet_neighbours"],
                distance_power=cfg["distance_power"],
                distance_offset_km=cfg["distance_offset_km"],
                variance_restoration_strength=cfg["variance_restoration_strength"],
                variance_restoration_cap=cfg["variance_restoration_cap"],
            )
        else:
            z_vr = np.full(len(rows), np.nan, dtype=np.float64)
            intensity_count = np.zeros(len(rows), dtype=np.uint8)

        curve = np.asarray(target_quantiles[month - 1, cell], dtype=np.float64)
        intensity_vr = two.inverse_target_quantile(
            z=z_vr,
            target_curve_mm=curve,
            wet_threshold_mm=cfg["wet_threshold_mm"],
        )
        fallback_value = float(np.interp(
            cfg["fallback_intensity_quantile"], qgrid, curve
        ))
        no_intensity = intensity_count < cfg["minimum_intensity_wet_neighbours"]
        intensity_vr[no_intensity] = fallback_value
        qm_vr = np.where(raw_predicted_wet, intensity_vr, 0.0).astype(np.float32)

        row_blocks = blocks[rows]
        for block_id in range(6):
            local = np.where(row_blocks == block_id)[0]
            if local.size == 0:
                continue
            occurrence_threshold = float(
                _P["hybrid_occurrence_threshold"][block_id, month - 1]
            )
            blend_weight = float(_P["hybrid_blend_weight"][block_id, month - 1])
            tail_factor = float(_P["hybrid_tail_factor"][block_id, month - 1])
            q_start = float(_P["hybrid_tail_q_start_mm"][block_id, month - 1])
            q_full = float(_P["hybrid_tail_q_full_mm"][block_id, month - 1])
            prediction, _ = hybrid.apply_hybrid_month(
                probability=probability[local],
                baseline=baseline[rows[local]],
                variance_restored=qm_vr[local],
                occurrence_threshold=occurrence_threshold,
                blend_weight=blend_weight,
                tail_q_start_mm=q_start,
                tail_q_full_mm=q_full,
                tail_factor=tail_factor,
                wet_threshold_mm=cfg["wet_threshold_mm"],
            )
            final[rows[local]] = prediction
    return final


def pack_precip(values: np.ndarray):
    out = np.full(values.shape, PACK_FILL, dtype=np.uint16)
    finite = np.isfinite(values)
    clipped_count = int(np.sum(finite & ((values < 0.0) | (values > MAXIMUM_DAILY_MM))))
    clean = np.clip(values[finite], 0.0, MAXIMUM_DAILY_MM)
    out[finite] = np.rint(clean / PACK_SCALE).astype(np.uint16)
    return out, clipped_count, int(np.sum(~finite))


def process_chunk(task):
    chunk_id, start, end = task
    packed = np.full((EXPECTED_DAYS, end - start), PACK_FILL, dtype=np.uint16)
    clipped_total = 0
    missing_total = 0
    for local, cell in enumerate(range(start, end)):
        baseline = baseline_for_cell(cell)
        prediction = hybrid_for_cell(cell, baseline)
        cell_packed, clipped, missing = pack_precip(prediction)
        packed[:, local] = cell_packed
        clipped_total += clipped
        missing_total += missing
    return chunk_id, start, end, packed, clipped_total, missing_total


def finalise_year(
    year: int,
    partial_path: Path,
    output_path: Path,
    grid: pd.DataFrame,
    lat: np.ndarray,
    lon: np.ndarray,
    compression_level: int,
):
    if output_path.exists():
        with netCDF4.Dataset(output_path) as ds:
            if (
                "precip" in ds.variables
                and len(ds.dimensions["latitude"]) == len(lat)
                and len(ds.dimensions["longitude"]) == len(lon)
            ):
                print(f"Using completed annual file: {output_path.name}")
                return
        output_path.unlink()

    temp_path = output_path.with_suffix(".nc.tmp")
    if temp_path.exists():
        temp_path.unlink()

    rows = grid["row"].to_numpy(dtype=np.int32)
    cols = grid["col"].to_numpy(dtype=np.int32)

    with h5py.File(partial_path, "r") as src:
        date_strings = decode_text(src["date"][:])
        dates = pd.DatetimeIndex(pd.to_datetime(date_strings))
        packed_source = src["packed_precip"]

        with netCDF4.Dataset(temp_path, "w", format="NETCDF4") as ds:
            ds.createDimension("time", len(dates))
            ds.createDimension("latitude", len(lat))
            ds.createDimension("longitude", len(lon))

            time_var = ds.createVariable("time", "i4", ("time",))
            lat_var = ds.createVariable("latitude", "f8", ("latitude",))
            lon_var = ds.createVariable("longitude", "f8", ("longitude",))
            crs_var = ds.createVariable("crs", "i1")

            lat_var[:] = lat
            lon_var[:] = lon
            time_var[:] = netCDF4.date2num(
                dates.to_pydatetime(),
                units="days since 1970-01-01 00:00:00",
                calendar="proleptic_gregorian",
            ).astype(np.int32)

            time_var.standard_name = "time"
            time_var.long_name = "time"
            time_var.units = "days since 1970-01-01 00:00:00"
            time_var.calendar = "proleptic_gregorian"
            lat_var.standard_name = "latitude"
            lat_var.units = "degrees_north"
            lat_var.axis = "Y"
            lon_var.standard_name = "longitude"
            lon_var.units = "degrees_east"
            lon_var.axis = "X"

            crs_var.grid_mapping_name = "latitude_longitude"
            crs_var.epsg_code = "EPSG:4326"
            crs_var.semi_major_axis = 6378137.0
            crs_var.inverse_flattening = 298.257223563

            precip = ds.createVariable(
                "precip",
                "u2",
                ("time", "latitude", "longitude"),
                fill_value=PACK_FILL,
                zlib=True,
                complevel=max(1, min(9, compression_level)),
                shuffle=True,
                chunksizes=(1, len(lat), len(lon)),
            )
            precip.set_auto_maskandscale(False)
            precip.scale_factor = np.float32(PACK_SCALE)
            precip.add_offset = np.float32(0.0)
            precip.units = "mm"
            precip.standard_name = "precipitation_amount"
            precip.long_name = "daily precipitation total"
            precip.cell_methods = "time: sum (interval: 1 day)"
            precip.coordinates = "latitude longitude"
            precip.grid_mapping = "crs"
            precip.valid_min = np.float32(0.0)
            precip.valid_max = np.float32(MAXIMUM_DAILY_MM)
            precip.comment = (
                "Packed unsigned 16-bit values. Decode as stored_value * 0.01 mm. "
                "Outside-Iran cells are missing."
            )

            full = np.full((len(lat), len(lon)), PACK_FILL, dtype=np.uint16)
            for day in range(len(dates)):
                full.fill(PACK_FILL)
                full[rows, cols] = np.asarray(packed_source[day, :], dtype=np.uint16)
                precip[day, :, :] = full

            ds.title = "Iran daily precipitation dataset on a PDIR-aligned 0.04-degree grid"
            ds.summary = (
                "Gauge-based daily precipitation generated with the locked cross-fitted "
                "occurrence-intensity hybrid method."
            )
            ds.Conventions = "CF-1.8"
            ds.institution = ""
            ds.source = "2,784 quality-controlled precipitation stations"
            ds.history = "Generated by precipitation_hybrid_grid.py"
            ds.spatial_resolution = "0.04 degree (nominally about 4 km)"
            ds.temporal_resolution = "daily"
            ds.geospatial_lat_min = float(np.min(lat))
            ds.geospatial_lat_max = float(np.max(lat))
            ds.geospatial_lon_min = float(np.min(lon))
            ds.geospatial_lon_max = float(np.max(lon))
            ds.method = (
                "Local monthly ordinary kriging plus cross-fitted occurrence-intensity "
                "quantile-mapping and variance-restoration hybrid"
            )
            ds.year = int(year)

    temp_path.replace(output_path)

    # Readability and packing verification.
    with netCDF4.Dataset(output_path) as check:
        variable = check.variables["precip"]
        if variable.shape != (len(dates), len(lat), len(lon)):
            raise RuntimeError(f"Final NetCDF shape verification failed: {output_path}")
        variable.set_auto_maskandscale(True)
        sample = variable[0, :, :]
        finite = np.asarray(sample.compressed() if np.ma.isMaskedArray(sample) else sample)
        if finite.size and (np.nanmin(finite) < 0.0 or np.nanmax(finite) > MAXIMUM_DAILY_MM + 0.01):
            raise RuntimeError(f"Final NetCDF value verification failed: {output_path}")
    print(f"Finalised: {output_path.name}")


def main() -> int:
    args = parse_args()
    workspace = ensure_inputs(args)
    output_dir = args.output_dir.expanduser().resolve()
    partial_dir = output_dir / "_partial_checkpoint"
    output_dir.mkdir(parents=True, exist_ok=True)

    dates = pd.DatetimeIndex(np.load(workspace / "dates_1985_2020.npy"))
    if len(dates) != EXPECTED_DAYS or dates[0] != pd.Timestamp(EXPECTED_START) or dates[-1] != pd.Timestamp(EXPECTED_END):
        raise ValueError("Workspace date axis is not the locked complete 1990-2019 period.")

    prepare_normal_score(args, workspace, dates)
    load_hybrid_parameters(args.hybrid_h5, workspace)

    grid = pd.read_csv(args.grid_cells.expanduser()).sort_values("grid_id", kind="stable")
    if len(grid) != EXPECTED_CELLS:
        raise ValueError(f"Expected {EXPECTED_CELLS} grid cells, found {len(grid)}")
    ds_grid = xr.open_dataset(args.grid_definition.expanduser())
    lat = np.asarray(ds_grid["latitude"].values, dtype=np.float64)
    lon = np.asarray(ds_grid["longitude"].values, dtype=np.float64)
    ds_grid.close()

    chunk_size = max(1, args.cell_chunk_size)
    tasks = []
    chunk_id = 0
    for start in range(0, len(grid), chunk_size):
        tasks.append((chunk_id, start, min(len(grid), start + chunk_size)))
        chunk_id += 1

    progress_path, partial_paths = initialise_partials(
        partial_dir, dates, len(grid), len(tasks), args.restart
    )
    with h5py.File(progress_path, "r") as progress:
        completed = np.asarray(progress["completed_chunk"][:], dtype=np.uint8)
    remaining_tasks = [task for task in tasks if completed[task[0]] == 0]
    print(f"Production checkpoint: {int(completed.sum()):,}/{len(tasks):,} chunks complete")
    print(f"Remaining grid cells: {sum(end - start for _, start, end in remaining_tasks):,}")

    config = {
        "maximum_interpolation_distance_km": args.maximum_interpolation_distance_km,
        "minimum_interpolation_neighbours": args.minimum_interpolation_neighbours,
        "interpolation_neighbours": args.interpolation_neighbours,
        "idw_power": args.idw_power,
        "wet_threshold_mm": args.wet_threshold_mm,
        "distance_power": args.distance_power,
        "distance_offset_km": args.distance_offset_km,
        "occurrence_neighbours": args.occurrence_neighbours,
        "minimum_occurrence_neighbours": args.minimum_occurrence_neighbours,
        "intensity_candidates": args.intensity_candidates,
        "intensity_wet_neighbours": args.intensity_wet_neighbours,
        "minimum_intensity_wet_neighbours": args.minimum_intensity_wet_neighbours,
        "variance_restoration_strength": args.variance_restoration_strength,
        "variance_restoration_cap": args.variance_restoration_cap,
        "fallback_intensity_quantile": args.fallback_intensity_quantile,
    }

    clipped_total = 0
    missing_total = 0
    if remaining_tasks:
        year_positions = {
            year: np.where(dates.year == year)[0] for year in YEARS
        }
        handles = {year: h5py.File(path, "r+") for year, path in partial_paths.items()}
        progress = h5py.File(progress_path, "r+")
        try:
            with ProcessPoolExecutor(
                max_workers=max(1, args.cores),
                initializer=init_worker,
                initargs=(
                    str(workspace),
                    str(args.baseline_script.expanduser().resolve()),
                    str(args.two_stage_script.expanduser().resolve()),
                    str(args.hybrid_script.expanduser().resolve()),
                    json.dumps(config),
                ),
            ) as ex:
                iterator = ex.map(process_chunk, remaining_tasks, chunksize=1)
                done_now = 0
                for chunk_id, start, end, packed, clipped, missing in iterator:
                    for year in YEARS:
                        pos = year_positions[year]
                        handles[year]["packed_precip"][:, start:end] = packed[pos, :]
                    progress["completed_chunk"][chunk_id] = 1
                    clipped_total += clipped
                    missing_total += missing
                    done_now += 1
                    if done_now % args.progress_every == 0 or done_now == len(remaining_tasks):
                        for handle in handles.values():
                            handle.flush()
                        progress.flush()
                        total_done = int(np.sum(progress["completed_chunk"][:]))
                        print(
                            f"  production: {total_done:,}/{len(tasks):,} chunks; "
                            f"cells through {end:,}/{len(grid):,}"
                        )
        except Exception as exc:
            error_path = output_dir / "final_production_errors.log"
            with error_path.open("a", encoding="utf-8") as handle:
                handle.write(f"\n{type(exc).__name__}: {exc}\n")
                handle.write(traceback.format_exc())
            raise RuntimeError(f"Production failed; see {error_path}") from exc
        finally:
            for handle in handles.values():
                handle.close()
            progress.close()

    with h5py.File(progress_path, "r") as progress:
        if not np.all(progress["completed_chunk"][:] == 1):
            raise RuntimeError("Not all grid chunks are complete; finalisation was not started.")

    for year in YEARS:
        final_path = output_dir / f"Iran_Precip_0p04deg_{year}.nc"
        finalise_year(
            year=year,
            partial_path=partial_paths[year],
            output_path=final_path,
            grid=grid,
            lat=lat,
            lon=lon,
            compression_level=args.compression_level,
        )

    manifest = {
        "status": "complete",
        "period_start": EXPECTED_START,
        "period_end": EXPECTED_END,
        "years": list(YEARS),
        "station_count": EXPECTED_STATIONS,
        "grid_cell_count_inside_iran": EXPECTED_CELLS,
        "grid_dimensions": [len(lat), len(lon)],
        "crs": "EPSG:4326",
        "resolution": "0.04 degree",
        "variable": "precip",
        "units": "mm",
        "precision_mm": PACK_SCALE,
        "storage": "NetCDF4 uint16 packed with scale_factor 0.01",
        "compression": f"DEFLATE level {args.compression_level} with shuffle",
        "annual_files": [
            str(output_dir / f"Iran_Precip_0p04deg_{year}.nc") for year in YEARS
        ],
        "clipped_value_count_current_run": clipped_total,
        "missing_inside_iran_count_current_run": missing_total,
    }
    (output_dir / "annual_dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report_lines = [
        "FINAL IRAN DAILY PRECIPITATION PRODUCTION",
        "=" * 76,
        f"Period: {EXPECTED_START} to {EXPECTED_END}",
        f"Annual files: {len(YEARS)}",
        f"Variable: precip",
        f"Units: mm",
        f"Precision: {PACK_SCALE:.2f} mm",
        f"Grid: {len(lon)} x {len(lat)}; {len(grid):,} cells inside Iran",
        f"Compression: NetCDF4 DEFLATE level {args.compression_level}, shuffle enabled",
        f"Output directory: {output_dir}",
        "STATUS: COMPLETE",
    ]
    (output_dir / "final_production_report.txt").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    print("\n".join(report_lines))

    if args.delete_partials_after_finalise:
        for path in partial_paths.values():
            path.unlink(missing_ok=True)
        progress_path.unlink(missing_ok=True)
        try:
            partial_dir.rmdir()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
