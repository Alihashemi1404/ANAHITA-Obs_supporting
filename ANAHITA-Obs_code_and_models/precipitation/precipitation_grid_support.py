#!/usr/bin/env python3
"""Precipitation step 4: static support of the 0.04-degree production grid: nearest-station variogram anchors, neighbour lists,
precomputed kriging weights, cell climatologies and DEM elevation of the target cells.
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import h5py
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from scipy.spatial import cKDTree

BASE = Path(DATA_ROOT + "/precip")
NETWORK_DIR = BASE / "FINAL_PRODUCTION_PRECIPITATION_NETWORK"
LOO_DIR = Path(DATA_ROOT + "/precipitation_work/LOO_BASELINE")
GRID_DIR = NETWORK_DIR / "FINAL_PDIR_GRID_0p04"
TWO_STAGE_DIR = Path(DATA_ROOT + "/precipitation_work/TWO_STAGE")
DEFAULT_OUTPUT_DIR = Path(DATA_ROOT + "/precipitation_work/STATIC_SUPPORT")

EXPECTED_STATIONS = 2687
EXPECTED_DAYS = 13149
EXPECTED_CELLS = 97569
EXPECTED_START = "1985-01-01"
EXPECTED_END = "2020-12-31"
MODEL_NAMES = ("spherical", "exponential", "gaussian")

_S: dict[str, Any] = {}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare static support for final Iran 0.04-degree precipitation production.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--production-h5", type=Path,
                   default=Path(DATA_ROOT + "/precipitation_work/inputs/precipitation_station_daily_1985_2020.h5"))
    p.add_argument("--metadata", type=Path,
                   default=Path(DATA_ROOT + "/precipitation_work/inputs/precipitation_station_metadata.csv"))
    p.add_argument("--variogram-summary", type=Path,
                   default=LOO_DIR / "LOO_variogram_fit_summary.csv")
    p.add_argument("--two-stage-cache", type=Path,
                   default=TWO_STAGE_DIR / "two_stage_climatology_cache.h5")
    p.add_argument("--baseline-script", type=Path,
                   default=Path(DATA_ROOT + "/precipitation_work/code/precipitation_baseline_kriging.py"))
    p.add_argument("--two-stage-script", type=Path,
                   default=Path(DATA_ROOT + "/precipitation_work/code/precipitation_occurrence_intensity.py"))
    p.add_argument("--grid-cells", type=Path,
                   default=GRID_DIR / "iran_pdir_0p04_grid_cells.csv")
    p.add_argument("--grid-definition", type=Path,
                   default=GRID_DIR / "iran_pdir_0p04_grid_definition.nc")
    p.add_argument("--grid-metadata", type=Path,
                   default=GRID_DIR / "iran_pdir_0p04_grid_metadata.json")
    p.add_argument("--dem", type=Path, required=True,
                   help="DEM raster covering Iran. Its CRS must be defined.")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--cores", type=int, default=8)
    p.add_argument("--candidate-neighbours", type=int, default=120)
    p.add_argument("--interpolation-neighbours", type=int, default=7)
    p.add_argument("--maximum-interpolation-distance-km", type=float, default=300.0)
    p.add_argument("--climatology-neighbours", type=int, default=50)
    p.add_argument("--climatology-radius-km", type=float, default=500.0)
    p.add_argument("--distance-power", type=float, default=2.0)
    p.add_argument("--distance-offset-km", type=float, default=10.0)
    p.add_argument("--weight-chunk-cells", type=int, default=400)
    p.add_argument("--climatology-chunk-cells", type=int, default=100)
    p.add_argument("--progress-every", type=int, default=20)
    p.add_argument("--restart", action="store_true")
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
    out = []
    for value in values:
        if isinstance(value, (bytes, np.bytes_)):
            out.append(value.decode("utf-8"))
        else:
            out.append(str(value))
    return out


def ensure_inputs(args: argparse.Namespace) -> None:
    for path in [
        args.production_h5, args.metadata, args.variogram_summary,
        args.two_stage_cache, args.baseline_script, args.two_stage_script,
        args.grid_cells, args.grid_definition, args.grid_metadata, args.dem,
    ]:
        path = Path(path).expanduser()
        if not path.exists():
            raise FileNotFoundError(path)


def load_station_data(args: argparse.Namespace, workspace: Path):
    obs_path = workspace / "observations_1985_2020.npy"
    dates_path = workspace / "dates_1985_2020.npy"
    station_ids_path = workspace / "station_ids.json"

    with h5py.File(args.production_h5.expanduser(), "r") as h5:
        full_dates = pd.DatetimeIndex(pd.to_datetime(decode_text(h5["date"][:]), errors="raise"))
        station_ids = [x.strip() for x in decode_text(h5["station_id"][:])]
        keep = (full_dates >= EXPECTED_START) & (full_dates <= EXPECTED_END)
        idx = np.where(keep)[0]
        dates = full_dates[idx]
        if len(station_ids) != EXPECTED_STATIONS:
            raise ValueError(f"Expected {EXPECTED_STATIONS} stations, found {len(station_ids)}")
        if len(dates) != EXPECTED_DAYS:
            raise ValueError(f"Expected {EXPECTED_DAYS} days, found {len(dates)}")
        expected = pd.date_range(EXPECTED_START, EXPECTED_END, freq="D")
        if not dates.equals(expected):
            raise ValueError("Date axis is not complete 1990-2019.")
        if args.restart or not obs_path.exists():
            observations = np.asarray(h5["precipitation_mm"][idx, :], dtype=np.float32)
            observations[observations <= -900.0] = np.nan
            np.save(obs_path, observations)
        else:
            observations = np.load(obs_path, mmap_mode="r")
            if observations.shape != (EXPECTED_DAYS, EXPECTED_STATIONS):
                raise ValueError("Existing observations workspace has an incompatible shape.")

    np.save(dates_path, dates.to_numpy(dtype="datetime64[ns]"))
    station_ids_path.write_text(json.dumps(station_ids, ensure_ascii=False), encoding="utf-8")

    metadata = pd.read_csv(args.metadata.expanduser(), low_memory=False)
    if "station_id" not in metadata.columns:
        raise KeyError("Metadata lacks station_id.")
    metadata["station_id"] = metadata["station_id"].astype("string").str.strip()
    if metadata["station_id"].duplicated().any():
        raise ValueError("Duplicate station IDs in metadata.")
    if set(metadata["station_id"]) != set(station_ids):
        raise ValueError("Station sets differ between metadata and production HDF5.")
    metadata = metadata.set_index("station_id").reindex(station_ids).reset_index()

    for col in ("longitude_current", "latitude_current"):
        metadata[col] = pd.to_numeric(metadata[col], errors="coerce")
    elev_col = None
    for candidate in ("dem_elevation_m", "elevation_current_m", "elevation_m", "altitude_m"):
        if candidate in metadata.columns:
            values = pd.to_numeric(metadata[candidate], errors="coerce")
            if values.notna().all():
                elev_col = candidate
                metadata["_elevation_m"] = values
                break
    if elev_col is None:
        raise ValueError("No complete station elevation column found.")
    if metadata[["longitude_current", "latitude_current", "_elevation_m"]].isna().any().any():
        raise ValueError("Station coordinates or elevations contain missing values.")
    return dates, station_ids, metadata


def load_grid(args: argparse.Namespace):
    grid = pd.read_csv(args.grid_cells.expanduser())
    required = {
        "grid_id", "row", "col", "longitude", "latitude",
        "projected_x_km", "projected_y_km", "cell_area_km2",
    }
    missing = required - set(grid.columns)
    if missing:
        raise KeyError(f"Grid CSV missing columns: {sorted(missing)}")
    grid = grid.sort_values("grid_id", kind="stable").reset_index(drop=True)
    if len(grid) != EXPECTED_CELLS:
        raise ValueError(f"Expected {EXPECTED_CELLS} grid cells, found {len(grid)}")
    if not np.array_equal(grid["grid_id"].to_numpy(), np.arange(len(grid))):
        raise ValueError("grid_id must be sequential from zero.")

    meta = json.loads(args.grid_metadata.expanduser().read_text(encoding="utf-8"))
    metric_crs = CRS.from_wkt(meta["internal_metric_crs_wkt"])

    ds = xr.open_dataset(args.grid_definition.expanduser())
    lat = np.asarray(ds["latitude"].values, dtype=np.float64)
    lon = np.asarray(ds["longitude"].values, dtype=np.float64)
    mask = np.asarray(ds["country_mask"].values, dtype=bool)
    ds.close()
    if int(mask.sum()) != len(grid):
        raise ValueError("Grid definition mask and grid CSV cell counts differ.")
    return grid, metric_crs, lat, lon, mask, meta


def sample_dem(
    dem_path: Path,
    grid: pd.DataFrame,
    station_tree: cKDTree,
    station_elevation: np.ndarray,
    grid_xy: np.ndarray,
):
    coords = list(zip(
        grid["longitude"].to_numpy(dtype=float),
        grid["latitude"].to_numpy(dtype=float),
    ))
    with rasterio.open(dem_path.expanduser()) as src:
        if src.crs is None:
            raise ValueError("DEM CRS is undefined.")
        with WarpedVRT(src, crs="EPSG:4326", resampling=Resampling.bilinear) as vrt:
            nodata = vrt.nodata
            sampled = np.array([v[0] for v in vrt.sample(coords)], dtype=np.float64)

    bad = ~np.isfinite(sampled)
    if nodata is not None and np.isfinite(nodata):
        bad |= np.isclose(sampled, nodata)
    bad |= (sampled < -500.0) | (sampled > 9000.0)

    source_flag = np.zeros(len(grid), dtype=np.uint8)
    source_flag[~bad] = 1  # DEM
    if np.any(bad):
        distances, indices = station_tree.query(grid_xy[bad], k=8)
        distances = np.atleast_2d(distances)
        indices = np.atleast_2d(indices)
        w = 1.0 / np.maximum(distances, 1.0) ** 2
        fallback = np.sum(w * station_elevation[indices], axis=1) / np.sum(w, axis=1)
        sampled[bad] = fallback
        source_flag[bad] = 2  # station-elevation IDW fallback
    return sampled.astype(np.float32), source_flag


def read_variogram_library(path: Path, n_stations: int):
    table = pd.read_csv(path.expanduser(), low_memory=False)
    required = {
        "station_index", "month", "model", "fit_status",
        "nugget", "partial_sill", "sill", "range_km",
    }
    missing = required - set(table.columns)
    if missing:
        raise KeyError(f"Variogram summary missing columns: {sorted(missing)}")

    shape = (n_stations, 12, 3)
    valid = np.zeros(shape, dtype=np.uint8)
    nugget = np.full(shape, np.nan, dtype=np.float32)
    partial = np.full(shape, np.nan, dtype=np.float32)
    sill = np.full(shape, np.nan, dtype=np.float32)
    range_km = np.full(shape, np.nan, dtype=np.float32)

    model_code = {name: i for i, name in enumerate(MODEL_NAMES)}
    successful = table[
        table["fit_status"].astype(str).str.upper().eq("SUCCESS")
        & table["model"].astype(str).str.lower().isin(model_code)
    ].copy()

    for row in successful.itertuples(index=False):
        s = int(row.station_index)
        m = int(row.month) - 1
        model = str(row.model).lower()
        if not (0 <= s < n_stations and 0 <= m < 12):
            continue
        k = model_code[model]
        values = [row.nugget, row.partial_sill, row.sill, row.range_km]
        if not all(np.isfinite(float(v)) for v in values):
            continue
        valid[s, m, k] = 1
        nugget[s, m, k] = float(row.nugget)
        partial[s, m, k] = float(row.partial_sill)
        sill[s, m, k] = float(row.sill)
        range_km[s, m, k] = float(row.range_km)

    if int(valid.sum()) == 0:
        raise ValueError("No successful variogram fits were loaded.")
    return valid, nugget, partial, sill, range_km


def variogram_values(h, nugget, partial_sill, range_km, model):
    h = np.asarray(h, dtype=np.float64)
    r = max(float(range_km), 1e-6)
    ratio = h / r
    if model == "spherical":
        core = np.where(ratio < 1.0, 1.5 * ratio - 0.5 * ratio**3, 1.0)
    elif model == "exponential":
        core = 1.0 - np.exp(-3.0 * h / r)
    elif model == "gaussian":
        core = 1.0 - np.exp(-3.0 * ratio**2)
    else:
        raise ValueError(model)
    gamma = max(float(nugget), 0.0) + max(float(partial_sill), 0.0) * core
    return np.where(h <= 1e-10, 0.0, gamma)


def kriging_weights(neighbour_coords, target_coord, fit):
    n = len(neighbour_coords)
    dnn = np.linalg.norm(neighbour_coords[:, None, :] - neighbour_coords[None, :, :], axis=2)
    dnt = np.linalg.norm(neighbour_coords - target_coord[None, :], axis=1)
    gamma_nn = variogram_values(
        dnn, fit["nugget"], fit["partial_sill"], fit["range_km"], fit["model"]
    )
    gamma_nt = variogram_values(
        dnt, fit["nugget"], fit["partial_sill"], fit["range_km"], fit["model"]
    )
    a = np.empty((n + 1, n + 1), dtype=np.float64)
    a[:n, :n] = gamma_nn
    a[:n, n] = 1.0
    a[n, :n] = 1.0
    a[n, n] = 0.0
    a[np.arange(n), np.arange(n)] += max(float(fit["sill"]), 1e-8) * 1e-10
    b = np.r_[gamma_nt, 1.0]
    try:
        solution = np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        return None
    weights = solution[:n]
    if not np.all(np.isfinite(weights)):
        return None
    return weights.astype(np.float32)


def init_weight_worker(workspace: str):
    ws = Path(workspace)
    for name in [
        "station_coordinates_km", "grid_coordinates_km",
        "grid_candidate_indices", "grid_candidate_distances_km",
        "variogram_valid", "variogram_nugget", "variogram_partial_sill",
        "variogram_sill", "variogram_range_km",
    ]:
        _S[name] = np.load(ws / f"{name}.npy", mmap_mode="r")


def weight_chunk(task):
    start, end, max_distance = task
    station_xy = _S["station_coordinates_km"]
    grid_xy = _S["grid_coordinates_km"]
    candidates = _S["grid_candidate_indices"]
    distances = _S["grid_candidate_distances_km"]
    valid = _S["variogram_valid"]
    nugget = _S["variogram_nugget"]
    partial = _S["variogram_partial_sill"]
    sill = _S["variogram_sill"]
    ranges = _S["variogram_range_km"]

    n = end - start
    weights = np.full((12, n, 3, 7), np.nan, dtype=np.float32)
    weight_valid = np.zeros((12, n, 3), dtype=np.uint8)
    idw = np.full((n, 7), np.nan, dtype=np.float32)
    default_valid = np.zeros(n, dtype=np.uint8)

    for local, cell in enumerate(range(start, end)):
        idx = np.asarray(candidates[cell, :7], dtype=np.int64)
        dist = np.asarray(distances[cell, :7], dtype=np.float64)
        if len(idx) < 7 or np.any(idx < 0) or np.any(~np.isfinite(dist)) or np.any(dist > max_distance):
            continue
        default_valid[local] = 1
        w = 1.0 / np.maximum(dist, 1e-6) ** 2
        idw[local] = (w / np.sum(w)).astype(np.float32)
        anchor = int(idx[0])
        ncoords = np.asarray(station_xy[idx], dtype=np.float64)
        target = np.asarray(grid_xy[cell], dtype=np.float64)
        for month in range(12):
            for model_index, model_name in enumerate(MODEL_NAMES):
                if valid[anchor, month, model_index] != 1:
                    continue
                fit = {
                    "model": model_name,
                    "nugget": float(nugget[anchor, month, model_index]),
                    "partial_sill": float(partial[anchor, month, model_index]),
                    "sill": float(sill[anchor, month, model_index]),
                    "range_km": float(ranges[anchor, month, model_index]),
                }
                kw = kriging_weights(ncoords, target, fit)
                if kw is not None:
                    weights[month, local, model_index, :] = kw
                    weight_valid[month, local, model_index] = 1
    return start, end, weights, weight_valid, idw, default_valid


def init_climatology_worker(workspace: str, two_stage_script: str, config_json: str):
    ws = Path(workspace)
    for name in [
        "grid_candidate_indices", "grid_candidate_distances_km",
        "station_elevation_m", "grid_elevation_m",
        "wet_frequency", "station_quantiles", "quantile_grid",
    ]:
        _S[name] = np.load(ws / f"{name}.npy", mmap_mode="r")
    _S["two"] = dynamic_import(Path(two_stage_script), "final_grid_two_support")
    _S["config"] = json.loads(config_json)


def estimate_cell_climatology(cell):
    two = _S["two"]
    cfg = _S["config"]
    idx_all = np.asarray(_S["grid_candidate_indices"][cell], dtype=np.int64)
    dist_all = np.asarray(_S["grid_candidate_distances_km"][cell], dtype=np.float64)
    keep = (idx_all >= 0) & np.isfinite(dist_all) & (dist_all <= cfg["climatology_radius_km"])
    idx = idx_all[keep][:cfg["climatology_neighbours"]]
    dist = dist_all[keep][:cfg["climatology_neighbours"]]
    if idx.size < 8:
        good = (idx_all >= 0) & np.isfinite(dist_all)
        idx = idx_all[good][:cfg["climatology_neighbours"]]
        dist = dist_all[good][:cfg["climatology_neighbours"]]
    if idx.size == 0:
        raise RuntimeError(f"No climatology neighbours for cell {cell}")

    wet_frequency = _S["wet_frequency"]
    station_quantiles = _S["station_quantiles"]
    qgrid = _S["quantile_grid"]
    station_elev = _S["station_elevation_m"]
    target_elev = float(_S["grid_elevation_m"][cell])

    target_freq = np.full(12, np.nan, dtype=np.float32)
    target_q = np.full((12, len(qgrid)), np.nan, dtype=np.float32)

    for month in range(12):
        f = np.asarray(wet_frequency[month], dtype=np.float64)
        transformed = np.full_like(f, np.nan)
        good = np.isfinite(f)
        clipped = np.clip(f[good], 0.001, 0.999)
        transformed[good] = np.log(clipped / (1.0 - clipped))
        estimate = two.weighted_local_prediction(
            transformed_values=transformed,
            neighbour_indices=idx,
            neighbour_distances_km=dist,
            elevations_m=station_elev,
            target_elevation_m=target_elev,
            distance_power=cfg["distance_power"],
            distance_offset_km=cfg["distance_offset_km"],
        )
        if not np.isfinite(estimate):
            w = 1.0 / np.power(dist + cfg["distance_offset_km"], cfg["distance_power"])
            estimate = two.weighted_mean(transformed[idx], w)
        if not np.isfinite(estimate):
            estimate = float(np.nanmedian(transformed))
        target_freq[month] = np.float32(np.clip(1.0 / (1.0 + np.exp(-estimate)), 0.001, 0.95))

        for qi in range(len(qgrid)):
            values = np.asarray(station_quantiles[month, :, qi], dtype=np.float64)
            transformed_q = np.where(np.isfinite(values), np.log1p(np.maximum(values, 0.0)), np.nan)
            est = two.weighted_local_prediction(
                transformed_values=transformed_q,
                neighbour_indices=idx,
                neighbour_distances_km=dist,
                elevations_m=station_elev,
                target_elevation_m=target_elev,
                distance_power=cfg["distance_power"],
                distance_offset_km=cfg["distance_offset_km"],
            )
            if not np.isfinite(est):
                w = 1.0 / np.power(dist + cfg["distance_offset_km"], cfg["distance_power"])
                est = two.weighted_mean(transformed_q[idx], w)
            if not np.isfinite(est):
                est = float(np.nanmedian(transformed_q))
            if np.isfinite(est):
                target_q[month, qi] = np.float32(max(0.1, np.expm1(est)))

        curve = target_q[month].astype(np.float64)
        finite = np.isfinite(curve)
        national = np.nanmedian(np.asarray(station_quantiles[month], dtype=np.float64), axis=0)
        curve[~finite] = national[~finite]
        finite = np.isfinite(curve)
        if finite.sum() < 5:
            raise RuntimeError(f"Target climatology failed for cell={cell}, month={month + 1}")
        if not np.all(finite):
            curve[~finite] = np.interp(qgrid[~finite], qgrid[finite], curve[finite])
        curve = np.maximum.accumulate(np.maximum(curve, 0.1))
        target_q[month] = curve.astype(np.float32)
    return cell, target_freq, target_q


def write_static_netcdf(
    path: Path,
    grid: pd.DataFrame,
    lat: np.ndarray,
    lon: np.ndarray,
    mask: np.ndarray,
    elevation: np.ndarray,
    elevation_source: np.ndarray,
    distances: np.ndarray,
):
    shape = mask.shape
    def full(values, fill=np.nan, dtype=np.float32):
        arr = np.full(shape, fill, dtype=dtype)
        arr[grid["row"].to_numpy(dtype=int), grid["col"].to_numpy(dtype=int)] = values
        return arr

    nearest = distances[:, 0]
    mean7 = np.mean(distances[:, :7], axis=1)
    seventh = distances[:, 6]
    fiftieth = distances[:, 49]

    ds = xr.Dataset(
        data_vars={
            "country_mask": (("latitude", "longitude"), mask.astype(np.uint8)),
            "elevation": (("latitude", "longitude"), full(elevation)),
            "elevation_source_flag": (("latitude", "longitude"), full(elevation_source, fill=0, dtype=np.uint8)),
            "nearest_station_distance": (("latitude", "longitude"), full(nearest)),
            "mean_7_station_distance": (("latitude", "longitude"), full(mean7)),
            "distance_to_7th_station": (("latitude", "longitude"), full(seventh)),
            "distance_to_50th_station": (("latitude", "longitude"), full(fiftieth)),
        },
        coords={
            "latitude": ("latitude", lat, {"units": "degrees_north", "standard_name": "latitude"}),
            "longitude": ("longitude", lon, {"units": "degrees_east", "standard_name": "longitude"}),
        },
        attrs={
            "title": "Static support layers for Iran 0.04-degree daily precipitation dataset",
            "crs": "EPSG:4326",
            "Conventions": "CF-1.8",
            "variogram_regionalisation": "nearest gauge anchor using final LOO monthly local variogram library",
        },
    )
    for name in [
        "elevation", "nearest_station_distance", "mean_7_station_distance",
        "distance_to_7th_station", "distance_to_50th_station",
    ]:
        ds[name].attrs["units"] = "m" if name == "elevation" else "km"
    ds["elevation_source_flag"].attrs.update({
        "flag_values": np.array([0, 1, 2], dtype=np.uint8),
        "flag_meanings": "outside_iran dem station_elevation_idw_fallback",
    })
    encoding = {name: {"zlib": True, "complevel": 4, "shuffle": True} for name in ds.data_vars}
    ds.to_netcdf(path, engine="netcdf4", encoding=encoding)


def main() -> int:
    args = parse_args()
    ensure_inputs(args)
    output_dir = args.output_dir.expanduser().resolve()
    workspace = output_dir / "workspace"
    output_dir.mkdir(parents=True, exist_ok=True)
    workspace.mkdir(parents=True, exist_ok=True)

    if args.restart:
        for path in workspace.glob("*.npy"):
            path.unlink()
        for path in workspace.glob("*.json"):
            path.unlink()

    dates, station_ids, metadata = load_station_data(args, workspace)
    grid, metric_crs, lat, lon, country_mask, grid_meta = load_grid(args)

    transformer = Transformer.from_crs("EPSG:4326", metric_crs, always_xy=True)
    sx, sy = transformer.transform(
        metadata["longitude_current"].to_numpy(dtype=float),
        metadata["latitude_current"].to_numpy(dtype=float),
    )
    station_xy = np.column_stack([sx, sy]).astype(np.float64) / 1000.0
    grid_xy = grid[["projected_x_km", "projected_y_km"]].to_numpy(dtype=np.float64)
    station_elevation = metadata["_elevation_m"].to_numpy(dtype=np.float32)

    np.save(workspace / "station_coordinates_km.npy", station_xy)
    np.save(workspace / "grid_coordinates_km.npy", grid_xy)
    np.save(workspace / "station_elevation_m.npy", station_elevation)

    station_tree = cKDTree(station_xy)
    distances, indices = station_tree.query(
        grid_xy, k=min(args.candidate_neighbours, len(station_xy)), workers=-1
    )
    distances = np.asarray(distances, dtype=np.float32)
    indices = np.asarray(indices, dtype=np.int32)
    np.save(workspace / "grid_candidate_indices.npy", indices)
    np.save(workspace / "grid_candidate_distances_km.npy", distances)

    elevation, elevation_source = sample_dem(
        args.dem, grid, station_tree, station_elevation, grid_xy
    )
    np.save(workspace / "grid_elevation_m.npy", elevation)
    np.save(workspace / "grid_elevation_source_flag.npy", elevation_source)

    valid, nugget, partial, sill, ranges = read_variogram_library(
        args.variogram_summary, len(station_ids)
    )
    for name, arr in [
        ("variogram_valid", valid),
        ("variogram_nugget", nugget),
        ("variogram_partial_sill", partial),
        ("variogram_sill", sill),
        ("variogram_range_km", ranges),
    ]:
        np.save(workspace / f"{name}.npy", arr)

    # Precompute default seven-neighbour kriging weights.
    weight_path = workspace / "baseline_weights.npy"
    valid_path = workspace / "baseline_weight_valid.npy"
    idw_path = workspace / "baseline_idw_weights.npy"
    default_path = workspace / "baseline_default_neighbour_set_valid.npy"
    if args.restart or not all(p.exists() for p in [weight_path, valid_path, idw_path, default_path]):
        weights_mm = np.lib.format.open_memmap(
            weight_path, mode="w+", dtype=np.float32,
            shape=(12, len(grid), 3, 7)
        )
        weights_mm[:] = np.nan
        weight_valid_mm = np.lib.format.open_memmap(
            valid_path, mode="w+", dtype=np.uint8,
            shape=(12, len(grid), 3)
        )
        weight_valid_mm[:] = 0
        idw_mm = np.lib.format.open_memmap(
            idw_path, mode="w+", dtype=np.float32, shape=(len(grid), 7)
        )
        idw_mm[:] = np.nan
        default_mm = np.lib.format.open_memmap(
            default_path, mode="w+", dtype=np.uint8, shape=(len(grid),)
        )
        default_mm[:] = 0

        tasks = []
        for start in range(0, len(grid), args.weight_chunk_cells):
            tasks.append((start, min(len(grid), start + args.weight_chunk_cells),
                          args.maximum_interpolation_distance_km))
        with ProcessPoolExecutor(
            max_workers=max(1, args.cores),
            initializer=init_weight_worker,
            initargs=(str(workspace),),
        ) as ex:
            futures = [ex.submit(weight_chunk, task) for task in tasks]
            for sequence, future in enumerate(as_completed(futures), start=1):
                start, end, w, v, iw, dv = future.result()
                weights_mm[:, start:end, :, :] = w
                weight_valid_mm[:, start:end, :] = v
                idw_mm[start:end, :] = iw
                default_mm[start:end] = dv
                if sequence % args.progress_every == 0 or sequence == len(tasks):
                    print(f"  kriging weights: {sequence:,}/{len(tasks):,} chunks")
        weights_mm.flush()
        weight_valid_mm.flush()
        idw_mm.flush()
        default_mm.flush()

    # Load climatology cache and export arrays for shared mmap use.
    with h5py.File(args.two_stage_cache.expanduser(), "r") as h5:
        wet_frequency = np.asarray(h5["wet_frequency"][:], dtype=np.float32)
        station_quantiles = np.asarray(h5["station_quantiles_mm"][:], dtype=np.float32)
        quantile_grid = np.asarray(h5["quantile_grid"][:], dtype=np.float64)
    np.save(workspace / "wet_frequency.npy", wet_frequency)
    np.save(workspace / "station_quantiles.npy", station_quantiles)
    np.save(workspace / "quantile_grid.npy", quantile_grid)

    target_freq_path = workspace / "target_wet_frequency.npy"
    target_q_path = workspace / "target_wet_quantiles.npy"
    completed_path = workspace / "target_climatology_completed.npy"
    if args.restart or not all(p.exists() for p in [target_freq_path, target_q_path, completed_path]):
        tf = np.lib.format.open_memmap(
            target_freq_path, mode="w+", dtype=np.float32, shape=(12, len(grid))
        )
        tq = np.lib.format.open_memmap(
            target_q_path, mode="w+", dtype=np.float32,
            shape=(12, len(grid), len(quantile_grid))
        )
        completed = np.lib.format.open_memmap(
            completed_path, mode="w+", dtype=np.uint8, shape=(len(grid),)
        )
        tf[:] = np.nan
        tq[:] = np.nan
        completed[:] = 0
    else:
        tf = np.load(target_freq_path, mmap_mode="r+")
        tq = np.load(target_q_path, mmap_mode="r+")
        completed = np.load(completed_path, mmap_mode="r+")

    remaining = np.where(completed == 0)[0]
    if remaining.size:
        config = {
            "climatology_neighbours": args.climatology_neighbours,
            "climatology_radius_km": args.climatology_radius_km,
            "distance_power": args.distance_power,
            "distance_offset_km": args.distance_offset_km,
        }
        with ProcessPoolExecutor(
            max_workers=max(1, args.cores),
            initializer=init_climatology_worker,
            initargs=(str(workspace), str(args.two_stage_script.expanduser().resolve()),
                      json.dumps(config)),
        ) as ex:
            done = 0
            iterator = ex.map(
                estimate_cell_climatology,
                (int(cell) for cell in remaining),
                chunksize=max(1, args.climatology_chunk_cells),
            )
            try:
                for cell, freq, quant in iterator:
                    tf[:, cell] = freq
                    tq[:, cell, :] = quant
                    completed[cell] = 1
                    done += 1
                    if done % max(1, args.progress_every * 10) == 0 or done == len(remaining):
                        tf.flush(); tq.flush(); completed.flush()
                        print(f"  target climatology: {int(completed.sum()):,}/{len(grid):,} cells")
            except Exception as exc:
                error_path = output_dir / "static_support_errors.log"
                with error_path.open("a", encoding="utf-8") as handle:
                    handle.write(f"\n{type(exc).__name__}: {exc}\n")
                    handle.write(traceback.format_exc())
                raise RuntimeError(f"Target climatology failed; see {error_path}") from exc
        tf.flush(); tq.flush(); completed.flush()

    static_nc = output_dir / "Iran_Precip_0p04deg_static_support.nc"
    write_static_netcdf(
        static_nc, grid, lat, lon, country_mask, elevation, elevation_source, distances
    )

    manifest = {
        "status": "complete",
        "period": [EXPECTED_START, EXPECTED_END],
        "station_count": len(station_ids),
        "grid_cell_count": len(grid),
        "grid_shape": [len(lat), len(lon)],
        "grid_crs": "EPSG:4326",
        "internal_metric_crs": metric_crs.to_string(),
        "candidate_neighbours": args.candidate_neighbours,
        "interpolation_neighbours": args.interpolation_neighbours,
        "maximum_interpolation_distance_km": args.maximum_interpolation_distance_km,
        "variogram_regionalisation": (
            "nearest gauge anchor; anchor local monthly variogram from final "
            "LOO_variogram_fit_summary.csv"
        ),
        "dem": str(args.dem.expanduser().resolve()),
        "dem_fallback_cell_count": int(np.sum(elevation_source == 2)),
        "static_support_netcdf": str(static_nc),
        "workspace": str(workspace),
    }
    (output_dir / "static_support_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report = [
        "FINAL 0.04-DEGREE STATIC SUPPORT",
        "=" * 76,
        f"Stations: {len(station_ids):,}",
        f"Grid cells: {len(grid):,}",
        f"DEM fallback cells: {int(np.sum(elevation_source == 2)):,}",
        f"Median nearest-station distance: {np.median(distances[:, 0]):.3f} km",
        f"Median mean-7 distance: {np.median(np.mean(distances[:, :7], axis=1)):.3f} km",
        f"Median 7th-station distance: {np.median(distances[:, 6]):.3f} km",
        f"Median 50th-station distance: {np.median(distances[:, 49]):.3f} km",
        f"Successful variogram models loaded: {int(valid.sum()):,}",
        f"Static support NetCDF: {static_nc}",
        "STATUS: COMPLETE",
    ]
    (output_dir / "static_support_report.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
