#!/usr/bin/env python3
"""Precipitation validation: spatial-block cross-validation (150-km blocks, five geographic folds, 50-km buffer). Variograms, local climatology,
occurrence, intensity and monthly scaling are recomputed from the training-fold stations.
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

# Avoid BLAS oversubscription before NumPy/SciPy imports.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import h5py
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


BASE = Path(DATA_ROOT + "/precip")
NETWORK_DIR = BASE / "FINAL_PRODUCTION_PRECIPITATION_NETWORK"
LOO_DIR = NETWORK_DIR / "FINAL_LOO_CV_MONTHLY_VARIogram"
TWO_STAGE_DIR = LOO_DIR / "02_TWO_STAGE_OCCURRENCE_INTENSITY_EXPERIMENT_1990_2019"

DEFAULT_PRODUCTION_H5 = Path(DATA_ROOT + "/precipitation_work/inputs/precipitation_station_daily_1985_2020.h5")
DEFAULT_METADATA = Path(DATA_ROOT + "/precipitation_work/inputs/precipitation_station_metadata.csv")
DEFAULT_BASELINE_LOO_H5 = Path(DATA_ROOT + "/precipitation_work/LOO_BASELINE/LOO_predictions_and_diagnostics.h5")
DEFAULT_TWO_STAGE_LOO_H5 = Path(DATA_ROOT + "/precipitation_work/TWO_STAGE/two_stage_loo_predictions.h5")
DEFAULT_TWO_STAGE_CACHE = Path(DATA_ROOT + "/precipitation_work/TWO_STAGE/two_stage_climatology_cache.h5")
DEFAULT_BASELINE_SCRIPT = Path(DATA_ROOT + "/precipitation_work/code/precipitation_baseline_kriging.py")
DEFAULT_TWO_STAGE_SCRIPT = Path(DATA_ROOT + "/precipitation_work/code/precipitation_occurrence_intensity.py")
DEFAULT_HYBRID_SCRIPT = Path(DATA_ROOT + "/precipitation_work/code/precipitation_crossfitted_hybrid.py")
DEFAULT_OUTPUT_DIR = Path(DATA_ROOT + "/precipitation_work/BLOCK_CV")

EXPECTED_STATIONS = 2687
EXPECTED_DAYS = 13149
EXPECTED_START = "1985-01-01"
EXPECTED_END = "2020-12-31"

SEASONS = {
    "ALL": tuple(range(1, 13)),
    "DJF": (12, 1, 2),
    "MAM": (3, 4, 5),
    "JJA": (6, 7, 8),
    "SON": (9, 10, 11),
}
SEASON_ORDER = ["ALL", "DJF", "MAM", "JJA", "SON"]
THRESHOLDS_MM = [0.1, 1.0, 5.0, 10.0, 20.0]
METHODS = ["baseline_block_cv", "hybrid_block_cv"]

TEMPORAL_BLOCKS = [
    (1985, 1990),
    (1991, 1996),
    (1997, 2002),
    (2003, 2008),
    (2009, 2014),
    (2015, 2020),
]

# Worker globals populated by init_worker.
_W: dict[str, Any] = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strict spatial block CV for baseline and locked hybrid.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--production-h5", type=Path, default=DEFAULT_PRODUCTION_H5)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--baseline-loo-h5", type=Path, default=DEFAULT_BASELINE_LOO_H5)
    parser.add_argument("--two-stage-loo-h5", type=Path, default=DEFAULT_TWO_STAGE_LOO_H5)
    parser.add_argument("--two-stage-cache", type=Path, default=DEFAULT_TWO_STAGE_CACHE)
    parser.add_argument("--baseline-script", type=Path, default=DEFAULT_BASELINE_SCRIPT)
    parser.add_argument("--two-stage-script", type=Path, default=DEFAULT_TWO_STAGE_SCRIPT)
    parser.add_argument("--hybrid-script", type=Path, default=DEFAULT_HYBRID_SCRIPT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)

    parser.add_argument("--cores", type=int, default=8)
    parser.add_argument("--block-size-km", type=float, default=150.0)
    parser.add_argument("--spatial-folds", type=int, default=5)
    parser.add_argument("--exclusion-buffer-km", type=float, default=50.0)
    parser.add_argument("--candidate-neighbours", type=int, default=500)

    parser.add_argument("--variogram-neighbours", type=int, default=50)
    parser.add_argument("--interpolation-neighbours", type=int, default=7)
    parser.add_argument("--minimum-interpolation-neighbours", type=int, default=3)
    parser.add_argument("--minimum-pair-days", type=int, default=45)
    parser.add_argument("--variogram-bins", type=int, default=12)
    parser.add_argument("--maximum-variogram-distance-km", type=float, default=500.0)
    parser.add_argument("--maximum-interpolation-distance-km", type=float, default=300.0)
    parser.add_argument("--maximum-daily-mm", type=float, default=500.0)
    parser.add_argument("--zero-tolerance-mm", type=float, default=0.0)
    parser.add_argument("--idw-power", type=float, default=2.0)

    parser.add_argument("--wet-threshold-mm", type=float, default=0.1)
    parser.add_argument("--distance-power", type=float, default=2.0)
    parser.add_argument("--distance-offset-km", type=float, default=10.0)
    parser.add_argument("--climatology-neighbours", type=int, default=50)
    parser.add_argument("--climatology-radius-km", type=float, default=500.0)
    parser.add_argument("--occurrence-neighbours", type=int, default=20)
    parser.add_argument("--minimum-occurrence-neighbours", type=int, default=3)
    parser.add_argument("--intensity-candidates", type=int, default=30)
    parser.add_argument("--intensity-wet-neighbours", type=int, default=7)
    parser.add_argument("--minimum-intensity-wet-neighbours", type=int, default=1)
    parser.add_argument("--variance-restoration-strength", type=float, default=0.50)
    parser.add_argument("--variance-restoration-cap", type=float, default=1.50)
    parser.add_argument("--fallback-intensity-quantile", type=float, default=0.35)

    parser.add_argument("--occurrence-bins", type=int, default=1000)
    parser.add_argument("--minimum-occurrence-pod", type=float, default=0.60)
    parser.add_argument("--minimum-frequency-bias", type=float, default=0.80)
    parser.add_argument("--maximum-frequency-bias", type=float, default=1.25)
    parser.add_argument("--minimum-intensity-hits", type=int, default=500)
    parser.add_argument("--tail-start-quantile", type=float, default=0.95)
    parser.add_argument("--tail-full-quantile", type=float, default=0.99)

    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--skip-station-metrics", action="store_true")
    parser.add_argument("--restart", action="store_true")
    return parser.parse_args()


def dynamic_import(path: Path, module_name: str):
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def decode_text(values: Iterable[Any]) -> list[str]:
    result: list[str] = []
    for value in values:
        if isinstance(value, (bytes, np.bytes_)):
            result.append(value.decode("utf-8"))
        else:
            result.append(str(value))
    return result


def encode_text(values: Iterable[str]) -> np.ndarray:
    items = [str(x) for x in values]
    maximum = max(1, max(len(x.encode("utf-8")) for x in items))
    return np.asarray(items, dtype=f"S{maximum}")


def safe_ratio(numerator: float, denominator: float) -> float:
    if not np.isfinite(denominator) or abs(denominator) <= 1e-12:
        return np.nan
    return float(numerator / denominator)


def read_core_inputs(args: argparse.Namespace):
    required = [
        args.production_h5,
        args.metadata,
        args.baseline_loo_h5,
        args.two_stage_loo_h5,
        args.two_stage_cache,
        args.baseline_script,
        args.two_stage_script,
        args.hybrid_script,
    ]
    for item in required:
        if not Path(item).expanduser().exists():
            raise FileNotFoundError(Path(item).expanduser())

    with h5py.File(Path(args.production_h5).expanduser(), "r") as h5:
        full_dates = pd.DatetimeIndex(
            pd.to_datetime(decode_text(h5["date"][:]), errors="raise")
        )
        station_ids = [x.strip() for x in decode_text(h5["station_id"][:])]
        keep_dates = (full_dates >= EXPECTED_START) & (full_dates <= EXPECTED_END)
        date_index = np.where(keep_dates)[0]
        dates = full_dates[date_index]
        observed = np.asarray(
            h5["precipitation_mm"][date_index, :], dtype=np.float32
        )

    observed[observed <= -900.0] = np.nan
    if len(station_ids) != EXPECTED_STATIONS:
        raise ValueError(
            f"Expected {EXPECTED_STATIONS} stations, found {len(station_ids)}."
        )
    if len(dates) != EXPECTED_DAYS:
        raise ValueError(f"Expected {EXPECTED_DAYS} dates, found {len(dates)}.")
    if observed.shape != (EXPECTED_DAYS, EXPECTED_STATIONS):
        raise ValueError(f"Unexpected observed shape: {observed.shape}")
    expected_dates = pd.date_range(EXPECTED_START, EXPECTED_END, freq="D")
    if not dates.equals(expected_dates):
        raise ValueError("Date axis is not the complete 1990-2019 daily sequence.")

    metadata = pd.read_csv(Path(args.metadata).expanduser(), low_memory=False)
    if "station_id" not in metadata.columns:
        raise KeyError("Metadata lacks station_id.")
    metadata["station_id"] = metadata["station_id"].astype("string").str.strip()
    if metadata["station_id"].duplicated().any():
        raise ValueError("Duplicate station IDs in metadata.")
    if set(metadata["station_id"]) != set(station_ids):
        raise ValueError("Metadata and production station sets differ.")
    metadata = metadata.set_index("station_id").reindex(station_ids).reset_index()

    for name in ["latitude_current", "longitude_current"]:
        if name not in metadata.columns:
            raise KeyError(f"Metadata lacks {name}.")
        metadata[name] = pd.to_numeric(metadata[name], errors="coerce")
    elevation_col = None
    for candidate in ["dem_elevation_m", "elevation_current_m"]:
        if candidate in metadata.columns:
            values = pd.to_numeric(metadata[candidate], errors="coerce")
            if values.notna().all():
                elevation_col = candidate
                metadata["_elevation_m"] = values
                break
    if elevation_col is None:
        raise KeyError("No complete elevation column found.")
    if metadata[["latitude_current", "longitude_current", "_elevation_m"]].isna().any().any():
        raise ValueError("Missing coordinate or elevation in metadata.")

    # Confirm LOO station order and load 1990-2019 arrays used only for nested
    # parameter tuning outside the held-out spatial fold.
    with h5py.File(Path(args.baseline_loo_h5).expanduser(), "r") as h5:
        loo_dates_full = pd.DatetimeIndex(
            pd.to_datetime(decode_text(h5["date"][:]), errors="raise")
        )
        loo_ids = [x.strip() for x in decode_text(h5["station_id"][:])]
        if loo_ids != station_ids:
            raise ValueError("Baseline LOO station order differs.")
        mask = (loo_dates_full >= EXPECTED_START) & (loo_dates_full <= EXPECTED_END)
        loo_index = np.where(mask)[0]
        if not loo_dates_full[loo_index].equals(dates):
            raise ValueError("Baseline LOO dates do not align.")
        loo_baseline = np.asarray(h5["predicted_mm"][loo_index, :], dtype=np.float32)

    with h5py.File(Path(args.two_stage_loo_h5).expanduser(), "r") as h5:
        two_dates = pd.DatetimeIndex(
            pd.to_datetime(decode_text(h5["date"][:]), errors="raise")
        )
        two_ids = [x.strip() for x in decode_text(h5["station_id"][:])]
        if two_ids != station_ids or not two_dates.equals(dates):
            raise ValueError("Two-stage LOO axes do not align with 1990-2019.")
        loo_probability = np.asarray(h5["wet_probability"][:], dtype=np.float32)
        loo_qm_vr = np.asarray(
            h5["predicted_two_stage_qm_vr"][:], dtype=np.float32
        )

    with h5py.File(Path(args.two_stage_cache).expanduser(), "r") as h5:
        cache_dates = pd.DatetimeIndex(
            pd.to_datetime(decode_text(h5["date"][:]), errors="raise")
        )
        cache_ids = [x.strip() for x in decode_text(h5["station_id"][:])]
        if cache_ids != station_ids or not cache_dates.equals(dates):
            raise ValueError("Two-stage cache axes do not align.")
        wet_frequency = np.asarray(h5["wet_frequency"][:], dtype=np.float32)
        station_quantiles = np.asarray(
            h5["station_quantiles_mm"][:], dtype=np.float32
        )
        normal_score = np.asarray(h5["normal_score"][:], dtype=np.float32)
        quantile_grid = np.asarray(h5["quantile_grid"][:], dtype=np.float64)

    return (
        dates,
        station_ids,
        observed,
        metadata,
        loo_baseline,
        loo_probability,
        loo_qm_vr,
        wet_frequency,
        station_quantiles,
        normal_score,
        quantile_grid,
    )


def project_and_assign_blocks(
    metadata: pd.DataFrame,
    block_size_km: float,
    n_folds: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, dict[str, Any]]:
    lon = metadata["longitude_current"].to_numpy(dtype=np.float64)
    lat = metadata["latitude_current"].to_numpy(dtype=np.float64)
    lon0 = float(np.median(lon))
    lat0 = float(np.median(lat))
    local_crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat0:.8f} +lon_0={lon0:.8f} "
        "+datum=WGS84 +units=m +no_defs"
    )
    transformer = Transformer.from_crs("EPSG:4326", local_crs, always_xy=True)
    x_m, y_m = transformer.transform(lon, lat)
    coordinates_km = np.column_stack([x_m, y_m]).astype(np.float64) / 1000.0

    x0 = math.floor(float(np.min(coordinates_km[:, 0])) / block_size_km) * block_size_km
    y0 = math.floor(float(np.min(coordinates_km[:, 1])) / block_size_km) * block_size_km
    block_x = np.floor((coordinates_km[:, 0] - x0) / block_size_km).astype(int)
    block_y = np.floor((coordinates_km[:, 1] - y0) / block_size_km).astype(int)
    block_id_text = np.array(
        [f"B{bx:03d}_{by:03d}" for bx, by in zip(block_x, block_y)],
        dtype=object,
    )
    # Deterministic checkerboard colouring; adjacent blocks receive different folds.
    fold = np.mod(block_x + 2 * block_y, n_folds).astype(np.int16)

    assignment = metadata.copy()
    assignment["projected_x_km"] = coordinates_km[:, 0]
    assignment["projected_y_km"] = coordinates_km[:, 1]
    assignment["spatial_block_x"] = block_x
    assignment["spatial_block_y"] = block_y
    assignment["spatial_block_id"] = block_id_text
    assignment["spatial_fold"] = fold

    fold_counts = assignment.groupby("spatial_fold").size().to_dict()
    block_counts = assignment.groupby("spatial_block_id").size()
    details = {
        "block_size_km": block_size_km,
        "n_folds": n_folds,
        "projection_proj4": local_crs.to_proj4(),
        "projection_centre_lon": lon0,
        "projection_centre_lat": lat0,
        "n_unique_blocks": int(block_counts.size),
        "fold_station_counts": {str(k): int(v) for k, v in fold_counts.items()},
        "minimum_stations_per_block": int(block_counts.min()),
        "median_stations_per_block": float(block_counts.median()),
        "maximum_stations_per_block": int(block_counts.max()),
    }
    return coordinates_km, block_id_text, fold, assignment, details


def build_candidate_table(
    coordinates_km: np.ndarray,
    candidate_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(coordinates_km)
    k = min(n, candidate_count + 1)
    tree = cKDTree(coordinates_km)
    distances, indices = tree.query(coordinates_km, k=k, workers=-1)
    if k == 1:
        distances = distances[:, None]
        indices = indices[:, None]
    out_idx = np.full((n, candidate_count), -1, dtype=np.int32)
    out_dist = np.full((n, candidate_count), np.inf, dtype=np.float32)
    for i in range(n):
        keep = indices[i] != i
        idx = np.asarray(indices[i][keep], dtype=np.int64)
        dist = np.asarray(distances[i][keep], dtype=np.float64)
        order = np.argsort(dist)
        idx = idx[order][:candidate_count]
        dist = dist[order][:candidate_count]
        out_idx[i, : len(idx)] = idx.astype(np.int32)
        out_dist[i, : len(dist)] = dist.astype(np.float32)
    return out_idx, out_dist


def prepare_workspace(
    output_dir: Path,
    dates: pd.DatetimeIndex,
    station_ids: list[str],
    observed: np.ndarray,
    coordinates_km: np.ndarray,
    fold: np.ndarray,
    elevation_m: np.ndarray,
    wet_frequency: np.ndarray,
    station_quantiles: np.ndarray,
    normal_score: np.ndarray,
    quantile_grid: np.ndarray,
    candidate_idx: np.ndarray,
    candidate_dist: np.ndarray,
    restart: bool,
) -> Path:
    workspace = output_dir / "workspace"
    if restart and workspace.exists():
        import shutil
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True, exist_ok=True)

    arrays = {
        "observed.npy": observed,
        "coordinates_km.npy": coordinates_km,
        "fold.npy": fold,
        "elevation_m.npy": elevation_m,
        "wet_frequency.npy": wet_frequency,
        "station_quantiles.npy": station_quantiles,
        "normal_score.npy": normal_score,
        "quantile_grid.npy": quantile_grid,
        "candidate_idx.npy": candidate_idx,
        "candidate_dist.npy": candidate_dist,
        "month.npy": dates.month.to_numpy(dtype=np.int8),
    }
    for filename, array in arrays.items():
        path = workspace / filename
        if not path.exists():
            np.save(path, array)

    (workspace / "station_ids.json").write_text(
        json.dumps(station_ids, ensure_ascii=False), encoding="utf-8"
    )
    np.save(workspace / "dates.npy", dates.to_numpy(dtype="datetime64[ns]"))
    return workspace


def initialise_output_h5(
    path: Path,
    dates: pd.DatetimeIndex,
    station_ids: list[str],
    fold: np.ndarray,
    restart: bool,
) -> None:
    if restart and path.exists():
        path.unlink()
    if path.exists():
        with h5py.File(path, "r") as h5:
            required = {
                "date",
                "station_id",
                "spatial_fold",
                "baseline_block_cv_mm",
                "wet_probability_block_cv",
                "qm_vr_block_cv_mm",
                "hybrid_block_cv_mm",
                "completed_raw_station",
                "completed_hybrid_fold_block_month",
            }
            missing = required - set(h5.keys())
            if missing:
                raise RuntimeError(
                    f"Existing checkpoint is incompatible; missing {sorted(missing)}. "
                    "Use --restart."
                )
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.attrs["period_start"] = EXPECTED_START
        h5.attrs["period_end"] = EXPECTED_END
        h5.attrs["description"] = (
            "Strict spatial block CV predictions for baseline and locked hybrid."
        )
        h5.create_dataset("date", data=encode_text(dates.strftime("%Y-%m-%d")))
        h5.create_dataset("station_id", data=encode_text(station_ids))
        h5.create_dataset("spatial_fold", data=fold.astype(np.int16))
        float_kwargs = dict(
            shape=(len(dates), len(station_ids)),
            dtype="f4",
            chunks=(min(512, len(dates)), 1),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            fillvalue=np.nan,
        )
        h5.create_dataset("baseline_block_cv_mm", **float_kwargs)
        h5.create_dataset("wet_probability_block_cv", **float_kwargs)
        h5.create_dataset("qm_vr_block_cv_mm", **float_kwargs)
        h5.create_dataset("hybrid_block_cv_mm", **float_kwargs)
        h5.create_dataset("predicted_wet_block_cv", shape=(len(dates), len(station_ids)), dtype="u1",
                          chunks=(min(512, len(dates)), 1), compression="gzip", compression_opts=4, fillvalue=255)
        h5.create_dataset(
            "nearest_training_distance_km",
            data=np.full(len(station_ids), np.nan, dtype=np.float32),
        )
        h5.create_dataset(
            "training_candidate_count",
            data=np.zeros(len(station_ids), dtype=np.int32),
        )
        h5.create_dataset(
            "completed_raw_station",
            data=np.zeros(len(station_ids), dtype=np.uint8),
        )
        h5.create_dataset(
            "completed_hybrid_fold_block_month",
            data=np.zeros((int(np.max(fold)) + 1, len(TEMPORAL_BLOCKS), 12), dtype=np.uint8),
        )


def worker_init(
    workspace: str,
    baseline_script: str,
    two_stage_script: str,
    config_json: str,
) -> None:
    ws = Path(workspace)
    _W["obs"] = np.load(ws / "observed.npy", mmap_mode="r")
    _W["coords"] = np.load(ws / "coordinates_km.npy", mmap_mode="r")
    _W["fold"] = np.load(ws / "fold.npy", mmap_mode="r")
    _W["elev"] = np.load(ws / "elevation_m.npy", mmap_mode="r")
    _W["wet_frequency"] = np.load(ws / "wet_frequency.npy", mmap_mode="r")
    _W["station_quantiles"] = np.load(ws / "station_quantiles.npy", mmap_mode="r")
    _W["normal_score"] = np.load(ws / "normal_score.npy", mmap_mode="r")
    _W["quantile_grid"] = np.load(ws / "quantile_grid.npy", mmap_mode="r")
    _W["candidate_idx"] = np.load(ws / "candidate_idx.npy", mmap_mode="r")
    _W["candidate_dist"] = np.load(ws / "candidate_dist.npy", mmap_mode="r")
    _W["month"] = np.load(ws / "month.npy", mmap_mode="r")
    _W["base"] = dynamic_import(Path(baseline_script), "spatial_cv_base_worker")
    _W["two"] = dynamic_import(Path(two_stage_script), "spatial_cv_two_worker")
    _W["cfg"] = json.loads(config_json)


def fit_target_monthly_variograms(
    target_idx: int,
    variogram_idx: np.ndarray,
) -> dict[int, list[dict[str, float]]]:
    obs = _W["obs"]
    coords = _W["coords"]
    months = _W["month"]
    base = _W["base"]
    cfg = _W["cfg"]

    if len(variogram_idx) < 4:
        return {m: [] for m in range(1, 13)}

    neighbour_coords = np.asarray(coords[variogram_idx], dtype=np.float64)
    distance_matrix = cdist(neighbour_coords, neighbour_coords)
    ii, jj = np.triu_indices(len(variogram_idx), k=1)
    pair_distances = distance_matrix[ii, jj]

    result: dict[int, list[dict[str, float]]] = {}
    for month in range(1, 13):
        day_mask = months == month
        x = np.asarray(obs[day_mask][:, variogram_idx], dtype=np.float64)
        empirical = base.empirical_variogram_from_month(
            x=x,
            pair_distances_km=pair_distances,
            pair_i=ii,
            pair_j=jj,
            minimum_pair_days=int(cfg["minimum_pair_days"]),
            n_bins=int(cfg["variogram_bins"]),
            max_distance_km=float(cfg["maximum_variogram_distance_km"]),
        )
        models: list[dict[str, float]] = []
        if empirical is not None:
            lags, semivars, weights = empirical
            for model in ("spherical", "exponential", "gaussian"):
                fitted = base.fit_one_variogram_model(
                    lags, semivars, weights, model
                )
                if fitted is not None:
                    models.append(fitted)
        result[month] = models
    return result


def estimate_target_climatology(
    target: int,
    climatology_idx: np.ndarray,
    climatology_dist: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate target monthly wet frequency and wet-day quantile curves.

    The target spatial fold is excluded at every fallback level. The fallback
    hierarchy is:
      1. elevation-aware local interpolation from admissible neighbours;
      2. distance-weighted local mean;
      3. median climatology across all stations outside the target fold;
      4. pooled wet-day distribution outside the target fold;
      5. conservative wet-threshold fallback.

    This prevents dry-season failure when too few nearby stations have enough
    wet samples to define all empirical quantiles.
    """
    two = _W["two"]
    obs = _W["obs"]
    month_array = _W["month"]
    folds = np.asarray(_W["fold"], dtype=np.int16)
    wet_frequency = _W["wet_frequency"]
    station_quantiles = _W["station_quantiles"]
    quantile_grid = _W["quantile_grid"]
    elevations = _W["elev"]
    cfg = _W["cfg"]

    wet_threshold = float(cfg["wet_threshold_mm"])
    target_fold = int(folds[target])
    fold_training_idx = np.where(folds != target_fold)[0].astype(np.int64)
    if fold_training_idx.size == 0:
        raise RuntimeError(f"No fold-excluded climatology stations for target={target}.")

    def column_median(matrix: np.ndarray) -> np.ndarray:
        matrix = np.asarray(matrix, dtype=np.float64)
        result = np.full(matrix.shape[1], np.nan, dtype=np.float64)
        for column in range(matrix.shape[1]):
            values = matrix[:, column]
            values = values[np.isfinite(values)]
            if values.size:
                result[column] = float(np.median(values))
        return result

    target_frequency = np.full(12, np.nan, dtype=np.float64)
    target_quantiles = np.full((12, len(quantile_grid)), np.nan, dtype=np.float64)

    local_weights = 1.0 / np.power(
        climatology_dist + float(cfg["distance_offset_km"]),
        float(cfg["distance_power"]),
    )

    for month_index in range(12):
        frequency = np.asarray(wet_frequency[month_index], dtype=np.float64)
        transformed = np.full_like(frequency, np.nan)
        valid = np.isfinite(frequency)
        clipped = np.clip(frequency[valid], 0.001, 0.999)
        transformed[valid] = np.log(clipped / (1.0 - clipped))

        estimate = two.weighted_local_prediction(
            transformed_values=transformed,
            neighbour_indices=climatology_idx,
            neighbour_distances_km=climatology_dist,
            elevations_m=elevations,
            target_elevation_m=float(elevations[target]),
            distance_power=float(cfg["distance_power"]),
            distance_offset_km=float(cfg["distance_offset_km"]),
        )
        if not np.isfinite(estimate):
            estimate = two.weighted_mean(
                transformed[climatology_idx], local_weights
            )
        if not np.isfinite(estimate):
            fold_values = transformed[fold_training_idx]
            fold_values = fold_values[np.isfinite(fold_values)]
            if fold_values.size:
                estimate = float(np.median(fold_values))

        if np.isfinite(estimate):
            target_frequency[month_index] = np.clip(
                1.0 / (1.0 + np.exp(-estimate)), 0.001, 0.95
            )
        else:
            # A conservative non-zero frequency is required by the occurrence
            # model, even in extremely dry summer months.
            target_frequency[month_index] = 0.001

        for q_index in range(len(quantile_grid)):
            q_values = np.asarray(
                station_quantiles[month_index, :, q_index], dtype=np.float64
            )
            transformed_q = np.where(
                np.isfinite(q_values),
                np.log1p(np.maximum(q_values, 0.0)),
                np.nan,
            )
            estimate_q = two.weighted_local_prediction(
                transformed_values=transformed_q,
                neighbour_indices=climatology_idx,
                neighbour_distances_km=climatology_dist,
                elevations_m=elevations,
                target_elevation_m=float(elevations[target]),
                distance_power=float(cfg["distance_power"]),
                distance_offset_km=float(cfg["distance_offset_km"]),
            )
            if not np.isfinite(estimate_q):
                estimate_q = two.weighted_mean(
                    transformed_q[climatology_idx], local_weights
                )
            if np.isfinite(estimate_q):
                target_quantiles[month_index, q_index] = max(
                    wet_threshold,
                    float(np.expm1(estimate_q)),
                )

        curve = target_quantiles[month_index]

        # Local median fallback from admissible climatology neighbours.
        missing = ~np.isfinite(curve)
        if np.any(missing):
            local_curves = np.asarray(
                station_quantiles[month_index, climatology_idx, :],
                dtype=np.float64,
            )
            local_fallback = column_median(local_curves)
            usable = missing & np.isfinite(local_fallback)
            curve[usable] = local_fallback[usable]

        # Broad fallback using every station outside the held-out spatial fold.
        missing = ~np.isfinite(curve)
        if np.any(missing):
            fold_curves = np.asarray(
                station_quantiles[month_index, fold_training_idx, :],
                dtype=np.float64,
            )
            fold_fallback = column_median(fold_curves)
            usable = missing & np.isfinite(fold_fallback)
            curve[usable] = fold_fallback[usable]

        # Last data-based fallback: pooled positive observations from all
        # stations outside the target fold for the same calendar month.
        missing = ~np.isfinite(curve)
        if np.any(missing):
            month_rows = np.where(month_array == month_index + 1)[0]
            pooled = np.asarray(
                obs[np.ix_(month_rows, fold_training_idx)],
                dtype=np.float32,
            )
            pooled_wet = pooled[
                np.isfinite(pooled) & (pooled >= wet_threshold)
            ].astype(np.float64, copy=False)
            if pooled_wet.size:
                pooled_curve = np.quantile(
                    pooled_wet,
                    quantile_grid,
                    method="linear",
                )
                usable = missing & np.isfinite(pooled_curve)
                curve[usable] = pooled_curve[usable]

        # Fill any isolated gaps by interpolation across the quantile axis.
        finite = np.isfinite(curve)
        if np.sum(finite) >= 2 and not np.all(finite):
            curve[~finite] = np.interp(
                quantile_grid[~finite],
                quantile_grid[finite],
                curve[finite],
            )
        elif np.sum(finite) == 1:
            curve[:] = float(curve[finite][0])
        elif np.sum(finite) == 0:
            curve[:] = wet_threshold

        curve[:] = np.maximum.accumulate(
            np.maximum(curve, wet_threshold)
        )

        if not np.all(np.isfinite(curve)):
            raise RuntimeError(
                f"Target climatology remained invalid for station={target}, "
                f"month={month_index + 1} after strict fold-excluded fallbacks."
            )

    return target_frequency, target_quantiles


def process_target_station(target: int):
    try:
        obs = _W["obs"]
        coords = _W["coords"]
        fold = _W["fold"]
        candidate_idx_all = np.asarray(_W["candidate_idx"][target], dtype=np.int64)
        candidate_dist_all = np.asarray(_W["candidate_dist"][target], dtype=np.float64)
        months = _W["month"]
        normal_score = _W["normal_score"]
        wet_frequency = _W["wet_frequency"]
        quantile_grid = _W["quantile_grid"]
        base = _W["base"]
        two = _W["two"]
        cfg = _W["cfg"]

        target_fold = int(fold[target])
        allowed = (
            (candidate_idx_all >= 0)
            & np.isfinite(candidate_dist_all)
            & (fold[candidate_idx_all] != target_fold)
            & (candidate_dist_all >= float(cfg["exclusion_buffer_km"]))
        )
        candidate_idx = candidate_idx_all[allowed]
        candidate_dist = candidate_dist_all[allowed]
        if candidate_idx.size == 0:
            raise RuntimeError("No training candidates after spatial exclusion.")

        nearest_training_distance = float(candidate_dist[0])
        training_candidate_count = int(candidate_idx.size)

        variogram_mask = (
            candidate_dist <= float(cfg["maximum_variogram_distance_km"])
        )
        variogram_idx = candidate_idx[variogram_mask][
            : int(cfg["variogram_neighbours"])
        ]
        fitted_by_month = fit_target_monthly_variograms(target, variogram_idx)

        target_obs = np.asarray(obs[:, target], dtype=np.float64)
        evaluation_rows = np.where(np.isfinite(target_obs))[0]
        baseline_prediction = np.full(obs.shape[0], np.nan, dtype=np.float32)

        interpolation_mask = (
            candidate_dist <= float(cfg["maximum_interpolation_distance_km"])
        )
        interpolation_idx = candidate_idx[interpolation_mask]
        interpolation_dist = candidate_dist[interpolation_mask]

        for day_idx in evaluation_rows:
            values_all = np.asarray(
                obs[day_idx, interpolation_idx], dtype=np.float64
            )
            valid = np.isfinite(values_all) & (values_all >= 0.0)
            slots = np.where(valid)[0][
                : int(cfg["interpolation_neighbours"])
            ]
            if slots.size == 0:
                continue
            selected_idx = interpolation_idx[slots]
            values = values_all[slots]
            distances = interpolation_dist[slots]

            if (
                slots.size == int(cfg["interpolation_neighbours"])
                and np.all(values <= float(cfg["zero_tolerance_mm"]))
            ):
                baseline_prediction[day_idx] = 0.0
                continue
            if slots.size < int(cfg["minimum_interpolation_neighbours"]):
                continue

            nn_dist = cdist(
                np.asarray(coords[selected_idx], dtype=np.float64),
                np.asarray(coords[selected_idx], dtype=np.float64),
            )
            estimate = None
            for fit in fitted_by_month.get(int(months[day_idx]), []):
                estimate = base.ordinary_kriging(
                    values=values,
                    neighbour_distance_matrix_km=nn_dist,
                    target_distances_km=distances,
                    fit=fit,
                    maximum_daily_mm=float(cfg["maximum_daily_mm"]),
                )
                if estimate is not None:
                    break
            if estimate is None:
                estimate = base.idw(
                    values, distances, float(cfg["idw_power"])
                )
            if (
                np.isfinite(estimate)
                and 0.0 <= estimate <= float(cfg["maximum_daily_mm"])
            ):
                baseline_prediction[day_idx] = np.float32(estimate)

        climatology_mask = candidate_dist <= float(cfg["climatology_radius_km"])
        climatology_idx = candidate_idx[climatology_mask][
            : int(cfg["climatology_neighbours"])
        ]
        climatology_dist = candidate_dist[climatology_mask][
            : int(cfg["climatology_neighbours"])
        ]
        if climatology_idx.size < 8:
            climatology_idx = candidate_idx[
                : int(cfg["climatology_neighbours"])
            ]
            climatology_dist = candidate_dist[
                : int(cfg["climatology_neighbours"])
            ]
        target_frequency, target_quantiles = estimate_target_climatology(
            target, climatology_idx, climatology_dist
        )

        probability_full = np.full(obs.shape[0], np.nan, dtype=np.float32)
        qm_vr_full = np.full(obs.shape[0], np.nan, dtype=np.float32)
        wet_full = np.full(obs.shape[0], 255, dtype=np.uint8)

        primary_radius = two.PRIMARY_RADIUS_KM_BY_MONTH
        fallback_radius = two.FALLBACK_RADIUS_KM_BY_MONTH

        for month in range(1, 13):
            rows = evaluation_rows[months[evaluation_rows] == month]
            if rows.size == 0:
                continue

            occ_primary = candidate_dist <= float(primary_radius[month])
            occ_idx = candidate_idx[occ_primary][
                : int(cfg["occurrence_neighbours"])
            ]
            occ_dist = candidate_dist[occ_primary][
                : int(cfg["occurrence_neighbours"])
            ]
            if occ_idx.size < int(cfg["minimum_occurrence_neighbours"]):
                occ_fallback = candidate_dist <= float(fallback_radius[month])
                occ_idx = candidate_idx[occ_fallback][
                    : int(cfg["occurrence_neighbours"])
                ]
                occ_dist = candidate_dist[occ_fallback][
                    : int(cfg["occurrence_neighbours"])
                ]
            if occ_idx.size == 0:
                continue

            occ_values = np.asarray(
                obs[np.ix_(rows, occ_idx)], dtype=np.float64
            )
            occ_climatology = np.asarray(
                wet_frequency[month - 1, occ_idx], dtype=np.float64
            )
            occ_weights = 1.0 / np.power(
                occ_dist + float(cfg["distance_offset_km"]),
                float(cfg["distance_power"]),
            )
            anomaly, _, any_wet = two.weighted_row_anomaly(
                neighbour_values=occ_values,
                neighbour_climatology=occ_climatology,
                weights=occ_weights,
                wet_threshold_mm=float(cfg["wet_threshold_mm"]),
            )
            target_freq = float(target_frequency[month - 1])
            probability = np.clip(target_freq + anomaly, 0.0, 1.0)
            raw_predicted_wet, _ = two.frequency_matched_wet_selection(
                probability=probability,
                support=any_wet,
                target_frequency=target_freq,
            )

            intensity_primary = candidate_dist <= float(primary_radius[month])
            intensity_idx = candidate_idx[intensity_primary][
                : int(cfg["intensity_candidates"])
            ]
            intensity_dist = candidate_dist[intensity_primary][
                : int(cfg["intensity_candidates"])
            ]
            if intensity_idx.size < int(cfg["minimum_intensity_wet_neighbours"]):
                intensity_fallback = candidate_dist <= float(
                    fallback_radius[month]
                )
                intensity_idx = candidate_idx[intensity_fallback][
                    : int(cfg["intensity_candidates"])
                ]
                intensity_dist = candidate_dist[intensity_fallback][
                    : int(cfg["intensity_candidates"])
                ]

            if intensity_idx.size:
                scores = np.asarray(
                    normal_score[np.ix_(rows, intensity_idx)],
                    dtype=np.float64,
                )
                _, z_vr, intensity_count = (
                    two.daily_normal_score_interpolation(
                        score_matrix=scores,
                        distances_km=intensity_dist,
                        maximum_wet_neighbours=int(
                            cfg["intensity_wet_neighbours"]
                        ),
                        distance_power=float(cfg["distance_power"]),
                        distance_offset_km=float(cfg["distance_offset_km"]),
                        variance_restoration_strength=float(
                            cfg["variance_restoration_strength"]
                        ),
                        variance_restoration_cap=float(
                            cfg["variance_restoration_cap"]
                        ),
                    )
                )
            else:
                z_vr = np.full(rows.size, np.nan)
                intensity_count = np.zeros(rows.size, dtype=np.uint8)

            curve = target_quantiles[month - 1]
            intensity_vr = two.inverse_target_quantile(
                z=z_vr,
                target_curve_mm=curve,
                wet_threshold_mm=float(cfg["wet_threshold_mm"]),
            )
            fallback_value = float(
                np.interp(
                    float(cfg["fallback_intensity_quantile"]),
                    quantile_grid,
                    curve,
                )
            )
            no_intensity = intensity_count < int(
                cfg["minimum_intensity_wet_neighbours"]
            )
            intensity_vr[no_intensity] = fallback_value
            raw_qm_vr = np.where(raw_predicted_wet, intensity_vr, 0.0)

            probability_full[rows] = probability.astype(np.float32)
            qm_vr_full[rows] = raw_qm_vr.astype(np.float32)
            wet_full[rows] = np.where(np.isfinite(probability), np.asarray(raw_predicted_wet, dtype=np.uint8), 255)

        return {
            "target": target,
            "baseline": baseline_prediction,
            "probability": probability_full,
            "qm_vr": qm_vr_full,
            "predicted_wet": wet_full,
            "nearest_training_distance_km": nearest_training_distance,
            "training_candidate_count": training_candidate_count,
            "error": None,
        }
    except Exception as exc:
        return {
            "target": target,
            "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
        }


def run_raw_block_predictions(
    output_h5: Path,
    workspace: Path,
    args: argparse.Namespace,
) -> None:
    config = {
        "exclusion_buffer_km": args.exclusion_buffer_km,
        "variogram_neighbours": args.variogram_neighbours,
        "interpolation_neighbours": args.interpolation_neighbours,
        "minimum_interpolation_neighbours": args.minimum_interpolation_neighbours,
        "minimum_pair_days": args.minimum_pair_days,
        "variogram_bins": args.variogram_bins,
        "maximum_variogram_distance_km": args.maximum_variogram_distance_km,
        "maximum_interpolation_distance_km": args.maximum_interpolation_distance_km,
        "maximum_daily_mm": args.maximum_daily_mm,
        "zero_tolerance_mm": args.zero_tolerance_mm,
        "idw_power": args.idw_power,
        "wet_threshold_mm": args.wet_threshold_mm,
        "distance_power": args.distance_power,
        "distance_offset_km": args.distance_offset_km,
        "climatology_neighbours": args.climatology_neighbours,
        "climatology_radius_km": args.climatology_radius_km,
        "occurrence_neighbours": args.occurrence_neighbours,
        "minimum_occurrence_neighbours": args.minimum_occurrence_neighbours,
        "intensity_candidates": args.intensity_candidates,
        "intensity_wet_neighbours": args.intensity_wet_neighbours,
        "minimum_intensity_wet_neighbours": args.minimum_intensity_wet_neighbours,
        "variance_restoration_strength": args.variance_restoration_strength,
        "variance_restoration_cap": args.variance_restoration_cap,
        "fallback_intensity_quantile": args.fallback_intensity_quantile,
    }

    with h5py.File(output_h5, "r") as h5:
        completed = np.asarray(h5["completed_raw_station"][:], dtype=np.uint8)
    targets = np.where(completed == 0)[0]
    print(
        f"Raw block-CV checkpoint: {int(np.sum(completed)):,} completed, "
        f"{len(targets):,} remaining."
    )
    if len(targets) == 0:
        return

    with ProcessPoolExecutor(
        max_workers=max(1, args.cores),
        initializer=worker_init,
        initargs=(
            str(workspace),
            str(Path(args.baseline_script).expanduser().resolve()),
            str(Path(args.two_stage_script).expanduser().resolve()),
            json.dumps(config),
        ),
    ) as executor:
        futures = {
            executor.submit(process_target_station, int(target)): int(target)
            for target in targets
        }
        completed_now = 0
        failed_targets: list[int] = []
        error_path = output_h5.parent / "spatial_block_cv_errors.log"
        for future in as_completed(futures):
            result = future.result()
            target = int(result["target"])
            if result.get("error"):
                with error_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        f"\n{'=' * 80}\nstation_index={target}\n"
                        f"{result['error']}\n"
                    )
                failed_targets.append(target)
                print(
                    f"  WARNING: station {target} failed; remaining stations continue. "
                    f"See {error_path}"
                )
                continue

            with h5py.File(output_h5, "r+") as h5:
                h5["baseline_block_cv_mm"][:, target] = result["baseline"]
                h5["wet_probability_block_cv"][:, target] = result["probability"]
                h5["qm_vr_block_cv_mm"][:, target] = result["qm_vr"]
                h5["predicted_wet_block_cv"][:, target] = result["predicted_wet"]
                h5["nearest_training_distance_km"][target] = result[
                    "nearest_training_distance_km"
                ]
                h5["training_candidate_count"][target] = result[
                    "training_candidate_count"
                ]
                h5["completed_raw_station"][target] = 1
                h5.flush()

            completed_now += 1
            if (
                completed_now % args.progress_every == 0
                or completed_now == len(targets)
            ):
                with h5py.File(output_h5, "r") as h5:
                    total = int(np.sum(h5["completed_raw_station"][:]))
                print(
                    f"  raw spatial block predictions: "
                    f"{total:,}/{EXPECTED_STATIONS:,} stations"
                )

        if failed_targets:
            failed_path = output_h5.parent / "spatial_block_cv_failed_stations.csv"
            pd.DataFrame({"station_index": sorted(failed_targets)}).to_csv(
                failed_path, index=False
            )
            raise RuntimeError(
                f"{len(failed_targets)} station(s) failed after all other stations "
                f"were processed. See {failed_path} and {error_path}. "
                "Re-run without --restart after correcting the logged cause."
            )


def temporal_labels(dates: pd.DatetimeIndex) -> np.ndarray:
    labels = np.full(len(dates), -1, dtype=np.int16)
    years = dates.year.to_numpy()
    for block_id, (start, end) in enumerate(TEMPORAL_BLOCKS):
        labels[(years >= start) & (years <= end)] = block_id
    if np.any(labels < 0):
        raise ValueError("Some dates are outside temporal blocks.")
    return labels


def run_nested_hybrid(
    output_h5: Path,
    observed: np.ndarray,
    fold: np.ndarray,
    loo_baseline: np.ndarray,
    loo_probability: np.ndarray,
    loo_qm_vr: np.ndarray,
    dates: pd.DatetimeIndex,
    hybrid_module,
    args: argparse.Namespace,
) -> pd.DataFrame:
    temporal = temporal_labels(dates)
    month_array = dates.month.to_numpy(dtype=np.int8)
    parameter_rows: list[dict[str, Any]] = []

    with h5py.File(output_h5, "r+") as h5:
        completed = np.asarray(
            h5["completed_hybrid_fold_block_month"][:], dtype=np.uint8
        )
        raw_baseline = h5["baseline_block_cv_mm"]
        raw_probability = h5["wet_probability_block_cv"]
        raw_qm_vr = h5["qm_vr_block_cv_mm"]
        hybrid_output = h5["hybrid_block_cv_mm"]

        for spatial_fold in range(args.spatial_folds):
            target_stations = np.where(fold == spatial_fold)[0]
            training_stations = np.where(fold != spatial_fold)[0]
            if target_stations.size == 0 or training_stations.size == 0:
                continue

            for temporal_block, (start_year, end_year) in enumerate(TEMPORAL_BLOCKS):
                for month in range(1, 13):
                    if completed[spatial_fold, temporal_block, month - 1] == 1:
                        continue

                    train_rows = (
                        (temporal != temporal_block)
                        & (month_array == month)
                    )
                    test_rows = (
                        (temporal == temporal_block)
                        & (month_array == month)
                    )

                    train_obs = observed[np.ix_(train_rows, training_stations)]
                    train_prob = loo_probability[
                        np.ix_(train_rows, training_stations)
                    ]
                    train_event = train_obs >= args.wet_threshold_mm

                    occurrence = hybrid_module.occurrence_threshold_from_training(
                        probability=train_prob,
                        observed_event=train_event,
                        bins=args.occurrence_bins,
                        minimum_pod=args.minimum_occurrence_pod,
                        minimum_frequency_bias=args.minimum_frequency_bias,
                        maximum_frequency_bias=args.maximum_frequency_bias,
                    )
                    threshold = float(occurrence["threshold"])
                    train_predicted_wet = np.isfinite(train_prob) & (
                        train_prob >= threshold
                    )

                    intensity = hybrid_module.tune_intensity_parameters(
                        observed=train_obs,
                        baseline=loo_baseline[
                            np.ix_(train_rows, training_stations)
                        ],
                        variance_restored=loo_qm_vr[
                            np.ix_(train_rows, training_stations)
                        ],
                        predicted_wet=train_predicted_wet,
                        wet_threshold_mm=args.wet_threshold_mm,
                        minimum_hits=args.minimum_intensity_hits,
                        tail_start_quantile=args.tail_start_quantile,
                        tail_full_quantile=args.tail_full_quantile,
                    )

                    test_index = np.where(test_rows)[0]
                    # h5py supports one fancy-indexed axis at a time. Read the
                    # selected rows first, then select target stations in NumPy.
                    baseline_test = np.asarray(
                        raw_baseline[test_index, :], dtype=np.float32
                    )[:, target_stations]
                    probability_test = np.asarray(
                        raw_probability[test_index, :], dtype=np.float32
                    )[:, target_stations]
                    qm_vr_test = np.asarray(
                        raw_qm_vr[test_index, :], dtype=np.float32
                    )[:, target_stations]
                    prediction, _ = hybrid_module.apply_hybrid_month(
                        probability=probability_test,
                        baseline=baseline_test,
                        variance_restored=qm_vr_test,
                        occurrence_threshold=threshold,
                        blend_weight=float(intensity["blend_weight"]),
                        tail_q_start_mm=float(intensity["tail_q_start_mm"]),
                        tail_q_full_mm=float(intensity["tail_q_full_mm"]),
                        tail_factor=float(intensity["tail_factor"]),
                        wet_threshold_mm=args.wet_threshold_mm,
                    )
                    # Write one target column at a time because h5py does not
                    # support two-axis fancy assignment.
                    for local_column, station_index in enumerate(target_stations):
                        hybrid_output[test_index, int(station_index)] = prediction[:, local_column]
                    completed[spatial_fold, temporal_block, month - 1] = 1
                    h5["completed_hybrid_fold_block_month"][
                        spatial_fold, temporal_block, month - 1
                    ] = 1
                    h5.flush()

                    parameter_rows.append(
                        {
                            "spatial_fold": spatial_fold,
                            "target_station_count": int(target_stations.size),
                            "training_station_count": int(training_stations.size),
                            "temporal_block": temporal_block,
                            "start_year": start_year,
                            "end_year": end_year,
                            "month": month,
                            "occurrence_threshold": threshold,
                            "occurrence_training_pod": occurrence["pod"],
                            "occurrence_training_far": occurrence["far"],
                            "occurrence_training_csi": occurrence["csi"],
                            "occurrence_training_frequency_bias": occurrence[
                                "frequency_bias"
                            ],
                            "occurrence_training_hss": occurrence["hss"],
                            **intensity,
                        }
                    )
                    print(
                        f"  hybrid fold={spatial_fold}, "
                        f"time={start_year}-{end_year}, month={month:02d}, "
                        f"threshold={threshold:.3f}, "
                        f"blend={float(intensity['blend_weight']):.2f}, "
                        f"tail={float(intensity['tail_factor']):.2f}"
                    )

    return pd.DataFrame(parameter_rows)


def continuous_metrics(
    observed: np.ndarray,
    predicted: np.ndarray,
    wet_threshold_mm: float,
    mode: str,
) -> dict[str, Any]:
    o = np.asarray(observed, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    valid = np.isfinite(o) & np.isfinite(p)
    if mode == "observed_wet_days_only":
        valid &= o >= wet_threshold_mm
    elif mode == "hits_only":
        valid &= (o >= wet_threshold_mm) & (p >= wet_threshold_mm)
    elif mode != "all_days":
        raise ValueError(mode)
    o = o[valid]
    p = p[valid]
    result = {
        "n": int(o.size),
        "cc": np.nan,
        "rmse_mm": np.nan,
        "mae_mm": np.nan,
        "bias_mm": np.nan,
        "alpha": np.nan,
        "beta_std": np.nan,
        "kge_sb": np.nan,
        "total_ratio": np.nan,
        "p95_ratio": np.nan,
        "p99_ratio": np.nan,
    }
    if o.size == 0:
        return result
    error = p - o
    result["rmse_mm"] = float(np.sqrt(np.mean(error ** 2)))
    result["mae_mm"] = float(np.mean(np.abs(error)))
    result["bias_mm"] = float(np.mean(error))
    result["total_ratio"] = safe_ratio(float(np.sum(p)), float(np.sum(o)))
    if o.size >= 2:
        result["p95_ratio"] = safe_ratio(
            float(np.quantile(p, 0.95)), float(np.quantile(o, 0.95))
        )
        result["p99_ratio"] = safe_ratio(
            float(np.quantile(p, 0.99)), float(np.quantile(o, 0.99))
        )
    if o.size >= 3:
        std_o = float(np.std(o, ddof=1))
        std_p = float(np.std(p, ddof=1))
        if std_o >= 0.1 and std_p > 1e-12:
            cc = float(np.corrcoef(o, p)[0, 1])
            if np.isfinite(cc):
                alpha = std_p / std_o
                beta = (float(np.mean(p)) - float(np.mean(o))) / std_o
                result["cc"] = cc
                result["alpha"] = alpha
                result["beta_std"] = beta
                result["kge_sb"] = 1.0 - math.sqrt(
                    (cc - 1.0) ** 2
                    + (alpha - 1.0) ** 2
                    + beta ** 2
                )
    return result


def categorical_metrics(
    observed: np.ndarray,
    predicted: np.ndarray,
    threshold_mm: float,
) -> dict[str, Any]:
    o = np.asarray(observed, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    valid = np.isfinite(o) & np.isfinite(p)
    o = o[valid]
    p = p[valid]
    oe = o >= threshold_mm
    pe = p >= threshold_mm
    hits = int(np.sum(oe & pe))
    misses = int(np.sum(oe & ~pe))
    false = int(np.sum(~oe & pe))
    correct = int(np.sum(~oe & ~pe))
    n = hits + misses + false + correct
    pod = safe_ratio(hits, hits + misses)
    far = safe_ratio(false, hits + false)
    csi = safe_ratio(hits, hits + misses + false)
    fbias = safe_ratio(hits + false, hits + misses)
    random_hits = (
        (hits + misses) * (hits + false) / n if n > 0 else np.nan
    )
    ets = safe_ratio(
        hits - random_hits, hits + misses + false - random_hits
    )
    hss = safe_ratio(
        2.0 * (hits * correct - misses * false),
        (hits + misses) * (misses + correct)
        + (hits + false) * (false + correct),
    )
    return {
        "n": n,
        "threshold_mm": threshold_mm,
        "observed_event_count": hits + misses,
        "predicted_event_count": hits + false,
        "hits": hits,
        "misses": misses,
        "false_alarms": false,
        "correct_negatives": correct,
        "pod": pod,
        "far": far,
        "csi": csi,
        "frequency_bias": fbias,
        "ets": ets,
        "hss": hss,
    }


def distance_class(values: np.ndarray) -> pd.Categorical:
    bins = [0, 75, 100, 150, 200, 300, np.inf]
    labels = ["50-75", "75-100", "100-150", "150-200", "200-300", ">300"]
    return pd.cut(values, bins=bins, labels=labels, right=False)


def evaluate(
    output_dir: Path,
    output_h5: Path,
    dates: pd.DatetimeIndex,
    station_ids: list[str],
    observed: np.ndarray,
    metadata: pd.DataFrame,
    assignment: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    with h5py.File(output_h5, "r") as h5:
        if not np.all(np.asarray(h5["completed_raw_station"][:]) == 1):
            raise RuntimeError("Raw spatial block predictions are incomplete.")
        if not np.all(
            np.asarray(h5["completed_hybrid_fold_block_month"][:]) == 1
        ):
            raise RuntimeError("Hybrid spatial block predictions are incomplete.")
        baseline = np.asarray(h5["baseline_block_cv_mm"][:], dtype=np.float32)
        hybrid = np.asarray(h5["hybrid_block_cv_mm"][:], dtype=np.float32)
        nearest_distance = np.asarray(
            h5["nearest_training_distance_km"][:], dtype=np.float32
        )
        candidate_count = np.asarray(
            h5["training_candidate_count"][:], dtype=np.int32
        )

    method_data = {
        "baseline_block_cv": baseline,
        "hybrid_block_cv": hybrid,
    }
    month_array = dates.month.to_numpy(dtype=np.int8)

    network_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    station_rows: list[dict[str, Any]] = []

    fold_values = assignment["spatial_fold"].to_numpy(dtype=int)

    for method, predicted in method_data.items():
        for season in SEASON_ORDER:
            date_mask = np.isin(month_array, SEASONS[season])
            o = observed[date_mask, :]
            p = predicted[date_mask, :]
            for mode in ["all_days", "observed_wet_days_only", "hits_only"]:
                network_rows.append(
                    {
                        "method": method,
                        "season": season,
                        "mode": mode,
                        **continuous_metrics(
                            o, p, args.wet_threshold_mm, mode
                        ),
                    }
                )
            for threshold in THRESHOLDS_MM:
                threshold_rows.append(
                    {
                        "method": method,
                        "season": season,
                        **categorical_metrics(o, p, threshold),
                    }
                )

            for spatial_fold in range(args.spatial_folds):
                stations = fold_values == spatial_fold
                for mode in ["all_days", "observed_wet_days_only", "hits_only"]:
                    fold_rows.append(
                        {
                            "method": method,
                            "season": season,
                            "mode": mode,
                            "spatial_fold": spatial_fold,
                            "station_count": int(np.sum(stations)),
                            **continuous_metrics(
                                o[:, stations],
                                p[:, stations],
                                args.wet_threshold_mm,
                                mode,
                            ),
                        }
                    )

            if not args.skip_station_metrics:
                for station_index, station_id in enumerate(station_ids):
                    for mode in [
                        "all_days",
                        "observed_wet_days_only",
                        "hits_only",
                    ]:
                        station_rows.append(
                            {
                                "station_id": station_id,
                                "method": method,
                                "season": season,
                                "mode": mode,
                                **continuous_metrics(
                                    o[:, station_index],
                                    p[:, station_index],
                                    args.wet_threshold_mm,
                                    mode,
                                ),
                            }
                        )

    network = pd.DataFrame(network_rows)
    thresholds = pd.DataFrame(threshold_rows)
    folds = pd.DataFrame(fold_rows)

    network.to_csv(
        output_dir / "spatial_block_cv_network_seasonal.csv", index=False
    )
    thresholds.to_csv(
        output_dir / "spatial_block_cv_threshold_metrics.csv", index=False
    )
    folds.to_csv(
        output_dir / "spatial_block_cv_fold_metrics.csv", index=False
    )

    station_diagnostics = assignment.copy()
    station_diagnostics["nearest_training_distance_km"] = nearest_distance
    station_diagnostics["training_candidate_count"] = candidate_count
    station_diagnostics["distance_class"] = distance_class(nearest_distance)
    station_diagnostics.to_csv(
        output_dir / "spatial_block_cv_station_design.csv", index=False
    )

    if station_rows:
        station_metrics = pd.DataFrame(station_rows)
        station_metrics = station_diagnostics.merge(
            station_metrics,
            on="station_id",
            how="right",
            validate="one_to_many",
        )
        station_metrics.to_csv(
            output_dir / "spatial_block_cv_station_season_metrics.csv",
            index=False,
        )

        distance_rows: list[dict[str, Any]] = []
        for (
            method,
            season,
            mode,
            dclass,
        ), group in station_metrics.groupby(
            ["method", "season", "mode", "distance_class"],
            observed=True,
        ):
            values = pd.to_numeric(group["kge_sb"], errors="coerce")
            finite = values[np.isfinite(values)]
            distance_rows.append(
                {
                    "method": method,
                    "season": season,
                    "mode": mode,
                    "distance_class": str(dclass),
                    "station_count": int(len(group)),
                    "valid_kge_count": int(len(finite)),
                    "median_kge": (
                        float(finite.median()) if len(finite) else np.nan
                    ),
                    "mean_kge": (
                        float(finite.mean()) if len(finite) else np.nan
                    ),
                    "median_rmse_mm": float(
                        pd.to_numeric(
                            group["rmse_mm"], errors="coerce"
                        ).median()
                    ),
                    "median_mae_mm": float(
                        pd.to_numeric(
                            group["mae_mm"], errors="coerce"
                        ).median()
                    ),
                }
            )
        pd.DataFrame(distance_rows).to_csv(
            output_dir / "spatial_block_cv_metrics_by_distance.csv",
            index=False,
        )

    summary_path = output_dir / "spatial_block_cv_summary.txt"
    lines = [
        "SPATIAL BLOCK CROSS-VALIDATION: 1990-2019",
        "=" * 104,
        f"Stations: {len(station_ids):,}",
        f"Days: {len(dates):,}",
        f"Block size: {args.block_size_km:g} km",
        f"Spatial folds: {args.spatial_folds}",
        f"Target-centred exclusion buffer: {args.exclusion_buffer_km:g} km",
        f"Median nearest training distance: {np.nanmedian(nearest_distance):.2f} km",
        "",
        "KEY NETWORK METRICS",
    ]
    for season in ["ALL", "JJA"]:
        lines.extend(["", season, "-" * 104])
        for mode in ["all_days", "observed_wet_days_only", "hits_only"]:
            lines.append(mode)
            subset = network[
                (network["season"] == season)
                & (network["mode"] == mode)
            ]
            for _, row in subset.iterrows():
                lines.append(
                    f"  {row['method']}: "
                    f"CC={row['cc']:.6f}, "
                    f"RMSE={row['rmse_mm']:.6f}, "
                    f"MAE={row['mae_mm']:.6f}, "
                    f"Bias={row['bias_mm']:.6f}, "
                    f"Alpha={row['alpha']:.6f}, "
                    f"KGE_SB={row['kge_sb']:.6f}, "
                    f"TotalRatio={row['total_ratio']:.6f}, "
                    f"P99Ratio={row['p99_ratio']:.6f}"
                )

    lines.extend(["", "OCCURRENCE AT 0.1 MM", "-" * 104])
    subset = thresholds[
        (thresholds["threshold_mm"] == 0.1)
        & thresholds["season"].isin(["ALL", "JJA"])
    ]
    for season in ["ALL", "JJA"]:
        lines.append(season)
        for _, row in subset[subset["season"] == season].iterrows():
            lines.append(
                f"  {row['method']}: "
                f"POD={row['pod']:.6f}, "
                f"FAR={row['far']:.6f}, "
                f"CSI={row['csi']:.6f}, "
                f"FrequencyBias={row['frequency_bias']:.6f}, "
                f"ETS={row['ets']:.6f}, "
                f"HSS={row['hss']:.6f}"
            )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Summary written: {summary_path}")


def write_configuration(
    output_dir: Path,
    args: argparse.Namespace,
    design_details: dict[str, Any],
) -> None:
    configuration = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    configuration["period_start"] = EXPECTED_START
    configuration["period_end"] = EXPECTED_END
    configuration["spatial_design"] = design_details
    configuration["temporal_blocks"] = TEMPORAL_BLOCKS
    (output_dir / "spatial_block_cv_configuration.json").write_text(
        json.dumps(configuration, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_h5 = output_dir / "spatial_block_cv_predictions.h5"

    print("=" * 92)
    print("STRICT SPATIAL BLOCK CV: BASELINE AND LOCKED HYBRID, 1990-2019")
    print("=" * 92)

    (
        dates,
        station_ids,
        observed,
        metadata,
        loo_baseline,
        loo_probability,
        loo_qm_vr,
        wet_frequency,
        station_quantiles,
        normal_score,
        quantile_grid,
    ) = read_core_inputs(args)

    (
        coordinates_km,
        block_id,
        fold,
        assignment,
        design_details,
    ) = project_and_assign_blocks(
        metadata,
        block_size_km=args.block_size_km,
        n_folds=args.spatial_folds,
    )

    print(f"Stations: {len(station_ids):,}")
    print(f"Days: {len(dates):,}")
    print(f"Unique spatial blocks: {design_details['n_unique_blocks']}")
    print(f"Fold station counts: {design_details['fold_station_counts']}")
    print(f"Exclusion buffer: {args.exclusion_buffer_km:g} km")

    assignment_path = output_dir / "spatial_block_assignment.csv"
    assignment.to_csv(assignment_path, index=False)
    write_configuration(output_dir, args, design_details)

    candidate_idx, candidate_dist = build_candidate_table(
        coordinates_km,
        candidate_count=args.candidate_neighbours,
    )

    workspace = prepare_workspace(
        output_dir=output_dir,
        dates=dates,
        station_ids=station_ids,
        observed=observed,
        coordinates_km=coordinates_km,
        fold=fold,
        elevation_m=metadata["_elevation_m"].to_numpy(dtype=np.float64),
        wet_frequency=wet_frequency,
        station_quantiles=station_quantiles,
        normal_score=normal_score,
        quantile_grid=quantile_grid,
        candidate_idx=candidate_idx,
        candidate_dist=candidate_dist,
        restart=args.restart,
    )

    initialise_output_h5(
        path=output_h5,
        dates=dates,
        station_ids=station_ids,
        fold=fold,
        restart=args.restart,
    )

    run_raw_block_predictions(
        output_h5=output_h5,
        workspace=workspace,
        args=args,
    )

    hybrid_module = dynamic_import(
        Path(args.hybrid_script).expanduser().resolve(),
        "spatial_cv_hybrid_main",
    )
    parameter_table = run_nested_hybrid(
        output_h5=output_h5,
        observed=observed,
        fold=fold,
        loo_baseline=loo_baseline,
        loo_probability=loo_probability,
        loo_qm_vr=loo_qm_vr,
        dates=dates,
        hybrid_module=hybrid_module,
        args=args,
    )
    if not parameter_table.empty:
        parameter_table.to_csv(
            output_dir / "spatial_block_cv_nested_parameters.csv",
            index=False,
        )

    evaluate(
        output_dir=output_dir,
        output_h5=output_h5,
        dates=dates,
        station_ids=station_ids,
        observed=observed,
        metadata=metadata,
        assignment=assignment,
        args=args,
    )

    print("=" * 92)
    print("SPATIAL BLOCK CV COMPLETED")
    print(f"Output directory: {output_dir}")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    sys.exit(main())
