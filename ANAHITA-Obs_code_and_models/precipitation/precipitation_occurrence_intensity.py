#!/usr/bin/env python3
"""Precipitation step 2: station climatology (wet-day frequency and 35 wet-day quantiles per calendar month), local target climatology,
occurrence anomalies (up to 20 neighbours) and variance-restored normal-score intensity (s = 0.5, cap 1.5), leave-one-out at all stations, 1985-2020.
"""

from __future__ import annotations
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import norm, rankdata


BASE = Path(DATA_ROOT + "/precip")
NETWORK_DIR = BASE / "FINAL_PRODUCTION_PRECIPITATION_NETWORK"
BASELINE_DIR = Path(DATA_ROOT + "/precipitation_work/LOO_BASELINE")

DEFAULT_PRODUCTION_H5 = (
    Path(DATA_ROOT + "/precipitation_work/inputs/precipitation_station_daily_1985_2020.h5")
)
DEFAULT_BASELINE_H5 = BASELINE_DIR / "LOO_predictions_and_diagnostics.h5"
DEFAULT_METADATA = (
    Path(DATA_ROOT + "/precipitation_work/inputs/precipitation_station_metadata.csv")
)
DEFAULT_OUTPUT_DIR = (
    Path(DATA_ROOT + "/precipitation_work/TWO_STAGE")
)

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
METHODS = ["baseline_ok", "two_stage_qm", "two_stage_qm_vr"]
THRESHOLDS_MM = [0.1, 1.0, 5.0, 10.0, 20.0]

# Empirical wet-day quantile grid. The upper tail is deliberately dense.
QUANTILE_GRID = np.array(
    [
        0.005, 0.010, 0.025, 0.050, 0.075, 0.100,
        0.150, 0.200, 0.250, 0.300, 0.350, 0.400,
        0.450, 0.500, 0.550, 0.600, 0.650, 0.700,
        0.750, 0.800, 0.850, 0.875, 0.900, 0.925,
        0.950, 0.960, 0.970, 0.975, 0.980, 0.985,
        0.990, 0.9925, 0.995, 0.9975, 0.999,
    ],
    dtype=np.float64,
)

# Primary daily search radii. JJA is intentionally more local.
PRIMARY_RADIUS_KM_BY_MONTH = {
    1: 250.0,
    2: 250.0,
    3: 225.0,
    4: 225.0,
    5: 200.0,
    6: 125.0,
    7: 125.0,
    8: 125.0,
    9: 175.0,
    10: 200.0,
    11: 225.0,
    12: 250.0,
}

# A wider radius is allowed only as a controlled fallback.
FALLBACK_RADIUS_KM_BY_MONTH = {
    1: 400.0,
    2: 400.0,
    3: 350.0,
    4: 350.0,
    5: 325.0,
    6: 250.0,
    7: 250.0,
    8: 250.0,
    9: 300.0,
    10: 325.0,
    11: 350.0,
    12: 400.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strict LOO occurrence-intensity experiment for all final stations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--production-h5", type=Path, default=DEFAULT_PRODUCTION_H5)
    parser.add_argument("--baseline-h5", type=Path, default=DEFAULT_BASELINE_H5)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)

    parser.add_argument("--wet-threshold-mm", type=float, default=0.1)
    parser.add_argument("--distance-power", type=float, default=2.0)
    parser.add_argument("--distance-offset-km", type=float, default=10.0)

    parser.add_argument("--tree-candidates", type=int, default=120)
    parser.add_argument("--climatology-neighbours", type=int, default=50)
    parser.add_argument("--climatology-radius-km", type=float, default=500.0)

    parser.add_argument("--occurrence-neighbours", type=int, default=20)
    parser.add_argument("--minimum-occurrence-neighbours", type=int, default=3)

    parser.add_argument("--intensity-candidates", type=int, default=30)
    parser.add_argument("--intensity-wet-neighbours", type=int, default=7)
    parser.add_argument("--minimum-intensity-wet-neighbours", type=int, default=1)

    parser.add_argument("--minimum-valid-month-days", type=int, default=90)
    parser.add_argument("--minimum-wet-samples-quantile", type=int, default=20)
    parser.add_argument("--minimum-wet-samples-score", type=int, default=8)

    parser.add_argument(
        "--variance-restoration-strength",
        type=float,
        default=0.50,
        help=(
            "0 disables restoration; 1 applies full independent-neighbour variance "
            "restoration. The default is a moderate square-root restoration."
        ),
    )
    parser.add_argument(
        "--variance-restoration-cap",
        type=float,
        default=1.50,
    )
    parser.add_argument(
        "--fallback-intensity-quantile",
        type=float,
        default=0.35,
    )

    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Rebuild station climatology, normal scores, and LOO target climatology.",
    )
    parser.add_argument(
        "--restart-predictions",
        action="store_true",
        help="Delete existing checkpointed prediction HDF5 and restart.",
    )
    parser.add_argument(
        "--skip-station-metrics",
        action="store_true",
        help="Skip the large station-by-season evaluation table.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=25,
    )
    return parser.parse_args()


def cache_signature(args: argparse.Namespace) -> str:
    payload = {
        "wet_threshold_mm": args.wet_threshold_mm,
        "distance_power": args.distance_power,
        "distance_offset_km": args.distance_offset_km,
        "tree_candidates": args.tree_candidates,
        "climatology_neighbours": args.climatology_neighbours,
        "climatology_radius_km": args.climatology_radius_km,
        "minimum_valid_month_days": args.minimum_valid_month_days,
        "minimum_wet_samples_quantile": args.minimum_wet_samples_quantile,
        "minimum_wet_samples_score": args.minimum_wet_samples_score,
        "quantile_grid": QUANTILE_GRID.tolist(),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def prediction_signature(args: argparse.Namespace) -> str:
    payload = {
        "cache_signature": cache_signature(args),
        "occurrence_neighbours": args.occurrence_neighbours,
        "minimum_occurrence_neighbours": args.minimum_occurrence_neighbours,
        "intensity_candidates": args.intensity_candidates,
        "intensity_wet_neighbours": args.intensity_wet_neighbours,
        "minimum_intensity_wet_neighbours": (
            args.minimum_intensity_wet_neighbours
        ),
        "variance_restoration_strength": (
            args.variance_restoration_strength
        ),
        "variance_restoration_cap": args.variance_restoration_cap,
        "fallback_intensity_quantile": args.fallback_intensity_quantile,
        "primary_radius_km_by_month": PRIMARY_RADIUS_KM_BY_MONTH,
        "fallback_radius_km_by_month": FALLBACK_RADIUS_KM_BY_MONTH,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def decode_text(values: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for value in values:
        if isinstance(value, (bytes, np.bytes_)):
            out.append(value.decode("utf-8"))
        else:
            out.append(str(value))
    return out


def encode_text(values: Iterable[str]) -> np.ndarray:
    values = [str(x) for x in values]
    max_len = max(1, max(len(x.encode("utf-8")) for x in values))
    return np.asarray(values, dtype=f"S{max_len}")


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def safe_ratio(numerator: float, denominator: float) -> float:
    if not np.isfinite(denominator) or abs(denominator) <= 1e-12:
        return np.nan
    return float(numerator / denominator)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(valid):
        return np.nan
    return float(np.sum(values[valid] * weights[valid]) / np.sum(weights[valid]))


def weighted_local_prediction(
    transformed_values: np.ndarray,
    neighbour_indices: np.ndarray,
    neighbour_distances_km: np.ndarray,
    elevations_m: np.ndarray,
    target_elevation_m: float,
    distance_power: float,
    distance_offset_km: float,
    minimum_regression_n: int = 8,
    minimum_elevation_span_m: float = 200.0,
) -> float:
    """
    Strict local estimate at the target using neighbours only.

    If enough elevation contrast exists, a regularised weighted local linear
    regression is fitted in elevation. Otherwise an IDW mean is returned.
    The prediction is clipped to the local transformed-value range to avoid
    unstable extrapolation.
    """
    idx = np.asarray(neighbour_indices, dtype=np.int64)
    dist = np.asarray(neighbour_distances_km, dtype=np.float64)
    y = np.asarray(transformed_values, dtype=np.float64)[idx]
    elev = np.asarray(elevations_m, dtype=np.float64)[idx]

    valid = (
        np.isfinite(y)
        & np.isfinite(dist)
        & (dist > 0)
        & np.isfinite(elev)
    )
    if not np.any(valid):
        return np.nan

    y = y[valid]
    dist = dist[valid]
    elev = elev[valid]
    w = 1.0 / np.power(dist + distance_offset_km, distance_power)

    idw = weighted_mean(y, w)
    if (
        y.size < minimum_regression_n
        or not np.isfinite(target_elevation_m)
        or np.ptp(elev) < minimum_elevation_span_m
    ):
        return idw

    # Elevation is centred at the target and expressed in kilometres.
    x = (elev - target_elevation_m) / 1000.0
    sw = float(np.sum(w))
    sx = float(np.sum(w * x))
    sxx = float(np.sum(w * x * x))
    sy = float(np.sum(w * y))
    sxy = float(np.sum(w * x * y))

    # Small ridge penalty only on the slope.
    ridge = 0.10 * max(sxx, 1e-6)
    matrix = np.array([[sw, sx], [sx, sxx + ridge]], dtype=np.float64)
    rhs = np.array([sy, sxy], dtype=np.float64)

    try:
        beta = np.linalg.solve(matrix, rhs)
        prediction = float(beta[0])
    except np.linalg.LinAlgError:
        prediction = idw

    lo = float(np.nanmin(y))
    hi = float(np.nanmax(y))
    if np.isfinite(prediction):
        prediction = float(np.clip(prediction, lo, hi))
    return prediction


def weighted_local_curve_prediction(
    transformed_curves: np.ndarray,
    neighbour_indices: np.ndarray,
    neighbour_distances_km: np.ndarray,
    elevations_m: np.ndarray,
    target_elevation_m: float,
    distance_power: float,
    distance_offset_km: float,
    minimum_regression_n: int = 8,
    minimum_elevation_span_m: float = 200.0,
) -> np.ndarray:
    """
    Vectorised counterpart of weighted_local_prediction for an entire
    quantile curve. Input shape is (station, quantile).
    """
    idx = np.asarray(neighbour_indices, dtype=np.int64)
    dist = np.asarray(neighbour_distances_km, dtype=np.float64)
    curves = np.asarray(transformed_curves, dtype=np.float64)[idx, :]
    elev = np.asarray(elevations_m, dtype=np.float64)[idx]

    base_valid = (
        np.isfinite(dist)
        & (dist > 0)
        & np.isfinite(elev)
    )
    valid = np.isfinite(curves) & base_valid[:, None]
    base_weight = 1.0 / np.power(
        dist + distance_offset_km,
        distance_power,
    )
    weights = np.where(valid, base_weight[:, None], 0.0)

    sw = np.sum(weights, axis=0)
    idw = np.full(curves.shape[1], np.nan, dtype=np.float64)
    usable = sw > 0
    idw[usable] = (
        np.sum(np.where(valid, curves, 0.0) * weights, axis=0)[usable]
        / sw[usable]
    )

    if not np.isfinite(target_elevation_m):
        return idw

    x = (elev - target_elevation_m) / 1000.0
    x2d = x[:, None]
    sx = np.sum(weights * x2d, axis=0)
    sxx = np.sum(weights * x2d * x2d, axis=0)
    sy = np.sum(np.where(valid, curves, 0.0) * weights, axis=0)
    sxy = np.sum(
        np.where(valid, curves, 0.0) * weights * x2d,
        axis=0,
    )
    count = np.sum(valid, axis=0)

    elev_min = np.min(
        np.where(valid, elev[:, None], np.inf),
        axis=0,
    )
    elev_max = np.max(
        np.where(valid, elev[:, None], -np.inf),
        axis=0,
    )
    elevation_span = elev_max - elev_min

    ridge = 0.10 * np.maximum(sxx, 1e-6)
    determinant = sw * (sxx + ridge) - sx * sx

    regression_ok = (
        (count >= minimum_regression_n)
        & (elevation_span >= minimum_elevation_span_m)
        & np.isfinite(determinant)
        & (np.abs(determinant) > 1e-12)
    )

    prediction = idw.copy()
    beta0 = np.full_like(prediction, np.nan)
    beta0[regression_ok] = (
        sy[regression_ok] * (sxx[regression_ok] + ridge[regression_ok])
        - sx[regression_ok] * sxy[regression_ok]
    ) / determinant[regression_ok]
    prediction[regression_ok] = beta0[regression_ok]

    local_min = np.min(
        np.where(valid, curves, np.inf),
        axis=0,
    )
    local_max = np.max(
        np.where(valid, curves, -np.inf),
        axis=0,
    )
    clip_ok = np.isfinite(prediction) & np.isfinite(local_min) & np.isfinite(local_max)
    prediction[clip_ok] = np.clip(
        prediction[clip_ok],
        local_min[clip_ok],
        local_max[clip_ok],
    )
    return prediction


def latlon_to_unit_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=np.float64))
    cos_lat = np.cos(lat)
    return np.column_stack(
        [cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)]
    )


def chord_to_km(chord: np.ndarray) -> np.ndarray:
    chord = np.clip(np.asarray(chord, dtype=np.float64), 0.0, 2.0)
    central_angle = 2.0 * np.arcsin(chord / 2.0)
    return 6371.0088 * central_angle


def build_neighbour_table(
    lat: np.ndarray,
    lon: np.ndarray,
    candidate_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    xyz = latlon_to_unit_xyz(lat, lon)
    tree = cKDTree(xyz)
    k = min(len(lat), candidate_count + 1)
    chord, index = tree.query(xyz, k=k)

    if k == 1:
        chord = chord[:, None]
        index = index[:, None]

    distance_km = chord_to_km(chord)
    out_idx = np.full((len(lat), candidate_count), -1, dtype=np.int32)
    out_dist = np.full((len(lat), candidate_count), np.inf, dtype=np.float32)

    for i in range(len(lat)):
        keep = index[i] != i
        idx_i = np.asarray(index[i][keep], dtype=np.int64)
        dist_i = np.asarray(distance_km[i][keep], dtype=np.float64)
        order = np.argsort(dist_i)
        idx_i = idx_i[order][:candidate_count]
        dist_i = dist_i[order][:candidate_count]
        out_idx[i, : len(idx_i)] = idx_i.astype(np.int32)
        out_dist[i, : len(dist_i)] = dist_i.astype(np.float32)

    return out_idx, out_dist


def read_inputs(
    production_h5_path: Path,
    baseline_h5_path: Path,
    metadata_path: Path,
) -> tuple[pd.DatetimeIndex, list[str], np.ndarray, pd.DataFrame]:
    for path in [production_h5_path, baseline_h5_path, metadata_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    with h5py.File(production_h5_path, "r") as h5:
        required = {"date", "station_id", "precipitation_mm"}
        missing = sorted(required - set(h5.keys()))
        if missing:
            raise KeyError(f"Production HDF5 missing datasets: {missing}")

        source_dates = pd.DatetimeIndex(
            pd.to_datetime(decode_text(h5["date"][:]), errors="raise")
        )
        station_ids = [x.strip() for x in decode_text(h5["station_id"][:])]
        source_precipitation = np.asarray(h5["precipitation_mm"][:], dtype=np.float32)

    date_mask = (source_dates >= EXPECTED_START) & (source_dates <= EXPECTED_END)
    dates = source_dates[date_mask]
    precipitation = source_precipitation[date_mask, :]
    precipitation[precipitation <= -900.0] = np.nan

    if len(station_ids) != EXPECTED_STATIONS:
        raise ValueError(
            f"Expected {EXPECTED_STATIONS} stations, found {len(station_ids)}."
        )
    if len(dates) != EXPECTED_DAYS:
        raise ValueError(f"Expected {EXPECTED_DAYS} dates, found {len(dates)}.")
    if precipitation.shape != (EXPECTED_DAYS, EXPECTED_STATIONS):
        raise ValueError(f"Unexpected production shape: {precipitation.shape}")
    if not dates.equals(pd.date_range(EXPECTED_START, EXPECTED_END, freq="D")):
        raise ValueError("Production date axis is not the expected complete daily sequence.")
    if len(set(station_ids)) != len(station_ids):
        raise ValueError("Production station IDs are not unique.")

    metadata = pd.read_csv(metadata_path, low_memory=False)
    if "station_id" not in metadata.columns:
        raise KeyError("Metadata does not contain station_id.")
    metadata["station_id"] = metadata["station_id"].astype("string").str.strip()
    if metadata["station_id"].duplicated().any():
        raise ValueError("Metadata station IDs are not unique.")
    if set(metadata["station_id"]) != set(station_ids):
        raise ValueError("Metadata and production HDF5 station sets differ.")
    metadata = metadata.set_index("station_id").reindex(station_ids).reset_index()

    lat_col = "latitude_current"
    lon_col = "longitude_current"
    if lat_col not in metadata.columns or lon_col not in metadata.columns:
        raise KeyError(
            f"Metadata must contain {lat_col} and {lon_col}."
        )

    elevation_col = None
    for candidate in ["dem_elevation_m", "elevation_current_m"]:
        if candidate in metadata.columns:
            values = pd.to_numeric(metadata[candidate], errors="coerce")
            if values.notna().all():
                elevation_col = candidate
                break
    if elevation_col is None:
        raise KeyError("No complete DEM/current elevation column was found.")

    metadata["_latitude"] = pd.to_numeric(metadata[lat_col], errors="coerce")
    metadata["_longitude"] = pd.to_numeric(metadata[lon_col], errors="coerce")
    metadata["_elevation"] = pd.to_numeric(metadata[elevation_col], errors="coerce")

    if metadata[["_latitude", "_longitude", "_elevation"]].isna().any().any():
        raise ValueError("Missing coordinate or elevation values in final metadata.")

    # Confirm baseline axes and observed matrix.
    with h5py.File(baseline_h5_path, "r") as h5:
        required = {"date", "station_id", "observed_mm", "predicted_mm"}
        missing = sorted(required - set(h5.keys()))
        if missing:
            raise KeyError(f"Baseline HDF5 missing datasets: {missing}")

        baseline_source_dates = pd.DatetimeIndex(
            pd.to_datetime(decode_text(h5["date"][:]), errors="raise")
        )
        baseline_station_ids = [x.strip() for x in decode_text(h5["station_id"][:])]
        baseline_date_mask = (
            (baseline_source_dates >= EXPECTED_START)
            & (baseline_source_dates <= EXPECTED_END)
        )
        baseline_dates = baseline_source_dates[baseline_date_mask]
        if not baseline_dates.equals(dates):
            raise ValueError("Baseline and production dates differ after the 1990-2019 cutoff.")
        if baseline_station_ids != station_ids:
            raise ValueError("Baseline and production station order differs.")

        # Chunked identity check over 1990-2019 only.
        mismatch = 0
        for start in range(0, EXPECTED_STATIONS, 128):
            stop = min(start + 128, EXPECTED_STATIONS)
            baseline_obs_full = np.asarray(
                h5["observed_mm"][:, start:stop], dtype=np.float32
            )
            baseline_obs = baseline_obs_full[baseline_date_mask, :]
            production_obs = precipitation[:, start:stop]
            same_nan = np.isnan(baseline_obs) == np.isnan(production_obs)
            finite = np.isfinite(baseline_obs) & np.isfinite(production_obs)
            close = np.ones_like(same_nan, dtype=bool)
            close[finite] = np.isclose(
                baseline_obs[finite],
                production_obs[finite],
                rtol=0.0,
                atol=1e-6,
            )
            mismatch += int(np.sum(~(same_nan & close)))
        if mismatch:
            raise ValueError(
                f"Production precipitation and baseline observed matrix differ "
                f"at {mismatch:,} cells."
            )

    return dates, station_ids, precipitation, metadata


def cache_is_compatible(
    cache_path: Path,
    dates: pd.DatetimeIndex,
    station_ids: list[str],
    args: argparse.Namespace,
) -> bool:
    if not cache_path.exists():
        return False
    try:
        with h5py.File(cache_path, "r") as h5:
            required = {
                "date",
                "station_id",
                "wet_frequency",
                "station_quantiles_mm",
                "normal_score",
                "neighbour_index",
                "neighbour_distance_km",
                "target_wet_frequency_loo",
                "target_quantiles_loo_mm",
            }
            if required - set(h5.keys()):
                return False
            if decode_text(h5["station_id"][:]) != station_ids:
                return False
            cache_dates = pd.DatetimeIndex(
                pd.to_datetime(decode_text(h5["date"][:]), errors="raise")
            )
            if not cache_dates.equals(dates):
                return False
            if h5.attrs.get("cache_signature", "") != cache_signature(args):
                return False
            if not np.array_equal(
                np.asarray(h5["quantile_grid"][:], dtype=np.float64),
                QUANTILE_GRID,
            ):
                return False
    except Exception:
        return False
    return True


def build_cache(
    cache_path: Path,
    dates: pd.DatetimeIndex,
    station_ids: list[str],
    precipitation: np.ndarray,
    metadata: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    print("Building climatology and normal-score cache...")
    n_days, n_stations = precipitation.shape
    month_array = dates.month.to_numpy(dtype=np.int8)

    wet_frequency = np.full((12, n_stations), np.nan, dtype=np.float32)
    station_quantiles = np.full(
        (12, n_stations, len(QUANTILE_GRID)),
        np.nan,
        dtype=np.float32,
    )
    normal_score = np.full((n_days, n_stations), np.nan, dtype=np.float32)

    for station_index in range(n_stations):
        series = precipitation[:, station_index].astype(np.float64, copy=False)

        for month in range(1, 13):
            rows = month_array == month
            valid = rows & np.isfinite(series)
            valid_count = int(np.sum(valid))
            if valid_count < args.minimum_valid_month_days:
                continue

            wet = valid & (series >= args.wet_threshold_mm)
            wet_count = int(np.sum(wet))
            wet_frequency[month - 1, station_index] = wet_count / valid_count

            if wet_count >= args.minimum_wet_samples_quantile:
                wet_values = series[wet]
                station_quantiles[month - 1, station_index, :] = np.quantile(
                    wet_values,
                    QUANTILE_GRID,
                    method="linear",
                ).astype(np.float32)

            if wet_count >= args.minimum_wet_samples_score:
                wet_rows = np.where(wet)[0]
                wet_values = series[wet_rows]
                ranks = rankdata(wet_values, method="average")
                u = (ranks - 0.5) / wet_count
                u = np.clip(u, QUANTILE_GRID[0], QUANTILE_GRID[-1])
                normal_score[wet_rows, station_index] = norm.ppf(u).astype(
                    np.float32
                )

        if (
            (station_index + 1) % args.progress_every == 0
            or station_index + 1 == n_stations
        ):
            print(
                f"  station climatology: "
                f"{station_index + 1:,}/{n_stations:,}"
            )

    neighbour_index, neighbour_distance_km = build_neighbour_table(
        metadata["_latitude"].to_numpy(dtype=np.float64),
        metadata["_longitude"].to_numpy(dtype=np.float64),
        args.tree_candidates,
    )

    elevations = metadata["_elevation"].to_numpy(dtype=np.float64)
    target_wet_frequency = np.full(
        (12, n_stations),
        np.nan,
        dtype=np.float32,
    )
    target_quantiles = np.full(
        (12, n_stations, len(QUANTILE_GRID)),
        np.nan,
        dtype=np.float32,
    )

    transformed_frequency = np.full(
        wet_frequency.shape,
        np.nan,
        dtype=np.float64,
    )
    valid_frequency = np.isfinite(wet_frequency)
    clipped_frequency = np.clip(
        wet_frequency[valid_frequency].astype(np.float64),
        0.001,
        0.999,
    )
    transformed_frequency[valid_frequency] = np.log(
        clipped_frequency / (1.0 - clipped_frequency)
    )

    transformed_quantiles = np.where(
        np.isfinite(station_quantiles),
        np.log1p(np.maximum(station_quantiles.astype(np.float64), 0.0)),
        np.nan,
    )

    print("Building strict LOO target climatology...")
    for target in range(n_stations):
        candidate_idx = neighbour_index[target]
        candidate_dist = neighbour_distance_km[target].astype(np.float64)
        valid_candidate = (
            (candidate_idx >= 0)
            & np.isfinite(candidate_dist)
            & (candidate_dist <= args.climatology_radius_km)
        )
        idx = candidate_idx[valid_candidate][: args.climatology_neighbours]
        dist = candidate_dist[valid_candidate][: args.climatology_neighbours]

        # If the configured window is sparse, use nearest available stations.
        if idx.size < 8:
            valid_any = (candidate_idx >= 0) & np.isfinite(candidate_dist)
            idx = candidate_idx[valid_any][: args.climatology_neighbours]
            dist = candidate_dist[valid_any][: args.climatology_neighbours]

        if idx.size == 0:
            raise RuntimeError(f"No climatology neighbours for station {target}.")

        fallback_weights = 1.0 / np.power(
            dist + args.distance_offset_km,
            args.distance_power,
        )

        for month_index in range(12):
            logit_estimate = weighted_local_prediction(
                transformed_values=transformed_frequency[month_index],
                neighbour_indices=idx,
                neighbour_distances_km=dist,
                elevations_m=elevations,
                target_elevation_m=elevations[target],
                distance_power=args.distance_power,
                distance_offset_km=args.distance_offset_km,
            )

            if not np.isfinite(logit_estimate):
                logit_estimate = weighted_mean(
                    transformed_frequency[month_index, idx],
                    fallback_weights,
                )

            if np.isfinite(logit_estimate):
                target_wet_frequency[month_index, target] = np.clip(
                    1.0 / (1.0 + np.exp(-logit_estimate)),
                    0.001,
                    0.95,
                )

            transformed_curve = weighted_local_curve_prediction(
                transformed_curves=transformed_quantiles[month_index],
                neighbour_indices=idx,
                neighbour_distances_km=dist,
                elevations_m=elevations,
                target_elevation_m=elevations[target],
                distance_power=args.distance_power,
                distance_offset_km=args.distance_offset_km,
            )

            missing_curve = ~np.isfinite(transformed_curve)
            if np.any(missing_curve):
                local_values = transformed_quantiles[month_index, idx, :]
                local_weights = np.where(
                    np.isfinite(local_values),
                    fallback_weights[:, None],
                    0.0,
                )
                denominator = np.sum(local_weights, axis=0)
                local_mean = np.full(len(QUANTILE_GRID), np.nan)
                usable = denominator > 0
                local_mean[usable] = (
                    np.sum(
                        np.where(np.isfinite(local_values), local_values, 0.0)
                        * local_weights,
                        axis=0,
                    )[usable]
                    / denominator[usable]
                )
                transformed_curve[missing_curve] = local_mean[missing_curve]

            curve = np.expm1(transformed_curve)
            finite_curve = np.isfinite(curve)
            if np.sum(finite_curve) < 5:
                # Strict fallback: national curve excluding the target.
                national = station_quantiles[month_index].astype(np.float64).copy()
                national[target, :] = np.nan
                fallback_curve = np.nanmedian(national, axis=0)
                curve[~finite_curve] = fallback_curve[~finite_curve]
            elif not np.all(finite_curve):
                curve[~finite_curve] = np.interp(
                    QUANTILE_GRID[~finite_curve],
                    QUANTILE_GRID[finite_curve],
                    curve[finite_curve],
                )

            if not np.all(np.isfinite(curve)):
                raise RuntimeError(
                    f"Unable to estimate target quantile curve for "
                    f"station={target}, month={month_index + 1}."
                )

            curve = np.maximum(curve, args.wet_threshold_mm)
            curve = np.maximum.accumulate(curve)
            target_quantiles[month_index, target, :] = curve.astype(np.float32)

        if (
            (target + 1) % args.progress_every == 0
            or target + 1 == n_stations
        ):
            print(
                f"  target climatology: "
                f"{target + 1:,}/{n_stations:,}"
            )

    ensure_parent(cache_path)
    temporary_path = cache_path.with_suffix(".tmp.h5")
    if temporary_path.exists():
        temporary_path.unlink()

    with h5py.File(temporary_path, "w") as h5:
        h5.attrs["wet_threshold_mm"] = args.wet_threshold_mm
        h5.attrs["cache_signature"] = cache_signature(args)
        h5.attrs["description"] = (
            "Station climatology, empirical wet-day normal scores, nearest "
            "neighbours, and strict LOO target climatology."
        )
        h5.create_dataset("date", data=encode_text(dates.strftime("%Y-%m-%d")))
        h5.create_dataset("station_id", data=encode_text(station_ids))
        h5.create_dataset("quantile_grid", data=QUANTILE_GRID.astype(np.float64))
        h5.create_dataset(
            "wet_frequency",
            data=wet_frequency,
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )
        h5.create_dataset(
            "station_quantiles_mm",
            data=station_quantiles,
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )
        h5.create_dataset(
            "normal_score",
            data=normal_score,
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            chunks=(min(512, n_days), 1),
        )
        h5.create_dataset(
            "neighbour_index",
            data=neighbour_index,
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )
        h5.create_dataset(
            "neighbour_distance_km",
            data=neighbour_distance_km,
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )
        h5.create_dataset(
            "target_wet_frequency_loo",
            data=target_wet_frequency,
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )
        h5.create_dataset(
            "target_quantiles_loo_mm",
            data=target_quantiles,
            compression="gzip",
            compression_opts=4,
            shuffle=True,
        )

    temporary_path.replace(cache_path)
    print(f"Cache written: {cache_path}")


def initialise_prediction_h5(
    prediction_path: Path,
    dates: pd.DatetimeIndex,
    station_ids: list[str],
    args: argparse.Namespace,
) -> None:
    ensure_parent(prediction_path)
    if args.restart_predictions and prediction_path.exists():
        prediction_path.unlink()

    if prediction_path.exists():
        with h5py.File(prediction_path, "r") as h5:
            required = {
                "date",
                "station_id",
                "predicted_two_stage_qm",
                "predicted_two_stage_qm_vr",
                "wet_probability",
                "predicted_wet",
                "occurrence_neighbour_count",
                "intensity_neighbour_count",
                "completed_station",
            }
            if required - set(h5.keys()):
                raise RuntimeError(
                    "Existing prediction checkpoint is incompatible. "
                    "Use --restart-predictions."
                )
            if decode_text(h5["station_id"][:]) != station_ids:
                raise RuntimeError(
                    "Prediction checkpoint station IDs differ. "
                    "Use --restart-predictions."
                )
            if h5.attrs.get("prediction_signature", "") != prediction_signature(args):
                raise RuntimeError(
                    "Prediction checkpoint was created with different model "
                    "settings. Use --restart-predictions."
                )
        return

    n_days = len(dates)
    n_stations = len(station_ids)
    with h5py.File(prediction_path, "w") as h5:
        h5.attrs["description"] = (
            "Strict LOO two-stage occurrence-intensity predictions."
        )
        h5.attrs["wet_threshold_mm"] = args.wet_threshold_mm
        h5.attrs["prediction_signature"] = prediction_signature(args)
        h5.attrs["variance_restoration_strength"] = (
            args.variance_restoration_strength
        )
        h5.attrs["variance_restoration_cap"] = args.variance_restoration_cap
        h5.create_dataset("date", data=encode_text(dates.strftime("%Y-%m-%d")))
        h5.create_dataset("station_id", data=encode_text(station_ids))

        float_kwargs = dict(
            shape=(n_days, n_stations),
            dtype="f4",
            chunks=(min(512, n_days), 1),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            fillvalue=np.nan,
        )
        h5.create_dataset("predicted_two_stage_qm", **float_kwargs)
        h5.create_dataset("predicted_two_stage_qm_vr", **float_kwargs)
        h5.create_dataset("wet_probability", **float_kwargs)

        uint_kwargs = dict(
            shape=(n_days, n_stations),
            dtype="u1",
            chunks=(min(512, n_days), 1),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            fillvalue=255,
        )
        h5.create_dataset("predicted_wet", **uint_kwargs)
        h5.create_dataset("occurrence_neighbour_count", **uint_kwargs)
        h5.create_dataset("intensity_neighbour_count", **uint_kwargs)
        h5.create_dataset(
            "completed_station",
            data=np.zeros(n_stations, dtype=np.uint8),
        )


def choose_neighbours(
    candidate_idx: np.ndarray,
    candidate_dist: np.ndarray,
    primary_radius_km: float,
    fallback_radius_km: float,
    maximum_count: int,
    minimum_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = (candidate_idx >= 0) & np.isfinite(candidate_dist)

    primary = valid & (candidate_dist <= primary_radius_km)
    selected_positions = np.where(primary)[0][:maximum_count]

    if selected_positions.size < minimum_count:
        fallback = valid & (candidate_dist <= fallback_radius_km)
        selected_positions = np.where(fallback)[0][:maximum_count]

    idx = candidate_idx[selected_positions].astype(np.int64)
    dist = candidate_dist[selected_positions].astype(np.float64)
    is_primary = dist <= primary_radius_km
    return idx, dist, is_primary


def weighted_row_anomaly(
    neighbour_values: np.ndarray,
    neighbour_climatology: np.ndarray,
    weights: np.ndarray,
    wet_threshold_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return daily weighted occurrence anomaly, number of usable neighbours,
    and whether at least one usable neighbour is wet.
    """
    valid = np.isfinite(neighbour_values) & np.isfinite(
        neighbour_climatology[None, :]
    )
    wet = neighbour_values >= wet_threshold_mm
    anomaly = wet.astype(np.float64) - neighbour_climatology[None, :]

    w = np.where(valid, weights[None, :], 0.0)
    denominator = np.sum(w, axis=1)
    numerator = np.sum(np.where(valid, anomaly, 0.0) * w, axis=1)

    result = np.full(neighbour_values.shape[0], np.nan, dtype=np.float64)
    usable = denominator > 0
    result[usable] = numerator[usable] / denominator[usable]
    count = np.sum(valid, axis=1).astype(np.uint8)
    any_wet = np.any(valid & wet, axis=1)
    return result, count, any_wet


def frequency_matched_wet_selection(
    probability: np.ndarray,
    support: np.ndarray,
    target_frequency: float,
) -> tuple[np.ndarray, float]:
    predicted_wet = np.zeros(probability.size, dtype=bool)
    eligible = np.isfinite(probability) & support

    if not np.isfinite(target_frequency) or not np.any(eligible):
        return predicted_wet, np.nan

    total_probability_days = int(np.sum(np.isfinite(probability)))
    desired_count = int(round(target_frequency * total_probability_days))
    desired_count = max(0, min(desired_count, int(np.sum(eligible))))

    if desired_count == 0:
        return predicted_wet, np.nan

    eligible_index = np.where(eligible)[0]
    eligible_probability = probability[eligible_index]

    # Stable ordering makes ties deterministic by date.
    order = np.argsort(-eligible_probability, kind="mergesort")
    chosen = eligible_index[order[:desired_count]]
    predicted_wet[chosen] = True
    threshold = float(np.min(probability[chosen]))
    return predicted_wet, threshold


def daily_normal_score_interpolation(
    score_matrix: np.ndarray,
    distances_km: np.ndarray,
    maximum_wet_neighbours: int,
    distance_power: float,
    distance_offset_km: float,
    variance_restoration_strength: float,
    variance_restoration_cap: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Interpolate daily normal scores using the nearest available wet neighbours.

    Returns:
        z_mean, z_variance_restored, wet_neighbour_count
    """
    valid = np.isfinite(score_matrix)
    cumulative = np.cumsum(valid, axis=1)
    selected = valid & (cumulative <= maximum_wet_neighbours)

    static_weight = 1.0 / np.power(
        distances_km + distance_offset_km,
        distance_power,
    )
    w = np.where(selected, static_weight[None, :], 0.0)
    denominator = np.sum(w, axis=1)

    z_mean = np.full(score_matrix.shape[0], np.nan, dtype=np.float64)
    usable = denominator > 0
    numerator = np.sum(
        np.where(selected, score_matrix, 0.0) * w,
        axis=1,
    )
    z_mean[usable] = numerator[usable] / denominator[usable]

    normalised_w = np.zeros_like(w, dtype=np.float64)
    normalised_w[usable] = w[usable] / denominator[usable, None]
    sum_squared = np.sum(normalised_w**2, axis=1)

    factor = np.ones(score_matrix.shape[0], dtype=np.float64)
    restorable = usable & (sum_squared > 0)
    raw_factor = np.ones_like(factor)
    raw_factor[restorable] = 1.0 / np.sqrt(sum_squared[restorable])
    factor[restorable] = np.power(
        raw_factor[restorable],
        variance_restoration_strength,
    )
    factor = np.minimum(factor, variance_restoration_cap)

    z_vr = z_mean * factor
    wet_count = np.sum(selected, axis=1).astype(np.uint8)
    return z_mean, z_vr, wet_count


def inverse_target_quantile(
    z: np.ndarray,
    target_curve_mm: np.ndarray,
    wet_threshold_mm: float,
) -> np.ndarray:
    result = np.full(z.size, np.nan, dtype=np.float64)
    valid = np.isfinite(z)
    if not np.any(valid):
        return result

    u = norm.cdf(z[valid])
    u = np.clip(u, QUANTILE_GRID[0], QUANTILE_GRID[-1])
    result[valid] = np.interp(
        u,
        QUANTILE_GRID,
        target_curve_mm,
    )
    result[valid] = np.maximum(result[valid], wet_threshold_mm)
    return result


def predict_all_stations(
    prediction_path: Path,
    cache_path: Path,
    dates: pd.DatetimeIndex,
    precipitation: np.ndarray,
    station_ids: list[str],
    args: argparse.Namespace,
) -> None:
    month_array = dates.month.to_numpy(dtype=np.int8)
    n_days, n_stations = precipitation.shape

    with h5py.File(cache_path, "r") as cache:
        normal_score = np.asarray(cache["normal_score"][:], dtype=np.float32)
        wet_frequency = np.asarray(cache["wet_frequency"][:], dtype=np.float32)
        neighbour_index = np.asarray(cache["neighbour_index"][:], dtype=np.int32)
        neighbour_distance = np.asarray(
            cache["neighbour_distance_km"][:],
            dtype=np.float32,
        )
        target_frequency = np.asarray(
            cache["target_wet_frequency_loo"][:],
            dtype=np.float32,
        )
        target_quantiles = np.asarray(
            cache["target_quantiles_loo_mm"][:],
            dtype=np.float32,
        )

    if normal_score.shape != precipitation.shape:
        raise ValueError("Normal-score cache shape differs from precipitation.")

    with h5py.File(prediction_path, "r+") as out:
        completed = np.asarray(out["completed_station"][:], dtype=np.uint8)
        remaining = np.where(completed == 0)[0]
        print(
            f"Prediction checkpoint: {int(np.sum(completed)):,} completed, "
            f"{remaining.size:,} remaining."
        )

        for sequence, target in enumerate(remaining, start=1):
            probability_full = np.full(n_days, np.nan, dtype=np.float32)
            predicted_wet_full = np.full(n_days, 255, dtype=np.uint8)
            occurrence_count_full = np.full(n_days, 255, dtype=np.uint8)
            intensity_count_full = np.full(n_days, 255, dtype=np.uint8)
            prediction_mean_full = np.full(n_days, np.nan, dtype=np.float32)
            prediction_vr_full = np.full(n_days, np.nan, dtype=np.float32)

            candidate_idx = neighbour_index[target]
            candidate_dist = neighbour_distance[target].astype(np.float64)

            for month in range(1, 13):
                rows = np.where(month_array == month)[0]
                primary_radius = PRIMARY_RADIUS_KM_BY_MONTH[month]
                fallback_radius = FALLBACK_RADIUS_KM_BY_MONTH[month]

                occurrence_idx, occurrence_dist, _ = choose_neighbours(
                    candidate_idx=candidate_idx,
                    candidate_dist=candidate_dist,
                    primary_radius_km=primary_radius,
                    fallback_radius_km=fallback_radius,
                    maximum_count=args.occurrence_neighbours,
                    minimum_count=args.minimum_occurrence_neighbours,
                )

                if occurrence_idx.size == 0:
                    continue

                occurrence_values = precipitation[
                    np.ix_(rows, occurrence_idx)
                ].astype(np.float64)
                occurrence_climatology = wet_frequency[
                    month - 1, occurrence_idx
                ].astype(np.float64)
                occurrence_weights = 1.0 / np.power(
                    occurrence_dist + args.distance_offset_km,
                    args.distance_power,
                )

                anomaly, occurrence_count, any_wet = weighted_row_anomaly(
                    neighbour_values=occurrence_values,
                    neighbour_climatology=occurrence_climatology,
                    weights=occurrence_weights,
                    wet_threshold_mm=args.wet_threshold_mm,
                )

                target_freq = float(target_frequency[month - 1, target])
                probability = target_freq + anomaly
                probability = np.clip(probability, 0.0, 1.0)

                predicted_wet, _ = frequency_matched_wet_selection(
                    probability=probability,
                    support=any_wet,
                    target_frequency=target_freq,
                )

                intensity_idx, intensity_dist, _ = choose_neighbours(
                    candidate_idx=candidate_idx,
                    candidate_dist=candidate_dist,
                    primary_radius_km=primary_radius,
                    fallback_radius_km=fallback_radius,
                    maximum_count=args.intensity_candidates,
                    minimum_count=args.minimum_intensity_wet_neighbours,
                )

                if intensity_idx.size > 0:
                    score_matrix = normal_score[
                        np.ix_(rows, intensity_idx)
                    ].astype(np.float64)

                    z_mean, z_vr, intensity_count = (
                        daily_normal_score_interpolation(
                            score_matrix=score_matrix,
                            distances_km=intensity_dist,
                            maximum_wet_neighbours=args.intensity_wet_neighbours,
                            distance_power=args.distance_power,
                            distance_offset_km=args.distance_offset_km,
                            variance_restoration_strength=(
                                args.variance_restoration_strength
                            ),
                            variance_restoration_cap=(
                                args.variance_restoration_cap
                            ),
                        )
                    )
                else:
                    z_mean = np.full(rows.size, np.nan, dtype=np.float64)
                    z_vr = np.full(rows.size, np.nan, dtype=np.float64)
                    intensity_count = np.zeros(rows.size, dtype=np.uint8)

                curve = target_quantiles[
                    month - 1, target, :
                ].astype(np.float64)
                intensity_mean = inverse_target_quantile(
                    z=z_mean,
                    target_curve_mm=curve,
                    wet_threshold_mm=args.wet_threshold_mm,
                )
                intensity_vr = inverse_target_quantile(
                    z=z_vr,
                    target_curve_mm=curve,
                    wet_threshold_mm=args.wet_threshold_mm,
                )

                no_intensity = intensity_count < (
                    args.minimum_intensity_wet_neighbours
                )
                fallback_value = float(
                    np.interp(
                        args.fallback_intensity_quantile,
                        QUANTILE_GRID,
                        curve,
                    )
                )
                intensity_mean[no_intensity] = fallback_value
                intensity_vr[no_intensity] = fallback_value

                probability_valid = np.isfinite(probability)
                monthly_mean_prediction = np.full(
                    rows.size,
                    np.nan,
                    dtype=np.float64,
                )
                monthly_vr_prediction = np.full(
                    rows.size,
                    np.nan,
                    dtype=np.float64,
                )
                monthly_mean_prediction[probability_valid] = 0.0
                monthly_vr_prediction[probability_valid] = 0.0
                monthly_mean_prediction[predicted_wet] = intensity_mean[
                    predicted_wet
                ]
                monthly_vr_prediction[predicted_wet] = intensity_vr[
                    predicted_wet
                ]

                probability_full[rows] = probability.astype(np.float32)
                month_wet_code = np.full(rows.size, 255, dtype=np.uint8)
                month_wet_code[probability_valid] = predicted_wet[
                    probability_valid
                ].astype(np.uint8)
                predicted_wet_full[rows] = month_wet_code

                month_occurrence_count = np.full(
                    rows.size,
                    255,
                    dtype=np.uint8,
                )
                month_intensity_count = np.full(
                    rows.size,
                    255,
                    dtype=np.uint8,
                )
                month_occurrence_count[probability_valid] = occurrence_count[
                    probability_valid
                ]
                month_intensity_count[probability_valid] = intensity_count[
                    probability_valid
                ]
                occurrence_count_full[rows] = month_occurrence_count
                intensity_count_full[rows] = month_intensity_count
                prediction_mean_full[rows] = monthly_mean_prediction.astype(
                    np.float32
                )
                prediction_vr_full[rows] = monthly_vr_prediction.astype(
                    np.float32
                )

            out["wet_probability"][:, target] = probability_full
            out["predicted_wet"][:, target] = predicted_wet_full
            out["occurrence_neighbour_count"][:, target] = occurrence_count_full
            out["intensity_neighbour_count"][:, target] = intensity_count_full
            out["predicted_two_stage_qm"][:, target] = prediction_mean_full
            out["predicted_two_stage_qm_vr"][:, target] = prediction_vr_full
            out["completed_station"][target] = 1
            out.flush()

            if (
                sequence % args.progress_every == 0
                or sequence == remaining.size
            ):
                total_done = int(np.sum(out["completed_station"][:]))
                print(
                    f"  predictions: {total_done:,}/{n_stations:,} stations"
                )

    print(f"Predictions written: {prediction_path}")


def continuous_metrics(
    observed: np.ndarray,
    predicted: np.ndarray,
    wet_threshold_mm: float,
    wet_days_only: bool,
) -> dict[str, Any]:
    o = np.asarray(observed, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    valid = np.isfinite(o) & np.isfinite(p)

    if wet_days_only:
        valid &= o >= wet_threshold_mm

    o = o[valid]
    p = p[valid]
    n = int(o.size)

    result: dict[str, Any] = {
        "n": n,
        "cc": np.nan,
        "rmse_mm": np.nan,
        "mae_mm": np.nan,
        "bias_mm": np.nan,
        "alpha": np.nan,
        "beta_std": np.nan,
        "kge_sb": np.nan,
        "observed_mean_mm": np.nan,
        "predicted_mean_mm": np.nan,
        "observed_std_mm": np.nan,
        "predicted_std_mm": np.nan,
        "total_ratio": np.nan,
        "p95_ratio": np.nan,
        "p99_ratio": np.nan,
    }
    if n == 0:
        return result

    error = p - o
    mean_o = float(np.mean(o))
    mean_p = float(np.mean(p))
    std_o = float(np.std(o, ddof=1)) if n >= 2 else np.nan
    std_p = float(np.std(p, ddof=1)) if n >= 2 else np.nan

    result.update(
        {
            "rmse_mm": float(np.sqrt(np.mean(error**2))),
            "mae_mm": float(np.mean(np.abs(error))),
            "bias_mm": float(np.mean(error)),
            "observed_mean_mm": mean_o,
            "predicted_mean_mm": mean_p,
            "observed_std_mm": std_o,
            "predicted_std_mm": std_p,
            "total_ratio": safe_ratio(float(np.sum(p)), float(np.sum(o))),
        }
    )

    if n >= 2:
        q95_o = float(np.quantile(o, 0.95))
        q95_p = float(np.quantile(p, 0.95))
        q99_o = float(np.quantile(o, 0.99))
        q99_p = float(np.quantile(p, 0.99))
        result["p95_ratio"] = safe_ratio(q95_p, q95_o)
        result["p99_ratio"] = safe_ratio(q99_p, q99_o)

    if (
        n >= 3
        and np.isfinite(std_o)
        and np.isfinite(std_p)
        and std_o >= 0.1
        and std_p > 1e-12
        and np.sum(o >= wet_threshold_mm) >= 3
    ):
        cc = float(np.corrcoef(o, p)[0, 1])
        if np.isfinite(cc):
            alpha = std_p / std_o
            beta_std = (mean_p - mean_o) / std_o
            kge = 1.0 - math.sqrt(
                (cc - 1.0) ** 2
                + (alpha - 1.0) ** 2
                + beta_std**2
            )
            result.update(
                {
                    "cc": cc,
                    "alpha": float(alpha),
                    "beta_std": float(beta_std),
                    "kge_sb": float(kge),
                }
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

    observed_event = o >= threshold_mm
    predicted_event = p >= threshold_mm

    hits = int(np.sum(observed_event & predicted_event))
    misses = int(np.sum(observed_event & ~predicted_event))
    false_alarms = int(np.sum(~observed_event & predicted_event))
    correct_negatives = int(np.sum(~observed_event & ~predicted_event))
    n = hits + misses + false_alarms + correct_negatives

    pod = safe_ratio(hits, hits + misses)
    far = safe_ratio(false_alarms, hits + false_alarms)
    csi = safe_ratio(hits, hits + misses + false_alarms)
    frequency_bias = safe_ratio(hits + false_alarms, hits + misses)

    random_hits = (
        ((hits + misses) * (hits + false_alarms) / n)
        if n > 0
        else np.nan
    )
    ets = safe_ratio(
        hits - random_hits,
        hits + misses + false_alarms - random_hits,
    )

    denominator_hss = (
        (hits + misses) * (misses + correct_negatives)
        + (hits + false_alarms) * (false_alarms + correct_negatives)
    )
    hss = safe_ratio(
        2.0
        * (
            hits * correct_negatives
            - misses * false_alarms
        ),
        denominator_hss,
    )

    observed_event_values = o[observed_event]
    predicted_on_observed_event = p[observed_event]
    conditional_bias = (
        float(np.mean(predicted_on_observed_event - observed_event_values))
        if observed_event_values.size
        else np.nan
    )
    conditional_ratio = safe_ratio(
        float(np.sum(predicted_on_observed_event)),
        float(np.sum(observed_event_values)),
    )

    return {
        "n": n,
        "threshold_mm": threshold_mm,
        "observed_event_count": int(hits + misses),
        "predicted_event_count": int(hits + false_alarms),
        "hits": hits,
        "misses": misses,
        "false_alarms": false_alarms,
        "correct_negatives": correct_negatives,
        "pod": pod,
        "far": far,
        "csi": csi,
        "frequency_bias": frequency_bias,
        "ets": ets,
        "hss": hss,
        "conditional_bias_mm": conditional_bias,
        "conditional_total_ratio": conditional_ratio,
    }


def load_method_predictions(
    baseline_h5_path: Path,
    prediction_path: Path,
) -> dict[str, np.ndarray]:
    # The baseline HDF5 still contains 1990-2020. Slice it explicitly to the
    # locked 1990-2019 analysis period before comparing it with the new
    # 10,957-day two-stage predictions.
    with h5py.File(baseline_h5_path, "r") as h5:
        baseline_source_dates = pd.DatetimeIndex(
            pd.to_datetime(decode_text(h5["date"][:]), errors="raise")
        )
        baseline_date_mask = (
            (baseline_source_dates >= EXPECTED_START)
            & (baseline_source_dates <= EXPECTED_END)
        )
        baseline_dates = baseline_source_dates[baseline_date_mask]
        expected_dates = pd.date_range(EXPECTED_START, EXPECTED_END, freq="D")
        if not baseline_dates.equals(expected_dates):
            raise ValueError(
                "Baseline date axis does not contain the complete 1990-2019 period."
            )
        baseline = np.asarray(
            h5["predicted_mm"][baseline_date_mask, :],
            dtype=np.float32,
        )

    with h5py.File(prediction_path, "r") as h5:
        completed = np.asarray(h5["completed_station"][:], dtype=np.uint8)
        if not np.all(completed == 1):
            raise RuntimeError(
                f"Predictions incomplete: {int(np.sum(completed))}/"
                f"{len(completed)} stations."
            )
        mean_prediction = np.asarray(
            h5["predicted_two_stage_qm"][:],
            dtype=np.float32,
        )
        vr_prediction = np.asarray(
            h5["predicted_two_stage_qm_vr"][:],
            dtype=np.float32,
        )

    expected_shape = (EXPECTED_DAYS, EXPECTED_STATIONS)
    shapes = {
        "baseline_ok": baseline.shape,
        "two_stage_qm": mean_prediction.shape,
        "two_stage_qm_vr": vr_prediction.shape,
    }
    invalid = {name: shape for name, shape in shapes.items() if shape != expected_shape}
    if invalid:
        raise ValueError(
            f"Prediction matrices do not match expected shape {expected_shape}: {invalid}"
        )

    return {
        "baseline_ok": baseline,
        "two_stage_qm": mean_prediction,
        "two_stage_qm_vr": vr_prediction,
    }


def evaluate(
    output_dir: Path,
    dates: pd.DatetimeIndex,
    station_ids: list[str],
    observed: np.ndarray,
    method_predictions: dict[str, np.ndarray],
    metadata: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    month_array = dates.month.to_numpy(dtype=np.int8)

    network_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []

    for method in METHODS:
        predicted = method_predictions[method]

        for season in SEASON_ORDER:
            months = SEASONS[season]
            date_mask = np.isin(month_array, months)
            o = observed[date_mask, :]
            p = predicted[date_mask, :]

            for mode, wet_only in [
                ("all_days", False),
                ("observed_wet_days_only", True),
            ]:
                metrics = continuous_metrics(
                    observed=o,
                    predicted=p,
                    wet_threshold_mm=args.wet_threshold_mm,
                    wet_days_only=wet_only,
                )
                network_rows.append(
                    {
                        "method": method,
                        "season": season,
                        "mode": mode,
                        **metrics,
                    }
                )

            for threshold in THRESHOLDS_MM:
                threshold_rows.append(
                    {
                        "method": method,
                        "season": season,
                        **categorical_metrics(
                            observed=o,
                            predicted=p,
                            threshold_mm=threshold,
                        ),
                    }
                )

    network = pd.DataFrame(network_rows)
    thresholds = pd.DataFrame(threshold_rows)

    network_path = output_dir / "comparison_network_overall_seasonal.csv"
    threshold_path = output_dir / "comparison_threshold_metrics.csv"
    network.to_csv(network_path, index=False)
    thresholds.to_csv(threshold_path, index=False)

    station_path = output_dir / "comparison_station_season_metrics.csv"
    if not args.skip_station_metrics:
        station_rows: list[dict[str, Any]] = []
        for method in METHODS:
            predicted = method_predictions[method]
            for season in SEASON_ORDER:
                months = SEASONS[season]
                date_mask = np.isin(month_array, months)
                for station_index, station_id in enumerate(station_ids):
                    o = observed[date_mask, station_index]
                    p = predicted[date_mask, station_index]
                    all_metrics = continuous_metrics(
                        observed=o,
                        predicted=p,
                        wet_threshold_mm=args.wet_threshold_mm,
                        wet_days_only=False,
                    )
                    wet_metrics = continuous_metrics(
                        observed=o,
                        predicted=p,
                        wet_threshold_mm=args.wet_threshold_mm,
                        wet_days_only=True,
                    )
                    station_rows.append(
                        {
                            "station_id": station_id,
                            "method": method,
                            "season": season,
                            **all_metrics,
                            **{
                                f"wet_{key}": value
                                for key, value in wet_metrics.items()
                            },
                        }
                    )

                print(f"  station evaluation: {method} {season}")

        station_metrics = pd.DataFrame(station_rows)
        station_metrics = metadata.merge(
            station_metrics,
            on="station_id",
            how="right",
            validate="one_to_many",
        )
        station_metrics.to_csv(station_path, index=False)

    summary_json_path = output_dir / "comparison_summary.json"
    summary_txt_path = output_dir / "comparison_summary.txt"

    key_rows = network[
        network["season"].isin(["ALL", "JJA"])
        & network["mode"].isin(["all_days", "observed_wet_days_only"])
    ].copy()

    baseline_index = network.set_index(["method", "season", "mode"])
    changes: list[dict[str, Any]] = []
    for method in ["two_stage_qm", "two_stage_qm_vr"]:
        for season in ["ALL", "JJA"]:
            for mode in ["all_days", "observed_wet_days_only"]:
                current = baseline_index.loc[(method, season, mode)]
                baseline = baseline_index.loc[
                    ("baseline_ok", season, mode)
                ]
                changes.append(
                    {
                        "method": method,
                        "season": season,
                        "mode": mode,
                        "delta_cc": current["cc"] - baseline["cc"],
                        "delta_rmse_mm": (
                            current["rmse_mm"] - baseline["rmse_mm"]
                        ),
                        "delta_mae_mm": (
                            current["mae_mm"] - baseline["mae_mm"]
                        ),
                        "delta_alpha": (
                            current["alpha"] - baseline["alpha"]
                        ),
                        "delta_kge_sb": (
                            current["kge_sb"] - baseline["kge_sb"]
                        ),
                        "delta_total_ratio": (
                            current["total_ratio"]
                            - baseline["total_ratio"]
                        ),
                        "delta_p95_ratio": (
                            current["p95_ratio"]
                            - baseline["p95_ratio"]
                        ),
                        "delta_p99_ratio": (
                            current["p99_ratio"]
                            - baseline["p99_ratio"]
                        ),
                    }
                )

    summary = {
        "analysis": "Strict LOO occurrence-intensity comparison",
        "methods": METHODS,
        "wet_threshold_mm": args.wet_threshold_mm,
        "primary_radius_km_by_month": PRIMARY_RADIUS_KM_BY_MONTH,
        "fallback_radius_km_by_month": FALLBACK_RADIUS_KM_BY_MONTH,
        "key_network_metrics": key_rows.to_dict(orient="records"),
        "changes_from_baseline": changes,
        "outputs": {
            "network_metrics": str(network_path),
            "threshold_metrics": str(threshold_path),
            "station_metrics": (
                None if args.skip_station_metrics else str(station_path)
            ),
        },
    }
    summary_json_path.write_text(
        json.dumps(summary, indent=2, allow_nan=True),
        encoding="utf-8",
    )

    lines = [
        "STRICT LOO OCCURRENCE-INTENSITY COMPARISON",
        "=" * 100,
        "",
        "KEY NETWORK METRICS",
    ]

    for season in ["ALL", "JJA"]:
        lines.extend(["", season, "-" * 100])
        for mode in ["all_days", "observed_wet_days_only"]:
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
                    f"P95Ratio={row['p95_ratio']:.6f}, "
                    f"P99Ratio={row['p99_ratio']:.6f}"
                )

    lines.extend(["", "OCCURRENCE AT 0.1 MM", "-" * 100])
    occurrence_subset = thresholds[
        (thresholds["threshold_mm"] == 0.1)
        & thresholds["season"].isin(["ALL", "JJA"])
    ]
    for season in ["ALL", "JJA"]:
        lines.append(season)
        for _, row in occurrence_subset[
            occurrence_subset["season"] == season
        ].iterrows():
            lines.append(
                f"  {row['method']}: "
                f"POD={row['pod']:.6f}, "
                f"FAR={row['far']:.6f}, "
                f"CSI={row['csi']:.6f}, "
                f"FrequencyBias={row['frequency_bias']:.6f}, "
                f"ETS={row['ets']:.6f}, "
                f"HSS={row['hss']:.6f}"
            )

    lines.extend(
        [
            "",
            "OUTPUTS",
            f"- {network_path}",
            f"- {threshold_path}",
            f"- {summary_json_path}",
            f"- {summary_txt_path}",
        ]
    )
    if not args.skip_station_metrics:
        lines.append(f"- {station_path}")

    summary_txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("=" * 88)
    print("EVALUATION COMPLETED")
    print(f"Network comparison   : {network_path}")
    print(f"Threshold comparison : {threshold_path}")
    if not args.skip_station_metrics:
        print(f"Station comparison   : {station_path}")
    print(f"Summary              : {summary_txt_path}")
    print("=" * 88)


def write_run_configuration(
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    configuration = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    configuration["primary_radius_km_by_month"] = (
        PRIMARY_RADIUS_KM_BY_MONTH
    )
    configuration["fallback_radius_km_by_month"] = (
        FALLBACK_RADIUS_KM_BY_MONTH
    )
    configuration["quantile_grid"] = QUANTILE_GRID.tolist()
    (output_dir / "run_configuration.json").write_text(
        json.dumps(configuration, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()

    production_h5_path = args.production_h5.expanduser().resolve()
    baseline_h5_path = args.baseline_h5.expanduser().resolve()
    metadata_path = args.metadata.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cache_path = output_dir / "two_stage_climatology_cache.h5"
    prediction_path = output_dir / "two_stage_loo_predictions.h5"

    write_run_configuration(output_dir, args)

    print("=" * 88)
    print("STRICT LOO TWO-STAGE OCCURRENCE-INTENSITY EXPERIMENT")
    print("=" * 88)
    print(f"Production HDF5 : {production_h5_path}")
    print(f"Baseline HDF5   : {baseline_h5_path}")
    print(f"Metadata        : {metadata_path}")
    print(f"Output          : {output_dir}")
    print()

    dates, station_ids, precipitation, metadata = read_inputs(
        production_h5_path=production_h5_path,
        baseline_h5_path=baseline_h5_path,
        metadata_path=metadata_path,
    )

    print(f"Stations : {len(station_ids):,}")
    print(f"Days     : {len(dates):,}")
    print(f"Period   : {dates.min().date()} to {dates.max().date()}")
    print("Input integrity: PASS")
    print()

    compatible_cache = cache_is_compatible(
        cache_path=cache_path,
        dates=dates,
        station_ids=station_ids,
        args=args,
    )
    if args.rebuild_cache and cache_path.exists():
        cache_path.unlink()
        compatible_cache = False

    if not compatible_cache:
        build_cache(
            cache_path=cache_path,
            dates=dates,
            station_ids=station_ids,
            precipitation=precipitation,
            metadata=metadata,
            args=args,
        )
    else:
        print(f"Using compatible cache: {cache_path}")

    initialise_prediction_h5(
        prediction_path=prediction_path,
        dates=dates,
        station_ids=station_ids,
        args=args,
    )

    predict_all_stations(
        prediction_path=prediction_path,
        cache_path=cache_path,
        dates=dates,
        precipitation=precipitation,
        station_ids=station_ids,
        args=args,
    )

    print("Loading method predictions for evaluation...")
    method_predictions = load_method_predictions(
        baseline_h5_path=baseline_h5_path,
        prediction_path=prediction_path,
    )

    evaluate(
        output_dir=output_dir,
        dates=dates,
        station_ids=station_ids,
        observed=precipitation,
        method_predictions=method_predictions,
        metadata=metadata,
        args=args,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
