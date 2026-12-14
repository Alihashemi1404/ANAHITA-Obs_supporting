#!/usr/bin/env python3
"""Precipitation step 1: local monthly variogram library (spherical, exponential, Gaussian; up to 50 neighbours within 500 km)
and leave-one-out daily ordinary kriging of every station (7 nearest valid stations within 300 km, minimum 3; IDW fallback).
Writes the baseline LOO predictions and the fitted variograms used by the later steps.
"""

from __future__ import annotations
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs

# Prevent BLAS oversubscription before importing NumPy/SciPy.
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import math
import time
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from multiprocessing import get_context

import h5py
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

warnings.filterwarnings("ignore", category=RuntimeWarning)

# -----------------------------------------------------------------------------
# Method codes stored in the HDF5 file.
# -----------------------------------------------------------------------------
METHOD_MISSING = np.uint8(0)
METHOD_ALL_ZERO = np.uint8(1)
METHOD_SPHERICAL = np.uint8(2)
METHOD_EXPONENTIAL = np.uint8(3)
METHOD_GAUSSIAN = np.uint8(4)
METHOD_IDW = np.uint8(5)
METHOD_INSUFFICIENT = np.uint8(6)

METHOD_LABELS = {
    0: "missing",
    1: "all_7_zero",
    2: "ordinary_kriging_spherical",
    3: "ordinary_kriging_exponential",
    4: "ordinary_kriging_gaussian",
    5: "idw_fallback",
    6: "insufficient_neighbours",
}

MODEL_METHOD_CODE = {
    "spherical": METHOD_SPHERICAL,
    "exponential": METHOD_EXPONENTIAL,
    "gaussian": METHOD_GAUSSIAN,
}

# Worker globals. Each process opens the same memory-mapped arrays.
_G: Dict[str, object] = {}


@dataclass(frozen=True)
class Config:
    data_file: str
    metadata_file: str
    output_dir: str
    cores: int = 10
    variogram_neighbours: int = 50
    interpolation_neighbours: int = 7
    minimum_interpolation_neighbours: int = 3
    minimum_pair_days: int = 45
    variogram_bins: int = 12
    maximum_variogram_distance_km: float = 500.0
    maximum_interpolation_distance_km: float = 300.0
    maximum_daily_precipitation_mm: float = 500.0
    zero_tolerance_mm: float = 0.0
    idw_power: float = 2.0
    wet_day_threshold_mm: float = 1.0
    minimum_active_months: int = 18
    synop_data_file: Optional[str] = None
    synop_coordinates_file: Optional[str] = None
    synop_match_max_distance_km: float = 5.0
    max_stations: Optional[int] = None
    max_days: Optional[int] = None
    resume: bool = False


def parse_args() -> Config:
    default_base = Path(
        DATA_ROOT + "/precip/"
        "iran_precipitation_final_qc"
    )
    parser = argparse.ArgumentParser(
        description="LOO-CV ordinary kriging for Iranian daily precipitation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data",
        default=str(default_base / "Iran_daily_precipitation_QC_cleaned_1990_2021.csv"),
        help="Wide daily precipitation CSV",
    )
    parser.add_argument(
        "--metadata",
        default=str(default_base / "station_metadata_final_qc.csv"),
        help="Station metadata CSV",
    )
    parser.add_argument(
        "--output-dir",
        default=str(default_base / "LOO_CV_monthly_local_variogram"),
    )
    parser.add_argument("--cores", type=int, default=10)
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
    parser.add_argument("--wet-day-threshold-mm", type=float, default=1.0)
    parser.add_argument("--minimum-active-months", type=int, default=18)
    parser.add_argument(
        "--synop-data",
        default=None,
        help="Optional Precip_synop_Iran_final.txt path",
    )
    parser.add_argument(
        "--synop-coordinates",
        default=None,
        help="Optional Coordinates_synop_Iran_final.csv path",
    )
    parser.add_argument("--synop-match-max-distance-km", type=float, default=5.0)
    parser.add_argument(
        "--max-stations",
        type=int,
        default=None,
        help="Testing only: process the first N coordinate-valid stations",
    )
    parser.add_argument(
        "--max-days",
        type=int,
        default=None,
        help="Testing only: process the first N dates",
    )
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    return Config(
        data_file=a.data,
        metadata_file=a.metadata,
        output_dir=a.output_dir,
        cores=max(1, a.cores),
        variogram_neighbours=max(3, a.variogram_neighbours),
        interpolation_neighbours=max(1, a.interpolation_neighbours),
        minimum_interpolation_neighbours=max(1, a.minimum_interpolation_neighbours),
        minimum_pair_days=max(2, a.minimum_pair_days),
        variogram_bins=max(4, a.variogram_bins),
        maximum_variogram_distance_km=max(1.0, a.maximum_variogram_distance_km),
        maximum_interpolation_distance_km=max(1.0, a.maximum_interpolation_distance_km),
        maximum_daily_precipitation_mm=max(1.0, a.maximum_daily_mm),
        zero_tolerance_mm=max(0.0, a.zero_tolerance_mm),
        idw_power=max(0.1, a.idw_power),
        wet_day_threshold_mm=max(0.0, a.wet_day_threshold_mm),
        minimum_active_months=max(1, a.minimum_active_months),
        synop_data_file=a.synop_data,
        synop_coordinates_file=a.synop_coordinates,
        synop_match_max_distance_km=max(0.1, a.synop_match_max_distance_km),
        max_stations=a.max_stations,
        max_days=a.max_days,
        resume=a.resume,
    )


# =============================================================================
# Variogram models
# =============================================================================

def variogram_values(
    h_km: np.ndarray,
    nugget: float,
    partial_sill: float,
    range_km: float,
    model: str,
) -> np.ndarray:
    """Semivariogram. Diagonal/zero-distance values are forced to zero."""
    h = np.asarray(h_km, dtype=np.float64)
    r = max(float(range_km), 1e-6)
    psill = max(float(partial_sill), 0.0)
    nug = max(float(nugget), 0.0)

    if model == "spherical":
        ratio = h / r
        core = np.where(
            ratio < 1.0,
            1.5 * ratio - 0.5 * ratio**3,
            1.0,
        )
    elif model == "exponential":
        # r is treated as an effective range (approximately 95% of sill).
        core = 1.0 - np.exp(-3.0 * h / r)
    elif model == "gaussian":
        core = 1.0 - np.exp(-3.0 * (h / r) ** 2)
    else:
        raise ValueError(f"Unsupported variogram model: {model}")

    gamma = nug + psill * core
    return np.where(h <= 1e-10, 0.0, gamma)


def empirical_variogram_from_month(
    x: np.ndarray,
    pair_distances_km: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    minimum_pair_days: int,
    n_bins: int,
    max_distance_km: float,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Compute pooled monthly pair semivariances efficiently with matrix products.

    x shape: days_in_calendar_month_across_all_years x neighbours.
    """
    if x.ndim != 2 or x.shape[1] < 3:
        return None

    valid = np.isfinite(x)
    # Neighbours with almost no data cannot support pair semivariances.
    keep = valid.sum(axis=0) >= minimum_pair_days
    if keep.sum() < 4:
        return None

    x = x[:, keep].astype(np.float64, copy=False)
    valid = np.isfinite(x)
    v = valid.astype(np.float64)
    x0 = np.where(valid, x, 0.0)
    x2 = x0 * x0

    # For every pair (i,j): number of common days and sum((xi-xj)^2).
    counts = v.T @ v
    sum_x2_on_pair = x2.T @ v
    cross = x0.T @ x0
    sum_sq_diff = sum_x2_on_pair + sum_x2_on_pair.T - 2.0 * cross

    n = x.shape[1]
    ii, jj = np.triu_indices(n, k=1)
    c = counts[ii, jj]
    good = c >= minimum_pair_days
    if good.sum() < max(12, n_bins):
        return None

    gamma = 0.5 * sum_sq_diff[ii, jj] / np.maximum(c, 1.0)

    # Reconstruct the corresponding distances after neighbour filtering.
    # pair_distances_km originally belongs to the unfiltered neighbour set.
    old_idx = np.flatnonzero(keep)
    distance_matrix = np.full((keep.size, keep.size), np.nan, dtype=np.float64)
    distance_matrix[pair_i, pair_j] = pair_distances_km
    distance_matrix[pair_j, pair_i] = pair_distances_km
    d = distance_matrix[np.ix_(old_idx, old_idx)][ii, jj]

    good &= np.isfinite(gamma) & np.isfinite(d) & (d > 0) & (d <= max_distance_km)
    d = d[good]
    gamma = gamma[good]
    c = c[good]
    if len(d) < max(12, n_bins):
        return None

    # Quantile bins provide better pair balance than fixed-width bins.
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(d, quantiles))
    if len(edges) < 5:
        return None
    edges[0] = max(0.0, edges[0] - 1e-9)
    edges[-1] = edges[-1] + 1e-9
    bin_id = np.digitize(d, edges[1:-1], right=False)

    lag_list: List[float] = []
    gamma_list: List[float] = []
    weight_list: List[float] = []
    for b in range(len(edges) - 1):
        m = bin_id == b
        if m.sum() < 3:
            continue
        w = c[m]
        lag_list.append(float(np.average(d[m], weights=w)))
        gamma_list.append(float(np.average(gamma[m], weights=w)))
        weight_list.append(float(np.sum(w)))

    if len(lag_list) < 4:
        return None
    lags = np.asarray(lag_list)
    semivars = np.asarray(gamma_list)
    weights = np.asarray(weight_list)
    if not np.all(np.isfinite(semivars)) or np.nanmax(semivars) <= 1e-10:
        return None
    return lags, semivars, weights


def fit_one_variogram_model(
    lags: np.ndarray,
    semivars: np.ndarray,
    weights: np.ndarray,
    model: str,
) -> Optional[Dict[str, float]]:
    scale = max(float(np.nanmedian(semivars)), float(np.nanmax(semivars)) * 0.1, 1e-6)
    max_gamma = max(float(np.nanmax(semivars)), scale)
    max_lag = max(float(np.nanmax(lags)), 1.0)

    nug0 = max(0.0, float(np.nanmin(semivars)) * 0.25)
    psill0 = max(max_gamma - nug0, max_gamma * 0.5, 1e-6)
    range0 = max(float(np.nanmedian(lags)), max_lag * 0.35, 1.0)

    sqrt_w = np.sqrt(weights / max(np.nanmean(weights), 1.0))

    def residuals(p: np.ndarray) -> np.ndarray:
        pred = variogram_values(lags, p[0], p[1], p[2], model)
        return sqrt_w * (pred - semivars) / scale

    try:
        result = least_squares(
            residuals,
            x0=np.asarray([nug0, psill0, range0], dtype=np.float64),
            bounds=(
                np.asarray([0.0, 1e-8, 0.5], dtype=np.float64),
                np.asarray([max_gamma * 3.0, max_gamma * 5.0, max_lag * 5.0], dtype=np.float64),
            ),
            method="trf",
            loss="soft_l1",
            f_scale=1.0,
            max_nfev=150,
        )
    except Exception:
        return None

    if not result.success or not np.all(np.isfinite(result.x)):
        return None

    nugget, partial_sill, range_km = map(float, result.x)
    fitted = variogram_values(lags, nugget, partial_sill, range_km, model)
    rmse = float(np.sqrt(np.average((fitted - semivars) ** 2, weights=weights)))
    nrmse = rmse / max(float(np.nanmean(semivars)), 1e-6)

    if partial_sill <= 1e-10 or range_km <= 0 or not np.isfinite(nrmse):
        return None
    # Reject only clearly unusable fits. This allows fallback models to be tried.
    if nrmse > 2.5:
        return None

    return {
        "model": model,
        "nugget": nugget,
        "partial_sill": partial_sill,
        "sill": nugget + partial_sill,
        "range_km": range_km,
        "weighted_rmse": rmse,
        "normalised_rmse": nrmse,
        "n_lags": int(len(lags)),
    }


def fit_monthly_variograms(
    target_idx: int,
    observation_data: np.ndarray,
    month_numbers: np.ndarray,
    coordinates_km: np.ndarray,
    neighbour_indices: np.ndarray,
    config: Config,
) -> Tuple[Dict[int, List[Dict[str, float]]], List[Dict[str, object]]]:
    neighbours = neighbour_indices[target_idx]
    neighbours = neighbours[neighbours >= 0]
    if len(neighbours) < 4:
        return {}, []

    neighbour_coords = coordinates_km[neighbours]
    distance_matrix = cdist(neighbour_coords, neighbour_coords)
    ii, jj = np.triu_indices(len(neighbours), k=1)
    pair_distances = distance_matrix[ii, jj]

    fitted_by_month: Dict[int, List[Dict[str, float]]] = {}
    summary_rows: List[Dict[str, object]] = []

    for month in range(1, 13):
        day_mask = month_numbers == month
        if day_mask.sum() < config.minimum_pair_days:
            fitted_by_month[month] = []
            continue
        x = np.asarray(observation_data[day_mask][:, neighbours], dtype=np.float64)
        empirical = empirical_variogram_from_month(
            x=x,
            pair_distances_km=pair_distances,
            pair_i=ii,
            pair_j=jj,
            minimum_pair_days=config.minimum_pair_days,
            n_bins=config.variogram_bins,
            max_distance_km=config.maximum_variogram_distance_km,
        )
        if empirical is None:
            fitted_by_month[month] = []
            summary_rows.append({
                "station_index": target_idx,
                "month": month,
                "model": "NONE",
                "fit_status": "EMPIRICAL_VARIOGRAM_UNAVAILABLE",
            })
            continue

        lags, semivars, weights = empirical
        models: List[Dict[str, float]] = []
        for model in ("spherical", "exponential", "gaussian"):
            fit = fit_one_variogram_model(lags, semivars, weights, model)
            if fit is not None:
                models.append(fit)
                summary_rows.append({
                    "station_index": target_idx,
                    "month": month,
                    "model": model,
                    "fit_status": "SUCCESS",
                    **{k: v for k, v in fit.items() if k != "model"},
                })
            else:
                summary_rows.append({
                    "station_index": target_idx,
                    "month": month,
                    "model": model,
                    "fit_status": "FAILED",
                })
        fitted_by_month[month] = models

    return fitted_by_month, summary_rows


# =============================================================================
# Daily interpolation
# =============================================================================

def idw(values: np.ndarray, distances_km: np.ndarray, power: float) -> float:
    if len(values) == 0:
        return np.nan
    nearest = np.argmin(distances_km)
    if distances_km[nearest] <= 1e-10:
        return float(values[nearest])
    w = 1.0 / np.maximum(distances_km, 1e-6) ** power
    return float(np.sum(w * values) / np.sum(w))


def ordinary_kriging(
    values: np.ndarray,
    neighbour_distance_matrix_km: np.ndarray,
    target_distances_km: np.ndarray,
    fit: Dict[str, float],
    maximum_daily_mm: float,
) -> Optional[float]:
    n = len(values)
    if n < 2:
        return None

    gamma_nn = variogram_values(
        neighbour_distance_matrix_km,
        fit["nugget"],
        fit["partial_sill"],
        fit["range_km"],
        str(fit["model"]),
    )
    gamma_nt = variogram_values(
        target_distances_km,
        fit["nugget"],
        fit["partial_sill"],
        fit["range_km"],
        str(fit["model"]),
    )

    a = np.empty((n + 1, n + 1), dtype=np.float64)
    a[:n, :n] = gamma_nn
    a[:n, n] = 1.0
    a[n, :n] = 1.0
    a[n, n] = 0.0
    # Tiny regularisation only for numerical stability.
    sill = max(float(fit["sill"]), 1e-8)
    a[np.arange(n), np.arange(n)] += sill * 1e-10

    b = np.empty(n + 1, dtype=np.float64)
    b[:n] = gamma_nt
    b[n] = 1.0

    try:
        solution = np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        return None

    estimate = float(np.dot(solution[:n], values))
    if not np.isfinite(estimate) or estimate < 0.0 or estimate > maximum_daily_mm:
        return None
    return estimate


def init_worker(config_dict: Dict[str, object], workspace: str) -> None:
    config = Config(**config_dict)
    ws = Path(workspace)
    _G["config"] = config
    _G["obs"] = np.load(ws / "observations.npy", mmap_mode="r")
    _G["pred"] = np.load(ws / "predictions.npy", mmap_mode="r+")
    _G["method"] = np.load(ws / "method_codes.npy", mmap_mode="r+")
    _G["n_used"] = np.load(ws / "neighbour_counts.npy", mmap_mode="r+")
    _G["completed"] = np.load(ws / "completed.npy", mmap_mode="r+")
    _G["coords"] = np.load(ws / "coordinates_km.npy", mmap_mode="r")
    _G["neighbours"] = np.load(ws / "neighbour_indices.npy", mmap_mode="r")
    _G["neighbour_distances"] = np.load(ws / "neighbour_distances_km.npy", mmap_mode="r")
    _G["months"] = np.load(ws / "month_numbers.npy", mmap_mode="r")


def process_one_station(target_idx: int) -> Tuple[int, Dict[str, int], List[Dict[str, object]]]:
    config: Config = _G["config"]  # type: ignore[assignment]
    obs: np.ndarray = _G["obs"]  # type: ignore[assignment]
    pred: np.ndarray = _G["pred"]  # type: ignore[assignment]
    method: np.ndarray = _G["method"]  # type: ignore[assignment]
    n_used: np.ndarray = _G["n_used"]  # type: ignore[assignment]
    completed: np.ndarray = _G["completed"]  # type: ignore[assignment]
    coords: np.ndarray = _G["coords"]  # type: ignore[assignment]
    neighbour_idx_all: np.ndarray = _G["neighbours"]  # type: ignore[assignment]
    neighbour_dist_all: np.ndarray = _G["neighbour_distances"]  # type: ignore[assignment]
    months: np.ndarray = _G["months"]  # type: ignore[assignment]

    if completed[target_idx] == 1:
        return target_idx, {"skipped_completed": 1}, []

    fitted_by_month, variogram_rows = fit_monthly_variograms(
        target_idx=target_idx,
        observation_data=obs,
        month_numbers=months,
        coordinates_km=coords,
        neighbour_indices=neighbour_idx_all,
        config=config,
    )

    neighbours = np.asarray(neighbour_idx_all[target_idx], dtype=np.int64)
    neighbour_target_distances = np.asarray(neighbour_dist_all[target_idx], dtype=np.float64)
    valid_slots = neighbours >= 0
    neighbours = neighbours[valid_slots]
    neighbour_target_distances = neighbour_target_distances[valid_slots]

    out = np.full(obs.shape[0], np.nan, dtype=np.float32)
    codes = np.full(obs.shape[0], METHOD_MISSING, dtype=np.uint8)
    counts = np.zeros(obs.shape[0], dtype=np.uint8)

    stats = {
        "all_7_zero": 0,
        "spherical": 0,
        "exponential": 0,
        "gaussian": 0,
        "idw": 0,
        "insufficient": 0,
        "no_available_neighbour": 0,
    }

    for day_idx in range(obs.shape[0]):
        values_all = np.asarray(obs[day_idx, neighbours], dtype=np.float64)
        valid = np.isfinite(values_all) & (values_all >= 0.0)
        valid &= neighbour_target_distances <= config.maximum_interpolation_distance_km
        available_slots = np.flatnonzero(valid)
        if len(available_slots) == 0:
            stats["no_available_neighbour"] += 1
            continue

        # Neighbour list is already sorted by target distance.
        selected_slots = available_slots[: config.interpolation_neighbours]
        selected_idx = neighbours[selected_slots]
        values = values_all[selected_slots]
        target_distances = neighbour_target_distances[selected_slots]
        counts[day_idx] = np.uint8(min(len(values), 255))

        if len(values) == config.interpolation_neighbours and np.all(
            values <= config.zero_tolerance_mm
        ):
            out[day_idx] = 0.0
            codes[day_idx] = METHOD_ALL_ZERO
            stats["all_7_zero"] += 1
            continue

        if len(values) < config.minimum_interpolation_neighbours:
            codes[day_idx] = METHOD_INSUFFICIENT
            stats["insufficient"] += 1
            continue

        selected_coords = coords[selected_idx]
        nn_dist = cdist(selected_coords, selected_coords)
        month = int(months[day_idx])

        estimate: Optional[float] = None
        selected_code = METHOD_MISSING
        for fit in fitted_by_month.get(month, []):
            estimate = ordinary_kriging(
                values=values,
                neighbour_distance_matrix_km=nn_dist,
                target_distances_km=target_distances,
                fit=fit,
                maximum_daily_mm=config.maximum_daily_precipitation_mm,
            )
            if estimate is not None:
                selected_code = MODEL_METHOD_CODE[str(fit["model"])]
                stats[str(fit["model"])] += 1
                break

        if estimate is None:
            estimate = idw(values, target_distances, config.idw_power)
            if np.isfinite(estimate) and 0.0 <= estimate <= config.maximum_daily_precipitation_mm:
                selected_code = METHOD_IDW
                stats["idw"] += 1
            else:
                estimate = np.nan

        out[day_idx] = np.float32(estimate)
        codes[day_idx] = selected_code

    # Output arrays are station x day, so each worker writes one contiguous row.
    pred[target_idx, :] = out
    method[target_idx, :] = codes
    n_used[target_idx, :] = counts
    completed[target_idx] = np.uint8(1)
    pred.flush()
    method.flush()
    n_used.flush()
    completed.flush()
    return target_idx, stats, variogram_rows


# =============================================================================
# Input preparation
# =============================================================================

def parse_dates(df: pd.DataFrame) -> pd.DatetimeIndex:
    if {"Year", "Month", "Day"}.issubset(df.columns):
        return pd.DatetimeIndex(
            pd.to_datetime(
                {
                    "year": pd.to_numeric(df["Year"], errors="coerce"),
                    "month": pd.to_numeric(df["Month"], errors="coerce"),
                    "day": pd.to_numeric(df["Day"], errors="coerce"),
                },
                errors="coerce",
            )
        )
    if "Date" not in df.columns:
        raise ValueError("Input CSV must contain Date or Year/Month/Day columns")
    return pd.DatetimeIndex(pd.to_datetime(df["Date"], errors="coerce"))


def active_month_count(values: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    month_codes = dates.year.to_numpy() * 100 + dates.month.to_numpy()
    unique_months = np.unique(month_codes)
    counts = np.zeros(values.shape[1], dtype=np.int32)
    for code in unique_months:
        mask = month_codes == code
        counts += np.any(np.isfinite(values[mask, :]), axis=0)
    return counts


def prepare_workspace(config: Config) -> Tuple[Path, pd.DataFrame, pd.DatetimeIndex, List[str]]:
    output_dir = Path(config.output_dir).expanduser().resolve()
    workspace = output_dir / "workspace"
    output_dir.mkdir(parents=True, exist_ok=True)
    workspace.mkdir(parents=True, exist_ok=True)

    required = [
        workspace / "observations.npy",
        workspace / "predictions.npy",
        workspace / "method_codes.npy",
        workspace / "neighbour_counts.npy",
        workspace / "completed.npy",
        workspace / "coordinates_km.npy",
        workspace / "neighbour_indices.npy",
        workspace / "neighbour_distances_km.npy",
        workspace / "month_numbers.npy",
        workspace / "station_ids.json",
        workspace / "dates.npy",
        workspace / "selected_metadata.csv",
    ]
    if config.resume and all(p.exists() for p in required):
        metadata = pd.read_csv(workspace / "selected_metadata.csv")
        station_ids = json.loads((workspace / "station_ids.json").read_text(encoding="utf-8"))
        date_values = np.load(workspace / "dates.npy")
        dates = pd.DatetimeIndex(pd.to_datetime(date_values))
        return workspace, metadata, dates, station_ids

    print("Reading cleaned precipitation CSV...")
    data_path = Path(config.data_file).expanduser()
    metadata_path = Path(config.metadata_file).expanduser()
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    df = pd.read_csv(data_path, low_memory=False)
    dates = parse_dates(df)
    good_dates = ~dates.isna()
    if not good_dates.all():
        df = df.loc[good_dates].reset_index(drop=True)
        dates = dates[good_dates]
    if config.max_days is not None:
        df = df.iloc[: config.max_days].copy()
        dates = dates[: config.max_days]

    metadata = pd.read_csv(metadata_path, low_memory=False)
    required_meta = {"station_id", "latitude_current", "longitude_current"}
    missing = required_meta - set(metadata.columns)
    if missing:
        raise ValueError(f"Metadata is missing columns: {sorted(missing)}")

    metadata["station_id"] = metadata["station_id"].astype(str)
    metadata["latitude_current"] = pd.to_numeric(metadata["latitude_current"], errors="coerce")
    metadata["longitude_current"] = pd.to_numeric(metadata["longitude_current"], errors="coerce")
    metadata = metadata.drop_duplicates("station_id", keep="first")

    non_station_columns = {"Date", "Year", "Month", "Day"}
    data_station_columns = [c for c in df.columns if c not in non_station_columns]
    metadata_ids = set(metadata["station_id"])
    station_ids = [str(c) for c in data_station_columns if str(c) in metadata_ids]
    if not station_ids:
        raise ValueError("No station columns could be matched to metadata.station_id")

    metadata = metadata.set_index("station_id").loc[station_ids].reset_index()
    coordinate_ok = (
        metadata["latitude_current"].between(20.0, 45.0)
        & metadata["longitude_current"].between(40.0, 70.0)
    )
    metadata = metadata.loc[coordinate_ok].reset_index(drop=True)
    station_ids = metadata["station_id"].tolist()
    if config.max_stations is not None:
        metadata = metadata.iloc[: config.max_stations].copy()
        station_ids = metadata["station_id"].tolist()

    print(f"Coordinate-valid stations before 18-month check: {len(station_ids):,}")
    values = df[station_ids].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    values[(values < 0.0) | (values > config.maximum_daily_precipitation_mm)] = np.nan

    active_months = active_month_count(values, dates)
    keep = active_months >= config.minimum_active_months
    metadata["loo_active_months_recomputed"] = active_months
    removed = metadata.loc[~keep].copy()
    removed.to_csv(output_dir / "stations_removed_before_loo_under_18_months.csv", index=False)
    metadata = metadata.loc[keep].reset_index(drop=True)
    station_ids = metadata["station_id"].tolist()
    values = values[:, keep]
    print(f"Stations retained for LOO-CV: {len(station_ids):,}")

    # Project WGS84 to a local azimuthal-equidistant CRS centred on the network.
    lon0 = float(metadata["longitude_current"].median())
    lat0 = float(metadata["latitude_current"].median())
    local_crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat0:.8f} +lon_0={lon0:.8f} "
        "+datum=WGS84 +units=m +no_defs"
    )
    transformer = Transformer.from_crs("EPSG:4326", local_crs, always_xy=True)
    x_m, y_m = transformer.transform(
        metadata["longitude_current"].to_numpy(),
        metadata["latitude_current"].to_numpy(),
    )
    coordinates_km = np.column_stack([x_m, y_m]).astype(np.float64) / 1000.0

    n_stations = len(station_ids)
    k = min(config.variogram_neighbours + 1, n_stations)
    tree = cKDTree(coordinates_km)
    neighbour_distances, neighbour_indices = tree.query(coordinates_km, k=k, workers=-1)
    if k == 1:
        neighbour_distances = neighbour_distances[:, None]
        neighbour_indices = neighbour_indices[:, None]
    # Remove self (the first query result) and pad if network is small.
    neighbour_distances = neighbour_distances[:, 1:]
    neighbour_indices = neighbour_indices[:, 1:]
    n_have = neighbour_indices.shape[1]
    if n_have < config.variogram_neighbours:
        pad = config.variogram_neighbours - n_have
        neighbour_indices = np.pad(neighbour_indices, ((0, 0), (0, pad)), constant_values=-1)
        neighbour_distances = np.pad(
            neighbour_distances,
            ((0, 0), (0, pad)),
            constant_values=np.inf,
        )

    np.save(workspace / "observations.npy", values)
    np.lib.format.open_memmap(
        workspace / "predictions.npy",
        mode="w+",
        dtype=np.float32,
        shape=(n_stations, len(dates)),
    )[:] = np.nan
    np.lib.format.open_memmap(
        workspace / "method_codes.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(n_stations, len(dates)),
    )[:] = METHOD_MISSING
    np.lib.format.open_memmap(
        workspace / "neighbour_counts.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(n_stations, len(dates)),
    )[:] = 0
    np.lib.format.open_memmap(
        workspace / "completed.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(n_stations,),
    )[:] = 0
    np.save(workspace / "coordinates_km.npy", coordinates_km)
    np.save(workspace / "neighbour_indices.npy", neighbour_indices.astype(np.int32))
    np.save(workspace / "neighbour_distances_km.npy", neighbour_distances.astype(np.float32))
    np.save(workspace / "month_numbers.npy", dates.month.to_numpy(dtype=np.int8))
    np.save(workspace / "dates.npy", dates.to_numpy(dtype="datetime64[ns]"))
    (workspace / "station_ids.json").write_text(
        json.dumps(station_ids, ensure_ascii=False), encoding="utf-8"
    )
    metadata.to_csv(workspace / "selected_metadata.csv", index=False)
    (workspace / "projection.json").write_text(
        json.dumps(
            {
                "source_crs": "EPSG:4326",
                "local_crs_proj4": local_crs.to_proj4(),
                "centre_longitude": lon0,
                "centre_latitude": lat0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return workspace, metadata, dates, station_ids


# =============================================================================
# Metrics and outputs
# =============================================================================

def safe_correlation(obs: np.ndarray, pred: np.ndarray) -> float:
    if len(obs) < 3 or np.nanstd(obs) <= 1e-12 or np.nanstd(pred) <= 1e-12:
        return np.nan
    return float(np.corrcoef(obs, pred)[0, 1])


def calculate_metrics(
    obs: np.ndarray,
    pred: np.ndarray,
    wet_threshold: float,
) -> Dict[str, float]:
    valid = np.isfinite(obs) & np.isfinite(pred)
    o = obs[valid].astype(np.float64)
    p = pred[valid].astype(np.float64)
    if len(o) == 0:
        return {
            "n": 0,
            "bias_mm": np.nan,
            "mae_mm": np.nan,
            "rmse_mm": np.nan,
            "correlation": np.nan,
            "total_ratio": np.nan,
            "pod": np.nan,
            "far": np.nan,
            "csi": np.nan,
            "wet_day_rmse_mm": np.nan,
            "p95_ratio": np.nan,
            "p99_ratio": np.nan,
        }

    err = p - o
    obs_wet = o >= wet_threshold
    pred_wet = p >= wet_threshold
    hit = int(np.sum(obs_wet & pred_wet))
    miss = int(np.sum(obs_wet & ~pred_wet))
    false_alarm = int(np.sum(~obs_wet & pred_wet))

    def ratio(a: float, b: float) -> float:
        return float(a / b) if abs(b) > 1e-12 else np.nan

    wet_rmse = (
        float(np.sqrt(np.mean((p[obs_wet] - o[obs_wet]) ** 2)))
        if obs_wet.any()
        else np.nan
    )
    obs95 = float(np.quantile(o, 0.95))
    pred95 = float(np.quantile(p, 0.95))
    obs99 = float(np.quantile(o, 0.99))
    pred99 = float(np.quantile(p, 0.99))

    return {
        "n": int(len(o)),
        "bias_mm": float(np.mean(err)),
        "mae_mm": float(np.mean(np.abs(err))),
        "rmse_mm": float(np.sqrt(np.mean(err * err))),
        "correlation": safe_correlation(o, p),
        "total_ratio": ratio(float(np.sum(p)), float(np.sum(o))),
        "pod": ratio(hit, hit + miss),
        "far": ratio(false_alarm, hit + false_alarm),
        "csi": ratio(hit, hit + miss + false_alarm),
        "wet_day_rmse_mm": wet_rmse,
        "p95_ratio": ratio(pred95, obs95),
        "p99_ratio": ratio(pred99, obs99),
    }


def write_main_outputs(
    config: Config,
    workspace: Path,
    metadata: pd.DataFrame,
    dates: pd.DatetimeIndex,
    station_ids: List[str],
    variogram_rows: List[Dict[str, object]],
    processing_stats: Dict[str, int],
) -> None:
    output_dir = Path(config.output_dir).expanduser().resolve()
    obs = np.load(workspace / "observations.npy", mmap_mode="r")
    pred_station_day = np.load(workspace / "predictions.npy", mmap_mode="r")
    method_station_day = np.load(workspace / "method_codes.npy", mmap_mode="r")
    count_station_day = np.load(workspace / "neighbour_counts.npy", mmap_mode="r")

    print("Calculating station metrics...")
    metric_rows: List[Dict[str, object]] = []
    for i, sid in enumerate(station_ids):
        metrics = calculate_metrics(
            np.asarray(obs[:, i]),
            np.asarray(pred_station_day[i, :]),
            config.wet_day_threshold_mm,
        )
        metric_rows.append({"station_id": sid, **metrics})
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df = metadata.merge(metrics_df, on="station_id", how="left")
    metrics_df.to_csv(output_dir / "LOO_station_metrics.csv", index=False)

    # Stratified diagnostics are important because pre-2013 TAMAB-common stations
    # and fully reconstructed noncommon stations do not have the same provenance.
    date_periods = {
        "ALL_1990_2021": np.ones(len(dates), dtype=bool),
        "PRE_2013": dates.year.to_numpy() <= 2012,
        "SYNOPTIC_ERA_2013_2019": (dates.year.to_numpy() >= 2013) & (dates.year.to_numpy() <= 2019),
        "POST_SYNOP_2020_2021": dates.year.to_numpy() >= 2020,
    }
    station_groups = {"ALL_STATIONS": np.ones(len(station_ids), dtype=bool)}
    if "is_common_with_cleaned_tamab" in metadata.columns:
        common_flag = metadata["is_common_with_cleaned_tamab"].fillna(False).astype(bool).to_numpy()
        station_groups["TAMAB_COMMON"] = common_flag
        station_groups["NONCOMMON"] = ~common_flag

    stratified_rows: List[Dict[str, object]] = []
    for period_name, date_mask in date_periods.items():
        for group_name, station_mask in station_groups.items():
            if not np.any(date_mask) or not np.any(station_mask):
                continue
            obs_sub = np.asarray(obs[date_mask][:, station_mask], dtype=np.float32)
            pred_sub = np.asarray(pred_station_day[station_mask][:, date_mask].T, dtype=np.float32)
            stratified_rows.append({
                "period": period_name,
                "station_group": group_name,
                "station_count": int(np.sum(station_mask)),
                **calculate_metrics(
                    obs_sub.ravel(), pred_sub.ravel(), config.wet_day_threshold_mm
                ),
            })
    pd.DataFrame(stratified_rows).to_csv(
        output_dir / "LOO_period_and_station_group_metrics.csv", index=False
    )

    overall = calculate_metrics(
        np.asarray(obs).ravel(order="F"),
        np.asarray(pred_station_day).ravel(order="C"),
        config.wet_day_threshold_mm,
    )
    # Note: obs is day x station and pred is station x day. The two flattenings
    # above both traverse station-by-station.
    overall["station_count"] = len(station_ids)
    overall["date_count"] = len(dates)
    overall["date_start"] = str(dates.min().date())
    overall["date_end"] = str(dates.max().date())
    overall["method_counts"] = {
        METHOD_LABELS[int(code)]: int(np.sum(method_station_day == code))
        for code in np.unique(method_station_day)
    }
    overall["processing_stats"] = processing_stats
    (output_dir / "LOO_overall_metrics.json").write_text(
        json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if variogram_rows:
        vario_df = pd.DataFrame(variogram_rows)
        index_to_id = dict(enumerate(station_ids))
        vario_df["station_id"] = vario_df["station_index"].map(index_to_id)
        vario_df.to_csv(output_dir / "LOO_variogram_fit_summary.csv", index=False)

    print("Writing compressed HDF5 output...")
    h5_path = output_dir / "LOO_predictions_and_diagnostics.h5"
    with h5py.File(h5_path, "w") as h5:
        text_dtype = h5py.string_dtype(encoding="utf-8")
        h5.create_dataset("date", data=dates.strftime("%Y-%m-%d").to_numpy(dtype=object), dtype=text_dtype)
        h5.create_dataset("station_id", data=np.asarray(station_ids, dtype=object), dtype=text_dtype)
        h5.create_dataset(
            "observed_mm",
            data=np.asarray(obs, dtype=np.float32),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            chunks=(min(366, len(dates)), min(64, len(station_ids))),
        )
        h5.create_dataset(
            "predicted_mm",
            data=np.asarray(pred_station_day.T, dtype=np.float32),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            chunks=(min(366, len(dates)), min(64, len(station_ids))),
        )
        h5.create_dataset(
            "method_code",
            data=np.asarray(method_station_day.T, dtype=np.uint8),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            chunks=(min(366, len(dates)), min(64, len(station_ids))),
        )
        h5.create_dataset(
            "neighbour_count",
            data=np.asarray(count_station_day.T, dtype=np.uint8),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            chunks=(min(366, len(dates)), min(64, len(station_ids))),
        )
        h5.attrs["method_code_labels_json"] = json.dumps(METHOD_LABELS)
        h5.attrs["configuration_json"] = json.dumps(asdict(config))
        h5.attrs["description"] = "Leave-one-station-out daily precipitation predictions"

    print("Writing wide prediction CSV.gz...")
    prediction_csv = output_dir / "LOO_predicted_daily_precipitation.csv.gz"
    # Write in date chunks to limit peak memory.
    with open(prediction_csv, "wb") as raw_handle:
        import gzip
        with gzip.GzipFile(fileobj=raw_handle, mode="wb", compresslevel=6) as gz:
            first = True
            chunk_days = 365
            for start in range(0, len(dates), chunk_days):
                end = min(start + chunk_days, len(dates))
                chunk = pd.DataFrame(
                    np.asarray(pred_station_day[:, start:end].T),
                    columns=station_ids,
                )
                chunk.insert(0, "Date", dates[start:end].strftime("%Y-%m-%d"))
                text = chunk.to_csv(index=False, header=first, na_rep="NA")
                gz.write(text.encode("utf-8"))
                first = False

    metadata.to_csv(output_dir / "LOO_station_metadata.csv", index=False)
    (output_dir / "method_codes.json").write_text(
        json.dumps(METHOD_LABELS, indent=2), encoding="utf-8"
    )


def greedy_spatial_match(
    gauge_xy_km: np.ndarray,
    synop_xy_km: np.ndarray,
    max_distance_km: float,
) -> List[Tuple[int, int, float]]:
    tree = cKDTree(synop_xy_km)
    candidates: List[Tuple[float, int, int]] = []
    for gauge_idx, xy in enumerate(gauge_xy_km):
        synop_candidates = tree.query_ball_point(xy, r=max_distance_km)
        for synop_idx in synop_candidates:
            distance = float(np.linalg.norm(xy - synop_xy_km[synop_idx]))
            candidates.append((distance, gauge_idx, synop_idx))
    candidates.sort()
    used_gauge: set[int] = set()
    used_synop: set[int] = set()
    matches: List[Tuple[int, int, float]] = []
    for distance, gauge_idx, synop_idx in candidates:
        if gauge_idx in used_gauge or synop_idx in used_synop:
            continue
        used_gauge.add(gauge_idx)
        used_synop.add(synop_idx)
        matches.append((gauge_idx, synop_idx, distance))
    return matches


def run_synoptic_consistency_check(
    config: Config,
    workspace: Path,
    metadata: pd.DataFrame,
    dates: pd.DatetimeIndex,
    station_ids: List[str],
) -> None:
    if not config.synop_data_file or not config.synop_coordinates_file:
        return
    synop_data_path = Path(config.synop_data_file).expanduser()
    synop_coord_path = Path(config.synop_coordinates_file).expanduser()
    if not synop_data_path.exists() or not synop_coord_path.exists():
        print("Synoptic consistency check skipped: optional files not found.")
        return

    print("Running synoptic co-location consistency check...")
    synop_coord = pd.read_csv(synop_coord_path)
    required = {"Name", "Latitude", "Longitude"}
    if not required.issubset(synop_coord.columns):
        raise ValueError(f"Synoptic coordinate file requires {sorted(required)}")
    synop_coord["Latitude"] = pd.to_numeric(synop_coord["Latitude"], errors="coerce")
    synop_coord["Longitude"] = pd.to_numeric(synop_coord["Longitude"], errors="coerce")
    synop_coord = synop_coord.dropna(subset=["Latitude", "Longitude"]).reset_index(drop=True)

    projection = json.loads((workspace / "projection.json").read_text(encoding="utf-8"))
    transformer = Transformer.from_crs(
        "EPSG:4326",
        CRS.from_proj4(projection["local_crs_proj4"]),
        always_xy=True,
    )
    gx, gy = transformer.transform(
        metadata["longitude_current"].to_numpy(),
        metadata["latitude_current"].to_numpy(),
    )
    sx, sy = transformer.transform(
        synop_coord["Longitude"].to_numpy(),
        synop_coord["Latitude"].to_numpy(),
    )
    gauge_xy = np.column_stack([gx, gy]) / 1000.0
    synop_xy = np.column_stack([sx, sy]) / 1000.0
    matches = greedy_spatial_match(
        gauge_xy,
        synop_xy,
        config.synop_match_max_distance_km,
    )

    synop = pd.read_csv(synop_data_path, sep="\t", low_memory=False)
    synop_dates = parse_dates(synop)
    date_to_synop_row = {d: i for i, d in enumerate(synop_dates) if not pd.isna(d)}
    common_gauge_rows: List[int] = []
    common_synop_rows: List[int] = []
    for gauge_row, d in enumerate(dates):
        if d in date_to_synop_row:
            common_gauge_rows.append(gauge_row)
            common_synop_rows.append(date_to_synop_row[d])

    obs = np.load(workspace / "observations.npy", mmap_mode="r")
    pred = np.load(workspace / "predictions.npy", mmap_mode="r")
    rows: List[Dict[str, object]] = []
    for gauge_idx, synop_idx, distance in matches:
        synop_name = str(synop_coord.iloc[synop_idx]["Name"])
        if synop_name not in synop.columns:
            continue
        synop_values = pd.to_numeric(
            synop.iloc[common_synop_rows][synop_name], errors="coerce"
        ).to_numpy(dtype=np.float64)
        gauge_obs = np.asarray(obs[common_gauge_rows, gauge_idx], dtype=np.float64)
        gauge_pred = np.asarray(pred[gauge_idx, common_gauge_rows], dtype=np.float64)
        rows.append({
            "station_id": station_ids[gauge_idx],
            "synop_id": synop_name,
            "distance_km": distance,
            **{
                f"loo_vs_synop_{k}": v
                for k, v in calculate_metrics(
                    synop_values, gauge_pred, config.wet_day_threshold_mm
                ).items()
            },
            **{
                f"gauge_observed_vs_synop_{k}": v
                for k, v in calculate_metrics(
                    synop_values, gauge_obs, config.wet_day_threshold_mm
                ).items()
            },
        })
    pd.DataFrame(rows).to_csv(
        Path(config.output_dir).expanduser().resolve() / "LOO_synoptic_colocated_consistency.csv",
        index=False,
    )


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    config = parse_args()
    start = time.time()
    print("=" * 88)
    print("LEAVE-ONE-STATION-OUT DAILY PRECIPITATION CROSS-VALIDATION")
    print(
        f"Local monthly variogram: {config.variogram_neighbours} neighbours | "
        f"Daily interpolation: {config.interpolation_neighbours} neighbours"
    )
    print("Model priority: spherical -> exponential -> gaussian -> IDW")
    print("=" * 88)

    workspace, metadata, dates, station_ids = prepare_workspace(config)
    completed = np.load(workspace / "completed.npy", mmap_mode="r")
    pending = [i for i in range(len(station_ids)) if completed[i] == 0]
    print(f"Pending stations: {len(pending):,} / {len(station_ids):,}")

    processing_stats: Dict[str, int] = {
        "all_7_zero": 0,
        "spherical": 0,
        "exponential": 0,
        "gaussian": 0,
        "idw": 0,
        "insufficient": 0,
        "no_available_neighbour": 0,
        "skipped_completed": 0,
    }
    variogram_rows: List[Dict[str, object]] = []

    if pending:
        ctx = get_context("spawn")
        with ctx.Pool(
            processes=min(config.cores, len(pending)),
            initializer=init_worker,
            initargs=(asdict(config), str(workspace)),
            maxtasksperchild=50,
        ) as pool:
            chunksize = max(1, len(pending) // max(1, config.cores * 8))
            for done_count, (idx, stats, rows) in enumerate(
                pool.imap_unordered(process_one_station, pending, chunksize=chunksize),
                start=1,
            ):
                for key, value in stats.items():
                    processing_stats[key] = processing_stats.get(key, 0) + int(value)
                variogram_rows.extend(rows)
                if done_count % 10 == 0 or done_count == len(pending):
                    elapsed_min = (time.time() - start) / 60.0
                    rate = done_count / max(elapsed_min, 1e-9)
                    print(
                        f"{done_count:,}/{len(pending):,} stations | "
                        f"{rate:.2f} stations/min | elapsed {elapsed_min:.1f} min"
                    )

    write_main_outputs(
        config=config,
        workspace=workspace,
        metadata=metadata,
        dates=dates,
        station_ids=station_ids,
        variogram_rows=variogram_rows,
        processing_stats=processing_stats,
    )
    run_synoptic_consistency_check(config, workspace, metadata, dates, station_ids)

    summary = {
        "configuration": asdict(config),
        "stations": len(station_ids),
        "days": len(dates),
        "elapsed_minutes": (time.time() - start) / 60.0,
        "processing_stats": processing_stats,
        "important_note": (
            "The synoptic comparison is a consistency check, not fully independent "
            "validation, because synoptic data contributed to the earlier QC stage."
        ),
    }
    (Path(config.output_dir).expanduser().resolve() / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("=" * 88)
    print(f"Completed in {summary['elapsed_minutes']:.1f} minutes")
    print(f"Outputs: {config.output_dir}")
    print("=" * 88)


if __name__ == "__main__":
    main()
