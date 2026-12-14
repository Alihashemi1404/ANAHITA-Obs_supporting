#!/usr/bin/env python3
"""Precipitation step 3: temporal cross-fitting (six 6-year blocks) of the monthly occurrence threshold, log-blend weight and upper-tail factor,
and leave-one-out hybrid predictions at all stations.
"""

from __future__ import annotations
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import pandas as pd


BASE = Path(DATA_ROOT + "/precip")
NETWORK_DIR = BASE / "FINAL_PRODUCTION_PRECIPITATION_NETWORK"
BASELINE_DIR = Path(DATA_ROOT + "/precipitation_work/LOO_BASELINE")
TWO_STAGE_DIR = Path(DATA_ROOT + "/precipitation_work/TWO_STAGE")
DEFAULT_PRODUCTION_H5 = Path(DATA_ROOT + "/precipitation_work/inputs/precipitation_station_daily_1985_2020.h5")
DEFAULT_BASELINE_H5 = BASELINE_DIR / "LOO_predictions_and_diagnostics.h5"
DEFAULT_TWO_STAGE_H5 = TWO_STAGE_DIR / "two_stage_loo_predictions.h5"
DEFAULT_METADATA = Path(DATA_ROOT + "/precipitation_work/inputs/precipitation_station_metadata.csv")
DEFAULT_OUTPUT_DIR = Path(DATA_ROOT + "/precipitation_work/CROSSFIT")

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
METHODS = ["baseline_ok", "two_stage_qm", "two_stage_qm_vr", "hybrid_crossfit"]
THRESHOLDS_MM = [0.1, 1.0, 5.0, 10.0, 20.0]

DEFAULT_BLOCKS = [
    (1985, 1990),
    (1991, 1996),
    (1997, 2002),
    (2003, 2008),
    (2009, 2014),
    (2015, 2020),
]

BLEND_WEIGHTS = np.linspace(0.0, 1.0, 11, dtype=np.float64)
TAIL_FACTORS = np.array(
    [0.80, 0.90, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30],
    dtype=np.float64,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-fitted hybrid occurrence-intensity LOO experiment.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--production-h5", type=Path, default=DEFAULT_PRODUCTION_H5)
    parser.add_argument("--baseline-h5", type=Path, default=DEFAULT_BASELINE_H5)
    parser.add_argument("--two-stage-h5", type=Path, default=DEFAULT_TWO_STAGE_H5)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--wet-threshold-mm", type=float, default=0.1)
    parser.add_argument("--occurrence-bins", type=int, default=1000)
    parser.add_argument("--minimum-occurrence-pod", type=float, default=0.60)
    parser.add_argument("--minimum-frequency-bias", type=float, default=0.80)
    parser.add_argument("--maximum-frequency-bias", type=float, default=1.25)
    parser.add_argument("--minimum-intensity-hits", type=int, default=500)
    parser.add_argument("--tail-start-quantile", type=float, default=0.95)
    parser.add_argument("--tail-full-quantile", type=float, default=0.99)
    parser.add_argument("--skip-station-metrics", action="store_true")
    parser.add_argument("--restart", action="store_true")
    return parser.parse_args()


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


def safe_ratio(numerator: float, denominator: float) -> float:
    if not np.isfinite(denominator) or abs(denominator) <= 1e-12:
        return np.nan
    return float(numerator / denominator)


def heidke_skill_score(h: np.ndarray, m: np.ndarray, f: np.ndarray, c: np.ndarray) -> np.ndarray:
    numerator = 2.0 * (h * c - m * f)
    denominator = (h + m) * (m + c) + (h + f) * (f + c)
    out = np.full_like(numerator, np.nan, dtype=np.float64)
    valid = denominator > 0
    out[valid] = numerator[valid] / denominator[valid]
    return out


def occurrence_threshold_from_training(
    probability: np.ndarray,
    observed_event: np.ndarray,
    bins: int,
    minimum_pod: float,
    minimum_frequency_bias: float,
    maximum_frequency_bias: float,
) -> dict[str, float]:
    p = np.asarray(probability, dtype=np.float64).ravel()
    o = np.asarray(observed_event, dtype=bool).ravel()
    valid = np.isfinite(p)
    p = np.clip(p[valid], 0.0, 1.0)
    o = o[valid]

    if p.size == 0 or np.sum(o) == 0:
        return {
            "threshold": 0.5,
            "pod": np.nan,
            "far": np.nan,
            "csi": np.nan,
            "frequency_bias": np.nan,
            "hss": np.nan,
            "objective": np.nan,
            "selection_rule": "fallback_no_events",
        }

    bin_index = np.floor(p * bins).astype(np.int64)
    bin_index = np.clip(bin_index, 0, bins)
    total_by_bin = np.bincount(bin_index, minlength=bins + 1).astype(np.float64)
    event_by_bin = np.bincount(
        bin_index,
        weights=o.astype(np.float64),
        minlength=bins + 1,
    )

    predicted_count = np.cumsum(total_by_bin[::-1])[::-1]
    hits = np.cumsum(event_by_bin[::-1])[::-1]
    observed_count = float(np.sum(o))
    total_count = float(p.size)
    misses = observed_count - hits
    false_alarms = predicted_count - hits
    correct_negatives = total_count - hits - misses - false_alarms

    pod = np.divide(hits, hits + misses, out=np.full_like(hits, np.nan), where=(hits + misses) > 0)
    far = np.divide(false_alarms, hits + false_alarms, out=np.full_like(hits, np.nan), where=(hits + false_alarms) > 0)
    csi = np.divide(hits, hits + misses + false_alarms, out=np.full_like(hits, np.nan), where=(hits + misses + false_alarms) > 0)
    frequency_bias = np.divide(predicted_count, observed_count)
    hss = heidke_skill_score(hits, misses, false_alarms, correct_negatives)

    frequency_score = np.exp(-np.abs(np.log(np.maximum(frequency_bias, 1e-6))) / 0.35)
    objective = 0.40 * csi + 0.30 * hss + 0.20 * pod + 0.10 * frequency_score

    threshold_values = np.arange(bins + 1, dtype=np.float64) / bins
    finite = np.isfinite(objective)
    feasible = (
        finite
        & (pod >= minimum_pod)
        & (frequency_bias >= minimum_frequency_bias)
        & (frequency_bias <= maximum_frequency_bias)
    )

    if np.any(feasible):
        candidates = np.where(feasible)[0]
        chosen = candidates[np.nanargmax(objective[candidates])]
        selection_rule = "pod_and_frequency_constrained"
    else:
        relaxed = finite & (pod >= minimum_pod)
        if np.any(relaxed):
            candidates = np.where(relaxed)[0]
            chosen = candidates[np.nanargmax(objective[candidates])]
            selection_rule = "pod_constrained_frequency_relaxed"
        else:
            candidates = np.where(finite)[0]
            chosen = candidates[np.nanargmax(objective[candidates])]
            selection_rule = "fully_relaxed"

    return {
        "threshold": float(threshold_values[chosen]),
        "pod": float(pod[chosen]),
        "far": float(far[chosen]),
        "csi": float(csi[chosen]),
        "frequency_bias": float(frequency_bias[chosen]),
        "hss": float(hss[chosen]),
        "objective": float(objective[chosen]),
        "selection_rule": selection_rule,
    }


def log_blend_intensity(
    baseline: np.ndarray,
    variance_restored: np.ndarray,
    weight: float,
    wet_threshold_mm: float,
) -> np.ndarray:
    b = np.maximum(np.asarray(baseline, dtype=np.float64), wet_threshold_mm)
    vr_raw = np.asarray(variance_restored, dtype=np.float64)
    vr = np.where(vr_raw >= wet_threshold_mm, vr_raw, b)
    blended = np.expm1((1.0 - weight) * np.log1p(b) + weight * np.log1p(vr))
    return np.maximum(blended, wet_threshold_mm)


def apply_smooth_tail_factor(
    intensity: np.ndarray,
    q_start: float,
    q_full: float,
    factor: float,
) -> np.ndarray:
    x = np.asarray(intensity, dtype=np.float64)
    if (
        not np.isfinite(q_start)
        or not np.isfinite(q_full)
        or q_full <= q_start
        or not np.isfinite(factor)
    ):
        return x.copy()

    ramp = np.clip((x - q_start) / (q_full - q_start), 0.0, 1.0)
    multiplier = 1.0 + (factor - 1.0) * ramp
    return x * multiplier


def intensity_cost(observed: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    o = np.asarray(observed, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    valid = np.isfinite(o) & np.isfinite(p)
    o = o[valid]
    p = p[valid]
    n = int(o.size)

    result = {
        "n": n,
        "cost": np.inf,
        "cc": np.nan,
        "alpha": np.nan,
        "beta_std": np.nan,
        "kge_sb": np.nan,
        "rmse_mm": np.nan,
        "mae_mm": np.nan,
        "p95_ratio": np.nan,
        "p99_ratio": np.nan,
    }
    if n < 20:
        return result

    std_o = float(np.std(o, ddof=1))
    std_p = float(np.std(p, ddof=1))
    if std_o <= 1e-12 or std_p <= 1e-12:
        return result

    cc = float(np.corrcoef(o, p)[0, 1])
    if not np.isfinite(cc):
        return result

    mean_o = float(np.mean(o))
    mean_p = float(np.mean(p))
    alpha = std_p / std_o
    beta_std = (mean_p - mean_o) / std_o
    kge = 1.0 - math.sqrt((cc - 1.0) ** 2 + (alpha - 1.0) ** 2 + beta_std**2)
    rmse = float(np.sqrt(np.mean((p - o) ** 2)))
    mae = float(np.mean(np.abs(p - o)))
    q95_ratio = safe_ratio(float(np.quantile(p, 0.95)), float(np.quantile(o, 0.95)))
    q99_ratio = safe_ratio(float(np.quantile(p, 0.99)), float(np.quantile(o, 0.99)))

    log_q95 = math.log(max(q95_ratio, 1e-6)) if np.isfinite(q95_ratio) else 5.0
    log_q99 = math.log(max(q99_ratio, 1e-6)) if np.isfinite(q99_ratio) else 5.0
    normalized_rmse = rmse / std_o

    cost = (
        (1.0 - cc) ** 2
        + (alpha - 1.0) ** 2
        + beta_std**2
        + 0.35 * log_q95**2
        + 0.50 * log_q99**2
        + 0.10 * normalized_rmse**2
    )

    result.update(
        {
            "cost": float(cost),
            "cc": cc,
            "alpha": float(alpha),
            "beta_std": float(beta_std),
            "kge_sb": float(kge),
            "rmse_mm": rmse,
            "mae_mm": mae,
            "p95_ratio": q95_ratio,
            "p99_ratio": q99_ratio,
        }
    )
    return result


def tune_intensity_parameters(
    observed: np.ndarray,
    baseline: np.ndarray,
    variance_restored: np.ndarray,
    predicted_wet: np.ndarray,
    wet_threshold_mm: float,
    minimum_hits: int,
    tail_start_quantile: float,
    tail_full_quantile: float,
) -> dict[str, float]:
    o = np.asarray(observed, dtype=np.float64).ravel()
    b = np.asarray(baseline, dtype=np.float64).ravel()
    vr = np.asarray(variance_restored, dtype=np.float64).ravel()
    wet = np.asarray(predicted_wet, dtype=bool).ravel()

    hits = wet & np.isfinite(o) & np.isfinite(b) & np.isfinite(vr) & (o >= wet_threshold_mm)
    if int(np.sum(hits)) < minimum_hits:
        return {
            "blend_weight": 0.50,
            "tail_factor": 1.00,
            "tail_q_start_mm": np.nan,
            "tail_q_full_mm": np.nan,
            "training_hit_count": int(np.sum(hits)),
            "training_cost": np.nan,
            "training_kge_hits": np.nan,
            "training_p95_ratio": np.nan,
            "training_p99_ratio": np.nan,
            "selection_rule": "fallback_insufficient_hits",
        }

    o_hit = o[hits]
    b_hit = b[hits]
    vr_hit = vr[hits]

    best: dict[str, float] | None = None
    for weight in BLEND_WEIGHTS:
        base_intensity = log_blend_intensity(
            baseline=b_hit,
            variance_restored=vr_hit,
            weight=float(weight),
            wet_threshold_mm=wet_threshold_mm,
        )
        q_start = float(np.quantile(base_intensity, tail_start_quantile))
        q_full = float(np.quantile(base_intensity, tail_full_quantile))
        if q_full <= q_start:
            q_full = q_start + max(0.1, 0.01 * q_start)

        for tail_factor in TAIL_FACTORS:
            adjusted = apply_smooth_tail_factor(
                intensity=base_intensity,
                q_start=q_start,
                q_full=q_full,
                factor=float(tail_factor),
            )
            metrics = intensity_cost(o_hit, adjusted)
            candidate = {
                "blend_weight": float(weight),
                "tail_factor": float(tail_factor),
                "tail_q_start_mm": q_start,
                "tail_q_full_mm": q_full,
                "training_hit_count": int(o_hit.size),
                "training_cost": metrics["cost"],
                "training_kge_hits": metrics["kge_sb"],
                "training_p95_ratio": metrics["p95_ratio"],
                "training_p99_ratio": metrics["p99_ratio"],
                "selection_rule": "grid_search_hits",
            }
            if best is None or candidate["training_cost"] < best["training_cost"]:
                best = candidate

    assert best is not None
    return best


def apply_hybrid_month(
    probability: np.ndarray,
    baseline: np.ndarray,
    variance_restored: np.ndarray,
    occurrence_threshold: float,
    blend_weight: float,
    tail_q_start_mm: float,
    tail_q_full_mm: float,
    tail_factor: float,
    wet_threshold_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    p_occ = np.asarray(probability, dtype=np.float64)
    valid_probability = np.isfinite(p_occ)
    predicted_wet = valid_probability & (p_occ >= occurrence_threshold)

    intensity = log_blend_intensity(
        baseline=baseline,
        variance_restored=variance_restored,
        weight=blend_weight,
        wet_threshold_mm=wet_threshold_mm,
    )
    intensity = apply_smooth_tail_factor(
        intensity=intensity,
        q_start=tail_q_start_mm,
        q_full=tail_q_full_mm,
        factor=tail_factor,
    )
    prediction = np.where(predicted_wet, intensity, 0.0)
    prediction[~np.isfinite(baseline)] = np.nan
    return prediction.astype(np.float32), predicted_wet.astype(np.uint8)


def read_inputs(
    production_h5_path: Path,
    baseline_h5_path: Path,
    two_stage_h5_path: Path,
    metadata_path: Path,
) -> tuple[pd.DatetimeIndex, list[str], np.ndarray, dict[str, np.ndarray], pd.DataFrame]:
    for path in [production_h5_path, baseline_h5_path, two_stage_h5_path, metadata_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    with h5py.File(production_h5_path, "r") as h5:
        source_dates = pd.DatetimeIndex(
            pd.to_datetime(decode_text(h5["date"][:]), errors="raise")
        )
        station_ids = [x.strip() for x in decode_text(h5["station_id"][:])]
        source_observed = np.asarray(h5["precipitation_mm"][:], dtype=np.float32)
    date_mask = (source_dates >= EXPECTED_START) & (source_dates <= EXPECTED_END)
    dates = source_dates[date_mask]
    observed = source_observed[date_mask, :]
    observed[observed <= -900.0] = np.nan

    if len(station_ids) != EXPECTED_STATIONS or len(dates) != EXPECTED_DAYS:
        raise ValueError("Unexpected final-network dimensions.")
    if observed.shape != (EXPECTED_DAYS, EXPECTED_STATIONS):
        raise ValueError(f"Unexpected observation shape: {observed.shape}")
    if not dates.equals(pd.date_range(EXPECTED_START, EXPECTED_END, freq="D")):
        raise ValueError("Unexpected date sequence.")

    with h5py.File(baseline_h5_path, "r") as h5:
        baseline_source_dates = pd.DatetimeIndex(
            pd.to_datetime(decode_text(h5["date"][:]), errors="raise")
        )
        baseline_ids = [x.strip() for x in decode_text(h5["station_id"][:])]
        baseline_source = np.asarray(h5["predicted_mm"][:], dtype=np.float32)
        baseline_observed_source = np.asarray(h5["observed_mm"][:], dtype=np.float32)
    baseline_date_mask = (
        (baseline_source_dates >= EXPECTED_START)
        & (baseline_source_dates <= EXPECTED_END)
    )
    baseline_dates = baseline_source_dates[baseline_date_mask]
    baseline = baseline_source[baseline_date_mask, :]
    baseline_observed = baseline_observed_source[baseline_date_mask, :]
    baseline[baseline <= -900.0] = np.nan
    baseline_observed[baseline_observed <= -900.0] = np.nan

    if not baseline_dates.equals(dates) or baseline_ids != station_ids:
        raise ValueError("Baseline axes differ from production axes after the 1990-2019 cutoff.")
    same_nan = np.isnan(observed) == np.isnan(baseline_observed)
    finite = np.isfinite(observed) & np.isfinite(baseline_observed)
    close = np.ones_like(same_nan, dtype=bool)
    close[finite] = np.isclose(observed[finite], baseline_observed[finite], atol=1e-6, rtol=0.0)
    if not np.all(same_nan & close):
        raise ValueError("Baseline observed values differ from production observations.")

    with h5py.File(two_stage_h5_path, "r") as h5:
        two_dates = pd.DatetimeIndex(pd.to_datetime(decode_text(h5["date"][:]), errors="raise"))
        two_ids = [x.strip() for x in decode_text(h5["station_id"][:])]
        completed = np.asarray(h5["completed_station"][:], dtype=np.uint8)
        probability = np.asarray(h5["wet_probability"][:], dtype=np.float32)
        qm = np.asarray(h5["predicted_two_stage_qm"][:], dtype=np.float32)
        qm_vr = np.asarray(h5["predicted_two_stage_qm_vr"][:], dtype=np.float32)
    if not two_dates.equals(dates) or two_ids != station_ids:
        raise ValueError("Two-stage axes differ from production axes.")
    if not np.all(completed == 1):
        raise ValueError(f"Two-stage predictions incomplete: {int(np.sum(completed))}/{len(completed)}")

    metadata = pd.read_csv(metadata_path, low_memory=False)
    if "station_id" not in metadata.columns:
        raise KeyError("Metadata has no station_id column.")
    metadata["station_id"] = metadata["station_id"].astype("string").str.strip()
    if set(metadata["station_id"]) != set(station_ids):
        raise ValueError("Metadata station set differs from HDF5 station set.")
    metadata = metadata.set_index("station_id").reindex(station_ids).reset_index()

    methods = {
        "baseline_ok": baseline,
        "two_stage_qm": qm,
        "two_stage_qm_vr": qm_vr,
        "wet_probability": probability,
    }
    return dates, station_ids, observed, methods, metadata


def block_labels(dates: pd.DatetimeIndex) -> tuple[np.ndarray, list[dict[str, Any]]]:
    years = dates.year.to_numpy(dtype=np.int16)
    labels = np.full(len(dates), -1, dtype=np.int16)
    table: list[dict[str, Any]] = []
    for block_id, (start_year, end_year) in enumerate(DEFAULT_BLOCKS):
        mask = (years >= start_year) & (years <= end_year)
        labels[mask] = block_id
        table.append(
            {
                "block_id": block_id,
                "start_year": start_year,
                "end_year": end_year,
                "date_count": int(np.sum(mask)),
            }
        )
    if np.any(labels < 0):
        missing_years = sorted(set(years[labels < 0].tolist()))
        raise ValueError(f"Dates outside defined temporal blocks: {missing_years}")
    return labels, table


def initialise_output_h5(
    path: Path,
    dates: pd.DatetimeIndex,
    station_ids: list[str],
    restart: bool,
) -> None:
    if restart and path.exists():
        path.unlink()
    if path.exists():
        with h5py.File(path, "r") as h5:
            required = {
                "station_id",
                "predicted_hybrid_mm",
                "predicted_wet_hybrid",
                "completed_block_month",
                "occurrence_threshold",
                "occurrence_training_pod",
                "occurrence_training_far",
                "occurrence_training_csi",
                "occurrence_training_frequency_bias",
                "occurrence_training_hss",
                "occurrence_training_objective",
                "blend_weight",
                "tail_factor",
                "tail_q_start_mm",
                "tail_q_full_mm",
                "intensity_training_hit_count",
                "intensity_training_cost",
                "intensity_training_kge_hits",
                "intensity_training_p95_ratio",
                "intensity_training_p99_ratio",
            }
            missing = sorted(required - set(h5.keys()))
            if missing:
                raise ValueError(
                    f"Existing hybrid HDF5 is incompatible; missing {missing}. Use --restart."
                )
            if decode_text(h5["station_id"][:]) != station_ids:
                raise ValueError("Existing hybrid HDF5 station order differs. Use --restart.")
        return

    with h5py.File(path, "w") as h5:
        h5.attrs["description"] = "Cross-fitted hybrid LOO precipitation predictions."
        h5.create_dataset("date", data=encode_text(dates.strftime("%Y-%m-%d")))
        h5.create_dataset("station_id", data=encode_text(station_ids))
        h5.create_dataset(
            "predicted_hybrid_mm",
            shape=(len(dates), len(station_ids)),
            dtype="f4",
            chunks=(min(512, len(dates)), 1),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            fillvalue=np.nan,
        )
        h5.create_dataset(
            "predicted_wet_hybrid",
            shape=(len(dates), len(station_ids)),
            dtype="u1",
            chunks=(min(512, len(dates)), 1),
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            fillvalue=255,
        )
        parameter_shape = (len(DEFAULT_BLOCKS), 12)
        h5.create_dataset("completed_block_month", data=np.zeros(parameter_shape, dtype=np.uint8))
        parameter_names = [
            "occurrence_threshold",
            "occurrence_training_pod",
            "occurrence_training_far",
            "occurrence_training_csi",
            "occurrence_training_frequency_bias",
            "occurrence_training_hss",
            "occurrence_training_objective",
            "blend_weight",
            "tail_factor",
            "tail_q_start_mm",
            "tail_q_full_mm",
            "intensity_training_hit_count",
            "intensity_training_cost",
            "intensity_training_kge_hits",
            "intensity_training_p95_ratio",
            "intensity_training_p99_ratio",
        ]
        for name in parameter_names:
            h5.create_dataset(
                name,
                data=np.full(parameter_shape, np.nan, dtype=np.float64),
            )


def build_crossfitted_hybrid(
    output_h5_path: Path,
    dates: pd.DatetimeIndex,
    observed: np.ndarray,
    methods: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> pd.DataFrame:
    labels, block_table = block_labels(dates)
    month_array = dates.month.to_numpy(dtype=np.int8)
    parameter_rows: list[dict[str, Any]] = []

    baseline = methods["baseline_ok"]
    qm_vr = methods["two_stage_qm_vr"]
    probability = methods["wet_probability"]

    with h5py.File(output_h5_path, "r+") as out:
        completed = np.asarray(out["completed_block_month"][:], dtype=np.uint8)

        for block in block_table:
            block_id = int(block["block_id"])
            for month in range(1, 13):
                if completed[block_id, month - 1] == 1:
                    print(f"Using checkpoint: block={block_id}, month={month:02d}")
                    continue

                train_rows = (labels != block_id) & (month_array == month)
                test_rows = (labels == block_id) & (month_array == month)

                train_observed = observed[train_rows, :]
                train_probability = probability[train_rows, :]
                train_event = train_observed >= args.wet_threshold_mm

                occurrence = occurrence_threshold_from_training(
                    probability=train_probability,
                    observed_event=train_event,
                    bins=args.occurrence_bins,
                    minimum_pod=args.minimum_occurrence_pod,
                    minimum_frequency_bias=args.minimum_frequency_bias,
                    maximum_frequency_bias=args.maximum_frequency_bias,
                )
                occurrence_threshold = float(occurrence["threshold"])
                train_predicted_wet = np.isfinite(train_probability) & (
                    train_probability >= occurrence_threshold
                )

                intensity = tune_intensity_parameters(
                    observed=train_observed,
                    baseline=baseline[train_rows, :],
                    variance_restored=qm_vr[train_rows, :],
                    predicted_wet=train_predicted_wet,
                    wet_threshold_mm=args.wet_threshold_mm,
                    minimum_hits=args.minimum_intensity_hits,
                    tail_start_quantile=args.tail_start_quantile,
                    tail_full_quantile=args.tail_full_quantile,
                )

                test_prediction, test_wet = apply_hybrid_month(
                    probability=probability[test_rows, :],
                    baseline=baseline[test_rows, :],
                    variance_restored=qm_vr[test_rows, :],
                    occurrence_threshold=occurrence_threshold,
                    blend_weight=float(intensity["blend_weight"]),
                    tail_q_start_mm=float(intensity["tail_q_start_mm"]),
                    tail_q_full_mm=float(intensity["tail_q_full_mm"]),
                    tail_factor=float(intensity["tail_factor"]),
                    wet_threshold_mm=args.wet_threshold_mm,
                )

                test_index = np.where(test_rows)[0]
                out["predicted_hybrid_mm"][test_index, :] = test_prediction
                out["predicted_wet_hybrid"][test_index, :] = test_wet
                out["occurrence_threshold"][block_id, month - 1] = occurrence_threshold
                out["occurrence_training_pod"][block_id, month - 1] = occurrence["pod"]
                out["occurrence_training_far"][block_id, month - 1] = occurrence["far"]
                out["occurrence_training_csi"][block_id, month - 1] = occurrence["csi"]
                out["occurrence_training_frequency_bias"][block_id, month - 1] = occurrence["frequency_bias"]
                out["occurrence_training_hss"][block_id, month - 1] = occurrence["hss"]
                out["occurrence_training_objective"][block_id, month - 1] = occurrence["objective"]
                out["blend_weight"][block_id, month - 1] = intensity["blend_weight"]
                out["tail_factor"][block_id, month - 1] = intensity["tail_factor"]
                out["tail_q_start_mm"][block_id, month - 1] = intensity["tail_q_start_mm"]
                out["tail_q_full_mm"][block_id, month - 1] = intensity["tail_q_full_mm"]
                out["intensity_training_hit_count"][block_id, month - 1] = intensity["training_hit_count"]
                out["intensity_training_cost"][block_id, month - 1] = intensity["training_cost"]
                out["intensity_training_kge_hits"][block_id, month - 1] = intensity["training_kge_hits"]
                out["intensity_training_p95_ratio"][block_id, month - 1] = intensity["training_p95_ratio"]
                out["intensity_training_p99_ratio"][block_id, month - 1] = intensity["training_p99_ratio"]
                out["completed_block_month"][block_id, month - 1] = 1
                out.flush()

                row = {
                    **block,
                    "month": month,
                    "training_date_count": int(np.sum(train_rows)),
                    "test_date_count": int(np.sum(test_rows)),
                    "occurrence_threshold": occurrence_threshold,
                    "occurrence_training_pod": occurrence["pod"],
                    "occurrence_training_far": occurrence["far"],
                    "occurrence_training_csi": occurrence["csi"],
                    "occurrence_training_frequency_bias": occurrence["frequency_bias"],
                    "occurrence_training_hss": occurrence["hss"],
                    "occurrence_training_objective": occurrence["objective"],
                    "occurrence_selection_rule": occurrence["selection_rule"],
                    **intensity,
                }
                parameter_rows.append(row)
                print(
                    f"Completed block={block_id} ({block['start_year']}-{block['end_year']}), "
                    f"month={month:02d}, threshold={occurrence_threshold:.3f}, "
                    f"blend={float(intensity['blend_weight']):.2f}, "
                    f"tail={float(intensity['tail_factor']):.2f}"
                )

    # Reconstruct the complete parameter table from the checkpoint HDF5 so
    # interrupted and resumed runs retain every selected parameter.
    complete_rows: list[dict[str, Any]] = []
    with h5py.File(output_h5_path, "r") as out:
        completed = np.asarray(out["completed_block_month"][:], dtype=np.uint8)
        for block in block_table:
            block_id = int(block["block_id"])
            for month in range(1, 13):
                if completed[block_id, month - 1] != 1:
                    continue
                complete_rows.append(
                    {
                        **block,
                        "month": month,
                        "training_date_count": int(np.sum((labels != block_id) & (month_array == month))),
                        "test_date_count": int(np.sum((labels == block_id) & (month_array == month))),
                        "occurrence_threshold": float(out["occurrence_threshold"][block_id, month - 1]),
                        "occurrence_training_pod": float(out["occurrence_training_pod"][block_id, month - 1]),
                        "occurrence_training_far": float(out["occurrence_training_far"][block_id, month - 1]),
                        "occurrence_training_csi": float(out["occurrence_training_csi"][block_id, month - 1]),
                        "occurrence_training_frequency_bias": float(out["occurrence_training_frequency_bias"][block_id, month - 1]),
                        "occurrence_training_hss": float(out["occurrence_training_hss"][block_id, month - 1]),
                        "occurrence_training_objective": float(out["occurrence_training_objective"][block_id, month - 1]),
                        "blend_weight": float(out["blend_weight"][block_id, month - 1]),
                        "tail_factor": float(out["tail_factor"][block_id, month - 1]),
                        "tail_q_start_mm": float(out["tail_q_start_mm"][block_id, month - 1]),
                        "tail_q_full_mm": float(out["tail_q_full_mm"][block_id, month - 1]),
                        "training_hit_count": int(round(float(out["intensity_training_hit_count"][block_id, month - 1]))),
                        "training_cost": float(out["intensity_training_cost"][block_id, month - 1]),
                        "training_kge_hits": float(out["intensity_training_kge_hits"][block_id, month - 1]),
                        "training_p95_ratio": float(out["intensity_training_p95_ratio"][block_id, month - 1]),
                        "training_p99_ratio": float(out["intensity_training_p99_ratio"][block_id, month - 1]),
                    }
                )
    return pd.DataFrame(complete_rows)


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
        raise ValueError(f"Unknown continuous mode: {mode}")

    o = o[valid]
    p = p[valid]
    n = int(o.size)
    result = {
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
        result["p95_ratio"] = safe_ratio(float(np.quantile(p, 0.95)), float(np.quantile(o, 0.95)))
        result["p99_ratio"] = safe_ratio(float(np.quantile(p, 0.99)), float(np.quantile(o, 0.99)))

    if n >= 3 and np.isfinite(std_o) and np.isfinite(std_p) and std_o >= 0.1 and std_p > 1e-12:
        cc = float(np.corrcoef(o, p)[0, 1])
        if np.isfinite(cc):
            alpha = std_p / std_o
            beta_std = (mean_p - mean_o) / std_o
            kge = 1.0 - math.sqrt((cc - 1.0) ** 2 + (alpha - 1.0) ** 2 + beta_std**2)
            result.update(
                {
                    "cc": cc,
                    "alpha": float(alpha),
                    "beta_std": float(beta_std),
                    "kge_sb": float(kge),
                }
            )
    return result


def categorical_metrics(observed: np.ndarray, predicted: np.ndarray, threshold_mm: float) -> dict[str, Any]:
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
    random_hits = ((hits + misses) * (hits + false_alarms) / n) if n > 0 else np.nan
    ets = safe_ratio(hits - random_hits, hits + misses + false_alarms - random_hits)
    denominator_hss = (
        (hits + misses) * (misses + correct_negatives)
        + (hits + false_alarms) * (false_alarms + correct_negatives)
    )
    hss = safe_ratio(2.0 * (hits * correct_negatives - misses * false_alarms), denominator_hss)

    return {
        "n": n,
        "threshold_mm": threshold_mm,
        "observed_event_count": hits + misses,
        "predicted_event_count": hits + false_alarms,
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
    }


def load_hybrid_predictions(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as h5:
        completed = np.asarray(h5["completed_block_month"][:], dtype=np.uint8)
        if not np.all(completed == 1):
            raise RuntimeError(
                f"Hybrid prediction checkpoint incomplete: {int(np.sum(completed))}/{completed.size} block-months."
            )
        hybrid = np.asarray(h5["predicted_hybrid_mm"][:], dtype=np.float32)
    return hybrid


def evaluate(
    output_dir: Path,
    dates: pd.DatetimeIndex,
    station_ids: list[str],
    observed: np.ndarray,
    methods: dict[str, np.ndarray],
    metadata: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    month_array = dates.month.to_numpy(dtype=np.int8)
    network_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []

    for method in METHODS:
        predicted = methods[method]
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
                        **continuous_metrics(o, p, args.wet_threshold_mm, mode),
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

    network = pd.DataFrame(network_rows)
    thresholds = pd.DataFrame(threshold_rows)
    network_path = output_dir / "hybrid_comparison_network_seasonal.csv"
    threshold_path = output_dir / "hybrid_comparison_threshold_metrics.csv"
    network.to_csv(network_path, index=False)
    thresholds.to_csv(threshold_path, index=False)

    station_path = output_dir / "hybrid_comparison_station_season_metrics.csv"
    if not args.skip_station_metrics:
        rows: list[dict[str, Any]] = []
        for method in METHODS:
            predicted = methods[method]
            for season in SEASON_ORDER:
                date_mask = np.isin(month_array, SEASONS[season])
                for station_index, station_id in enumerate(station_ids):
                    o = observed[date_mask, station_index]
                    p = predicted[date_mask, station_index]
                    all_metrics = continuous_metrics(o, p, args.wet_threshold_mm, "all_days")
                    wet_metrics = continuous_metrics(o, p, args.wet_threshold_mm, "observed_wet_days_only")
                    hit_metrics = continuous_metrics(o, p, args.wet_threshold_mm, "hits_only")
                    rows.append(
                        {
                            "station_id": station_id,
                            "method": method,
                            "season": season,
                            **all_metrics,
                            **{f"wet_{k}": v for k, v in wet_metrics.items()},
                            **{f"hit_{k}": v for k, v in hit_metrics.items()},
                        }
                    )
                print(f"Station metrics completed: {method} {season}")
        station_metrics = pd.DataFrame(rows)
        station_metrics = metadata.merge(station_metrics, on="station_id", how="right", validate="one_to_many")
        station_metrics.to_csv(station_path, index=False)

    summary_path = output_dir / "hybrid_comparison_summary.txt"
    json_path = output_dir / "hybrid_comparison_summary.json"
    lines = [
        "CROSSFITTED HYBRID LOO COMPARISON",
        "=" * 108,
        "",
        "KEY NETWORK METRICS",
    ]

    for season in ["ALL", "JJA"]:
        lines.extend(["", season, "-" * 108])
        for mode in ["all_days", "observed_wet_days_only", "hits_only"]:
            lines.append(mode)
            subset = network[(network["season"] == season) & (network["mode"] == mode)]
            for _, row in subset.iterrows():
                lines.append(
                    f"  {row['method']}: CC={row['cc']:.6f}, RMSE={row['rmse_mm']:.6f}, "
                    f"MAE={row['mae_mm']:.6f}, Bias={row['bias_mm']:.6f}, Alpha={row['alpha']:.6f}, "
                    f"KGE_SB={row['kge_sb']:.6f}, TotalRatio={row['total_ratio']:.6f}, "
                    f"P95Ratio={row['p95_ratio']:.6f}, P99Ratio={row['p99_ratio']:.6f}"
                )

    lines.extend(["", "OCCURRENCE AT 0.1 MM", "-" * 108])
    occurrence = thresholds[(thresholds["threshold_mm"] == 0.1) & thresholds["season"].isin(["ALL", "JJA"])]
    for season in ["ALL", "JJA"]:
        lines.append(season)
        for _, row in occurrence[occurrence["season"] == season].iterrows():
            lines.append(
                f"  {row['method']}: POD={row['pod']:.6f}, FAR={row['far']:.6f}, CSI={row['csi']:.6f}, "
                f"FrequencyBias={row['frequency_bias']:.6f}, ETS={row['ets']:.6f}, HSS={row['hss']:.6f}"
            )

    lines.extend(
        [
            "",
            "OUTPUTS",
            f"- {network_path}",
            f"- {threshold_path}",
            f"- {summary_path}",
            f"- {json_path}",
        ]
    )
    if not args.skip_station_metrics:
        lines.append(f"- {station_path}")
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "analysis": "Cross-fitted hybrid LOO comparison",
        "methods": METHODS,
        "temporal_blocks": [
            {"block_id": i, "start_year": start, "end_year": end}
            for i, (start, end) in enumerate(DEFAULT_BLOCKS)
        ],
        "occurrence_tuning": {
            "minimum_pod": args.minimum_occurrence_pod,
            "minimum_frequency_bias": args.minimum_frequency_bias,
            "maximum_frequency_bias": args.maximum_frequency_bias,
        },
        "intensity_tuning": {
            "blend_weights": BLEND_WEIGHTS.tolist(),
            "tail_factors": TAIL_FACTORS.tolist(),
            "tail_start_quantile": args.tail_start_quantile,
            "tail_full_quantile": args.tail_full_quantile,
        },
        "key_metrics": network[
            network["season"].isin(["ALL", "JJA"])
            & network["mode"].isin(["all_days", "observed_wet_days_only", "hits_only"])
        ].to_dict(orient="records"),
        "occurrence_0.1_mm": occurrence.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8")

    print("=" * 88)
    print("HYBRID EVALUATION COMPLETED")
    print(f"Network comparison   : {network_path}")
    print(f"Threshold comparison : {threshold_path}")
    if not args.skip_station_metrics:
        print(f"Station comparison   : {station_path}")
    print(f"Summary              : {summary_path}")
    print("=" * 88)


def main() -> int:
    args = parse_args()
    production_h5_path = args.production_h5.expanduser().resolve()
    baseline_h5_path = args.baseline_h5.expanduser().resolve()
    two_stage_h5_path = args.two_stage_h5.expanduser().resolve()
    metadata_path = args.metadata.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    output_h5_path = output_dir / "hybrid_crossfitted_predictions.h5"
    parameter_path = output_dir / "hybrid_crossfit_parameters.csv"
    config_path = output_dir / "hybrid_run_configuration.json"

    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config["temporal_blocks"] = DEFAULT_BLOCKS
    config["blend_weights"] = BLEND_WEIGHTS.tolist()
    config["tail_factors"] = TAIL_FACTORS.tolist()
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("=" * 88)
    print("CROSSFITTED HYBRID LOO EXPERIMENT")
    print("=" * 88)
    print(f"Production HDF5 : {production_h5_path}")
    print(f"Baseline HDF5   : {baseline_h5_path}")
    print(f"Two-stage HDF5  : {two_stage_h5_path}")
    print(f"Metadata        : {metadata_path}")
    print(f"Output          : {output_dir}")
    print()

    dates, station_ids, observed, methods, metadata = read_inputs(
        production_h5_path,
        baseline_h5_path,
        two_stage_h5_path,
        metadata_path,
    )
    print(f"Stations : {len(station_ids):,}")
    print(f"Days     : {len(dates):,}")
    print(f"Period   : {dates.min().date()} to {dates.max().date()}")
    print("Input integrity: PASS")
    print()

    initialise_output_h5(output_h5_path, dates, station_ids, args.restart)
    parameter_rows = build_crossfitted_hybrid(
        output_h5_path=output_h5_path,
        dates=dates,
        observed=observed,
        methods=methods,
        args=args,
    )

    if not parameter_rows.empty:
        parameter_rows = parameter_rows.sort_values(["block_id", "month"])
        parameter_rows.to_csv(parameter_path, index=False)

    methods["hybrid_crossfit"] = load_hybrid_predictions(output_h5_path)
    evaluate(
        output_dir=output_dir,
        dates=dates,
        station_ids=station_ids,
        observed=observed,
        methods=methods,
        metadata=metadata,
        args=args,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
