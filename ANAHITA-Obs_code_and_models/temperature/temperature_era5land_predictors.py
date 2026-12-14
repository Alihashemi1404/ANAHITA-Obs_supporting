#!/usr/bin/env python3
"""ERA5-Land predictor construction and gridded inference functions of the temperature residual models:
nan-aware bilinear sampling, observation day D-1 16:00 UTC to D 15:00 UTC, radiation deaccumulation, day/night split,
Bolton (1980) humidity, 60 dynamic predictors; terrain predictors; Tmin terrain constraint. Used as a module by the scripts below.
"""

from __future__ import annotations
import os
DATA_ROOT = os.environ.get("ANAHITA_DATA_ROOT", "/path/to/ANAHITA_inputs")  # single configurable root of all inputs and outputs

import argparse
import gc
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset

from catboost import CatBoostRegressor

from eccodes import (
    codes_grib_new_from_file,
    codes_get,
    codes_get_array,
    codes_get_values,
    codes_release,
)

import rasterio
from scipy.ndimage import label as connected_component_label
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling


# =============================================================================
# LOCKED FEATURE ORDER
# =============================================================================

DYNAMIC_FEATURES = [
    "doy_sin",
    "doy_cos",
    "daylight_hours",
    "night_hours",
    "era5_tmax",
    "era5_tmin",
    "era5_tmean",
    "era5_dtr",
    "t2m_day_mean",
    "t2m_night_mean",
    "dewpoint_mean",
    "dewpoint_min",
    "dewpoint_max",
    "dewpoint_day_mean",
    "dewpoint_night_mean",
    "dewpoint_depression_mean",
    "dewpoint_depression_day_mean",
    "dewpoint_depression_night_mean",
    "rh_mean",
    "rh_min",
    "rh_max",
    "rh_day_mean",
    "rh_night_mean",
    "vpd_mean",
    "vpd_max",
    "vpd_day_mean",
    "vpd_night_mean",
    "skin_tmax",
    "skin_tmin",
    "skin_tmean",
    "skin_dtr",
    "skin_day_mean",
    "skin_night_mean",
    "wind_mean",
    "wind_max",
    "wind_day_mean",
    "wind_night_mean",
    "u10_mean",
    "v10_mean",
    "solar_daily_mj",
    "solar_day_mj",
    "solar_day_mean_wm2",
    "solar_peak_wm2",
    "thermal_daily_mj",
    "thermal_mean_wm2",
    "thermal_day_mj",
    "thermal_night_mj",
    "thermal_day_mean_wm2",
    "thermal_night_mean_wm2",
    "soil_moisture_mean",
    "soil_moisture_min",
    "soil_moisture_max",
    "snow_cover_mean",
    "snow_cover_max",
    "swe_mean",
    "swe_max",
    "albedo_mean",
    "albedo_day_mean",
    "pressure_mean_pa",
    "pressure_range_pa",
]

TOPO_FEATURES = [
    "elevation_1km_m",
    "era5land_elevation_m",
    "dem1km_minus_era5land_elevation_m",
    "slope_deg",
    "northness",
    "eastness",
    "tpi_5km_m",
    "relief_5km_m",
    "elev_sd_5km_m",
    "tpi_15km_m",
    "relief_15km_m",
    "elev_sd_15km_m",
    "tpi_30km_m",
    "relief_30km_m",
    "elev_sd_30km_m",
]

FEATURES = DYNAMIC_FEATURES + TOPO_FEATURES

if len(DYNAMIC_FEATURES) != 60:
    raise RuntimeError(f"Expected 60 dynamic predictors, got {len(DYNAMIC_FEATURES)}")

if len(TOPO_FEATURES) != 15:
    raise RuntimeError(f"Expected 15 topographic predictors, got {len(TOPO_FEATURES)}")

if len(FEATURES) != 75:
    raise RuntimeError(f"Expected 75 predictors, got {len(FEATURES)}")


# =============================================================================
# RAW VARIABLE NAMES
# =============================================================================

SHORT_TO_VAR = {
    "2d": "d2m",
    "2t": "t2m",
    "skt": "skt",
    "snowc": "snowc",
    "sd": "sd",
    "swvl1": "swvl1",
    "fal": "fal",
    "ssrd": "ssrd",
    "strd": "strd",
    "10u": "u10",
    "10v": "v10",
    "sp": "sp",
}

NONRAD_VARS = [
    "t2m",
    "d2m",
    "skt",
    "snowc",
    "sd",
    "swvl1",
    "fal",
    "u10",
    "v10",
    "sp",
]

RAD_VARS = ["ssrd", "strd"]


# =============================================================================
# GENERAL UTILITIES
# =============================================================================

def H(title: str) -> None:
    print("\n" + "=" * 120)
    print(title)
    print("=" * 120)


def detect_root() -> Path:
    candidates = [
        Path("/content/gdrive/MyDrive/Iran_data"),
        Path(DATA_ROOT + ""),
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Google Drive root not found. Mount Drive at /content/gdrive or /content/drive."
    )


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(block_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def parse_grib_datetime(date_value, time_value) -> pd.Timestamp:
    d = int(date_value)
    t = int(time_value)
    return pd.Timestamp(
        year=d // 10000,
        month=(d // 100) % 100,
        day=d % 100,
        hour=t // 100,
        minute=t % 100,
    )


def locate_grid_template(root: Path, explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"--grid-template does not exist: {p}")
        return p

    env = os.environ.get("IRAN_PRECIP_TEMPLATE")
    if env:
        p = Path(env)
        if p.exists():
            return p

    direct_candidates = [
        Path("/content/Iran_Precip_0p04deg_1990.nc"),
        root / "Iran_Precip_0p04deg_1990.nc",
    ]

    for p in direct_candidates:
        if p.exists():
            return p

    # Search only outside known massive/raw-data trees.
    skip_top = {"ERA5_Land", "temperature", "topography"}
    target_name = "Iran_Precip_0p04deg_1990.nc"

    try:
        for current_root, dirs, files in os.walk(
            root,
            topdown=True,
            onerror=lambda e: None,
        ):
            if Path(current_root) == root:
                dirs[:] = [d for d in dirs if d not in skip_top]

            if target_name in files:
                return Path(current_root) / target_name
    except OSError:
        pass

    raise FileNotFoundError(
        "Could not locate Iran_Precip_0p04deg_1990.nc.\n"
        "Upload it to /content/ or run with:\n"
        "  --grid-template /full/path/to/Iran_Precip_0p04deg_1990.nc"
    )


def infer_precip_variable(ds: xr.Dataset) -> str:
    candidates = []
    for name, da in ds.data_vars.items():
        dims = set(da.dims)
        if {"time", "latitude", "longitude"}.issubset(dims):
            candidates.append(name)

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one time-lat-lon precipitation variable; found {candidates}"
        )

    return candidates[0]


def load_canonical_grid(template_file: Path):
    H("CANONICAL 0.04-DEGREE GRID")

    ds = xr.open_dataset(template_file, mask_and_scale=True)

    try:
        if "latitude" not in ds.coords or "longitude" not in ds.coords:
            raise RuntimeError("Template must contain latitude and longitude coordinates.")

        lat = np.asarray(ds["latitude"].values, dtype=np.float64)
        lon = np.asarray(ds["longitude"].values, dtype=np.float64)

        pvar = infer_precip_variable(ds)
        first = np.asarray(ds[pvar].isel(time=0).values)

        mask = np.isfinite(first)

    finally:
        ds.close()

    print("Template:", template_file)
    print("Latitude :", len(lat), lat[0], "->", lat[-1])
    print("Longitude:", len(lon), lon[0], "->", lon[-1])
    print("Iran cells:", int(mask.sum()))

    if len(lat) != 370:
        raise RuntimeError(f"Expected 370 latitude cells, got {len(lat)}")
    if len(lon) != 484:
        raise RuntimeError(f"Expected 484 longitude cells, got {len(lon)}")
    if int(mask.sum()) != 97_569:
        raise RuntimeError(
            f"Expected 97,569 Iran cells from canonical precipitation mask, got {int(mask.sum())}"
        )

    expected = {
        "lat0": 39.82,
        "lat1": 25.06,
        "lon0": 44.02,
        "lon1": 63.34,
        "dlat": -0.04,
        "dlon": 0.04,
    }

    checks = [
        np.isclose(lat[0], expected["lat0"], atol=1e-10),
        np.isclose(lat[-1], expected["lat1"], atol=1e-10),
        np.isclose(lon[0], expected["lon0"], atol=1e-10),
        np.isclose(lon[-1], expected["lon1"], atol=1e-10),
        np.allclose(np.diff(lat), expected["dlat"], atol=1e-10),
        np.allclose(np.diff(lon), expected["dlon"], atol=1e-10),
    ]

    if not all(checks):
        raise RuntimeError("Canonical precipitation-grid coordinate checks failed.")

    rr, cc = np.where(mask)
    valid_lat = lat[rr]
    valid_lon = lon[cc]

    print("Canonical grid checks: PASS")

    return lat, lon, mask, rr, cc, valid_lat, valid_lon


# =============================================================================
# REGULAR-GRID BILINEAR SAMPLER
# =============================================================================

class BilinearSampler:
    """
    Missing-aware regular-grid bilinear sampler.

    Locked coastal policy:
    1) >=1 valid source neighbour:
         bilinear interpolation using only valid neighbours, followed by
         renormalization of the remaining weights.
    2) zero valid source neighbours, but the target-mask component has other
       ERA5-Land-supported 0.04-degree cells:
         copy from the nearest supported TARGET cell within the same connected
         component of the canonical Iran mask.
    3) target-mask component has no ERA5-Land support at all:
         leave as NaN.

    The fallback map is constructed once from the first retained GRIB message.
    """

    def __init__(
        self,
        source_lat,
        source_lon,
        target_lat,
        target_lon,
        target_component_labels=None,
    ):
        source_lat = np.asarray(source_lat, dtype=np.float64)
        source_lon = np.asarray(source_lon, dtype=np.float64)
        target_lat = np.asarray(target_lat, dtype=np.float64)
        target_lon = np.asarray(target_lon, dtype=np.float64)

        if target_component_labels is None:
            target_component_labels_arr = None
        else:
            target_component_labels_arr = np.asarray(
                target_component_labels,
                dtype=np.int32,
            )
            if not (
                target_lat.shape
                == target_lon.shape
                == target_component_labels_arr.shape
            ):
                raise RuntimeError(
                    'Target coordinate/component arrays must have identical shape.'
                )

        self.target_lat = target_lat
        self.target_lon = target_lon
        self.target_component_labels = target_component_labels_arr

        self.flip_lat = source_lat[0] > source_lat[-1]
        self.flip_lon = source_lon[0] > source_lon[-1]

        if self.flip_lat:
            source_lat = source_lat[::-1]
        if self.flip_lon:
            source_lon = source_lon[::-1]

        if (
            target_lat.min() < source_lat.min()
            or target_lat.max() > source_lat.max()
            or target_lon.min() < source_lon.min()
            or target_lon.max() > source_lon.max()
        ):
            raise RuntimeError('Target grid extends beyond source regular grid.')

        iy1 = np.clip(
            np.searchsorted(source_lat, target_lat, side='right'),
            1,
            len(source_lat) - 1,
        )
        ix1 = np.clip(
            np.searchsorted(source_lon, target_lon, side='right'),
            1,
            len(source_lon) - 1,
        )

        iy0 = iy1 - 1
        ix0 = ix1 - 1

        y0 = source_lat[iy0]
        y1 = source_lat[iy1]
        x0 = source_lon[ix0]
        x1 = source_lon[ix1]

        wy = (target_lat - y0) / (y1 - y0)
        wx = (target_lon - x0) / (x1 - x0)

        self.iy0 = iy0
        self.iy1 = iy1
        self.ix0 = ix0
        self.ix1 = ix1

        self.weights = np.column_stack([
            (1.0 - wy) * (1.0 - wx),
            (1.0 - wy) * wx,
            wy * (1.0 - wx),
            wy * wx,
        ])

        self.fallback_donor = None
        self.structural_supported = None
        self.n_structural_zero = None
        self.n_component_fallback = None
        self.n_unsupported = None

    @staticmethod
    def _haversine_km(lat1, lon1, lat2, lon2):
        r = 6371.0088
        p1 = np.radians(lat1)
        p2 = np.radians(lat2)
        dp = p2 - p1
        dl = np.radians(lon2 - lon1)
        a = (
            np.sin(dp / 2.0) ** 2
            + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
        )
        return 2.0 * r * np.arcsin(np.sqrt(a))

    def _orient(self, field2d):
        a = np.asarray(field2d, dtype=np.float64)
        if self.flip_lat:
            a = a[::-1, :]
        if self.flip_lon:
            a = a[:, ::-1]
        return a

    def _neighbor_values(self, oriented):
        return np.column_stack([
            oriented[self.iy0, self.ix0],
            oriented[self.iy0, self.ix1],
            oriented[self.iy1, self.ix0],
            oriented[self.iy1, self.ix1],
        ])

    def _valid_neighbors(self, vals, missing_value):
        valid = np.isfinite(vals)
        if missing_value is not None and np.isfinite(missing_value):
            valid &= vals != float(missing_value)
        return valid

    def _configure_fallback(self, structural_supported):
        if self.target_component_labels is None:
            raise RuntimeError(
                'Component fallback requested without target_component_labels.'
            )

        structural_supported = np.asarray(structural_supported, dtype=bool)
        self.structural_supported = structural_supported.copy()

        donor = np.full(len(structural_supported), -1, dtype=np.int64)
        zero_idx = np.where(~structural_supported)[0]

        for k in zero_idx:
            lab = self.target_component_labels[k]
            candidates = np.where(
                structural_supported & (self.target_component_labels == lab)
            )[0]
            if len(candidates) == 0:
                continue

            dist = self._haversine_km(
                self.target_lat[k],
                self.target_lon[k],
                self.target_lat[candidates],
                self.target_lon[candidates],
            )
            donor[k] = candidates[int(np.argmin(dist))]

        self.fallback_donor = donor
        self.n_structural_zero = int(len(zero_idx))
        self.n_component_fallback = int(np.sum(donor >= 0))
        self.n_unsupported = int(np.sum((~structural_supported) & (donor < 0)))

        print(
            'ERA5-Land target-support policy: '
            f'structural_zero={self.n_structural_zero}, '
            f'same_component_fallback={self.n_component_fallback}, '
            f'unsupported={self.n_unsupported}'
        )

        if (
            self.n_structural_zero != 28
            or self.n_component_fallback != 16
            or self.n_unsupported != 12
        ):
            raise RuntimeError(
                'Coastal support counts differ from the audited January 2010 policy '
                '(expected 28 structural-zero, 16 same-component fallback, 12 unsupported).'
            )

    def sample(self, field2d, missing_value=None):
        a = self._orient(field2d)
        vals = self._neighbor_values(a)
        valid = self._valid_neighbors(vals, missing_value)

        valid_weights = np.where(valid, self.weights, 0.0)
        weighted_values = np.where(valid, vals * self.weights, 0.0)
        wsum = valid_weights.sum(axis=1)

        out = np.full(len(self.target_lat), np.nan, dtype=np.float64)
        ok = wsum > 0.0
        out[ok] = weighted_values[ok].sum(axis=1) / wsum[ok]

        # Coastal/component fallback is active only for ERA5-Land hourly
        # sampling, where target component labels are explicitly supplied.
        # Static regular-grid fields (e.g. geopotential) use ordinary
        # missing-aware bilinear interpolation without component fallback.
        if self.target_component_labels is not None:
            if self.fallback_donor is None:
                self._configure_fallback(ok)

            target_idx = np.where(self.fallback_donor >= 0)[0]
            donor_idx = self.fallback_donor[target_idx]
            donor_values = out[donor_idx]
            donor_ok = np.isfinite(donor_values)
            out[target_idx[donor_ok]] = donor_values[donor_ok]

        return out


def make_grib_sampler(
    gid,
    target_lat,
    target_lon,
    target_component_labels,
):
    ni = int(codes_get(gid, 'Ni'))
    nj = int(codes_get(gid, 'Nj'))

    lats = np.asarray(
        codes_get_array(gid, 'latitudes'),
        dtype=np.float64,
    ).reshape(nj, ni)

    lons = np.asarray(
        codes_get_array(gid, 'longitudes'),
        dtype=np.float64,
    ).reshape(nj, ni)

    source_lat = lats[:, 0]
    source_lon = lons[0, :]

    if not np.allclose(lats, source_lat[:, None], atol=1e-8):
        raise RuntimeError('ERA5-Land latitude grid is not regular.')
    if not np.allclose(lons, source_lon[None, :], atol=1e-8):
        raise RuntimeError('ERA5-Land longitude grid is not regular.')

    sampler = BilinearSampler(
        source_lat,
        source_lon,
        target_lat,
        target_lon,
        target_component_labels,
    )

    return sampler, nj, ni


# =============================================================================
# TOPOGRAPHIC / STATIC PREDICTORS
# =============================================================================

def terrain_source(root: Path) -> Path:
    buffered = (
        root
        / "topography"
        / "terrain_predictors_buffer30km"
        / "Iran_terrain_predictors_1km_LCC_buffer30km.tif"
    )

    standard = (
        root
        / "topography"
        / "terrain_predictors"
        / "Iran_terrain_predictors_1km_LCC.tif"
    )

    if buffered.exists():
        return buffered
    if standard.exists():
        return standard

    raise FileNotFoundError(
        "Could not find the 13-band terrain predictor raster."
    )


def target_transform(lat, lon):
    dy = abs(float(lat[1] - lat[0]))
    dx = abs(float(lon[1] - lon[0]))

    return from_origin(
        float(lon[0] - dx / 2.0),
        float(lat[0] + dy / 2.0),
        dx,
        dy,
    )


def build_static_predictors(
    root: Path,
    lat,
    lon,
    mask,
    rr,
    cc,
    valid_lat,
    valid_lon,
):
    H("BUILD 15 STATIC TOPOGRAPHIC PREDICTORS")

    terrain_file = terrain_source(root)

    geo_file = (
        root
        / "ERA5_Land"
        / "statics"
        / "geo.area-subset.43.65.24.40.nc"
    )

    if not geo_file.exists():
        raise FileNotFoundError(geo_file)

    known_terrain_names = [
        "elevation_1km_m",
        "slope_deg",
        "northness",
        "eastness",
        "tpi_5km_m",
        "relief_5km_m",
        "elev_sd_5km_m",
        "tpi_15km_m",
        "relief_15km_m",
        "elev_sd_15km_m",
        "tpi_30km_m",
        "relief_30km_m",
        "elev_sd_30km_m",
    ]

    static_full = {}

    dst_transform = target_transform(lat, lon)
    dst_crs = "EPSG:4326"
    dst_shape = (len(lat), len(lon))

    print("Terrain:", terrain_file)

    with rasterio.open(terrain_file) as src:
        if src.count != 13:
            raise RuntimeError(
                f"Expected 13 terrain bands, found {src.count}"
            )

        descriptions = list(src.descriptions)

        if all(
            d is not None and str(d).strip()
            for d in descriptions
        ):
            names = [str(d).strip() for d in descriptions]
            if names != known_terrain_names:
                print("Raster band descriptions differ from locked order.")
                print("Using locked band order after count check.")
                names = known_terrain_names
        else:
            names = known_terrain_names

        for band_index, name in enumerate(names, start=1):
            dst = np.full(dst_shape, np.nan, dtype=np.float32)

            reproject(
                source=rasterio.band(src, band_index),
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )

            dst[~mask] = np.nan
            static_full[name] = dst

            inside = dst[mask]
            print(
                f"{name:35s} finite_inside={np.isfinite(inside).mean():.8f} "
                f"min={np.nanmin(inside):.3f} max={np.nanmax(inside):.3f}"
            )

    # ERA5-Land geopotential -> elevation
    print("ERA5 geopotential:", geo_file)

    zds = xr.open_dataset(geo_file)

    try:
        if "z" not in zds:
            raise RuntimeError("Static geopotential file does not contain variable 'z'.")

        z = np.asarray(zds["z"].squeeze().values, dtype=np.float64)
        zlat = np.asarray(zds["latitude"].values, dtype=np.float64)
        zlon = np.asarray(zds["longitude"].values, dtype=np.float64)

    finally:
        zds.close()

    z_sampler = BilinearSampler(
        zlat,
        zlon,
        valid_lat,
        valid_lon,
    )

    z_valid = z_sampler.sample(z)
    era5_elev_valid = (z_valid / 9.80665).astype(np.float32)

    era5_elev_full = np.full(mask.shape, np.nan, dtype=np.float32)
    era5_elev_full[rr, cc] = era5_elev_valid

    static_full["era5land_elevation_m"] = era5_elev_full

    mismatch = (
        static_full["elevation_1km_m"]
        - static_full["era5land_elevation_m"]
    ).astype(np.float32)

    mismatch[~mask] = np.nan
    static_full["dem1km_minus_era5land_elevation_m"] = mismatch

    # Enforce exact locked feature order.
    missing = [f for f in TOPO_FEATURES if f not in static_full]
    if missing:
        raise RuntimeError(f"Missing static predictors: {missing}")

    static_valid = {
        f: np.asarray(static_full[f][rr, cc], dtype=np.float32)
        for f in TOPO_FEATURES
    }

    print("\nStatic feature completeness inside Iran:")
    for f in TOPO_FEATURES:
        frac = float(np.isfinite(static_valid[f]).mean())
        print(f"  {f:40s} {frac:.8f}")

    return static_full, static_valid, terrain_file, geo_file


# =============================================================================
# EXACT DAILY AGGREGATION HELPERS
# =============================================================================

def finite_mean(x):
    with np.errstate(invalid="ignore"):
        return np.nanmean(x, axis=0)


def finite_min(x):
    with np.errstate(invalid="ignore"):
        return np.nanmin(x, axis=0)


def finite_max(x):
    with np.errstate(invalid="ignore"):
        return np.nanmax(x, axis=0)


def masked_mean(x, mask):
    with np.errstate(invalid="ignore"):
        return np.nanmean(
            np.where(mask, x, np.nan),
            axis=0,
        )


def masked_sum(x, mask):
    z = np.where(mask, x, np.nan)
    n = np.sum(np.isfinite(z), axis=0)
    s = np.nansum(z, axis=0)
    return np.where(n > 0, s, np.nan)


def bolton_es_kpa(tc):
    tc = np.asarray(tc)
    return np.float32(0.6112) * np.exp(
        np.float32(17.67) * tc
        / (tc + np.float32(243.5))
    )


# =============================================================================
# GRIB -> TARGET-GRID HOURLY MEMMAP
# =============================================================================

def decode_to_memmaps(
    files,
    wanted_vars,
    times,
    target_lat,
    target_lon,
    target_component_labels,
    tempdir: Path,
    prefix: str,
):
    """
    Decode requested variables at exact target times, bilinearly sample to
    canonical 0.04-degree Iran cells, then cast to float32.

    Returns:
        arrays[var] -> np.memmap-compatible .npy array (time, n_cells)
    """
    ntime = len(times)
    ncells = len(target_lat)

    arrays = {}
    seen = {}

    for var in wanted_vars:
        path = tempdir / f"{prefix}_{var}.npy"

        mm = np.lib.format.open_memmap(
            path,
            mode="w+",
            dtype=np.float32,
            shape=(ntime, ncells),
        )
        mm[:] = np.nan
        arrays[var] = mm
        seen[var] = np.zeros(ntime, dtype=bool)

    time_to_index = {
        pd.Timestamp(t): i
        for i, t in enumerate(times)
    }

    wanted = set(wanted_vars)

    sampler = None
    nj = ni = None

    for fp in files:
        print("Reading:", fp.name)

        with open(fp, "rb") as f:
            while True:
                gid = codes_grib_new_from_file(f)

                if gid is None:
                    break

                try:
                    short = str(codes_get(gid, "shortName"))

                    if short not in SHORT_TO_VAR:
                        continue

                    var = SHORT_TO_VAR[short]

                    if var not in wanted:
                        continue

                    vt = parse_grib_datetime(
                        codes_get(gid, "validityDate"),
                        codes_get(gid, "validityTime"),
                    )

                    idx = time_to_index.get(vt)

                    if idx is None:
                        continue

                    if sampler is None:
                        sampler, nj, ni = make_grib_sampler(
                            gid,
                            target_lat,
                            target_lon,
                            target_component_labels,
                        )

                        print(
                            f"ERA5 grid: Nj={nj}, Ni={ni}; "
                            f"target Iran cells={ncells}"
                        )

                    values = np.asarray(
                        codes_get_values(gid),
                        dtype=np.float64,
                    ).reshape(nj, ni)

                    try:
                        missing_value = float(codes_get(gid, "missingValue"))
                    except Exception:
                        missing_value = np.nan

                    # CRITICAL: missing-aware interpolation / audited fallback
                    # first, then canonical float32 cast.
                    sampled = sampler.sample(
                        values,
                        missing_value=missing_value,
                    ).astype(np.float32)

                    if seen[var][idx]:
                        existing = np.asarray(arrays[var][idx], dtype=np.float32)

                        if not np.allclose(
                            existing,
                            sampled,
                            atol=0.0,
                            rtol=0.0,
                            equal_nan=True,
                        ):
                            raise RuntimeError(
                                f"Conflicting duplicate GRIB message: {var} {vt}"
                            )
                    else:
                        arrays[var][idx, :] = sampled
                        seen[var][idx] = True

                finally:
                    codes_release(gid)

    for var in wanted_vars:
        nseen = int(seen[var].sum())

        print(
            f"{var:8s}: retained {nseen}/{ntime} hourly fields"
        )

        if nseen != ntime:
            missing_times = [
                str(times[i])
                for i in np.where(~seen[var])[0][:20]
            ]

            raise RuntimeError(
                f"{var}: missing {ntime - nseen} required hours. "
                f"Examples: {missing_times}"
            )

        arrays[var].flush()

    return arrays


# =============================================================================
# RADIATION PASS
# =============================================================================

def build_radiation_features(
    grib_files,
    target_lat,
    target_lon,
    target_component_labels,
    tempdir: Path,
):
    H("PASS 1 | RADIATION + DAY/NIGHT MASK")

    # Precursor 15 UTC is required for the first 16 UTC deaccumulation.
    rad_times = pd.date_range(
        "2009-12-31 15:00",
        "2010-01-31 15:00",
        freq="h",
    )

    target_times = rad_times[1:]

    if len(target_times) != 31 * 24:
        raise RuntimeError("Unexpected target-hour count.")

    arrays = decode_to_memmaps(
        files=grib_files,
        wanted_vars=RAD_VARS,
        times=rad_times,
        target_lat=target_lat,
        target_lon=target_lon,
        target_component_labels=target_component_labels,
        tempdir=tempdir,
        prefix="rad_acc",
    )

    ssrd = arrays["ssrd"]
    strd = arrays["strd"]

    # Deaccumulate IN PLACE, backwards, preserving previous accumulated values.
    for i in range(len(rad_times) - 1, 0, -1):
        t = rad_times[i]

        if t.hour == 1:
            # Step 1 is already a one-hour accumulation.
            continue

        ssrd[i, :] = ssrd[i, :] - ssrd[i - 1, :]
        strd[i, :] = strd[i, :] - strd[i - 1, :]

    ssrd.flush()
    strd.flush()

    # Store masks because all non-radiation day/night features need them.
    day_mm = np.lib.format.open_memmap(
        tempdir / "day_mask.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(31 * 24, len(target_lat)),
    )

    valid_mm = np.lib.format.open_memmap(
        tempdir / "solar_valid_mask.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(31 * 24, len(target_lat)),
    )

    radiation_daily = {
        name: np.full(
            (31, len(target_lat)),
            np.nan,
            dtype=np.float32,
        )
        for name in [
            "daylight_hours",
            "night_hours",
            "solar_daily_mj",
            "solar_day_mj",
            "solar_day_mean_wm2",
            "solar_peak_wm2",
            "thermal_daily_mj",
            "thermal_mean_wm2",
            "thermal_day_mj",
            "thermal_night_mj",
            "thermal_day_mean_wm2",
            "thermal_night_mean_wm2",
        ]
    }

    for day_i in range(31):
        sl = slice(
            1 + day_i * 24,
            1 + (day_i + 1) * 24,
        )

        SW = np.asarray(ssrd[sl, :], dtype=np.float32)
        LW = np.asarray(strd[sl, :], dtype=np.float32)

        valid = np.isfinite(SW)
        day = valid & (SW > np.float32(0.0))
        night = valid & (SW <= np.float32(0.0))

        out_sl = slice(day_i * 24, (day_i + 1) * 24)
        day_mm[out_sl, :] = day.astype(np.uint8)
        valid_mm[out_sl, :] = valid.astype(np.uint8)

        SW_W = SW / np.float32(3600.0)
        LW_W = LW / np.float32(3600.0)

        # solar_daily_mj clips negative float32 deaccumulation artifacts to zero.
        SW_CLIP = np.where(
            np.isfinite(SW),
            np.maximum(SW, np.float32(0.0)),
            np.nan,
        ).astype(np.float32)

        radiation_daily["daylight_hours"][day_i] = (
            np.sum(day, axis=0).astype(np.float32)
        )

        radiation_daily["night_hours"][day_i] = (
            np.sum(night, axis=0).astype(np.float32)
        )

        radiation_daily["solar_daily_mj"][day_i] = (
            np.nansum(SW_CLIP, axis=0) / np.float32(1e6)
        )

        radiation_daily["solar_day_mj"][day_i] = (
            masked_sum(SW, day) / np.float32(1e6)
        )

        radiation_daily["solar_day_mean_wm2"][day_i] = (
            masked_mean(SW_W, day)
        )

        radiation_daily["solar_peak_wm2"][day_i] = finite_max(SW_W)

        radiation_daily["thermal_daily_mj"][day_i] = (
            np.nansum(LW, axis=0) / np.float32(1e6)
        )

        radiation_daily["thermal_mean_wm2"][day_i] = finite_mean(LW_W)

        radiation_daily["thermal_day_mj"][day_i] = (
            masked_sum(LW, day) / np.float32(1e6)
        )

        radiation_daily["thermal_night_mj"][day_i] = (
            masked_sum(LW, night) / np.float32(1e6)
        )

        radiation_daily["thermal_day_mean_wm2"][day_i] = (
            masked_mean(LW_W, day)
        )

        radiation_daily["thermal_night_mean_wm2"][day_i] = (
            masked_mean(LW_W, night)
        )

    day_mm.flush()
    valid_mm.flush()

    # Radiation accumulated arrays are no longer required.
    del arrays
    del ssrd
    del strd
    gc.collect()

    for p in tempdir.glob("rad_acc_*.npy"):
        try:
            p.unlink()
        except OSError:
            pass

    print("Radiation/day-night feature pass: COMPLETE")

    return target_times, day_mm, valid_mm, radiation_daily


# =============================================================================
# NON-RADIATION PASS
# =============================================================================

def build_nonrad_hourly(
    grib_files,
    target_times,
    target_lat,
    target_lon,
    target_component_labels,
    tempdir: Path,
):
    H("PASS 2 | NON-RADIATION HOURLY TARGET-GRID VALUES")

    arrays = decode_to_memmaps(
        files=grib_files,
        wanted_vars=NONRAD_VARS,
        times=target_times,
        target_lat=target_lat,
        target_lon=target_lon,
        target_component_labels=target_component_labels,
        tempdir=tempdir,
        prefix="hourly",
    )

    print("Non-radiation hourly interpolation: COMPLETE")

    return arrays


# =============================================================================
# MODELS
# =============================================================================

def load_models(root: Path):
    H("LOAD FROZEN PRODUCTION MODELS")

    model_dir = (
        root
        / "temperature"
        / "downscaling_004"
        / "final_production_models_1990_2016"
    )

    tmax_file = (
        model_dir
        / "FINAL_PRODUCTION_TMAX_CATBOOST_1990_2016.cbm"
    )

    tmin_file = (
        model_dir
        / "FINAL_PRODUCTION_TMIN_RIDGE_1990_2016.joblib"
    )

    if not tmax_file.exists():
        raise FileNotFoundError(tmax_file)
    if not tmin_file.exists():
        raise FileNotFoundError(tmin_file)

    tmax_model = CatBoostRegressor()
    tmax_model.load_model(str(tmax_file))

    ridge_bundle = joblib.load(tmin_file)

    # -------------------------------------------------------------------------
    # SCIKIT-LEARN SIMPLEIMPUTER COMPATIBILITY GUARD
    # -------------------------------------------------------------------------
    # The frozen Tmin Ridge bundle was serialized with an older scikit-learn
    # attribute `_fill_dtype`, while older serialized SimpleImputer objects
    # contain `_fit_dtype` instead. Reconstructing `_fill_dtype` from
    # statistics, scaler parameters, Ridge coefficients, or feature order.
    # It only restores the private compatibility attribute required by the
    # newer transform implementation.
    imputer = ridge_bundle.get("imputer") if isinstance(ridge_bundle, dict) else None

    if imputer is None:
        raise RuntimeError("Frozen Tmin Ridge bundle does not contain an imputer.")

    if not hasattr(imputer, "_fill_dtype"):
        if not hasattr(imputer, "_fit_dtype"):
            raise RuntimeError(
                "Frozen Tmin SimpleImputer has neither _fill_dtype nor _fit_dtype; "
                "cannot apply the audited compatibility repair."
            )

        imputer._fill_dtype = imputer._fit_dtype
        print(
            "Applied frozen SimpleImputer compatibility repair: "
            "_fill_dtype <- _fit_dtype"
        )

    required_keys = {
        "features",
        "imputer",
        "scaler",
        "model",
    }

    if not required_keys.issubset(ridge_bundle):
        raise RuntimeError(
            f"Unexpected Ridge bundle. Keys: {sorted(ridge_bundle.keys())}"
        )

    if list(ridge_bundle["features"]) != FEATURES:
        raise RuntimeError(
            "Ridge model feature order does not match locked 75-feature order."
        )

    cb_names = list(tmax_model.feature_names_)

    if cb_names and cb_names != FEATURES:
        raise RuntimeError(
            "CatBoost feature order/names do not match locked 75-feature order."
        )

    print("Tmax:", tmax_file)
    print("Tmin:", tmin_file)
    print("Feature order: PASS (75 predictors)")

    hashes = {
        "tmax_model_sha256": sha256_file(tmax_file),
        "tmin_model_sha256": sha256_file(tmin_file),
    }

    return (
        tmax_model,
        ridge_bundle,
        tmax_file,
        tmin_file,
        hashes,
    )


# =============================================================================
# ONE-DAY FEATURE BUILD + INFERENCE
# =============================================================================

def build_dynamic_day(
    day_i: int,
    hourly,
    day_mm,
    valid_mm,
    radiation_daily,
):
    sl = slice(day_i * 24, (day_i + 1) * 24)

    T_K = np.asarray(hourly["t2m"][sl, :], dtype=np.float32)
    TD_K = np.asarray(hourly["d2m"][sl, :], dtype=np.float32)
    SK_K = np.asarray(hourly["skt"][sl, :], dtype=np.float32)

    T = T_K - np.float32(273.15)
    TD = TD_K - np.float32(273.15)
    SK = SK_K - np.float32(273.15)

    SNC = np.asarray(hourly["snowc"][sl, :], dtype=np.float32)
    SD = np.asarray(hourly["sd"][sl, :], dtype=np.float32)
    SM = np.asarray(hourly["swvl1"][sl, :], dtype=np.float32)
    ALB = np.asarray(hourly["fal"][sl, :], dtype=np.float32)
    U = np.asarray(hourly["u10"][sl, :], dtype=np.float32)
    V = np.asarray(hourly["v10"][sl, :], dtype=np.float32)
    P = np.asarray(hourly["sp"][sl, :], dtype=np.float32)

    day = np.asarray(day_mm[sl, :], dtype=bool)
    solar_valid = np.asarray(valid_mm[sl, :], dtype=bool)
    night = solar_valid & ~day

    DP = T - TD
    WIND = np.sqrt(U * U + V * V)

    es = bolton_es_kpa(T)
    ea = bolton_es_kpa(TD)

    RH = np.clip(
        np.float32(100.0) * ea / es,
        np.float32(0.0),
        np.float32(100.0),
    )

    VPD = np.maximum(
        es - ea,
        np.float32(0.0),
    )

    date = pd.Timestamp("2010-01-01") + pd.Timedelta(days=day_i)
    doy = float(date.dayofyear)
    angle = 2.0 * np.pi * doy / 365.25

    ncells = T.shape[1]

    f = {
        "doy_sin": np.full(ncells, np.sin(angle), dtype=np.float32),
        "doy_cos": np.full(ncells, np.cos(angle), dtype=np.float32),

        "daylight_hours": radiation_daily["daylight_hours"][day_i],
        "night_hours": radiation_daily["night_hours"][day_i],

        "era5_tmax": finite_max(T),
        "era5_tmin": finite_min(T),
        "era5_tmean": finite_mean(T),
        "era5_dtr": finite_max(T) - finite_min(T),

        "t2m_day_mean": masked_mean(T, day),
        "t2m_night_mean": masked_mean(T, night),

        "dewpoint_mean": finite_mean(TD),
        "dewpoint_min": finite_min(TD),
        "dewpoint_max": finite_max(TD),
        "dewpoint_day_mean": masked_mean(TD, day),
        "dewpoint_night_mean": masked_mean(TD, night),

        "dewpoint_depression_mean": finite_mean(DP),
        "dewpoint_depression_day_mean": masked_mean(DP, day),
        "dewpoint_depression_night_mean": masked_mean(DP, night),

        "rh_mean": finite_mean(RH),
        "rh_min": finite_min(RH),
        "rh_max": finite_max(RH),
        "rh_day_mean": masked_mean(RH, day),
        "rh_night_mean": masked_mean(RH, night),

        "vpd_mean": finite_mean(VPD),
        "vpd_max": finite_max(VPD),
        "vpd_day_mean": masked_mean(VPD, day),
        "vpd_night_mean": masked_mean(VPD, night),

        "skin_tmax": finite_max(SK),
        "skin_tmin": finite_min(SK),
        "skin_tmean": finite_mean(SK),
        "skin_dtr": finite_max(SK) - finite_min(SK),
        "skin_day_mean": masked_mean(SK, day),
        "skin_night_mean": masked_mean(SK, night),

        "wind_mean": finite_mean(WIND),
        "wind_max": finite_max(WIND),
        "wind_day_mean": masked_mean(WIND, day),
        "wind_night_mean": masked_mean(WIND, night),

        "u10_mean": finite_mean(U),
        "v10_mean": finite_mean(V),

        "solar_daily_mj": radiation_daily["solar_daily_mj"][day_i],
        "solar_day_mj": radiation_daily["solar_day_mj"][day_i],
        "solar_day_mean_wm2": radiation_daily["solar_day_mean_wm2"][day_i],
        "solar_peak_wm2": radiation_daily["solar_peak_wm2"][day_i],

        "thermal_daily_mj": radiation_daily["thermal_daily_mj"][day_i],
        "thermal_mean_wm2": radiation_daily["thermal_mean_wm2"][day_i],
        "thermal_day_mj": radiation_daily["thermal_day_mj"][day_i],
        "thermal_night_mj": radiation_daily["thermal_night_mj"][day_i],
        "thermal_day_mean_wm2": radiation_daily["thermal_day_mean_wm2"][day_i],
        "thermal_night_mean_wm2": radiation_daily["thermal_night_mean_wm2"][day_i],

        "soil_moisture_mean": finite_mean(SM),
        "soil_moisture_min": finite_min(SM),
        "soil_moisture_max": finite_max(SM),

        "snow_cover_mean": finite_mean(SNC),
        "snow_cover_max": finite_max(SNC),

        "swe_mean": finite_mean(SD),
        "swe_max": finite_max(SD),

        "albedo_mean": finite_mean(ALB),
        "albedo_day_mean": masked_mean(ALB, day),

        "pressure_mean_pa": finite_mean(P),
        "pressure_range_pa": finite_max(P) - finite_min(P),
    }

    missing = [name for name in DYNAMIC_FEATURES if name not in f]
    if missing:
        raise RuntimeError(f"Missing dynamic features: {missing}")

    return f


def predict_month(
    lat,
    lon,
    mask,
    rr,
    cc,
    static_valid,
    hourly,
    day_mm,
    valid_mm,
    radiation_daily,
    tmax_model,
    ridge_bundle,
    diagnostic_dir,
):
    H("FROZEN MODEL INFERENCE | JANUARY 2010")

    nlat = len(lat)
    nlon = len(lon)
    ncells = len(rr)

    dates = pd.date_range(
        "2010-01-01",
        "2010-01-31",
        freq="D",
    )

    tmax_grid = np.full(
        (31, nlat, nlon),
        np.nan,
        dtype=np.float32,
    )

    tmin_grid = np.full(
        (31, nlat, nlon),
        np.nan,
        dtype=np.float32,
    )

    qc_rows = []

    diagnostic_dir = Path(diagnostic_dir)
    diagnostic_dir.mkdir(parents=True, exist_ok=True)

    crossing_frames = []
    crossing_z_frames = []
    daily_decomp_rows = []

    ridge_coef = np.asarray(
        ridge_bundle["model"].coef_,
        dtype=np.float64,
    ).reshape(-1)

    ridge_intercept = float(
        np.asarray(ridge_bundle["model"].intercept_).reshape(-1)[0]
        if np.asarray(ridge_bundle["model"].intercept_).ndim
        else ridge_bundle["model"].intercept_
    )

    feature_array = np.asarray(FEATURES, dtype=object)
    static_index = np.asarray(
        [FEATURES.index(f) for f in TOPO_FEATURES],
        dtype=int,
    )
    dynamic_index = np.asarray(
        [FEATURES.index(f) for f in DYNAMIC_FEATURES],
        dtype=int,
    )

    for day_i, date in enumerate(dates):
        dynamic = build_dynamic_day(
            day_i,
            hourly,
            day_mm,
            valid_mm,
            radiation_daily,
        )

        columns = {}

        for feature in FEATURES:
            if feature in dynamic:
                arr = dynamic[feature]
            else:
                arr = static_valid[feature]

            arr = np.asarray(arr, dtype=np.float32)

            if arr.shape != (ncells,):
                raise RuntimeError(
                    f"{feature}: expected shape {(ncells,)}, got {arr.shape}"
                )

            columns[feature] = arr

        X = pd.DataFrame(
            columns,
            columns=FEATURES,
        ).astype(np.float32)

        # CatBoost residual prediction
        residual_tmax = np.asarray(
            tmax_model.predict(X),
            dtype=np.float32,
        )

        # Ridge residual prediction with frozen preprocessing.
        X_imp = ridge_bundle["imputer"].transform(X)
        X_std = ridge_bundle["scaler"].transform(X_imp)

        residual_tmin = np.asarray(
            ridge_bundle["model"].predict(X_std),
            dtype=np.float32,
        )

        raw_tmax = np.asarray(dynamic["era5_tmax"], dtype=np.float32)
        raw_tmin = np.asarray(dynamic["era5_tmin"], dtype=np.float32)

        corrected_tmax = raw_tmax + residual_tmax
        corrected_tmin = raw_tmin + residual_tmin

        day_tmax = np.full((nlat, nlon), np.nan, dtype=np.float32)
        day_tmin = np.full((nlat, nlon), np.nan, dtype=np.float32)

        day_tmax[rr, cc] = corrected_tmax
        day_tmin[rr, cc] = corrected_tmin

        tmax_grid[day_i] = day_tmax
        tmin_grid[day_i] = day_tmin

        violations = (
            np.isfinite(corrected_tmax)
            & np.isfinite(corrected_tmin)
            & (corrected_tmin > corrected_tmax)
        )

        raw_dtr = raw_tmax - raw_tmin
        residual_difference = residual_tmax - residual_tmin
        corrected_dtr = corrected_tmax - corrected_tmin

        finite_pair = (
            np.isfinite(raw_dtr)
            & np.isfinite(residual_difference)
            & np.isfinite(corrected_dtr)
        )

        # Daily decomposition summary for all supported grid cells.
        def _q(a, q):
            a = np.asarray(a, dtype=np.float64)
            a = a[np.isfinite(a)]
            return float(np.quantile(a, q)) if len(a) else np.nan

        daily_decomp_rows.append({
            "date": date,
            "finite_pairs": int(finite_pair.sum()),
            "crossings": int(violations.sum()),
            "crossing_pct": float(100.0 * violations.sum() / finite_pair.sum()),
            "raw_dtr_mean_c": float(np.nanmean(raw_dtr[finite_pair])),
            "raw_dtr_median_c": _q(raw_dtr[finite_pair], 0.5),
            "raw_dtr_p05_c": _q(raw_dtr[finite_pair], 0.05),
            "raw_dtr_p95_c": _q(raw_dtr[finite_pair], 0.95),
            "residual_difference_mean_c": float(np.nanmean(residual_difference[finite_pair])),
            "residual_difference_median_c": _q(residual_difference[finite_pair], 0.5),
            "residual_difference_p05_c": _q(residual_difference[finite_pair], 0.05),
            "residual_difference_p95_c": _q(residual_difference[finite_pair], 0.95),
            "corrected_dtr_mean_c": float(np.nanmean(corrected_dtr[finite_pair])),
            "corrected_dtr_median_c": _q(corrected_dtr[finite_pair], 0.5),
            "corrected_dtr_p05_c": _q(corrected_dtr[finite_pair], 0.05),
            "corrected_dtr_p95_c": _q(corrected_dtr[finite_pair], 0.95),
        })

        # Save ALL crossing rows with their exact 75 predictor values and
        # compact Ridge extrapolation/contribution diagnostics.
        cross_idx = np.where(violations)[0]

        if len(cross_idx):
            cross = X.iloc[cross_idx].copy()

            z_cross = np.asarray(X_std[cross_idx], dtype=np.float64)
            contrib_cross = z_cross * ridge_coef[None, :]

            abs_z = np.abs(z_cross)
            top_z_idx = np.argmax(abs_z, axis=1)

            abs_contrib = np.abs(contrib_cross)
            top_contrib_idx = np.argmax(abs_contrib, axis=1)

            meta = pd.DataFrame({
                "date": np.repeat(date, len(cross_idx)),
                "target_index": cross_idx.astype(np.int64),
                "latitude": np.asarray(lat[rr[cross_idx]], dtype=np.float64),
                "longitude": np.asarray(lon[cc[cross_idx]], dtype=np.float64),
                "raw_tmax_c": raw_tmax[cross_idx],
                "raw_tmin_c": raw_tmin[cross_idx],
                "raw_dtr_c": raw_dtr[cross_idx],
                "tmax_predicted_residual_c": residual_tmax[cross_idx],
                "tmin_predicted_residual_c": residual_tmin[cross_idx],
                "residual_difference_c": residual_difference[cross_idx],
                "corrected_tmax_c": corrected_tmax[cross_idx],
                "corrected_tmin_c": corrected_tmin[cross_idx],
                "corrected_dtr_c": corrected_dtr[cross_idx],
                "ridge_static_contribution_c": contrib_cross[:, static_index].sum(axis=1),
                "ridge_dynamic_contribution_c": contrib_cross[:, dynamic_index].sum(axis=1),
                "ridge_intercept_c": np.repeat(ridge_intercept, len(cross_idx)),
                "ridge_max_abs_z": abs_z[np.arange(len(cross_idx)), top_z_idx],
                "ridge_top_abs_z_feature": feature_array[top_z_idx],
                "ridge_top_abs_z_value": z_cross[np.arange(len(cross_idx)), top_z_idx],
                "ridge_n_abs_z_gt3": (abs_z > 3.0).sum(axis=1),
                "ridge_n_abs_z_gt5": (abs_z > 5.0).sum(axis=1),
                "ridge_top_abs_contribution_feature": feature_array[top_contrib_idx],
                "ridge_top_contribution_c": contrib_cross[np.arange(len(cross_idx)), top_contrib_idx],
            })

            cross.reset_index(drop=True, inplace=True)
            crossing_frames.append(pd.concat([meta, cross], axis=1))
            crossing_z_frames.append(
                pd.DataFrame(
                    z_cross,
                    columns=FEATURES,
                )
            )

        finite_tmax = corrected_tmax[np.isfinite(corrected_tmax)]
        finite_tmin = corrected_tmin[np.isfinite(corrected_tmin)]
        finite_rtmax = residual_tmax[np.isfinite(residual_tmax)]
        finite_rtmin = residual_tmin[np.isfinite(residual_tmin)]

        qc_rows.append({
            "date": date,
            "iran_cells": ncells,
            "tmax_finite": int(np.isfinite(corrected_tmax).sum()),
            "tmin_finite": int(np.isfinite(corrected_tmin).sum()),
            "tmin_gt_tmax_count": int(violations.sum()),
            "tmax_min_c": float(np.min(finite_tmax)),
            "tmax_mean_c": float(np.mean(finite_tmax)),
            "tmax_max_c": float(np.max(finite_tmax)),
            "tmin_min_c": float(np.min(finite_tmin)),
            "tmin_mean_c": float(np.mean(finite_tmin)),
            "tmin_max_c": float(np.max(finite_tmin)),
            "tmax_residual_min_c": float(np.min(finite_rtmax)),
            "tmax_residual_mean_c": float(np.mean(finite_rtmax)),
            "tmax_residual_max_c": float(np.max(finite_rtmax)),
            "tmin_residual_min_c": float(np.min(finite_rtmin)),
            "tmin_residual_mean_c": float(np.mean(finite_rtmin)),
            "tmin_residual_max_c": float(np.max(finite_rtmin)),
        })

        print(
            f"{date.date()} | "
            f"Tmax {qc_rows[-1]['tmax_min_c']:.2f} .. "
            f"{qc_rows[-1]['tmax_max_c']:.2f} | "
            f"Tmin {qc_rows[-1]['tmin_min_c']:.2f} .. "
            f"{qc_rows[-1]['tmin_max_c']:.2f} | "
            f"Tmin>Tmax={qc_rows[-1]['tmin_gt_tmax_count']}"
        )

        del X, X_imp, X_std
        gc.collect()

    qc = pd.DataFrame(qc_rows)

    expected_finite = 97_569 - 12

    bad_tmax = qc["tmax_finite"] != expected_finite
    bad_tmin = qc["tmin_finite"] != expected_finite

    if bad_tmax.any() or bad_tmin.any():
        raise RuntimeError(
            "Unexpected final dynamic support. Expected exactly "
            f"{expected_finite} finite Tmax/Tmin cells per day "
            "(97,569 canonical Iran cells minus 12 completely unsupported "
            "ERA5-Land component cells)."
        )

    # -------------------------------------------------------------------------
    # Diagnostic outputs: decomposition and predictor extrapolation at crossings
    # -------------------------------------------------------------------------
    daily_decomp = pd.DataFrame(daily_decomp_rows)
    daily_decomp.to_csv(
        diagnostic_dir / "daily_grid_dtr_decomposition_jan2010.csv",
        index=False,
    )

    if crossing_frames:
        crossing = pd.concat(crossing_frames, ignore_index=True)
        crossing_z = pd.concat(crossing_z_frames, ignore_index=True)

        crossing.to_parquet(
            diagnostic_dir / "grid_crossing_rows_with_75_predictors_jan2010.parquet",
            index=False,
        )

        summary_rows = []
        for j, feature in enumerate(FEATURES):
            z = crossing_z[feature].to_numpy(dtype=np.float64)
            contrib = z * ridge_coef[j]
            raw = crossing[feature].to_numpy(dtype=np.float64)

            summary_rows.append({
                "feature": feature,
                "ridge_coef_standardized": float(ridge_coef[j]),
                "cross_raw_min": float(np.nanmin(raw)),
                "cross_raw_p01": float(np.nanquantile(raw, 0.01)),
                "cross_raw_median": float(np.nanmedian(raw)),
                "cross_raw_p99": float(np.nanquantile(raw, 0.99)),
                "cross_raw_max": float(np.nanmax(raw)),
                "cross_z_p01": float(np.nanquantile(z, 0.01)),
                "cross_z_median": float(np.nanmedian(z)),
                "cross_z_p99": float(np.nanquantile(z, 0.99)),
                "cross_max_abs_z": float(np.nanmax(np.abs(z))),
                "cross_pct_abs_z_gt3": float(100.0 * np.mean(np.abs(z) > 3.0)),
                "cross_pct_abs_z_gt5": float(100.0 * np.mean(np.abs(z) > 5.0)),
                "ridge_contrib_min_c": float(np.nanmin(contrib)),
                "ridge_contrib_p01_c": float(np.nanquantile(contrib, 0.01)),
                "ridge_contrib_median_c": float(np.nanmedian(contrib)),
                "ridge_contrib_p99_c": float(np.nanquantile(contrib, 0.99)),
                "ridge_contrib_max_c": float(np.nanmax(contrib)),
            })

        feature_summary = pd.DataFrame(summary_rows)
        feature_summary["max_abs_ridge_contrib_c"] = np.maximum(
            np.abs(feature_summary["ridge_contrib_min_c"]),
            np.abs(feature_summary["ridge_contrib_max_c"]),
        )
        feature_summary = feature_summary.sort_values(
            ["cross_pct_abs_z_gt3", "max_abs_ridge_contrib_c"],
            ascending=False,
        )
        feature_summary.to_csv(
            diagnostic_dir / "crossing_feature_extrapolation_and_ridge_contribution.csv",
            index=False,
        )

        H("CROSSING DECOMPOSITION DIAGNOSTIC")
        print("Crossing rows saved:", len(crossing))
        print("Diagnostic directory:", diagnostic_dir)
        print("Top 20 features by |z|>3 frequency among crossings:")
        print(
            feature_summary.head(20).to_string(
                index=False,
                float_format=lambda x: f"{x:.5f}",
            )
        )

        print("\nCrossing decomposition summary:")
        for col in [
            "raw_dtr_c",
            "tmax_predicted_residual_c",
            "tmin_predicted_residual_c",
            "residual_difference_c",
            "corrected_dtr_c",
            "ridge_static_contribution_c",
            "ridge_dynamic_contribution_c",
            "ridge_max_abs_z",
        ]:
            x = crossing[col].to_numpy(dtype=np.float64)
            print(
                f"{col:34s} "
                f"mean={np.nanmean(x):9.4f} "
                f"median={np.nanmedian(x):9.4f} "
                f"p05={np.nanquantile(x, 0.05):9.4f} "
                f"p95={np.nanquantile(x, 0.95):9.4f}"
            )
    else:
        H("CROSSING DECOMPOSITION DIAGNOSTIC")
        print("No crossing rows found.")

    return dates, tmax_grid, tmin_grid, qc


# =============================================================================
# NETCDF OUTPUT
# =============================================================================

def write_temperature_file(
    path: Path,
    variable_name: str,
    data,
    dates,
    lat,
    lon,
    attrs,
):
    if variable_name == "tmax":
        long_name = "daily maximum near-surface air temperature"
        cell_methods = "time: maximum (interval: 1 day)"
    elif variable_name == "tmin":
        long_name = "daily minimum near-surface air temperature"
        cell_methods = "time: minimum (interval: 1 day)"
    else:
        raise ValueError(variable_name)

    ds = xr.Dataset(
        data_vars={
            variable_name: (
                ("time", "latitude", "longitude"),
                np.asarray(data, dtype=np.float32),
                {
                    "units": "degree_Celsius",
                    "standard_name": "air_temperature",
                    "long_name": long_name,
                    "cell_methods": cell_methods,
                    "coordinates": "latitude longitude",
                    "grid_mapping": "crs",
                    "comment": (
                        "Prototype residual-downscaled temperature. "
                        "ERA5-Land daily temperature plus frozen predicted residual."
                    ),
                },
            ),
            "crs": (
                (),
                np.int8(0),
                {
                    "grid_mapping_name": "latitude_longitude",
                    "epsg_code": "EPSG:4326",
                    "semi_major_axis": 6378137.0,
                    "inverse_flattening": 298.257223563,
                },
            ),
        },
        coords={
            "time": (
                "time",
                dates.values.astype("datetime64[ns]"),
                {
                    "standard_name": "time",
                    "long_name": "time",
                },
            ),
            "latitude": (
                "latitude",
                np.asarray(lat, dtype=np.float64),
                {
                    "standard_name": "latitude",
                    "units": "degrees_north",
                    "axis": "Y",
                },
            ),
            "longitude": (
                "longitude",
                np.asarray(lon, dtype=np.float64),
                {
                    "standard_name": "longitude",
                    "units": "degrees_east",
                    "axis": "X",
                },
            ),
        },
        attrs=attrs,
    )

    encoding = {
        variable_name: {
            "dtype": "float32",
            "_FillValue": np.float32(-9999.0),
            "zlib": True,
            "complevel": 4,
            "shuffle": True,
            "chunksizes": (1, len(lat), len(lon)),
        },
        "time": {
            "dtype": "int32",
            "units": "days since 1970-01-01 00:00:00",
            "calendar": "proleptic_gregorian",
        },
    }

    ds.to_netcdf(
        path,
        engine="netcdf4",
        encoding=encoding,
        unlimited_dims=[],
    )

    ds.close()


# =============================================================================
# MAIN
# =============================================================================


# =============================================================================
# FINAL PRODUCTION OVERRIDES | 1990-2019
# =============================================================================

PRODUCTION_START_YEAR = 1990
PRODUCTION_END_YEAR = 2019
EXPECTED_SUPPORTED_CELLS = 97_569 - 12
PRODUCTION_NAME = "regression_grid_0p04deg"


def month_dates(year: int, month: int) -> pd.DatetimeIndex:
    start = pd.Timestamp(year=year, month=month, day=1)
    if month == 12:
        end = pd.Timestamp(year=year + 1, month=1, day=1)
    else:
        end = pd.Timestamp(year=year, month=month + 1, day=1)
    return pd.date_range(start, end - pd.Timedelta(days=1), freq="D")


def previous_year_month(year: int, month: int):
    if month == 1:
        return year - 1, 12
    return year, month - 1


def grib_file_for(grib_dir: Path, year: int, month: int) -> Path:
    return grib_dir / f"ERA5Land_hourly_predictors_{year}_{month:02d}.grib"


def audit_required_gribs(grib_dir: Path, start_year: int, end_year: int):
    H("RAW GRIB COVERAGE AUDIT")

    required = []
    required.append(grib_file_for(grib_dir, start_year - 1, 12))
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            required.append(grib_file_for(grib_dir, year, month))

    missing = [p for p in required if not p.exists()]

    print("Required monthly GRIB files:", len(required))
    print("Present:", len(required) - len(missing))
    print("Missing:", len(missing))

    if missing:
        print("\nMISSING FILES:")
        for p in missing[:50]:
            print(" ", p)
        if len(missing) > 50:
            print(f"  ... plus {len(missing)-50} more")
        raise FileNotFoundError(
            "Required ERA5-Land monthly GRIB coverage is incomplete. "
            "For a complete 1990 product, December 1989 is required because "
            "1990-01-01 uses the synoptic window 1989-12-31 16 UTC through "
            "1990-01-01 15 UTC."
        )

    print("GRIB coverage audit: PASS")
    return required


def load_topographic_guardrail_bounds(root: Path):
    H("TMIN RIDGE TOPOGRAPHIC GUARDRAIL")

    candidates = [
        root / "topography" / "distance_to_coast" / "terrain_predictors_stations_164_with_coast.parquet",
        root / "topography" / "terrain_predictors" / "terrain_predictors_stations_164.parquet",
    ]

    source = next((p for p in candidates if p.exists()), None)
    if source is None:
        raise FileNotFoundError(
            "Could not locate the 164-station static-topography parquet used by production fitting."
        )

    df = pd.read_parquet(source)
    missing = [f for f in TOPO_FEATURES if f not in df.columns]
    if missing:
        raise RuntimeError(f"Guardrail source is missing topographic predictors: {missing}")

    bounds = {}
    rows = []

    for f in TOPO_FEATURES:
        x = pd.to_numeric(df[f], errors="coerce").to_numpy(dtype=np.float64)
        x = x[np.isfinite(x)]
        if len(x) == 0:
            raise RuntimeError(f"No finite station values for guardrail feature {f}")
        lo = float(np.min(x))
        hi = float(np.max(x))
        bounds[f] = (lo, hi)
        rows.append({"feature": f, "station_min": lo, "station_max": hi, "n_finite_stations": len(x)})

    bounds_df = pd.DataFrame(rows)
    print("Guardrail source:", source)
    print(bounds_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(
        "Policy: clip ONLY the 15 raw topographic predictors supplied to Tmin Ridge; "
        "60 dynamic predictors and the Tmax CatBoost inputs remain untouched."
    )

    return bounds, bounds_df, source


def apply_static_topographic_guardrail(static_valid, bounds, ridge_bundle, z_threshold=3.0):
    """
    Build numerically guarded Tmin-Ridge static inputs and a fixed spatial
    out-of-domain mask. A cell is OOD if ANY topographic predictor is:
      - non-finite,
      - outside the min/max seen at the 164 production stations, or
      - farther than |z| > z_threshold under the frozen Ridge scaler.

    Ridge is still evaluated on clipped inputs for numerical stability, but its
    predicted residual is discarded (set to zero) at OOD cells. Therefore those
    cells retain raw ERA5-Land Tmin rather than receiving unsupported linear
    spatial extrapolation.
    """
    guarded = {}
    rows = []
    ncells = len(np.asarray(static_valid[TOPO_FEATURES[0]]))
    ood_any = np.zeros(ncells, dtype=bool)

    scaler = ridge_bundle["scaler"]
    means = np.asarray(scaler.mean_, dtype=np.float64)
    scales = np.asarray(scaler.scale_, dtype=np.float64)

    for f in TOPO_FEATURES:
        a = np.asarray(static_valid[f], dtype=np.float32)
        lo, hi = bounds[f]
        finite = np.isfinite(a)
        below = finite & (a < lo)
        above = finite & (a > hi)

        j = FEATURES.index(f)
        scale = float(scales[j])
        mean = float(means[j])
        if not np.isfinite(scale) or scale <= 0:
            z = np.zeros_like(a, dtype=np.float64)
            z[~finite] = np.nan
        else:
            z = (a.astype(np.float64) - mean) / scale

        z_ood = finite & (np.abs(z) > float(z_threshold))
        feature_ood = (~finite) | below | above | z_ood
        ood_any |= feature_ood

        g = a.copy()
        g[below] = np.float32(lo)
        g[above] = np.float32(hi)
        guarded[f] = g

        rows.append({
            "feature": f,
            "station_min": lo,
            "station_max": hi,
            "ridge_scaler_mean": mean,
            "ridge_scaler_scale": scale,
            "z_threshold": float(z_threshold),
            "grid_finite": int(finite.sum()),
            "grid_below_min": int(below.sum()),
            "grid_above_max": int(above.sum()),
            "grid_abs_z_gt_threshold": int(z_ood.sum()),
            "grid_feature_ood_total": int(feature_ood.sum()),
            "grid_feature_ood_pct": float(100.0 * feature_ood.sum() / len(a)),
        })

    return guarded, ood_any, pd.DataFrame(rows)


def build_radiation_features(
    grib_files,
    dates,
    target_lat,
    target_lon,
    target_component_labels,
    tempdir: Path,
):
    H(f"PASS 1 | RADIATION + DAY/NIGHT MASK | {dates[0].strftime('%Y-%m')}")

    n_days = len(dates)
    rad_start = dates[0] - pd.Timedelta(days=1) + pd.Timedelta(hours=15)
    rad_end = dates[-1] + pd.Timedelta(hours=15)
    rad_times = pd.date_range(rad_start, rad_end, freq="h")
    target_times = rad_times[1:]

    if len(target_times) != n_days * 24:
        raise RuntimeError(
            f"Unexpected target-hour count for {dates[0].strftime('%Y-%m')}: "
            f"{len(target_times)} != {n_days*24}"
        )

    arrays = decode_to_memmaps(
        files=grib_files,
        wanted_vars=RAD_VARS,
        times=rad_times,
        target_lat=target_lat,
        target_lon=target_lon,
        target_component_labels=target_component_labels,
        tempdir=tempdir,
        prefix="rad_acc",
    )

    ssrd = arrays["ssrd"]
    strd = arrays["strd"]

    for i in range(len(rad_times) - 1, 0, -1):
        t = rad_times[i]
        if t.hour == 1:
            continue
        ssrd[i, :] = ssrd[i, :] - ssrd[i - 1, :]
        strd[i, :] = strd[i, :] - strd[i - 1, :]

    ssrd.flush()
    strd.flush()

    day_mm = np.lib.format.open_memmap(
        tempdir / "day_mask.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(n_days * 24, len(target_lat)),
    )

    valid_mm = np.lib.format.open_memmap(
        tempdir / "solar_valid_mask.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(n_days * 24, len(target_lat)),
    )

    radiation_names = [
        "daylight_hours", "night_hours", "solar_daily_mj", "solar_day_mj",
        "solar_day_mean_wm2", "solar_peak_wm2", "thermal_daily_mj",
        "thermal_mean_wm2", "thermal_day_mj", "thermal_night_mj",
        "thermal_day_mean_wm2", "thermal_night_mean_wm2",
    ]

    radiation_daily = {
        name: np.full((n_days, len(target_lat)), np.nan, dtype=np.float32)
        for name in radiation_names
    }

    for day_i in range(n_days):
        sl = slice(1 + day_i * 24, 1 + (day_i + 1) * 24)
        SW = np.asarray(ssrd[sl, :], dtype=np.float32)
        LW = np.asarray(strd[sl, :], dtype=np.float32)

        valid = np.isfinite(SW)
        day = valid & (SW > np.float32(0.0))
        night = valid & (SW <= np.float32(0.0))

        out_sl = slice(day_i * 24, (day_i + 1) * 24)
        day_mm[out_sl, :] = day.astype(np.uint8)
        valid_mm[out_sl, :] = valid.astype(np.uint8)

        SW_W = SW / np.float32(3600.0)
        LW_W = LW / np.float32(3600.0)
        SW_CLIP = np.where(
            np.isfinite(SW),
            np.maximum(SW, np.float32(0.0)),
            np.nan,
        ).astype(np.float32)

        radiation_daily["daylight_hours"][day_i] = np.sum(day, axis=0).astype(np.float32)
        radiation_daily["night_hours"][day_i] = np.sum(night, axis=0).astype(np.float32)
        radiation_daily["solar_daily_mj"][day_i] = np.nansum(SW_CLIP, axis=0) / np.float32(1e6)
        radiation_daily["solar_day_mj"][day_i] = masked_sum(SW, day) / np.float32(1e6)
        radiation_daily["solar_day_mean_wm2"][day_i] = masked_mean(SW_W, day)
        radiation_daily["solar_peak_wm2"][day_i] = finite_max(SW_W)
        radiation_daily["thermal_daily_mj"][day_i] = np.nansum(LW, axis=0) / np.float32(1e6)
        radiation_daily["thermal_mean_wm2"][day_i] = finite_mean(LW_W)
        radiation_daily["thermal_day_mj"][day_i] = masked_sum(LW, day) / np.float32(1e6)
        radiation_daily["thermal_night_mj"][day_i] = masked_sum(LW, night) / np.float32(1e6)
        radiation_daily["thermal_day_mean_wm2"][day_i] = masked_mean(LW_W, day)
        radiation_daily["thermal_night_mean_wm2"][day_i] = masked_mean(LW_W, night)

    day_mm.flush()
    valid_mm.flush()

    del arrays, ssrd, strd
    gc.collect()
    for p in tempdir.glob("rad_acc_*.npy"):
        try:
            p.unlink()
        except OSError:
            pass

    print("Radiation/day-night feature pass: COMPLETE")
    return target_times, day_mm, valid_mm, radiation_daily


def build_dynamic_day(
    day_i: int,
    date: pd.Timestamp,
    hourly,
    day_mm,
    valid_mm,
    radiation_daily,
):
    sl = slice(day_i * 24, (day_i + 1) * 24)

    T_K = np.asarray(hourly["t2m"][sl, :], dtype=np.float32)
    TD_K = np.asarray(hourly["d2m"][sl, :], dtype=np.float32)
    SK_K = np.asarray(hourly["skt"][sl, :], dtype=np.float32)

    T = T_K - np.float32(273.15)
    TD = TD_K - np.float32(273.15)
    SK = SK_K - np.float32(273.15)

    SNC = np.asarray(hourly["snowc"][sl, :], dtype=np.float32)
    SD = np.asarray(hourly["sd"][sl, :], dtype=np.float32)
    SM = np.asarray(hourly["swvl1"][sl, :], dtype=np.float32)
    ALB = np.asarray(hourly["fal"][sl, :], dtype=np.float32)
    U = np.asarray(hourly["u10"][sl, :], dtype=np.float32)
    V = np.asarray(hourly["v10"][sl, :], dtype=np.float32)
    P = np.asarray(hourly["sp"][sl, :], dtype=np.float32)

    day = np.asarray(day_mm[sl, :], dtype=bool)
    solar_valid = np.asarray(valid_mm[sl, :], dtype=bool)
    night = solar_valid & ~day

    DP = T - TD
    WIND = np.sqrt(U * U + V * V)
    es = bolton_es_kpa(T)
    ea = bolton_es_kpa(TD)
    RH = np.clip(np.float32(100.0) * ea / es, np.float32(0.0), np.float32(100.0))
    VPD = np.maximum(es - ea, np.float32(0.0))

    doy = float(pd.Timestamp(date).dayofyear)
    angle = 2.0 * np.pi * doy / 365.25
    ncells = T.shape[1]

    f = {
        "doy_sin": np.full(ncells, np.sin(angle), dtype=np.float32),
        "doy_cos": np.full(ncells, np.cos(angle), dtype=np.float32),
        "daylight_hours": radiation_daily["daylight_hours"][day_i],
        "night_hours": radiation_daily["night_hours"][day_i],
        "era5_tmax": finite_max(T),
        "era5_tmin": finite_min(T),
        "era5_tmean": finite_mean(T),
        "era5_dtr": finite_max(T) - finite_min(T),
        "t2m_day_mean": masked_mean(T, day),
        "t2m_night_mean": masked_mean(T, night),
        "dewpoint_mean": finite_mean(TD),
        "dewpoint_min": finite_min(TD),
        "dewpoint_max": finite_max(TD),
        "dewpoint_day_mean": masked_mean(TD, day),
        "dewpoint_night_mean": masked_mean(TD, night),
        "dewpoint_depression_mean": finite_mean(DP),
        "dewpoint_depression_day_mean": masked_mean(DP, day),
        "dewpoint_depression_night_mean": masked_mean(DP, night),
        "rh_mean": finite_mean(RH),
        "rh_min": finite_min(RH),
        "rh_max": finite_max(RH),
        "rh_day_mean": masked_mean(RH, day),
        "rh_night_mean": masked_mean(RH, night),
        "vpd_mean": finite_mean(VPD),
        "vpd_max": finite_max(VPD),
        "vpd_day_mean": masked_mean(VPD, day),
        "vpd_night_mean": masked_mean(VPD, night),
        "skin_tmax": finite_max(SK),
        "skin_tmin": finite_min(SK),
        "skin_tmean": finite_mean(SK),
        "skin_dtr": finite_max(SK) - finite_min(SK),
        "skin_day_mean": masked_mean(SK, day),
        "skin_night_mean": masked_mean(SK, night),
        "wind_mean": finite_mean(WIND),
        "wind_max": finite_max(WIND),
        "wind_day_mean": masked_mean(WIND, day),
        "wind_night_mean": masked_mean(WIND, night),
        "u10_mean": finite_mean(U),
        "v10_mean": finite_mean(V),
        "solar_daily_mj": radiation_daily["solar_daily_mj"][day_i],
        "solar_day_mj": radiation_daily["solar_day_mj"][day_i],
        "solar_day_mean_wm2": radiation_daily["solar_day_mean_wm2"][day_i],
        "solar_peak_wm2": radiation_daily["solar_peak_wm2"][day_i],
        "thermal_daily_mj": radiation_daily["thermal_daily_mj"][day_i],
        "thermal_mean_wm2": radiation_daily["thermal_mean_wm2"][day_i],
        "thermal_day_mj": radiation_daily["thermal_day_mj"][day_i],
        "thermal_night_mj": radiation_daily["thermal_night_mj"][day_i],
        "thermal_day_mean_wm2": radiation_daily["thermal_day_mean_wm2"][day_i],
        "thermal_night_mean_wm2": radiation_daily["thermal_night_mean_wm2"][day_i],
        "soil_moisture_mean": finite_mean(SM),
        "soil_moisture_min": finite_min(SM),
        "soil_moisture_max": finite_max(SM),
        "snow_cover_mean": finite_mean(SNC),
        "snow_cover_max": finite_max(SNC),
        "swe_mean": finite_mean(SD),
        "swe_max": finite_max(SD),
        "albedo_mean": finite_mean(ALB),
        "albedo_day_mean": masked_mean(ALB, day),
        "pressure_mean_pa": finite_mean(P),
        "pressure_range_pa": finite_max(P) - finite_min(P),
    }

    missing = [name for name in DYNAMIC_FEATURES if name not in f]
    if missing:
        raise RuntimeError(f"Missing dynamic features: {missing}")
    return f


def predict_month(
    dates,
    lat,
    lon,
    rr,
    cc,
    static_valid,
    static_guarded_tmin,
    tmin_topo_ood_mask,
    hourly,
    day_mm,
    valid_mm,
    radiation_daily,
    tmax_model,
    ridge_bundle,
    apply_physical_constraint=True,
):
    H(f"FROZEN MODEL INFERENCE | {dates[0].strftime('%Y-%m')}")

    nlat = len(lat)
    nlon = len(lon)
    ncells = len(rr)
    n_days = len(dates)

    tmax_grid = np.full((n_days, nlat, nlon), np.nan, dtype=np.float32)
    tmin_grid = np.full((n_days, nlat, nlon), np.nan, dtype=np.float32)
    qc_rows = []

    for day_i, date in enumerate(dates):
        dynamic = build_dynamic_day(
            day_i, pd.Timestamp(date), hourly, day_mm, valid_mm, radiation_daily
        )

        cols_tmax = {}
        cols_tmin = {}

        for feature in FEATURES:
            if feature in dynamic:
                a = np.asarray(dynamic[feature], dtype=np.float32)
                cols_tmax[feature] = a
                cols_tmin[feature] = a
            else:
                cols_tmax[feature] = np.asarray(static_valid[feature], dtype=np.float32)
                cols_tmin[feature] = np.asarray(static_guarded_tmin[feature], dtype=np.float32)

        X_tmax = pd.DataFrame(cols_tmax, columns=FEATURES).astype(np.float32)
        X_tmin = pd.DataFrame(cols_tmin, columns=FEATURES).astype(np.float32)

        residual_tmax = np.asarray(tmax_model.predict(X_tmax), dtype=np.float32)

        X_imp = ridge_bundle["imputer"].transform(X_tmin)
        X_std = ridge_bundle["scaler"].transform(X_imp)
        residual_tmin = np.asarray(ridge_bundle["model"].predict(X_std), dtype=np.float32)

        # Deployment support guardrail: outside station-supported topographic
        # domain, do not apply an unsupported Ridge residual correction.
        # Keep raw ERA5-Land Tmin at those cells.
        residual_tmin = residual_tmin.copy()
        residual_tmin[np.asarray(tmin_topo_ood_mask, dtype=bool)] = np.float32(0.0)

        raw_tmax = np.asarray(dynamic["era5_tmax"], dtype=np.float32)
        raw_tmin = np.asarray(dynamic["era5_tmin"], dtype=np.float32)

        corrected_tmax = raw_tmax + residual_tmax
        corrected_tmin_pre = raw_tmin + residual_tmin

        finite_pair = np.isfinite(corrected_tmax) & np.isfinite(corrected_tmin_pre)
        crossing_pre = finite_pair & (corrected_tmin_pre > corrected_tmax)
        dtr_pre = corrected_tmax - corrected_tmin_pre

        corrected_tmin = corrected_tmin_pre.copy()
        if apply_physical_constraint:
            corrected_tmin[crossing_pre] = corrected_tmax[crossing_pre]

        crossing_post = (
            np.isfinite(corrected_tmax)
            & np.isfinite(corrected_tmin)
            & (corrected_tmin > corrected_tmax)
        )

        if int(crossing_post.sum()) != 0:
            raise RuntimeError(f"Post-constraint Tmin>Tmax remains on {date}: {int(crossing_post.sum())}")

        finite_tmax_n = int(np.isfinite(corrected_tmax).sum())
        finite_tmin_n = int(np.isfinite(corrected_tmin).sum())

        if finite_tmax_n != EXPECTED_SUPPORTED_CELLS or finite_tmin_n != EXPECTED_SUPPORTED_CELLS:
            raise RuntimeError(
                f"Unexpected finite support on {date}: Tmax={finite_tmax_n}, Tmin={finite_tmin_n}, "
                f"expected={EXPECTED_SUPPORTED_CELLS}"
            )

        day_tmax = np.full((nlat, nlon), np.nan, dtype=np.float32)
        day_tmin = np.full((nlat, nlon), np.nan, dtype=np.float32)
        day_tmax[rr, cc] = corrected_tmax
        day_tmin[rr, cc] = corrected_tmin
        tmax_grid[day_i] = day_tmax
        tmin_grid[day_i] = day_tmin

        neg = dtr_pre[crossing_pre]
        max_adjustment = float(np.max(-neg)) if len(neg) else 0.0

        qc_rows.append({
            "date": pd.Timestamp(date),
            "iran_cells": ncells,
            "supported_cells": EXPECTED_SUPPORTED_CELLS,
            "tmax_finite": finite_tmax_n,
            "tmin_finite": finite_tmin_n,
            "crossings_before_constraint": int(crossing_pre.sum()),
            "crossing_pct_before_constraint": float(100.0 * crossing_pre.sum() / finite_pair.sum()),
            "dtr_lt_minus_1c_before": int(np.sum(dtr_pre[finite_pair] < -1.0)),
            "dtr_lt_minus_2c_before": int(np.sum(dtr_pre[finite_pair] < -2.0)),
            "dtr_lt_minus_5c_before": int(np.sum(dtr_pre[finite_pair] < -5.0)),
            "max_tmin_downward_adjustment_c": max_adjustment,
            "crossings_after_constraint": int(crossing_post.sum()),
            "tmax_min_c": float(np.nanmin(corrected_tmax)),
            "tmax_max_c": float(np.nanmax(corrected_tmax)),
            "tmin_min_c": float(np.nanmin(corrected_tmin)),
            "tmin_max_c": float(np.nanmax(corrected_tmin)),
            "tmax_residual_min_c": float(np.nanmin(residual_tmax)),
            "tmax_residual_max_c": float(np.nanmax(residual_tmax)),
            "tmin_residual_min_c": float(np.nanmin(residual_tmin)),
            "tmin_residual_max_c": float(np.nanmax(residual_tmin)),
            "tmin_topographic_ood_fallback_cells": int(np.asarray(tmin_topo_ood_mask, dtype=bool).sum()),
            "tmin_topographic_ood_fallback_pct": float(100.0 * np.asarray(tmin_topo_ood_mask, dtype=bool).sum() / len(tmin_topo_ood_mask)),
        })

        print(
            f"{pd.Timestamp(date).date()} | "
            f"Tmax {np.nanmin(corrected_tmax):6.2f}..{np.nanmax(corrected_tmax):6.2f} | "
            f"Tmin {np.nanmin(corrected_tmin):6.2f}..{np.nanmax(corrected_tmin):6.2f} | "
            f"pre-cross={int(crossing_pre.sum()):5d} | post=0"
        )

    return tmax_grid, tmin_grid, pd.DataFrame(qc_rows)


def create_annual_netcdf(
    path: Path,
    year: int,
    lat,
    lon,
    mask,
    attrs,
):
    dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")

    nc = Dataset(path, "w", format="NETCDF4")
    nc.createDimension("time", len(dates))
    nc.createDimension("latitude", len(lat))
    nc.createDimension("longitude", len(lon))

    tv = nc.createVariable("time", "i4", ("time",))
    lav = nc.createVariable("latitude", "f8", ("latitude",))
    lov = nc.createVariable("longitude", "f8", ("longitude",))
    maskv = nc.createVariable("iran_mask", "u1", ("latitude", "longitude"), zlib=True, complevel=4)
    crs = nc.createVariable("crs", "i1")

    fill = np.float32(-9999.0)
    chunks = (1, min(185, len(lat)), min(242, len(lon)))

    tmaxv = nc.createVariable(
        "tmax", "f4", ("time", "latitude", "longitude"),
        fill_value=fill, zlib=True, complevel=4, shuffle=True, chunksizes=chunks
    )
    tminv = nc.createVariable(
        "tmin", "f4", ("time", "latitude", "longitude"),
        fill_value=fill, zlib=True, complevel=4, shuffle=True, chunksizes=chunks
    )

    epoch = pd.Timestamp("1970-01-01")
    tv[:] = np.asarray([(d - epoch).days for d in dates], dtype=np.int32)
    tv.units = "days since 1970-01-01 00:00:00"
    tv.calendar = "proleptic_gregorian"
    tv.standard_name = "time"
    tv.axis = "T"

    lav[:] = np.asarray(lat, dtype=np.float64)
    lov[:] = np.asarray(lon, dtype=np.float64)
    lav.units = "degrees_north"
    lov.units = "degrees_east"
    lav.standard_name = "latitude"
    lov.standard_name = "longitude"
    lav.axis = "Y"
    lov.axis = "X"

    maskv[:] = np.asarray(mask, dtype=np.uint8)
    maskv.long_name = "canonical Iran domain mask"
    maskv.flag_values = "0, 1"
    maskv.flag_meanings = "outside_iran inside_iran"

    crs.grid_mapping_name = "latitude_longitude"
    crs.epsg_code = "EPSG:4326"
    crs.semi_major_axis = 6378137.0
    crs.inverse_flattening = 298.257223563

    for v, name, method in [
        (tmaxv, "daily maximum near-surface air temperature", "time: maximum (interval: 1 day)"),
        (tminv, "daily minimum near-surface air temperature", "time: minimum (interval: 1 day)"),
    ]:
        v.units = "degree_Celsius"
        v.standard_name = "air_temperature"
        v.long_name = name
        v.cell_methods = method
        v.grid_mapping = "crs"
        v.coordinates = "latitude longitude"

    for k, v in attrs.items():
        try:
            setattr(nc, k, v)
        except TypeError:
            setattr(nc, k, str(v))

    return nc, tmaxv, tminv, dates


def annual_qc_summary(year: int, daily_qc: pd.DataFrame):
    finite_days = len(daily_qc)
    total_supported = int(daily_qc["supported_cells"].sum())
    pre = int(daily_qc["crossings_before_constraint"].sum())

    return {
        "year": year,
        "n_days": finite_days,
        "supported_cell_days": total_supported,
        "crossings_before_constraint": pre,
        "crossing_pct_before_constraint": float(100.0 * pre / total_supported),
        "dtr_lt_minus_1c_before": int(daily_qc["dtr_lt_minus_1c_before"].sum()),
        "dtr_lt_minus_2c_before": int(daily_qc["dtr_lt_minus_2c_before"].sum()),
        "dtr_lt_minus_5c_before": int(daily_qc["dtr_lt_minus_5c_before"].sum()),
        "max_tmin_downward_adjustment_c": float(daily_qc["max_tmin_downward_adjustment_c"].max()),
        "crossings_after_constraint": int(daily_qc["crossings_after_constraint"].sum()),
        "tmax_min_c": float(daily_qc["tmax_min_c"].min()),
        "tmax_max_c": float(daily_qc["tmax_max_c"].max()),
        "tmin_min_c": float(daily_qc["tmin_min_c"].min()),
        "tmin_max_c": float(daily_qc["tmin_max_c"].max()),
    }


def validate_temperature_ranges(summary):
    # Deliberately broad hard-stop safety bounds; these are assertions, not clipping.
    if not (-70.0 <= summary["tmax_min_c"] <= 60.0):
        raise RuntimeError(f"Tmax minimum outside safety bound: {summary['tmax_min_c']}")
    if not (-40.0 <= summary["tmax_max_c"] <= 70.0):
        raise RuntimeError(f"Tmax maximum outside safety bound: {summary['tmax_max_c']}")
    if not (-80.0 <= summary["tmin_min_c"] <= 50.0):
        raise RuntimeError(f"Tmin minimum outside safety bound: {summary['tmin_min_c']}")
    if not (-50.0 <= summary["tmin_max_c"] <= 60.0):
        raise RuntimeError(f"Tmin maximum outside safety bound: {summary['tmin_max_c']}")
    if summary["crossings_after_constraint"] != 0:
        raise RuntimeError("Post-constraint Tmin>Tmax violations are nonzero.")


def process_one_month(
    root,
    grib_dir,
    year,
    month,
    lat,
    lon,
    rr,
    cc,
    valid_lat,
    valid_lon,
    target_component_labels,
    static_valid,
    static_guarded_tmin,
    tmin_topo_ood_mask,
    tmax_model,
    ridge_bundle,
    keep_temp=False,
):
    dates = month_dates(year, month)
    py, pm = previous_year_month(year, month)
    grib_files = [
        grib_file_for(grib_dir, py, pm),
        grib_file_for(grib_dir, year, month),
    ]

    for p in grib_files:
        if not p.exists():
            raise FileNotFoundError(p)

    tempdir = Path(tempfile.mkdtemp(prefix=f"iran_temp_{year}_{month:02d}_", dir="/content"))
    print("Temporary directory:", tempdir)

    try:
        target_times, day_mm, valid_mm, radiation_daily = build_radiation_features(
            grib_files, dates, valid_lat, valid_lon, target_component_labels, tempdir
        )

        hourly = build_nonrad_hourly(
            grib_files, target_times, valid_lat, valid_lon, target_component_labels, tempdir
        )

        tmax_grid, tmin_grid, qc = predict_month(
            dates, lat, lon, rr, cc, static_valid, static_guarded_tmin, tmin_topo_ood_mask,
            hourly, day_mm, valid_mm, radiation_daily,
            tmax_model, ridge_bundle, apply_physical_constraint=True,
        )

        return dates, tmax_grid, tmin_grid, qc

    finally:
        gc.collect()
        if not keep_temp and tempdir.exists():
            shutil.rmtree(tempdir, ignore_errors=True)
            print("Temporary files removed:", tempdir)


def run_preflight_jan2010(
    root,
    grib_dir,
    lat,
    lon,
    rr,
    cc,
    valid_lat,
    valid_lon,
    target_component_labels,
    static_valid,
    static_guarded_tmin,
    tmin_topo_ood_mask,
    tmax_model,
    ridge_bundle,
    max_crossing_pct,
    keep_temp=False,
):
    H("FINAL PREFLIGHT | JANUARY 2010 WITH TMIN TOPOGRAPHIC OOD FALLBACK")

    dates, tmax_grid, tmin_grid, qc = process_one_month(
        root, grib_dir, 2010, 1, lat, lon, rr, cc, valid_lat, valid_lon,
        target_component_labels, static_valid, static_guarded_tmin, tmin_topo_ood_mask,
        tmax_model, ridge_bundle, keep_temp=keep_temp,
    )

    total_supported = int(qc["supported_cells"].sum())
    crossings = int(qc["crossings_before_constraint"].sum())
    pct = float(100.0 * crossings / total_supported)
    severe2 = int(qc["dtr_lt_minus_2c_before"].sum())
    severe5 = int(qc["dtr_lt_minus_5c_before"].sum())
    max_adjust = float(qc["max_tmin_downward_adjustment_c"].max())

    print("January 2010 supported cell-days:", total_supported)
    print("Crossings before constraint:", crossings)
    print("Crossing percent before constraint:", pct)
    print("DTR < -2 C before constraint:", severe2)
    print("DTR < -5 C before constraint:", severe5)
    print("Maximum Tmin downward adjustment:", max_adjust)
    print("Crossings after constraint:", int(qc["crossings_after_constraint"].sum()))
    print("Tmax range:", float(np.nanmin(tmax_grid)), "to", float(np.nanmax(tmax_grid)))
    print("Tmin range:", float(np.nanmin(tmin_grid)), "to", float(np.nanmax(tmin_grid)))

    if pct > max_crossing_pct:
        raise RuntimeError(
            f"Preflight failed: pre-constraint crossing rate {pct:.6f}% exceeds "
            f"allowed {max_crossing_pct:.6f}%. Production not started."
        )

    if severe5 > 0:
        raise RuntimeError(
            f"Preflight failed: {severe5} cell-days still have DTR < -5 C before constraint."
        )

    print("FINAL JANUARY 2010 PREFLIGHT: PASS")
    return qc


def main():
    parser = argparse.ArgumentParser(
        description="Final annual 0.04-degree Iran Tmax/Tmin production, 1990-2019."
    )
    parser.add_argument("--grid-template", default=None)
    parser.add_argument("--start-year", type=int, default=PRODUCTION_START_YEAR)
    parser.add_argument("--end-year", type=int, default=PRODUCTION_END_YEAR)
    parser.add_argument(
        "--mode",
        choices=["all", "preflight", "production"],
        default="all",
        help="all=preflight then production; preflight=Jan2010 only; production=skip preflight.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-temp", action="store_true")
    parser.add_argument(
        "--max-preflight-crossing-pct",
        type=float,
        default=0.30,
        help="Hard stop for January 2010 pre-constraint crossing rate after Tmin topographic OOD fallback.",
    )
    args = parser.parse_args()

    if args.start_year < 1990 or args.end_year > 2019 or args.start_year > args.end_year:
        raise ValueError("Production period must be within 1990-2019 and start_year <= end_year.")

    root = detect_root()
    template_file = locate_grid_template(root, args.grid_template)
    grib_dir = root / "ERA5_Land" / "hourly_predictors_grib_1990_2025"

    H("FINAL PRODUCTION CONFIGURATION")
    print("Iran_data root:", root)
    print("Grid template:", template_file)
    print("Period:", args.start_year, "->", args.end_year)
    print("Mode:", args.mode)
    print("Output: one annual NetCDF containing tmax + tmin")

    audit_required_gribs(grib_dir, args.start_year, args.end_year)

    output_dir = root / "temperature" / "downscaling_004" / PRODUCTION_NAME
    annual_dir = output_dir / "annual_nc"
    qc_dir = output_dir / "qc"
    annual_dir.mkdir(parents=True, exist_ok=True)
    qc_dir.mkdir(parents=True, exist_ok=True)

    lat, lon, mask, rr, cc, valid_lat, valid_lon = load_canonical_grid(template_file)
    component_grid, n_components = connected_component_label(
        mask, structure=np.ones((3, 3), dtype=np.int8)
    )
    target_component_labels = component_grid[rr, cc].astype(np.int32)
    print("Canonical-mask connected components:", int(n_components))

    tmax_model, ridge_bundle, tmax_model_file, tmin_model_file, model_hashes = load_models(root)

    static_full, static_valid, terrain_file, geo_file = build_static_predictors(
        root, lat, lon, mask, rr, cc, valid_lat, valid_lon
    )

    bounds, bounds_df, bounds_source = load_topographic_guardrail_bounds(root)
    static_guarded_tmin, tmin_topo_ood_mask, guardrail_grid_df = apply_static_topographic_guardrail(
        static_valid, bounds, ridge_bundle, z_threshold=3.0
    )

    guardrail_report = bounds_df.merge(
        guardrail_grid_df,
        on=["feature", "station_min", "station_max"],
        how="left",
    )
    guardrail_report.to_csv(qc_dir / "tmin_topographic_ood_guardrail_diagnostics.csv", index=False)

    print("\nGrid Tmin topographic support diagnostics:")
    print(
        guardrail_grid_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print(
        "Tmin topographic OOD fallback cells:",
        int(tmin_topo_ood_mask.sum()),
        "/", len(tmin_topo_ood_mask),
        f"({100.0*tmin_topo_ood_mask.mean():.3f}%)"
    )

    preflight_qc = None
    if args.mode in {"all", "preflight"}:
        preflight_qc = run_preflight_jan2010(
            root, grib_dir, lat, lon, rr, cc, valid_lat, valid_lon,
            target_component_labels, static_valid, static_guarded_tmin, tmin_topo_ood_mask,
            tmax_model, ridge_bundle, args.max_preflight_crossing_pct,
            keep_temp=args.keep_temp,
        )
        preflight_qc.to_csv(qc_dir / "FINAL_PREFLIGHT_JAN2010_DAILY_QC.csv", index=False)

    if args.mode == "preflight":
        print("Preflight-only mode complete. Production was not started.")
        return

    common_attrs = {
        "title": "Iran daily 0.04-degree station-constrained residual-downscaled Tmax and Tmin",
        "summary": (
            "Daily maximum and minimum near-surface air temperature generated by residual "
            "correction of ERA5-Land using frozen station-trained models and topographic predictors."
        ),
        "Conventions": "CF-1.8",
        "spatial_resolution": "0.04 degree",
        "temporal_resolution": "daily",
        "synoptic_day": "D-1 16:00 UTC through D 15:00 UTC",
        "residual_definition": "OBS - ERA5-Land",
        "correction_definition": "ERA5-Land + predicted residual",
        "tmax_model": "CatBoost DYNAMIC_TOPO, 1184 trees; production fit 1990-2016",
        "tmin_model": "Ridge DYNAMIC_TOPO, alpha=1; production fit 1990-2016",
        "tmin_topographic_guardrail": (
            "For Tmin Ridge only, the 15 static topographic inputs are clipped to the 164-station "
            "min/max for numerical stability. In addition, if any raw topographic predictor is "
            "non-finite, outside the 164-station min/max, or farther than |z|>3 under the frozen "
            "Ridge scaler, the predicted Tmin residual is set to zero at that grid cell, retaining "
            "raw ERA5-Land Tmin. Dynamic predictors and Tmax CatBoost are not clipped or fallback-masked."
        ),
        "tmin_tmax_physical_consistency": (
            "If predicted Tmin exceeds predicted Tmax, Tmin is set equal to Tmax; Tmax is never altered. "
            "Pre-constraint counts and adjustment magnitudes are recorded in annual QC."
        ),
        "era5land_missing_interpolation_policy": (
            ">=1 valid source neighbour: missing-aware bilinear with weight renormalization; "
            "zero-neighbour target in a supported canonical-mask component: nearest supported "
            "0.04-degree target cell within the same component; completely unsupported components remain missing."
        ),
        "era5land_zero_neighbor_cells": 28,
        "era5land_same_component_fallback_cells": 16,
        "era5land_unsupported_component_cells": 12,
        "supported_iran_cells_per_day": EXPECTED_SUPPORTED_CELLS,
        "predictor_count": 75,
        "dynamic_predictor_count": 60,
        "topographic_predictor_count": 15,
        "grid_template": str(template_file),
        "grid_template_sha256": sha256_file(template_file),
        "terrain_source": str(terrain_file),
        "era5_geopotential_source": str(geo_file),
        "topographic_guardrail_source": str(bounds_source),
        "radiation_float_precision_rule": "interpolate/fallback -> float32 -> deaccumulate",
        "day_definition": "deaccumulated SSRD > 0",
        "night_definition": "deaccumulated SSRD <= 0",
        "solar_daily_negative_increment_rule": "negative float32 SSRD increments clipped to zero for solar_daily_mj sum only",
        "rh_vpd_formula": "Bolton: es=0.6112*exp(17.67*T/(T+243.5))",
        "swe_definition": "ERA5-Land sd directly; no x1000 conversion",
        "doy_harmonic_period_days": 365.25,
        "production_model_fit_period": "1990-2016",
        "forward_application_period": "2017-2019",
        **model_hashes,
    }

    annual_summaries = []

    for year in range(args.start_year, args.end_year + 1):
        H(f"ANNUAL PRODUCTION | {year}")

        final_file = annual_dir / f"Iran_Daily_Tmax_Tmin_0p04deg_{year}.nc"
        partial_file = annual_dir / f".Iran_Daily_Tmax_Tmin_0p04deg_{year}.partial.nc"
        daily_qc_file = qc_dir / f"Iran_Daily_Tmax_Tmin_0p04deg_{year}_daily_qc.csv"
        annual_qc_file = qc_dir / f"Iran_Daily_Tmax_Tmin_0p04deg_{year}_annual_qc.json"

        if final_file.exists() and not args.overwrite:
            print("Already complete -> SKIP:", final_file)
            if annual_qc_file.exists():
                try:
                    annual_summaries.append(json.loads(annual_qc_file.read_text()))
                except Exception:
                    pass
            continue

        if final_file.exists() and args.overwrite:
            final_file.unlink()
        if partial_file.exists():
            partial_file.unlink()
        if daily_qc_file.exists() and args.overwrite:
            daily_qc_file.unlink()
        if annual_qc_file.exists() and args.overwrite:
            annual_qc_file.unlink()

        year_attrs = dict(common_attrs)
        year_attrs["year"] = year
        year_attrs["model_temporal_status"] = (
            "inside production fit period" if year <= 2016 else "forward application beyond production fit period"
        )

        nc = None
        year_qc_parts = []

        try:
            nc, tmaxv, tminv, year_dates = create_annual_netcdf(
                partial_file, year, lat, lon, mask, year_attrs
            )

            for month in range(1, 13):
                H(f"{year}-{month:02d}")
                dates, tmax_grid, tmin_grid, qc = process_one_month(
                    root, grib_dir, year, month, lat, lon, rr, cc,
                    valid_lat, valid_lon, target_component_labels,
                    static_valid, static_guarded_tmin, tmin_topo_ood_mask,
                    tmax_model, ridge_bundle,
                    keep_temp=args.keep_temp,
                )

                start_idx = int((dates[0] - pd.Timestamp(year=year, month=1, day=1)).days)
                end_idx = start_idx + len(dates)

                tmaxv[start_idx:end_idx, :, :] = np.ma.masked_invalid(tmax_grid)
                tminv[start_idx:end_idx, :, :] = np.ma.masked_invalid(tmin_grid)
                nc.sync()

                year_qc_parts.append(qc)
                del tmax_grid, tmin_grid, qc
                gc.collect()

            daily_qc = pd.concat(year_qc_parts, ignore_index=True)

            expected_days = 366 if pd.Timestamp(f"{year}-12-31").dayofyear == 366 else 365
            if len(daily_qc) != expected_days:
                raise RuntimeError(f"Year {year}: daily QC rows {len(daily_qc)} != expected {expected_days}")

            summary = annual_qc_summary(year, daily_qc)
            validate_temperature_ranges(summary)

            nc.production_status = "COMPLETE"
            nc.close()
            nc = None

            partial_file.replace(final_file)
            summary["netcdf_file"] = str(final_file)
            summary["netcdf_size_bytes"] = int(final_file.stat().st_size)
            summary["netcdf_sha256"] = sha256_file(final_file)
            daily_qc.to_csv(daily_qc_file, index=False)
            annual_qc_file.write_text(json.dumps(summary, indent=2, default=str))
            annual_summaries.append(summary)

            print("YEAR COMPLETE:", final_file)
            print(json.dumps(summary, indent=2))

        except Exception:
            if nc is not None:
                try:
                    nc.close()
                except Exception:
                    pass
            if partial_file.exists():
                partial_file.unlink()
            print(f"FAILED YEAR {year}: incomplete annual NetCDF removed.")
            raise

    annual_summary_df = pd.DataFrame(annual_summaries).sort_values("year")
    annual_summary_df.to_csv(qc_dir / "ANNUAL_QC_SUMMARY_1990_2019.csv", index=False)

    manifest = {
        "status": "FINAL_PRODUCTION_CONFIGURATION",
        "period": f"{args.start_year}-{args.end_year}",
        "output_pattern": "Iran_Daily_Tmax_Tmin_0p04deg_YYYY.nc",
        "one_file_per_year": True,
        "variables": ["tmax", "tmin"],
        "grid": {
            "n_latitude": int(len(lat)),
            "n_longitude": int(len(lon)),
            "iran_mask_cells": int(mask.sum()),
            "supported_cells_per_day": EXPECTED_SUPPORTED_CELLS,
        },
        "features": FEATURES,
        "topographic_guardrail_features": TOPO_FEATURES,
            "tmin_topographic_ood_z_threshold": 3.0,
            "tmin_topographic_ood_fallback_cells": int(tmin_topo_ood_mask.sum()),
        "tmax_model_file": str(tmax_model_file),
        "tmin_model_file": str(tmin_model_file),
        "model_hashes": model_hashes,
        "topographic_guardrail_source": str(bounds_source),
        "grid_template": str(template_file),
        "grid_template_sha256": sha256_file(template_file),
        "preflight_threshold_crossing_pct": args.max_preflight_crossing_pct,
    }

    (output_dir / "FINAL_PRODUCTION_MANIFEST_1990_2019.json").write_text(
        json.dumps(manifest, indent=2)
    )

    H("FINAL PRODUCTION COMPLETE")
    print("Annual NetCDF directory:", annual_dir)
    print("QC directory:", qc_dir)
    print("Years expected:", args.end_year - args.start_year + 1)
    print("Annual summary:")
    print(annual_summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
