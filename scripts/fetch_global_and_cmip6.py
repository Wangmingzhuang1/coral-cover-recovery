"""离线/在线一体化拉取与校验：Walker et al. (2024) 全球珊瑚及逐站 DHW/气旋事件库、McWhorter et al. (2022) GBR 10 km CMIP6 降尺度 DHW，以及 10 模式全球 CMIP6 Omon/tos 珊瑚礁格点序列。"""
from __future__ import annotations

import argparse
import io
import itertools
import math
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cftime
import numcodecs
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

from data_sources import AUDIT, PROCESSED, RAW, json_dump, sha

WALKER_COVER_URL = (
    "https://raw.githubusercontent.com/InstituteForGlobalEcology/"
    "Past-disturbances-and-local-conditions-influence-recovery-rates-of-coral-reefs/"
    "main/All_Cover_All_Variables_3_28_23.csv"
)
WALKER_COEFF_URL = (
    "https://raw.githubusercontent.com/InstituteForGlobalEcology/"
    "Past-disturbances-and-local-conditions-influence-recovery-rates-of-coral-reefs/"
    "main/Site_Coeff.10.25.23.csv"
)
WALKER_ZIP_URL = "https://zenodo.org/api/records/13225549/files/Walker%20et%20al.%202024%20Code%20and%20Data%20v2.zip/content"
MCWHORTER_DHW_URL = "https://zenodo.org/api/records/5534875/files/McWhorter_dhws.csv/content"

WALKER_COVER_PATH = RAW / "global_coral_walker2024.csv"
WALKER_COEFF_PATH = RAW / "global_recovery_coeffs_walker2024.csv"
WALKER_ZIP_PATH = RAW / "walker2024_code_data_v2.zip"
WALKER_DHW_EVENTS_PATH = RAW / "walker2024_site_dhw_events.csv.gz"
WALKER_CYCLONES_PATH = RAW / "walker2024_severe_cyclones.csv"
MCWHORTER_PATH = RAW / "mcwhorter2022_gbr_cmip6_dhw.csv"
GRID_PATH = RAW / "global_reef_grid_1deg.csv"
CMIP6_CACHE_DIR = RAW / "cmip6_cache"
CMIP6_MASTER_PATH = RAW / "cmip6_global_reef_annual.csv.gz"

CMIP6_PRIMARY_ESMS = [
    ("NOAA-GFDL", "GFDL-ESM4", "r1i1p1f1"),
    ("MRI", "MRI-ESM2-0", "r1i1p1f1"),
    ("INM", "INM-CM5-0", "r1i1p1f1"),
    ("CSIRO-ARCCSS", "ACCESS-CM2", "r1i1p1f1"),
    ("MPI-M", "MPI-ESM1-2-LR", "r1i1p1f1"),
    ("MIROC", "MIROC6", "r1i1p1f1"),
    ("CNRM-CERFACS", "CNRM-ESM2-1", "r1i1p1f2"),
    ("MOHC", "UKESM1-0-LL", "r1i1p1f2"),
]
CMIP6_FALLBACK_ESMS = [
    ("IPSL", "IPSL-CM6A-LR", "r1i1p1f1"),
    ("CCCma", "CanESM5", "r1i1p1f1"),
    ("BCC", "BCC-CSM2-MR", "r1i1p1f1"),
]


def download_file(session: requests.Session, url: str, dest: Path, min_bytes: int = 10000) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"  [CACHE HIT] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  [DOWNLOAD] {url} -> {dest.name}", flush=True)
    with session.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    assert tmp.stat().st_size >= min_bytes, f"Downloaded file too small: {tmp.stat().st_size}"
    os.replace(tmp, dest)
    print(f"  [DONE] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
    return dest


def extract_walker_disturbance_archive() -> None:
    if (
        WALKER_DHW_EVENTS_PATH.exists()
        and WALKER_DHW_EVENTS_PATH.stat().st_size > 10000
        and WALKER_CYCLONES_PATH.exists()
        and WALKER_CYCLONES_PATH.stat().st_size > 1000
    ):
        print("  [CACHE HIT] walker2024_site_dhw_events.csv.gz & walker2024_severe_cyclones.csv", flush=True)
        return

    print("  [EXTRACT] 解析 Walker 2024 DHW by Site.zip 与强气旋清单...", flush=True)
    with zipfile.ZipFile(WALKER_ZIP_PATH, "r") as zouter:
        WALKER_CYCLONES_PATH.write_bytes(zouter.read("Full_Date_Severe_Cyclones_200km.8.24.23.csv"))
        dhw_zip_bytes = zouter.read("DHW by Site.zip")

    event_rows = []
    n_sites = 0
    with zipfile.ZipFile(io.BytesIO(dhw_zip_bytes), "r") as zinner:
        members = [m for m in zinner.namelist() if m.lower().endswith(".csv")]
        for member in members:
            base = Path(member).name
            parts = base.split("_")
            if len(parts) < 2 or not parts[1].isdigit():
                continue
            site_id = int(parts[1])
            n_sites += 1
            raw_bytes = zinner.read(member)
            if not raw_bytes.strip():
                continue
            df = pd.read_csv(io.BytesIO(raw_bytes))
            if df.empty or "DHW" not in df.columns or "Date" not in df.columns:
                continue
            df["DHW"] = pd.to_numeric(df["DHW"], errors="coerce")
            df = df[df["DHW"] >= 4.0].copy()
            if df.empty:
                continue
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = df.dropna(subset=["Date"]).sort_values("Date")
            if df.empty:
                continue
            gap = df["Date"].diff().dt.days.fillna(99)
            df["event_id"] = (gap > 1).cumsum()
            agg = (
                df.groupby("event_id", as_index=False)
                .agg(
                    start_date=("Date", "min"),
                    end_date=("Date", "max"),
                    peak_dhw=("DHW", "max"),
                    n_days=("DHW", "size"),
                )
            )
            agg["Site_ID"] = site_id
            idx_max = df.groupby("event_id")["DHW"].idxmax()
            agg["peak_date"] = df.loc[idx_max, "Date"].to_numpy()
            event_rows.append(agg[["Site_ID", "event_id", "start_date", "peak_date", "end_date", "peak_dhw", "n_days"]])

    events_df = pd.concat(event_rows, ignore_index=True) if event_rows else pd.DataFrame(
        columns=["Site_ID", "event_id", "start_date", "peak_date", "end_date", "peak_dhw", "n_days"]
    )
    events_df.to_csv(WALKER_DHW_EVENTS_PATH, index=False, compression="gzip")
    print(f"  [DONE] Extracted {len(events_df)} DHW>=4 episodes across {events_df['Site_ID'].nunique()} / {n_sites} site files", flush=True)


def inspect_walker_and_mcwhorter() -> dict:
    w = pd.read_csv(WALKER_COVER_PATH, encoding="latin1", low_memory=False)
    w["Latitude_Degrees"] = pd.to_numeric(w["Latitude_Degrees"], errors="coerce")
    w["Longitude_Degrees"] = pd.to_numeric(w["Longitude_Degrees"], errors="coerce")
    w["Date_Year"] = pd.to_numeric(w["Date_Year"], errors="coerce")
    w["%Hard_Coral_Cover"] = pd.to_numeric(w["%Hard_Coral_Cover"], errors="coerce")

    ev = pd.read_csv(WALKER_DHW_EVENTS_PATH, parse_dates=["start_date", "peak_date", "end_date"])
    cyc = pd.read_csv(WALKER_CYCLONES_PATH, encoding="latin1", low_memory=False)

    is_gbr = w["Ecoregion_Name"].astype(str).str.contains("Great Barrier Reef", case=False, na=False) | (
        (w["Country_Name"].astype(str) == "Australia")
        & w["Latitude_Degrees"].between(-25.5, -9.5)
        & w["Longitude_Degrees"].between(142.0, 155.0)
    )
    site_counts = w.groupby("Site_ID")["Date_Year"].nunique()
    repeat_sites = int((site_counts >= 2).sum())
    repeat_non_gbr = int((w.loc[~is_gbr].groupby("Site_ID")["Date_Year"].nunique() >= 2).sum())

    mc = pd.read_csv(
        MCWHORTER_PATH,
        header=None,
        names=["dhw", "lat", "lon", "model_id", "ssp", "year"],
    )
    diag = dict(
        walker_rows=int(len(w)),
        walker_sites=int(w["Site_ID"].nunique()),
        walker_repeat_sites=repeat_sites,
        walker_non_gbr_repeat_sites=repeat_non_gbr,
        walker_year_min=int(w["Date_Year"].min()),
        walker_year_max=int(w["Date_Year"].max()),
        walker_realms=w["Realm_Name"].value_counts(dropna=False).to_dict(),
        walker_dhw4_episodes=int(len(ev)),
        walker_dhw4_sites=int(ev["Site_ID"].nunique()) if len(ev) else 0,
        walker_cyclone_rows=int(len(cyc)),
        mcwhorter_rows=int(len(mc)),
        mcwhorter_models=sorted(mc["model_id"].unique().tolist()),
        mcwhorter_ssps=sorted(mc["ssp"].unique().tolist()),
        mcwhorter_years=[int(mc["year"].min()), int(mc["year"].max())],
        mcwhorter_unique_cells=int(mc[["lat", "lon"]].drop_duplicates().shape[0]),
    )
    json_dump(diag, AUDIT / "global_data_diagnostics.json")
    print(
        f"  Walker 2024: {diag['walker_rows']} rows, {diag['walker_sites']} sites "
        f"(repeat={repeat_sites}, non-GBR repeat={repeat_non_gbr}), DHW>=4 episodes={diag['walker_dhw4_episodes']}, "
        f"cyclones={diag['walker_cyclone_rows']}"
    )
    print(
        f"  McWhorter 2022: {diag['mcwhorter_rows']} rows, cells={diag['mcwhorter_unique_cells']}, "
        f"models={diag['mcwhorter_models']}, ssps={diag['mcwhorter_ssps']}, years={diag['mcwhorter_years']}"
    )
    return diag


def build_global_reef_grid() -> pd.DataFrame:
    if GRID_PATH.exists() and GRID_PATH.stat().st_size > 1000:
        return pd.read_csv(GRID_PATH)
    w = pd.read_csv(WALKER_COVER_PATH, encoding="latin1", low_memory=False)
    w["lat"] = pd.to_numeric(w["Latitude_Degrees"], errors="coerce")
    w["lon"] = pd.to_numeric(w["Longitude_Degrees"], errors="coerce")
    w = w.dropna(subset=["lat", "lon"]).copy()
    w = w[w["lat"].between(-35.0, 35.0)].copy()
    w["lon360"] = np.mod(w["lon"], 360.0)
    w["is_gbr"] = w["Ecoregion_Name"].astype(str).str.contains("Great Barrier Reef", case=False, na=False) | (
        (w["Country_Name"].astype(str) == "Australia") & w["lat"].between(-25.5, -9.5) & w["lon360"].between(142.0, 155.0)
    )
    sites = pd.read_csv(PROCESSED / "reef_sites.csv")
    gbr_df = pd.DataFrame(
        dict(
            Site_ID=sites["reef_key"],
            lat=sites["latitude"],
            lon360=np.mod(sites["longitude"], 360.0),
            Realm_Name="Central Indo-Pacific",
            Ocean_Name="Pacific",
            is_gbr=True,
        )
    )
    comb = pd.concat(
        [
            w[["Site_ID", "lat", "lon360", "Realm_Name", "Ocean_Name", "is_gbr"]],
            gbr_df,
        ],
        ignore_index=True,
    )
    comb["grid_lat"] = np.floor(comb["lat"]).astype(float) + 0.5
    comb["grid_lon"] = np.floor(comb["lon360"]).astype(float) + 0.5
    comb["cell_id"] = comb.apply(lambda r: f"{r['grid_lat']:.1f}_{r['grid_lon']:.1f}", axis=1)

    def mode_or_first(s: pd.Series) -> str:
        s = s.dropna().astype(str)
        return s.mode().iloc[0] if not s.empty else "Unknown"

    grid = (
        comb.groupby("cell_id", as_index=False)
        .agg(
            lat=("grid_lat", "first"),
            lon=("grid_lon", "first"),
            realm=("Realm_Name", mode_or_first),
            ocean=("Ocean_Name", mode_or_first),
            n_sites=("Site_ID", "nunique"),
            is_gbr=("is_gbr", "any"),
        )
        .sort_values(["lat", "lon"])
        .reset_index(drop=True)
    )
    grid.to_csv(GRID_PATH, index=False)
    print(f"  Built global 1-deg reef grid: {len(grid)} cells (GBR cells={int(grid['is_gbr'].sum())})", flush=True)
    return grid


def find_zstore(session: requests.Session, activity: str, inst: str, model: str, exp: str, mem: str) -> tuple[str, str]:
    for grid in ("gr", "gn", "gr1"):
        prefix = f"CMIP6/{activity}/{inst}/{model}/{exp}/{mem}/Omon/tos/{grid}/"
        r = session.get(
            "https://storage.googleapis.com/storage/v1/b/cmip6/o",
            params={"prefix": prefix, "delimiter": "/"},
            timeout=25,
        )
        if r.status_code == 200:
            prefs = r.json().get("prefixes", [])
            if prefs:
                return f"https://storage.googleapis.com/cmip6/{prefs[-1].rstrip('/')}", grid
    raise RuntimeError(f"Missing Zarr store for {model} {exp} {mem}")


def _make_pooled_session(pool_size: int = 16) -> requests.Session:
    s = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def _fetch_bytes_parallel_range(chunk_url: str, n_workers: int = 12, session: requests.Session | None = None) -> bytes:
    """用持久连接池 + 12 线程并发 HTTP Range 分段拉取单个 Zarr 分块（支持 AWS S3 镜像自动切换）。"""
    sess = session or _make_pooled_session(n_workers + 4)
    # Try AWS cmip6-pds mirror if fast HEAD succeeds
    candidate_urls = [chunk_url]
    if chunk_url.startswith("https://storage.googleapis.com/cmip6/CMIP6/"):
        aws_url = chunk_url.replace("https://storage.googleapis.com/cmip6/CMIP6/", "https://cmip6-pds.s3.amazonaws.com/CMIP6/")
        candidate_urls = [aws_url, chunk_url]

    active_url = chunk_url
    size = 0
    accept_ranges = False
    for u in candidate_urls:
        try:
            rh = sess.head(u, timeout=12)
            if rh.status_code == 200:
                active_url = u
                size = int(rh.headers.get("Content-Length", 0))
                accept_ranges = rh.headers.get("Accept-Ranges") == "bytes"
                break
        except Exception:
            continue

    for attempt in range(3):
        try:
            if size <= 1_500_000 or not accept_ranges:
                r = sess.get(active_url, timeout=90)
                r.raise_for_status()
                return r.content

            part_size = max(1_048_576, math.ceil(size / n_workers))
            ranges = [(i, min(size - 1, i + part_size - 1)) for i in range(0, size, part_size)]

            def get_part(rng_pair: tuple[int, int]) -> bytes:
                lo, hi = rng_pair
                for sub_try in range(4):
                    try:
                        rp = sess.get(active_url, headers={"Range": f"bytes={lo}-{hi}"}, timeout=45)
                        rp.raise_for_status()
                        return rp.content
                    except Exception:
                        if sub_try == 3:
                            raise
                        time.sleep(1.5 * (sub_try + 1))
                raise RuntimeError("Unreachable")

            with ThreadPoolExecutor(max_workers=min(n_workers, len(ranges))) as ex:
                parts = list(ex.map(get_part, ranges))
            blob = b"".join(parts)
            assert len(blob) == size, f"Range length mismatch {len(blob)} != {size}"
            return blob
        except Exception:
            active_url = chunk_url  # fallback to GCS on retry
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {chunk_url}")


def _read_zarr_array_fast(store_url: str, zm: dict, var: str, time_chunk_indices: list[int] | None = None) -> tuple[np.ndarray, dict]:
    """直接解析 .zmetadata 并并行下载解码指定 Zarr 数组（可只取所需时间分块）。"""
    meta = zm[f"{var}/.zarray"]
    attrs = zm.get(f"{var}/.zattrs", {})
    shape = tuple(meta["shape"])
    chunks = tuple(meta["chunks"])
    dtype = np.dtype(meta["dtype"])
    order = meta.get("order", "C")
    comp = meta.get("compressor")
    codec = numcodecs.get_codec(comp) if comp else None

    chunk_counts = [math.ceil(s / c) for s, c in zip(shape, chunks)]
    axes_ranges = [range(n) for n in chunk_counts]
    if time_chunk_indices is not None:
        axes_ranges[0] = time_chunk_indices

    out_shape = list(shape)
    t_offset = 0
    if time_chunk_indices is not None:
        # Compute contiguous slice length if time_chunk_indices are selected
        t_lens = [min(chunks[0], shape[0] - c0 * chunks[0]) for c0 in time_chunk_indices]
        out_shape[0] = sum(t_lens)
    arr_out = np.empty(out_shape, dtype=dtype)

    t_pos_map = {}
    if time_chunk_indices is not None:
        cur = 0
        for c0 in time_chunk_indices:
            clen = min(chunks[0], shape[0] - c0 * chunks[0])
            t_pos_map[c0] = (cur, cur + clen)
            cur += clen

    for idx_tuple in itertools.product(*axes_ranges):
        chunk_key = ".".join(str(i) for i in idx_tuple)
        raw = _fetch_bytes_parallel_range(f"{store_url}/{var}/{chunk_key}")
        dec = codec.decode(raw) if codec else raw
        actual_shape = tuple(min(c, s - i * c) for i, s, c in zip(idx_tuple, shape, chunks))
        sub = np.frombuffer(dec, dtype=dtype).reshape(chunks, order=order)
        sub = sub[tuple(slice(0, a) for a in actual_shape)]
        slices = []
        for ax, (i, s, c) in enumerate(zip(idx_tuple, shape, chunks)):
            if ax == 0 and time_chunk_indices is not None:
                lo, hi = t_pos_map[i]
                slices.append(slice(lo, hi))
            else:
                slices.append(slice(i * c, min(s, (i + 1) * c)))
        arr_out[tuple(slices)] = sub

    val = arr_out.astype(float, copy=True)
    # Apply CF mask and scale/offset
    for fv_key in ("_FillValue", "missing_value"):
        fv = attrs.get(fv_key)
        if fv is not None:
            val[np.isclose(val, float(fv), equal_nan=False)] = np.nan
    zfv = meta.get("fill_value")
    if zfv is not None and isinstance(zfv, (int, float)) and not np.isnan(zfv):
        val[np.isclose(val, float(zfv), equal_nan=False)] = np.nan
    val[np.abs(val) > 1e10] = np.nan
    sf = attrs.get("scale_factor")
    ao = attrs.get("add_offset")
    if sf is not None:
        val = val * float(sf)
    if ao is not None:
        val = val + float(ao)
    return val, attrs


def _time_to_ym_from_zarr(store_url: str, zm: dict) -> tuple[np.ndarray, np.ndarray]:
    t_vals, t_attrs = _read_zarr_array_fast(store_url, zm, "time")
    dates = cftime.num2date(t_vals, units=t_attrs["units"], calendar=t_attrs.get("calendar", "standard"))
    yrs = np.array([int(d.year) for d in dates], dtype=int)
    mos = np.array([int(d.month) for d in dates], dtype=int)
    return yrs, mos


def _extract_lat_lon_from_zarr(store_url: str, zm: dict, spatial_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    z_vars = {k.split("/")[0] for k in zm if k.endswith("/.zarray")}
    lat_cands = [c for c in ("lat", "latitude", "nav_lat", "TLAT") if c in z_vars]
    lon_cands = [c for c in ("lon", "longitude", "nav_lon", "TLONG") if c in z_vars]
    if not lat_cands:
        lat_cands = [v for v in z_vars if "lat" in v.lower() and "bnds" not in v.lower() and "vert" not in v.lower()]
    if not lon_cands:
        lon_cands = [v for v in z_vars if "lon" in v.lower() and "bnds" not in v.lower() and "vert" not in v.lower()]
    lat_v, _ = _read_zarr_array_fast(store_url, zm, lat_cands[0])
    lon_v, _ = _read_zarr_array_fast(store_url, zm, lon_cands[0])
    if lat_v.ndim == 1 and lon_v.ndim == 1:
        if len(lat_v) == spatial_shape[0] and len(lon_v) == spatial_shape[1]:
            lon2d, lat2d = np.meshgrid(lon_v, lat_v)
        else:
            lat2d, lon2d = np.meshgrid(lat_v, lon_v)
            lat2d, lon2d = lat2d.T, lon2d.T
    elif lat_v.ndim == 2:
        lat2d, lon2d = lat_v, lon_v
        if lat2d.shape != spatial_shape:
            lat2d, lon2d = lat2d.T, lon2d.T
    else:
        raise ValueError(f"Unsupported lat/lon dims: {lat_v.shape}, {lon_v.shape}")
    return lat2d, np.mod(lon2d, 360.0)


def _latlon_to_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    la = np.deg2rad(lat_deg)
    lo = np.deg2rad(lon_deg)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def extract_one_esm(inst: str, model: str, mem: str, grid: pd.DataFrame) -> Path:
    CMIP6_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CMIP6_CACHE_DIR / f"{model}_dhw_annual.csv.gz"
    if out_path.exists() and out_path.stat().st_size > 5000:
        print(f"  [CMIP6 CACHE HIT] {model} -> {out_path.name}", flush=True)
        return out_path

    session = requests.Session()
    t0 = time.time()
    print(f"  [CMIP6 EXTRACT] {model} ({mem}) via parallel HTTP-Range...", flush=True)
    hist_url, _ = find_zstore(session, "CMIP", inst, model, "historical", mem)
    zm_h = requests.get(hist_url + "/.zmetadata", timeout=20).json()["metadata"]
    yrs_h, mos_h = _time_to_ym_from_zarr(hist_url, zm_h)
    tos_meta_h = zm_h["tos/.zarray"]
    t_chunk_h = int(tos_meta_h["chunks"][0])
    spatial_shape = tuple(tos_meta_h["shape"][1:])

    idx_85_14 = np.where((yrs_h >= 1985) & (yrs_h <= 2014))[0]
    needed_chunks_h = sorted({int(i // t_chunk_h) for i in idx_85_14})
    arr_h_chunks, _ = _read_zarr_array_fast(hist_url, zm_h, "tos", time_chunk_indices=needed_chunks_h)
    chunk_global_idx_h = np.concatenate([
        np.arange(c0 * t_chunk_h, min(tos_meta_h["shape"][0], (c0 + 1) * t_chunk_h))
        for c0 in needed_chunks_h
    ])
    local_mask_h = np.isin(chunk_global_idx_h, idx_85_14)
    arr_h_sub = arr_h_chunks[local_mask_h]
    yrs_h_sub = yrs_h[idx_85_14]
    mos_h_sub = mos_h[idx_85_14]

    lat2d, lon2d = _extract_lat_lon_from_zarr(hist_url, zm_h, spatial_shape)
    sample_slice = arr_h_sub[0]
    ocean_mask = np.isfinite(sample_slice) & np.isfinite(lat2d) & np.isfinite(lon2d) & (np.abs(sample_slice) < 400.0)
    ocean_flat_idx = np.flatnonzero(ocean_mask.ravel())
    ocean_xyz = _latlon_to_xyz(lat2d.ravel()[ocean_flat_idx], lon2d.ravel()[ocean_flat_idx])
    reef_xyz = _latlon_to_xyz(grid["lat"].to_numpy(), grid["lon"].to_numpy())

    tree = cKDTree(ocean_xyz)
    chord_dist, nn_pos = tree.query(reef_xyz)
    dist_km = 2.0 * 6371.0 * np.arcsin(np.clip(chord_dist / 2.0, 0.0, 1.0))
    matched_flat_idx = ocean_flat_idx[nn_pos]
    valid_grid = dist_km <= 250.0
    if valid_grid.sum() < len(grid) * 0.90:
        raise RuntimeError(f"{model}: too many grid cells >250km from ocean ({(~valid_grid).sum()})")

    uniq_flat, inv_idx = np.unique(matched_flat_idx, return_inverse=True)
    sst_h = arr_h_sub.reshape(len(idx_85_14), -1)[:, uniq_flat]
    if np.nanmean(sst_h) > 100.0:
        sst_h = sst_h - 273.15

    mmm = np.full(len(uniq_flat), np.nan, dtype=float)
    for m in range(1, 13):
        sel = (yrs_h_sub >= 1985) & (yrs_h_sub <= 2012) & (mos_h_sub == m)
        x = yrs_h_sub[sel].astype(float)
        y = sst_h[sel, :]
        xm = x.mean()
        dx = x - xm
        ym = np.nanmean(y, axis=0)
        slope = np.nansum(dx[:, None] * (y - ym[None, :]), axis=0) / np.sum(dx ** 2)
        intercept = ym - slope * xm
        mmm = np.fmax(mmm, intercept + slope * 1988.2857) if m > 1 else (intercept + slope * 1988.2857)

    grid_lat = grid["lat"].to_numpy()
    valid_cell_idx = np.where(valid_grid)[0]
    cell_ids = grid["cell_id"].to_numpy()
    s_idx = (grid_lat < 0) & valid_grid
    n_idx = (grid_lat >= 0) & valid_grid

    def compute_dhw_series(sst_mat: np.ndarray, yrs: np.ndarray, mos: np.ndarray, exp_name: str, yr_min: int, yr_max: int) -> pd.DataFrame:
        hs_all = np.maximum(0.0, sst_mat - mmm[None, :])
        hs_05 = np.where(hs_all >= 0.5, hs_all, 0.0)
        dhm_all = np.zeros_like(hs_all)
        dhm_05 = np.zeros_like(hs_05)
        for k in range(len(yrs)):
            k0 = max(0, k - 2)
            dhm_all[k, :] = np.nansum(hs_all[k0 : k + 1, :], axis=0)
            dhm_05[k, :] = np.nansum(hs_05[k0 : k + 1, :], axis=0)

        dhm_cell = dhm_all[:, inv_idx]
        dhm05_cell = dhm_05[:, inv_idx]
        hs_cell = hs_all[:, inv_idx]

        rows = []
        for y in range(yr_min, yr_max + 1):
            m_south = (yrs + (mos >= 7).astype(int)) == y
            m_north = yrs == y
            max_dhm_raw = np.full(len(grid), np.nan)
            max_dhm_05 = np.full(len(grid), np.nan)
            max_hs_val = np.full(len(grid), np.nan)
            if m_south.any() and s_idx.any():
                max_dhm_raw[s_idx] = np.nanmax(dhm_cell[m_south][:, s_idx], axis=0)
                max_dhm_05[s_idx] = np.nanmax(dhm05_cell[m_south][:, s_idx], axis=0)
                max_hs_val[s_idx] = np.nanmax(hs_cell[m_south][:, s_idx], axis=0)
            if m_north.any() and n_idx.any():
                max_dhm_raw[n_idx] = np.nanmax(dhm_cell[m_north][:, n_idx], axis=0)
                max_dhm_05[n_idx] = np.nanmax(dhm05_cell[m_north][:, n_idx], axis=0)
                max_hs_val[n_idx] = np.nanmax(hs_cell[m_north][:, n_idx], axis=0)
            rows.append(
                pd.DataFrame(
                    dict(
                        model=model,
                        ssp=exp_name,
                        year=y,
                        cell_id=cell_ids[valid_cell_idx],
                        dhm_raw=np.round(max_dhm_raw[valid_cell_idx], 4),
                        dhm_05=np.round(max_dhm_05[valid_cell_idx], 4),
                        dhw_eq=np.round(4.345 * max_dhm_raw[valid_cell_idx], 4),
                        max_hs=np.round(max_hs_val[valid_cell_idx], 4),
                    )
                )
            )
        return pd.concat(rows, ignore_index=True)

    frames = [compute_dhw_series(sst_h, yrs_h_sub, mos_h_sub, "historical", 1986, 2014)]
    tail_sst_h = sst_h[-6:, :]
    tail_yrs_h = yrs_h_sub[-6:]
    tail_mos_h = mos_h_sub[-6:]

    for exp in ("ssp126", "ssp245", "ssp370", "ssp585"):
        exp_url, _ = find_zstore(session, "ScenarioMIP", inst, model, exp, mem)
        zm_e = requests.get(exp_url + "/.zmetadata", timeout=20).json()["metadata"]
        yrs_e, mos_e = _time_to_ym_from_zarr(exp_url, zm_e)
        tos_meta_e = zm_e["tos/.zarray"]
        t_chunk_e = int(tos_meta_e["chunks"][0])
        idx_15_00 = np.where((yrs_e >= 2015) & (yrs_e <= 2100))[0]
        needed_chunks_e = sorted({int(i // t_chunk_e) for i in idx_15_00})
        arr_e_chunks, _ = _read_zarr_array_fast(exp_url, zm_e, "tos", time_chunk_indices=needed_chunks_e)
        chunk_global_idx_e = np.concatenate([
            np.arange(c0 * t_chunk_e, min(tos_meta_e["shape"][0], (c0 + 1) * t_chunk_e))
            for c0 in needed_chunks_e
        ])
        local_mask_e = np.isin(chunk_global_idx_e, idx_15_00)
        arr_e_sub = arr_e_chunks[local_mask_e]
        sst_e = arr_e_sub.reshape(len(idx_15_00), -1)[:, uniq_flat]
        if np.nanmean(sst_e) > 100.0:
            sst_e = sst_e - 273.15
        sst_comb = np.vstack([tail_sst_h, sst_e])
        yrs_comb = np.concatenate([tail_yrs_h, yrs_e[idx_15_00]])
        mos_comb = np.concatenate([tail_mos_h, mos_e[idx_15_00]])
        frames.append(compute_dhw_series(sst_comb, yrs_comb, mos_comb, exp, 2015, 2100))
        print(f"    -> {model} {exp} done ({time.time() - t0:.1f}s elapsed)", flush=True)

    full = pd.concat(frames, ignore_index=True)
    tmp_out = CMIP6_CACHE_DIR / f"{model}_dhw_annual.tmp.csv.gz"
    full.to_csv(tmp_out, index=False, compression="gzip")
    os.replace(tmp_out, out_path)
    print(f"  [CMIP6 DONE] {model}: {len(full)} rows in {time.time() - t0:.1f}s", flush=True)
    return out_path


def run_fetch(offline_only: bool) -> None:
    if offline_only:
        for p in (WALKER_COVER_PATH, WALKER_COEFF_PATH, WALKER_DHW_EVENTS_PATH, WALKER_CYCLONES_PATH, MCWHORTER_PATH, GRID_PATH, CMIP6_MASTER_PATH):
            assert p.exists() and p.stat().st_size > 500, f"Offline mode missing cache: {p}"
        inspect_walker_and_mcwhorter()
        print("全球与 CMIP6 离线缓存完整性校验通过。", flush=True)
        return

    s = requests.Session()
    s.headers.update({"User-Agent": "python-requests/2.31 (academic-research)"})

    print("1. 拉取 Walker et al. (2024) 完整数据包及 McWhorter et al. (2022) GBR 10 km CMIP6 DHW...", flush=True)
    download_file(s, WALKER_COVER_URL, WALKER_COVER_PATH, min_bytes=5_000_000)
    download_file(s, WALKER_COEFF_URL, WALKER_COEFF_PATH, min_bytes=200_000)
    download_file(s, WALKER_ZIP_URL, WALKER_ZIP_PATH, min_bytes=200_000_000)
    download_file(s, MCWHORTER_DHW_URL, MCWHORTER_PATH, min_bytes=20_000_000)
    extract_walker_disturbance_archive()
    inspect_walker_and_mcwhorter()

    print("2. 构建全球 1°x1° 珊瑚礁联合网格...", flush=True)
    grid = build_global_reef_grid()

    print("3. 并发 Range 提取 8 模式独立机构 CMIP6 Omon/tos 珊瑚礁热胁迫年值...", flush=True)
    succeeded: dict[str, Path] = {}
    failed: dict[str, str] = {}
    for inst, model, mem in CMIP6_PRIMARY_ESMS + CMIP6_FALLBACK_ESMS:
        if len(succeeded) >= 8:
            break
        try:
            succeeded[model] = extract_one_esm(inst, model, mem, grid)
        except Exception as e:
            failed[model] = f"{type(e).__name__}: {e}"
            print(f"  [WARN] {model} failed ({failed[model]}), continuing...", flush=True)

    assert len(succeeded) >= 8, f"Too few CMIP6 ESMs succeeded ({len(succeeded)}): {failed}"
    parts = [pd.read_csv(succeeded[m]) for m in sorted(succeeded)]
    master = pd.concat(parts, ignore_index=True)
    master.to_csv(CMIP6_MASTER_PATH, index=False, compression="gzip")

    manifest = dict(
        walker_cover_sha256=sha(WALKER_COVER_PATH),
        walker_coeff_sha256=sha(WALKER_COEFF_PATH),
        walker_dhw_events_sha256=sha(WALKER_DHW_EVENTS_PATH),
        walker_cyclones_sha256=sha(WALKER_CYCLONES_PATH),
        mcwhorter_sha256=sha(MCWHORTER_PATH),
        grid_cells=int(len(grid)),
        cmip6_models=sorted(succeeded.keys()),
        cmip6_failed=failed,
        cmip6_rows=int(len(master)),
        cmip6_master_sha256=sha(CMIP6_MASTER_PATH),
    )
    json_dump(manifest, AUDIT / "global_cmip6_manifest.json")
    print(f"全球与 {len(succeeded)} 模式 CMIP6 缓存构建完成：models={manifest['cmip6_models']}, rows={len(master)}", flush=True)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline-only", action="store_true")
    args = parser.parse_args()
    run_fetch(args.offline_only)


if __name__ == "__main__":
    main()
