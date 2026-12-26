"""构建 144 个独立 LTMP 礁区坐标主表，并从 CoastWatch NOAA_DHW_Lon0360 (CoralTemp v3.1) 补齐 1985–2026 年逐日与月度最大 DHW。"""
from __future__ import annotations

import argparse
import calendar
import hashlib
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import xarray as xr
from pyproj import Geod
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
AUDIT = ROOT / "analysis"
BACKUP_ROOT = Path(os.environ.get("GBR_AIMS_BACKUP_ROOT", str(RAW / "GBR_AIMS_Data_Backup")))
STAR_DLS_SITES = Path(os.environ.get("GBR_REEF_SITES_STOCK", str(PROCESSED / "reef_sites.csv")))

NRM_NAMES = {"burdekin", "burnett mary", "cape york", "fitzroy", "mackay whitsunday", "wet tropics"}
MMP_ONLY_REEFS = {
    "barren island",
    "double cone island",
    "dunk island",
    "frankland islands",
    "geoffrey bay",
    "high island",
    "hook island",
    "humpy island and halfway island",
    "north barnard islands",
    "pelican island",
    "seaforth island",
    "snapper island",
}
MMP_COORD_LOOKUP = {
    "barren island": (-23.15700, 151.07360),
    "double cone island": (-20.10734, 148.71393),
    "dunk island": (-17.94389, 146.15361),
    "frankland islands": (-17.20950, 146.07715),  # Normanby-Mabel Reef
    "geoffrey bay": (-19.15416, 146.86458),       # Magnetic Island Reef No. 2
    "high island": (-17.15750, 146.00861),
    "hook island": (-20.12861, 148.92611),
    "humpy island and halfway island": (-23.21116, 150.96768),
    "north barnard islands": (-17.67463, 146.17664),  # Jessie-Kent Reef
    "pelican island": (-23.24312, 150.87335),     # Keppels Pelican Island Reef
    "seaforth island": (-20.47167, 149.04444),
    "snapper island": (-16.29472, 145.49861),
}

ERDDAP_BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/NOAA_DHW_Lon0360.nc"
GEOD = Geod(ellps="WGS84")
LAT_MIN, LAT_MAX = -24.5, -10.5
LON_MIN, LON_MAX = 142.5, 153.2


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def assign_nrm_region(df: pd.DataFrame) -> pd.Series:
    nrm_shp = RAW / "NRM_Terrestrial_and_Marine_Regions_GBR_GDA20" / "NRM_Terrestrial_and_Marine_Regions_GBR_GDA20.shp"
    nrm_gdf = gpd.read_file(nrm_shp).to_crs("EPSG:4326")
    pts = gpd.GeoDataFrame(
        df[["reef_key"]].copy(),
        geometry=[Point(lon, lat) for lon, lat in zip(df["longitude"], df["latitude"])],
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(pts, nrm_gdf[["NAME", "geometry"]], how="left", predicate="within")
    joined = joined.drop_duplicates("reef_key").set_index("reef_key")["NAME"]
    # Nearest fallback for any reef slightly outside polygon boundary
    missing = joined[joined.isna()].index.tolist()
    if missing:
        nrm_proj = nrm_gdf.to_crs("EPSG:3577")
        pts_proj = pts[pts["reef_key"].isin(missing)].to_crs("EPSG:3577")
        nearest = gpd.sjoin_nearest(pts_proj, nrm_proj[["NAME", "geometry"]], how="left").drop_duplicates("reef_key").set_index("reef_key")["NAME"]
        joined.loc[missing] = nearest.loc[missing]
    return df["reef_key"].map(joined)


def build_reef_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    sm = pd.read_csv(BACKUP_ROOT / "source_manifest.csv")
    pref = sm[sm["preferred"] == True].copy()

    # Read existing verified coordinates
    cee_sites_path = PROCESSED / "reef_sites.csv"
    if cee_sites_path.exists():
        r_cee = pd.read_csv(cee_sites_path)
    else:
        r_cee = pd.DataFrame(columns=["reef_key", "latitude", "longitude"])
    r_star = pd.read_csv(STAR_DLS_SITES)

    coords = pd.concat(
        [
            r_cee[["reef_key", "latitude", "longitude"]],
            r_star[["reef_key", "latitude", "longitude"]],
        ],
        ignore_index=True,
    ).drop_duplicates("reef_key", keep="first")

    all_keys = set(pref["reef_key"].unique())
    ltmp_keys = sorted(all_keys - NRM_NAMES - MMP_ONLY_REEFS)
    sites = pd.DataFrame({"reef_key": ltmp_keys}).merge(coords, on="reef_key", how="left")
    assert sites["latitude"].notna().all() and sites["longitude"].notna().all(), "存在缺失坐标的 LTMP 礁区"
    assert len(sites) == 144, f"预期 144 个 LTMP 礁区，实际 {len(sites)}"

    # Extract shelf and official reef display name from AIMS exports
    shelf_map: dict[str, str] = {}
    reef_name_map: dict[str, str] = {}
    for cat in ["photo_hc", "manta_hc", "benthic", "juvenile", "cots"]:
        sub = pref[pref["category"] == cat]
        for _, row in sub.iterrows():
            rk = row["reef_key"]
            if rk not in ltmp_keys:
                continue
            if rk not in reef_name_map:
                reef_name_map[rk] = row["reef"]
            if rk not in shelf_map and cat in {"photo_hc", "manta_hc", "benthic", "juvenile"}:
                df_tmp = pd.read_csv(BACKUP_ROOT / row["backup_relative_path"], usecols=lambda c: c in {"shelf", "domain_name"})
                if "shelf" in df_tmp.columns:
                    vals = [str(v).strip() for v in df_tmp["shelf"].dropna().unique() if str(v).strip()]
                    if vals:
                        shelf_map[rk] = vals[0]

    sites["reef_name"] = sites["reef_key"].map(reef_name_map)
    sites["shelf"] = sites["reef_key"].map(shelf_map).fillna("Unknown")
    sites["nrm_region"] = assign_nrm_region(sites)

    # Platform availability flags (strictly LTMP for photo/manta/benthic/fish/juv)
    def has_cat(cat: str, series_prefix: str | None = None) -> set[str]:
        sub = pref[pref["category"] == cat]
        if series_prefix:
            sub = sub[sub["series"].fillna("").str.startswith(series_prefix)]
        return set(sub["reef_key"].unique())

    s_photo = has_cat("photo_hc", "LTMP")
    s_manta = has_cat("manta_hc", "LTMP")
    s_cots = has_cat("cots", None)
    s_ben = has_cat("benthic", "LTMP")
    s_fish = has_cat("fish", "LTMP")
    s_juv = has_cat("juvenile", "LTMP")

    sites["in_photo"] = sites["reef_key"].isin(s_photo)
    sites["in_manta"] = sites["reef_key"].isin(s_manta)
    sites["in_cots"] = sites["reef_key"].isin(s_cots)
    sites["in_benthic"] = sites["reef_key"].isin(s_ben)
    sites["in_fish"] = sites["reef_key"].isin(s_fish)
    sites["in_juv"] = sites["reef_key"].isin(s_juv)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    sites.to_csv(PROCESSED / "reef_sites.csv", index=False, encoding="utf-8-sig", float_format="%.10g")

    # Build MMP inshore reef sites (using GBR_Features island/reef centroids for 12 MMP-only + fitzroy island)
    mmp_rows = []
    for rk in sorted(MMP_ONLY_REEFS):
        lat, lon = MMP_COORD_LOOKUP[rk]
        mmp_rows.append({"reef_key": rk, "reef_name": rk.title(), "latitude": lat, "longitude": lon, "program": "MMP"})
    fitz = sites[sites["reef_key"] == "fitzroy island"].iloc[0]
    mmp_rows.append({"reef_key": "fitzroy island", "reef_name": fitz["reef_name"], "latitude": fitz["latitude"], "longitude": fitz["longitude"], "program": "MMP"})
    mmp_df = pd.DataFrame(mmp_rows)
    mmp_df["nrm_region"] = assign_nrm_region(mmp_df)
    mmp_df.to_csv(PROCESSED / "mmp_reef_sites.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    return sites, mmp_df


def month_list(start_ym: str = "1985-04", end_ym: str = "2026-06") -> list[tuple[int, int]]:
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    out = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def fetch_and_extract_month(
    ym: tuple[int, int],
    sites_all: pd.DataFrame,
    chunk_dir: Path,
    cool_stride: int = 5,
    max_retries: int = 4,
) -> dict:
    yr, mo = ym
    tag = f"{yr}{mo:02d}"
    chunk_path = chunk_dir / f"{tag}.csv"
    last_day = calendar.monthrange(yr, mo)[1]
    stride = 1 if mo in {12, 1, 2, 3, 4, 5, 6} else cool_stride
    t0_str = f"{yr}-{mo:02d}-01T12:00:00Z"
    t1_str = f"{yr}-{mo:02d}-{last_day:02d}T12:00:00Z"
    url = f"{ERDDAP_BASE}?CRW_DHW[({t0_str}):{stride}:({t1_str})][({LAT_MIN}):1:({LAT_MAX})][({LON_MIN}):1:({LON_MAX})]"

    if chunk_path.exists() and chunk_path.stat().st_size > 100:
        df_cached = pd.read_csv(chunk_path)
        return {
            "ym": tag,
            "year": yr,
            "month": mo,
            "stride": stride,
            "status": "cached",
            "n_rows": len(df_cached),
            "url": url,
            "sha256": "",
            "bytes": 0,
        }

    content = None
    last_err = ""
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=90)
            if resp.status_code == 404:
                return {"ym": tag, "year": yr, "month": mo, "stride": stride, "status": "http_404", "n_rows": 0, "url": url, "sha256": "", "bytes": 0}
            resp.raise_for_status()
            content = resp.content
            break
        except Exception as exc:
            last_err = str(exc)
            time.sleep(2.0 * (2 ** attempt))

    if content is None:
        return {"ym": tag, "year": yr, "month": mo, "stride": stride, "status": f"error:{last_err[:120]}", "n_rows": 0, "url": url, "sha256": "", "bytes": 0}

    h = sha256_bytes(content)
    fd, tmp_name = tempfile.mkstemp(suffix=".nc")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_bytes(content)
        with xr.open_dataset(tmp_path) as ds:
            assert str(ds.attrs.get("product_version", "")) == "3.1", f"Unexpected version: {ds.attrs.get('product_version')}"
            lats = ds["latitude"].values.astype(float)
            lons = ds["longitude"].values.astype(float)
            times = pd.to_datetime(ds["time"].values).tz_localize(None).normalize()
            arr = ds["CRW_DHW"].values  # shape: (T, Lat, Lon)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    # Build ocean cell validity mask (valid if finite on first or any day in month)
    valid_mask = np.any(np.isfinite(arr), axis=0)  # (Lat, Lon)
    valid_ij = np.argwhere(valid_mask)
    valid_lats = lats[valid_ij[:, 0]]
    valid_lons = lons[valid_ij[:, 1]]

    # Match each reef once to nearest valid ocean grid cell (< 10 km)
    rows = []
    for site in sites_all.itertuples():
        _, _, dists_m = GEOD.inv(
            np.full(len(valid_lats), site.longitude),
            np.full(len(valid_lats), site.latitude),
            valid_lons,
            valid_lats,
        )
        best_idx = int(np.argmin(dists_m))
        dist_km = float(dists_m[best_idx] / 1000.0)
        if dist_km > 10.0:
            raise ValueError(f"礁区 {site.reef_key} 最近有效海网格距离 {dist_km:.2f} km > 10 km")
        i_lat, j_lon = int(valid_ij[best_idx, 0]), int(valid_ij[best_idx, 1])
        vals = arr[:, i_lat, j_lon].astype(float)
        glat = float(lats[i_lat])
        glon = float(lons[j_lon])
        for t, v in zip(times, vals):
            if np.isfinite(v):
                rows.append((site.reef_key, t.strftime("%Y-%m-%d"), round(float(v), 4), round(glat, 4), round(glon, 4), round(dist_km, 3)))

    df_chunk = pd.DataFrame(rows, columns=["reef_key", "date", "DHW", "grid_lat", "grid_lon", "distance_km"])
    df_chunk.to_csv(chunk_path, index=False)
    return {
        "ym": tag,
        "year": yr,
        "month": mo,
        "stride": stride,
        "status": "downloaded",
        "n_rows": len(df_chunk),
        "url": url,
        "sha256": h,
        "bytes": len(content),
    }


def cross_validate(daily_new: pd.DataFrame) -> pd.DataFrame:
    old_path = PROCESSED / "daily_thermal.csv"
    if not old_path.exists():
        return pd.DataFrame()
    old = pd.read_csv(old_path, usecols=["reef_key", "date", "DHW"], parse_dates=["date"])
    old["date"] = old["date"].dt.strftime("%Y-%m-%d")
    merged = daily_new.merge(old, on=["reef_key", "date"], suffixes=("_new", "_old"))
    merged["abs_diff"] = (merged["DHW_new"] - merged["DHW_old"]).abs()

    per_reef = (
        merged.groupby("reef_key")
        .agg(
            n_matched_days=("abs_diff", "count"),
            corr=("DHW_new", lambda s: s.corr(merged.loc[s.index, "DHW_old"]) if s.std() > 0 and merged.loc[s.index, "DHW_old"].std() > 0 else np.nan),
            median_abs_diff=("abs_diff", "median"),
            mean_abs_diff=("abs_diff", "mean"),
            max_abs_diff=("abs_diff", "max"),
            max_dhw_new=("DHW_new", "max"),
            max_dhw_old=("DHW_old", "max"),
        )
        .reset_index()
    )
    # Monthly max comparison across matched months
    m_new = merged.assign(ym=merged["date"].str.slice(0, 7)).groupby(["reef_key", "ym"])["DHW_new"].max()
    m_old = merged.assign(ym=merged["date"].str.slice(0, 7)).groupby(["reef_key", "ym"])["DHW_old"].max()
    m_df = pd.concat([m_new, m_old], axis=1).dropna()
    m_corr = float(m_df["DHW_new"].corr(m_df["DHW_old"]))
    m_med = float((m_df["DHW_new"] - m_df["DHW_old"]).abs().median())
    m_max = float((m_df["DHW_new"] - m_df["DHW_old"]).abs().max())

    daily_corr = float(merged["DHW_new"].corr(merged["DHW_old"]))
    daily_med = float(merged["abs_diff"].median())
    daily_max = float(merged["abs_diff"].max())
    print(
        f"[Cross-Validation] matched_days={len(merged)}, reefs={merged['reef_key'].nunique()}, "
        f"daily r={daily_corr:.6f} (median_diff={daily_med:.4f}, max_diff={daily_max:.4f}), "
        f"monthly_max r={m_corr:.6f} (median_diff={m_med:.4f}, max_diff={m_max:.4f})",
        flush=True,
    )
    summary_row = pd.DataFrame([{
        "reef_key": "__OVERALL_SUMMARY__",
        "n_matched_days": len(merged),
        "corr": daily_corr,
        "median_abs_diff": daily_med,
        "mean_abs_diff": float(merged["abs_diff"].mean()),
        "max_abs_diff": daily_max,
        "max_dhw_new": m_corr,
        "max_dhw_old": m_med,
    }])
    out = pd.concat([summary_row, per_reef], ignore_index=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    out.to_csv(AUDIT / "noaa_dhw_cross_validation.csv", index=False, encoding="utf-8-sig")
    assert daily_corr > 0.99, f"交叉验证相关系数过低: {daily_corr}"
    return out


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cool-stride", type=int, default=5)
    parser.add_argument("--end-ym", type=str, default="2026-06")
    parser.add_argument("--offline-only", action="store_true")
    args = parser.parse_args()

    sites, mmp_df = build_reef_tables()
    sites_all = pd.concat(
        [sites[["reef_key", "latitude", "longitude"]], mmp_df[["reef_key", "latitude", "longitude"]]],
        ignore_index=True,
    ).drop_duplicates("reef_key")
    print(f"坐标主表完成: LTMP={len(sites)} 礁, 总提取(含MMP)={len(sites_all)} 礁", flush=True)

    daily_gz = RAW / "noaa_daily_dhw_144reefs.csv.gz"
    monthly_csv = RAW / "noaa_monthly_dhw_144reefs.csv"
    manifest_csv = RAW / "noaa_dhw_manifest.csv"

    if args.offline_only and daily_gz.exists() and monthly_csv.exists():
        print("检测到持久化提取缓存，离线直接复用。", flush=True)
        return

    chunk_dir = RAW / "noaa_dhw_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    months = month_list("1985-04", args.end_ym)

    t0 = time.time()
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_and_extract_month, ym, sites_all, chunk_dir, args.cool_stride): ym for ym in months}
        done_cnt = 0
        for fut in as_completed(futs):
            rec = fut.result()
            records.append(rec)
            done_cnt += 1
            if done_cnt % 30 == 0 or done_cnt == len(months):
                elapsed = time.time() - t0
                print(f"进度 {done_cnt}/{len(months)} 月 ({elapsed:.1f}s), 最新 {rec['ym']}: {rec['status']} rows={rec['n_rows']}", flush=True)

    man = pd.DataFrame(records).sort_values("ym")
    man.to_csv(manifest_csv, index=False, encoding="utf-8-sig")
    failed = man[~man["status"].isin(["downloaded", "cached", "http_404"])]
    assert len(failed) <= max(5, int(0.05 * len(months))), f"过多月份下载失败: {len(failed)}"

    # Merge all chunks
    chunk_files = sorted(chunk_dir.glob("*.csv"))
    assert len(chunk_files) > 400, f"有效月份分块过少: {len(chunk_files)}"
    daily_df = pd.concat([pd.read_csv(p) for p in chunk_files], ignore_index=True)
    daily_df = daily_df.sort_values(["reef_key", "date"]).drop_duplicates(["reef_key", "date"])
    daily_df.to_csv(daily_gz, index=False, compression="gzip")

    dt_parsed = pd.to_datetime(daily_df["date"])
    daily_df["year"] = dt_parsed.dt.year
    daily_df["month"] = dt_parsed.dt.month
    daily_df["aims_year"] = np.where(daily_df["month"] >= 7, daily_df["year"] + 1, daily_df["year"])
    monthly_df = (
        daily_df.groupby(["reef_key", "year", "month", "aims_year"], as_index=False)
        .agg(
            dhw_max=("DHW", "max"),
            dhw_mean=("DHW", "mean"),
            n_obs=("DHW", "count"),
            grid_lat=("grid_lat", "first"),
            grid_lon=("grid_lon", "first"),
            distance_km=("distance_km", "first"),
        )
    )
    monthly_df["source_file"] = "CoastWatch NOAA_DHW_Lon0360 (CoralTemp v3.1)"
    monthly_df.to_csv(monthly_csv, index=False, encoding="utf-8-sig")
    print(f"已输出 {daily_gz.name} ({len(daily_df)} 行) 与 {monthly_csv.name} ({len(monthly_df)} 行)", flush=True)

    cross_validate(daily_df[["reef_key", "date", "DHW"]])


if __name__ == "__main__":
    main()
