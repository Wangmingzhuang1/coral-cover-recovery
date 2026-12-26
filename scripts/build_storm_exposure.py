"""基于 BOM 气旋轨迹重建 144 个独立 LTMP 礁区与 MMP 敏感性礁区的 100 km 径向持续风代理暴露。"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from pyproj import Geod

from data_sources import AUDIT, CUTOFF, PROCESSED, RAW, json_dump, load_mmp_reef_sites, load_reef_sites, save

GEOD = Geod(ellps="WGS84")
RMAX_KM = 45.0
DECAY = 0.8
BUFFER_KM = 100.0
THRESHOLD = 17.5


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ltmp_sites = load_reef_sites()[["reef_key", "latitude", "longitude"]].copy()
    mmp_path = PROCESSED / "mmp_reef_sites.csv"
    if mmp_path.exists():
        mmp_sites = load_mmp_reef_sites()[["reef_key", "latitude", "longitude"]].copy()
        sites = pd.concat([ltmp_sites, mmp_sites], ignore_index=True).drop_duplicates("reef_key")
    else:
        sites = ltmp_sites

    d = pd.read_csv(RAW / "IDCKMSTM0S.csv", skiprows=4, encoding="latin1", low_memory=False)
    d["source_row"] = np.arange(len(d)) + 6
    d["time"] = pd.to_datetime(d["TM"], format="mixed", errors="coerce")
    d["track_id"] = d["DISTURBANCE_ID"].fillna("").astype(str).str.strip()
    for c in ["LAT", "LON", "MAX_WIND_SPD", "MAX_WIND_GUST", "WIND_SPD_PER"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    # 仅使用 10 分钟平均持续风（或按澳大利亚 BOM 默认 10 分钟口径的未知平均时长记录），不以阵风替代
    d["wind_ms"] = d["MAX_WIND_SPD"].where(d["WIND_SPD_PER"].isna() | d["WIND_SPD_PER"].eq(10))
    d = d[d["time"].between("1980-01-01", CUTOFF + pd.Timedelta(days=1))].dropna(subset=["LAT", "LON", "time"])
    assert d["track_id"].ne("").all(), "存在无稳定气旋编号的记录"

    rows = []
    for track, g in d.groupby("track_id"):
        g = g.sort_values("time")
        if g["time"].duplicated().any():
            g = g.drop_duplicates(["time", "LAT", "LON", "wind_ms"])
            assert not g["time"].duplicated().any(), f"同气旋同时间记录冲突: {track}"
        if len(g) < 2:
            continue
        a = g.iloc[:-1].reset_index(drop=True)
        b = g.iloc[1:].reset_index(drop=True)
        for site in sites.itertuples():
            lon = np.full(len(a), site.longitude)
            lat = np.full(len(a), site.latitude)
            az1, _, r1 = GEOD.inv(lon, lat, a["LON"].to_numpy(), a["LAT"].to_numpy())
            az2, _, r2 = GEOD.inv(lon, lat, b["LON"].to_numpy(), b["LAT"].to_numpy())
            x1 = r1 / 1000.0 * np.sin(np.radians(az1))
            y1 = r1 / 1000.0 * np.cos(np.radians(az1))
            x2 = r2 / 1000.0 * np.sin(np.radians(az2))
            y2 = r2 / 1000.0 * np.cos(np.radians(az2))
            vx, vy = x2 - x1, y2 - y1
            den = vx * vx + vy * vy
            u = np.clip(np.divide(-(x1 * vx + y1 * vy), den, out=np.zeros(len(a)), where=den > 0), 0.0, 1.0)
            dist = np.hypot(x1 + u * vx, y1 + u * vy)
            for j in np.flatnonzero(dist <= BUFFER_KM):
                aa, bb = a.iloc[j], b.iloc[j]
                gap = (bb["time"] - aa["time"]).total_seconds() / 3600.0
                known = pd.notna(aa["wind_ms"]) and pd.notna(bb["wind_ms"]) and gap <= 24.0
                vmax = max(aa["wind_ms"], bb["wind_ms"]) if known else np.nan
                wind = vmax if (known and dist[j] <= RMAX_KM) else (vmax * (RMAX_KM / dist[j]) ** DECAY if known else np.nan)
                rows.append(
                    dict(
                        reef_key=site.reef_key,
                        track_id=track,
                        storm_name=str(aa["NAME"]).strip(),
                        start_date=aa["time"].normalize(),
                        end_date=bb["time"].normalize() + pd.Timedelta(days=1),
                        peak_date=(aa["time"] + (bb["time"] - aa["time"]) * u[j]).normalize(),
                        distance_km=float(dist[j]),
                        wind_ms=float(wind) if pd.notna(wind) else np.nan,
                        wind_status="known" if known else "unknown",
                        source_file="data/raw/IDCKMSTM0S.csv",
                        source_row_start=int(aa["source_row"]),
                        source_row_end=int(bb["source_row"]),
                        track_gap_hours=float(gap),
                    )
                )

    out = pd.DataFrame(rows).sort_values(["reef_key", "start_date", "track_id", "source_row_start"])
    save(out, PROCESSED / "storm_segments.csv")
    json_dump(
        dict(
            n_reefs=int(sites["reef_key"].nunique()),
            bom_max_time=str(d["time"].max()),
            unit="m/s",
            mean_wind_period="10 minutes",
            radius_km=RMAX_KM,
            decay_exponent=DECAY,
            buffer_km=BUFFER_KM,
            threshold_ms=THRESHOLD,
            total_segments=len(out),
            known_segments=int(out["wind_status"].eq("known").sum()),
            unknown_segments=int(out["wind_status"].eq("unknown").sum()),
        ),
        AUDIT / "storm_protocol.json",
    )
    print(f"风暴代理重建完成: {len(out)} 片段 (覆盖 {sites['reef_key'].nunique()} 礁), 已知风速 {out['wind_status'].eq('known').sum()}", flush=True)


if __name__ == "__main__":
    main()
