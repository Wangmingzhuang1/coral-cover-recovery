"""唯一数据接口：整合 GBR_AIMS_Data_Backup_20261120、NOAA DHW 补齐序列与 BOM 气旋轨迹。"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
AUDIT = ROOT / "analysis"
TABLES = ROOT / "output" / "tables"
FIGURES = ROOT / "output" / "figures"

BACKUP_ROOT = Path(os.environ.get("GBR_AIMS_BACKUP_ROOT", str(RAW / "GBR_AIMS_Data_Backup")))
CUTOFF = pd.Timestamp("2026-06-30")
SEED = 20261203

TAXA_6 = ["Acropora", "Porites", "Pocilloporidae", "Montipora", "Merulinidae", "Other"]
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


def save(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.15g")


def read(name: str, dates: tuple[str, ...] = ()) -> pd.DataFrame:
    d = pd.read_csv(PROCESSED / name, low_memory=False)
    for c in dates:
        if c in d.columns:
            d[c] = pd.to_datetime(d[c])
    return d


def sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize_reef_name(value: object) -> str:
    t = str(value).lower().replace("&", "and")
    t = re.sub(r"no\.?\s*([0-9]+)", r"no \1", t)
    return re.sub(r"\s+", " ", re.sub("[^a-z0-9]+", " ", t)).strip()


def decimal_day(value: object, denominator: int = 365) -> pd.Timestamp | pd.NaT:
    if pd.isna(value):
        return pd.NaT
    year = int(np.floor(float(value)))
    day = max(1, int(round((float(value) - year) * denominator)))
    return pd.Timestamp(year, 1, 1) + pd.Timedelta(days=day - 1)


def aims_year(value: object) -> int:
    t = pd.Timestamp(value)
    return t.year + int(t.month >= 7)


def zscore(x: pd.Series) -> pd.Series:
    s = x.std(ddof=1)
    return (x - x.mean()) / s if pd.notna(s) and s > 0 else x * 0


def json_dump(value: object, path: str | Path) -> None:
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.bool_):
            return bool(x)
        if isinstance(x, (float, np.floating)):
            return float(x) if np.isfinite(x) else None
        if isinstance(x, (pd.Timestamp, Path)):
            return str(x)
        return x

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_reef_sites() -> pd.DataFrame:
    return read("reef_sites.csv")


def load_mmp_reef_sites() -> pd.DataFrame:
    return read("mmp_reef_sites.csv")


def load_photo_surveys() -> pd.DataFrame:
    return read("photo_surveys.csv", ("survey_dt",))


def load_manta_surveys() -> pd.DataFrame:
    return read("manta_surveys.csv", ("survey_dt",))


def load_cots_surveys() -> pd.DataFrame:
    return read("cots_surveys.csv", ("survey_dt",))


def load_benthic_composition() -> pd.DataFrame:
    return read("benthic_composition.csv", ("survey_dt",))


def load_storms() -> pd.DataFrame:
    return read("storm_segments.csv", ("start_date", "end_date", "peak_date"))


def load_compound_exposure() -> pd.DataFrame:
    return read("reef_year_compound_exposure.csv")


def load_noaa_daily_dhw() -> pd.DataFrame:
    p = RAW / "noaa_daily_dhw_144reefs.csv.gz"
    df = pd.read_csv(p, parse_dates=["date"])
    return df


def load_noaa_monthly_dhw() -> pd.DataFrame:
    p = RAW / "noaa_monthly_dhw_144reefs.csv"
    return pd.read_csv(p)
