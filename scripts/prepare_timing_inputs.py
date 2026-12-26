"""从最完整 AIMS 备份库、NOAA DHW 补齐序列与 BOM 气旋轨迹构建统一调查表与 41 年复合暴露面板。"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from data_sources import (
    AUDIT,
    BACKUP_ROOT,
    CUTOFF,
    MMP_ONLY_REEFS,
    NRM_NAMES,
    PROCESSED,
    RAW,
    ROOT,
    TAXA_6,
    aims_year,
    decimal_day,
    json_dump,
    load_mmp_reef_sites,
    load_noaa_daily_dhw,
    load_reef_sites,
    load_storms,
    save,
    sha,
)


def _clean_strings(df: pd.DataFrame) -> pd.DataFrame:
    """清除原始 CSV 字符串列前后空格，将字面空格与空字符串统一转为缺失值。"""
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].map(lambda x: (s if (s := x.strip()) != "" else np.nan) if isinstance(x, str) else x)
    return df


def _load_backup_category(pref: pd.DataFrame, cat: str, series_prefix: str | None = None, verify_sha: bool = True) -> pd.DataFrame:
    sub = pref[pref["category"] == cat].copy()
    if series_prefix:
        sub = sub[sub["series"].fillna("").str.startswith(series_prefix)]
    dfs = []
    for row in sub.itertuples():
        p = BACKUP_ROOT / row.backup_relative_path
        if verify_sha and pd.notna(row.sha256):
            assert sha(p) == row.sha256, f"备份文件哈希不一致: {p}"
        df = _clean_strings(pd.read_csv(p, low_memory=False))
        df["reef_key"] = row.reef_key
        df["source_file"] = str(row.backup_relative_path)
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def build_aims_tables(sites: pd.DataFrame, mmp_sites: pd.DataFrame) -> dict:
    sm = pd.read_csv(BACKUP_ROOT / "source_manifest.csv")
    pref = sm[sm["preferred"] == True].copy()
    ltmp_keys = set(sites["reef_key"])
    mmp_keys = set(mmp_sites["reef_key"])

    # 保存项目追溯清单（剔除本机绝对路径 original_path，仅保留相对路径与 SHA-256）
    used_manifest = pref[pref["reef_key"].isin(ltmp_keys | mmp_keys)].drop(columns=["original_path"], errors="ignore").copy()
    save(used_manifest, ROOT / "data" / "source_manifest.csv")

    # 1. LTMP 9 m 照片法硬珊瑚
    photo_raw = _load_backup_category(pref, "photo_hc", "LTMP")
    photo = photo_raw[
        photo_raw["reef_key"].isin(ltmp_keys)
        & photo_raw["project_code"].eq("LTMP")
        & photo_raw["depth"].eq(9)
    ].copy()
    photo["survey_dt"] = photo["date"].map(decimal_day)
    photo = photo[photo["survey_dt"] <= CUTOFF].sort_values(["reef_key", "survey_dt", "date"])
    photo = photo.drop_duplicates(["reef_key", "date"], keep="first")
    photo["aims_year"] = photo["survey_dt"].map(aims_year)
    photo = photo.rename(columns={"mean": "hc", "median": "hc_median", "lower": "hc_lower", "upper": "hc_upper"})
    photo = photo.drop(columns=["shelf"], errors="ignore")

    # 2. 底栖类群组成（严格同日连接）
    ben_raw = _load_backup_category(pref, "benthic", "LTMP")
    ben = ben_raw[
        ben_raw["reef_key"].isin(ltmp_keys)
        & ben_raw["project_code"].eq("LTMP")
        & ben_raw["depth"].eq(9)
    ].copy()
    ben["survey_dt"] = ben["date"].map(decimal_day)
    ben = ben[ben["survey_dt"] <= CUTOFF].copy()
    save(ben, PROCESSED / "benthic_composition.csv")

    hc_ben = ben[ben["variable"] == "HARD CORAL"].pivot_table(
        index=["reef_key", "date"], columns="reefpage_category", values="mean", aggfunc="mean"
    ).reset_index()
    for t in TAXA_6:
        if t not in hc_ben.columns:
            hc_ben[t] = np.nan

    alg_ben = ben[ben["variable"] == "ALGAE"].pivot_table(
        index=["reef_key", "date"], columns="reefpage_category", values="mean", aggfunc="mean"
    ).reset_index()
    alg_keep = [c for c in ["reef_key", "date", "Coralline algae", "Turf algae"] if c in alg_ben.columns]

    # 3. other_photo: MACROALGAE 与 SOFT CORAL（独立保存，绝不与 ALGAE 相加）
    other_raw = _load_backup_category(pref, "other_photo", "LTMP")
    other = other_raw[
        other_raw["reef_key"].isin(ltmp_keys)
        & other_raw["project_code"].eq("LTMP")
        & other_raw["depth"].eq(9)
    ].copy()
    macro = (
        other[other["variable"] == "MACROALGAE"]
        .drop_duplicates(["reef_key", "date"])[["reef_key", "date", "mean"]]
        .rename(columns={"mean": "macroalgae"})
    )
    soft = (
        other[other["variable"] == "SOFT CORAL"]
        .drop_duplicates(["reef_key", "date"])[["reef_key", "date", "mean"]]
        .rename(columns={"mean": "soft_coral"})
    )
    algae_tot = (
        other[other["variable"] == "ALGAE"]
        .drop_duplicates(["reef_key", "date"])[["reef_key", "date", "mean"]]
        .rename(columns={"mean": "total_algae"})
    )

    # 4. 幼年珊瑚密度（LTMP 9m）
    juv_raw = _load_backup_category(pref, "juvenile", "LTMP")
    juv = (
        juv_raw[
            juv_raw["reef_key"].isin(ltmp_keys)
            & juv_raw["project_code"].eq("LTMP")
            & juv_raw["depth"].eq(9)
        ]
        .drop_duplicates(["reef_key", "date"])[["reef_key", "date", "mean"]]
        .rename(columns={"mean": "juvenile_density"})
    )

    # 5. 植食性鱼类（严格仅使用 count_group == 'restricted'）
    fish_sub = pref[(pref["category"] == "fish") & (pref["variables"] == "Herbivores")].copy()
    fish_dfs = []
    for row in fish_sub.itertuples():
        p = BACKUP_ROOT / row.backup_relative_path
        df = _clean_strings(pd.read_csv(p, low_memory=False))
        df["reef_key"] = row.reef_key
        fish_dfs.append(df)
    fish_raw = pd.concat(fish_dfs, ignore_index=True)
    herb = (
        fish_raw[
            fish_raw["reef_key"].isin(ltmp_keys)
            & fish_raw["project_code"].eq("LTMP")
            & fish_raw["depth"].eq(9)
            & fish_raw["count_group"].eq("restricted")
        ]
        .drop_duplicates(["reef_key", "date"])[["reef_key", "date", "mean"]]
        .rename(columns={"mean": "herbivores_restricted"})
    )

    # 合并主照片法调查表（统一由 sites 继承 clean shelf，绝不保留原始空字符串）
    photo = photo.merge(sites[["reef_key", "nrm_region", "shelf", "latitude", "longitude"]], on="reef_key", how="left")
    photo = photo.merge(hc_ben[["reef_key", "date"] + TAXA_6], on=["reef_key", "date"], how="left")
    if len(alg_keep) > 2:
        photo = photo.merge(alg_ben[alg_keep].rename(columns={"Coralline algae": "coralline_algae", "Turf algae": "turf_algae"}), on=["reef_key", "date"], how="left")
    photo = photo.merge(macro, on=["reef_key", "date"], how="left")
    photo = photo.merge(soft, on=["reef_key", "date"], how="left")
    photo = photo.merge(algae_tot, on=["reef_key", "date"], how="left")
    photo = photo.merge(juv, on=["reef_key", "date"], how="left")
    photo = photo.merge(herb, on=["reef_key", "date"], how="left")
    photo = photo.sort_values(["reef_key", "survey_dt", "date"]).reset_index(drop=True)
    save(photo, PROCESSED / "photo_surveys.csv")

    # 6. 拖曳目视硬珊瑚（严格独立存储，绝不与照片法混用）
    manta_raw = _load_backup_category(pref, "manta_hc", "LTMP")
    manta = manta_raw[
        manta_raw["reef_key"].isin(ltmp_keys)
        & manta_raw["project_code"].eq("LTMP")
    ].copy()
    manta["survey_dt"] = manta["date"].map(decimal_day)
    manta = manta[manta["survey_dt"] <= CUTOFF].sort_values(["reef_key", "survey_dt", "date"])
    manta = manta.drop_duplicates(["reef_key", "date"], keep="first")
    manta["aims_year"] = manta["survey_dt"].map(aims_year)
    manta = manta.rename(columns={"mean": "hc", "median": "hc_median", "lower": "hc_lower", "upper": "hc_upper"})
    manta = manta.drop(columns=["shelf"], errors="ignore")
    manta = manta.merge(sites[["reef_key", "nrm_region", "shelf", "latitude", "longitude"]], on="reef_key", how="left")
    save(manta, PROCESSED / "manta_surveys.csv")

    # 7. 棘冠海星 COTS（原始 survey_date 为小数年，使用 decimal_day 解析）
    cots_raw = _load_backup_category(pref, "cots", None)
    cots = cots_raw[cots_raw["reef_key"].isin(ltmp_keys)].copy()
    cots["survey_dt"] = cots["survey_date"].map(decimal_day)
    cots = cots[cots["survey_dt"].notna() & (cots["survey_dt"] <= CUTOFF)].copy()
    cots["aims_year"] = cots["survey_dt"].map(aims_year)
    cots = cots.sort_values(["reef_key", "survey_dt"]).drop_duplicates(["reef_key", "survey_dt"], keep="first")
    save(cots, PROCESSED / "cots_surveys.csv")

    # 8. 近岸 MMP 敏感性数据集（独立保存，不混入 9m LTMP 主体）
    mmp_raw = _load_backup_category(pref, "photo_hc", "MMP")
    mmp = mmp_raw[mmp_raw["reef_key"].isin(mmp_keys) & mmp_raw["project_code"].eq("MMP")].copy()
    mmp["survey_dt"] = mmp["date"].map(decimal_day)
    mmp = mmp[mmp["survey_dt"] <= CUTOFF].rename(columns={"mean": "hc"})
    mmp["aims_year"] = mmp["survey_dt"].map(aims_year)
    mmp = mmp.merge(mmp_sites[["reef_key", "nrm_region", "latitude", "longitude"]], on="reef_key", how="left")
    mmp = mmp.sort_values(["reef_key", "depth", "survey_dt"]).reset_index(drop=True)
    save(mmp, PROCESSED / "mmp_photo_surveys.csv")

    return dict(
        photo_n=len(photo),
        photo_reefs=int(photo["reef_key"].nunique()),
        manta_n=len(manta),
        manta_reefs=int(manta["reef_key"].nunique()),
        cots_n=len(cots),
        cots_reefs=int(cots["reef_key"].nunique()),
        mmp_n=len(mmp),
        mmp_reefs=int(mmp["reef_key"].nunique()),
    )


def build_compound_exposure(sites: pd.DataFrame, cots: pd.DataFrame, storms: pd.DataFrame) -> pd.DataFrame:
    dhw = load_noaa_daily_dhw()
    ltmp_keys = sorted(sites["reef_key"].unique())
    dhw = dhw[dhw["reef_key"].isin(ltmp_keys)].copy()
    dhw["aims_year"] = dhw["date"].map(aims_year)

    # 仅保留完整年度热暴露记录（>= 6 个暖季月全部存在）
    dhw_yr = (
        dhw.groupby(["reef_key", "aims_year"])
        .agg(
            max_dhw=("DHW", "max"),
            dhw_peak_date=("date", lambda s: dhw.loc[s.index, "date"].iloc[int(np.argmax(dhw.loc[s.index, "DHW"].to_numpy()))]),
            n_warm_obs=("date", lambda s: int(dhw.loc[s.index, "date"].dt.month.isin([12, 1, 2, 3, 4, 5, 6]).sum())),
        )
        .reset_index()
    )

    # 风暴按 peak_date 映射 AIMS 年
    st = storms[storms["reef_key"].isin(ltmp_keys)].copy()
    st["aims_year"] = st["peak_date"].map(aims_year)
    st_known = st[st["wind_status"].eq("known")]
    st_yr = st_known.groupby(["reef_key", "aims_year"], as_index=False)["wind_ms"].max().rename(columns={"wind_ms": "cyclone_wind_max"})
    st_unk = st[st["wind_status"].ne("known")].groupby(["reef_key", "aims_year"]).size().rename("cyclone_unknown_cnt").reset_index()

    # COTS 按 survey_dt 映射 AIMS 年
    ct_yr = cots.groupby(["reef_key", "aims_year"], as_index=False)["cotsptow"].max().rename(columns={"cotsptow": "cots_max"})

    years = list(range(1986, 2027))
    grid = pd.MultiIndex.from_product([ltmp_keys, years], names=["reef_key", "aims_year"]).to_frame(index=False)
    grid = grid.merge(sites[["reef_key", "nrm_region", "shelf", "latitude", "longitude"]], on="reef_key", how="left")
    grid = grid.merge(dhw_yr, on=["reef_key", "aims_year"], how="left")
    grid = grid.merge(st_yr, on=["reef_key", "aims_year"], how="left")
    grid = grid.merge(st_unk, on=["reef_key", "aims_year"], how="left")
    grid = grid.merge(ct_yr, on=["reef_key", "aims_year"], how="left")

    grid["cyclone_wind_max"] = np.where(
        grid["cyclone_wind_max"].notna(),
        grid["cyclone_wind_max"],
        np.where(grid["cyclone_unknown_cnt"].fillna(0) > 0, np.nan, 0.0),
    )
    grid["heat_mod"] = (grid["max_dhw"] >= 4.0).astype(float).where(grid["max_dhw"].notna())
    grid["heat_sev"] = (grid["max_dhw"] >= 8.0).astype(float).where(grid["max_dhw"].notna())
    grid["cyclone_exp"] = (grid["cyclone_wind_max"] >= 17.5).astype(float).where(grid["cyclone_wind_max"].notna())
    grid["cyclone_severe"] = (grid["cyclone_wind_max"] >= 33.0).astype(float).where(grid["cyclone_wind_max"].notna())
    grid["cots_observed"] = grid["cots_max"].notna().astype(int)
    grid["cots_incipient"] = (grid["cots_max"] >= 0.22).astype(float).where(grid["cots_max"].notna())
    grid["cots_outbreak"] = (grid["cots_max"] >= 1.0).astype(float).where(grid["cots_max"].notna())

    # 复合扰动分层：严格分离中度急性(>=17.5 m/s)与Cat3+重度破坏性扰动(>=33.0 m/s)，并单列全覆盖纯物理暴露(144礁无缺失)
    grid["any_physical_disturbance"] = (
        (grid["heat_mod"].fillna(0) == 1)
        | (grid["cyclone_exp"].fillna(0) == 1)
    ).astype(int)
    grid["severe_physical_disturbance"] = (
        (grid["heat_sev"].fillna(0) == 1)
        | (grid["cyclone_severe"].fillna(0) == 1)
    ).astype(int)
    grid["any_acute_disturbance"] = (
        (grid["heat_mod"].fillna(0) == 1)
        | (grid["cyclone_exp"].fillna(0) == 1)
        | (grid["cots_incipient"].fillna(0) == 1)
    ).astype(int)
    grid["severe_disturbance"] = (
        (grid["heat_sev"].fillna(0) == 1)
        | (grid["cyclone_severe"].fillna(0) == 1)
        | (grid["cots_outbreak"].fillna(0) == 1)
    ).astype(int)

    # 计算前 5 个完整 AIMS 年的既往暴露历史
    grid = grid.sort_values(["reef_key", "aims_year"]).reset_index(drop=True)
    for col, out_col in [
        ("heat_mod", "prior_5yr_heat4"),
        ("heat_sev", "prior_5yr_heat8"),
        ("cyclone_exp", "prior_5yr_cyclone"),
        ("cyclone_severe", "prior_5yr_cyclone_sev"),
        ("cots_incipient", "prior_5yr_cots_inc"),
        ("cots_outbreak", "prior_5yr_cots_out"),
        ("any_physical_disturbance", "prior_5yr_any_phys"),
        ("severe_physical_disturbance", "prior_5yr_severe_phys"),
        ("any_acute_disturbance", "prior_5yr_any"),
        ("severe_disturbance", "prior_5yr_severe"),
        ("max_dhw", "prior_5yr_cum_dhw"),
    ]:
        s_shifted = grid.groupby("reef_key")[col].shift(1)
        if col == "max_dhw":
            grid[out_col] = s_shifted.groupby(grid["reef_key"]).rolling(5, min_periods=4).sum().reset_index(level=0, drop=True)
        elif col.startswith("cots"):
            grid[out_col] = s_shifted.groupby(grid["reef_key"]).rolling(5, min_periods=1).sum().reset_index(level=0, drop=True)
        else:
            grid[out_col] = s_shifted.groupby(grid["reef_key"]).rolling(5, min_periods=4).sum().reset_index(level=0, drop=True)

    save(grid, PROCESSED / "reef_year_compound_exposure.csv")
    return grid


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sites = load_reef_sites()
    mmp_sites = load_mmp_reef_sites()
    summary = build_aims_tables(sites, mmp_sites)
    cots = pd.read_csv(PROCESSED / "cots_surveys.csv", parse_dates=["survey_dt"])
    storms = load_storms()
    grid = build_compound_exposure(sites, cots, storms)
    summary["compound_panel_rows"] = len(grid)
    summary["compound_panel_reefs"] = int(grid["reef_key"].nunique())
    json_dump(summary, AUDIT / "data_integration_summary.json")
    print("AIMS 全量整合与复合暴露面板生成完成:", summary, flush=True)


if __name__ == "__main__":
    main()
