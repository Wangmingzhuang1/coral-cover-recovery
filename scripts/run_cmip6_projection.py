"""双尺度 CMIP6 恢复窗口关闭与“表观韧性陷阱区”相图建模（McWhorter 10 km GBR 降尺度 + 全球 8 模式 IPCC AR6 CMIP6 集合，2015–2100）。"""
from __future__ import annotations

import io
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from data_sources import AUDIT, PROCESSED, RAW, TABLES, json_dump, load_noaa_daily_dhw, load_reef_sites, save

MCWHORTER_MODEL_MAP = {
    2: "MRI-ESM2-0",
    3: "EC-Earth3-Veg",
    4: "UKESM1-0-LL",
    5: "CNRM-ESM2-1",
    6: "IPSL-CM6A-LR",
}
SSP_LABEL_MAP = {
    119: "SSP1-1.9",
    126: "SSP1-2.6",
    245: "SSP2-4.5",
    370: "SSP3-7.0",
    585: "SSP5-8.5",
    "ssp126": "SSP1-2.6",
    "ssp245": "SSP2-4.5",
    "ssp370": "SSP3-7.0",
    "ssp585": "SSP5-8.5",
}


def gaussian_smooth_matrix(years: np.ndarray, values: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    """沿时间轴对年度二元暴露做归一化双侧高斯核平滑（敏感性检验用），得到连续瞬时发生频率 λ(t)。"""
    dy = years[:, None] - years[None, :]
    w = np.exp(-0.5 * (dy / sigma) ** 2)
    w /= w.sum(axis=1, keepdims=True)
    return w @ values


def causal_gaussian_smooth_matrix(years: np.ndarray, values: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    """严格因果单侧半高斯核平滑（仅使用 s <= t 历史与截至当年的模拟序列），完全消除未来暖化信息泄露。"""
    dy = years[:, None] - years[None, :]
    w = np.where(dy >= 0, np.exp(-0.5 * (dy / sigma) ** 2), 0.0)
    w /= w.sum(axis=1, keepdims=True)
    return w @ values


def assign_realm_bucket(df: pd.DataFrame) -> pd.Series:
    r = df["realm"].astype(str)
    is_gbr = df["is_gbr"].astype(bool)
    conds = [
        is_gbr,
        r == "Tropical Atlantic",
        r == "Western Indo-Pacific",
        (r == "Central Indo-Pacific") & (~is_gbr),
        r.isin(["Eastern Indo-Pacific", "Tropical Eastern Pacific"]),
    ]
    choices = [
        "Great Barrier Reef",
        "Tropical Atlantic",
        "Western Indo-Pacific",
        "Central Indo-Pacific (excl. GBR)",
        "Eastern Indo-Pacific & TEP",
    ]
    return pd.Series(np.select(conds, choices, default="Other Subtropical"), index=df.index)


def _latlon_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la = np.deg2rad(lat)
    lo = np.deg2rad(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def build_observed_grid_rates(grid: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """构建与 586 个 1° 珊瑚礁格点严格空间对齐的 NOAA CRW 1986-2014 与 2016-2020 观测发生率，并同步计算 8,170 同站位等权基准。"""
    w = pd.read_csv(RAW / "global_coral_walker2024.csv", encoding="latin1", low_memory=False)
    w["Site_ID"] = pd.to_numeric(w["Site_ID"], errors="coerce")
    w["lat"] = pd.to_numeric(w["Latitude_Degrees"], errors="coerce")
    w["lon"] = pd.to_numeric(w["Longitude_Degrees"], errors="coerce")
    sites_w = w.dropna(subset=["Site_ID", "lat", "lon"]).drop_duplicates("Site_ID")[["Site_ID", "lat", "lon"]].copy()
    sites_w["Site_ID"] = sites_w["Site_ID"].astype(int)

    years_eval = list(range(1986, 2015)) + list(range(2016, 2021))
    years_eval_set = set(years_eval)

    with zipfile.ZipFile(RAW / "walker2024_code_data_v2.zip", "r") as zo:
        dhw_zip_bytes = zo.read("DHW by Site.zip")

    member_by_sid: dict[int, str] = {}
    with zipfile.ZipFile(io.BytesIO(dhw_zip_bytes), "r") as zi:
        for n in zi.namelist():
            parts = n.split("/")[-1].split("_")
            if n.lower().endswith(".csv") and len(parts) >= 2 and parts[1].isdigit():
                member_by_sid[int(parts[1])] = n

        dhw_ids = set(member_by_sid.keys())
        matched_sites = sites_w[sites_w["Site_ID"].isin(dhw_ids)].copy()
        matched_sites["lon360"] = np.mod(matched_sites["lon"], 360.0)
        matched_sites["cell_id"] = (
            (np.floor(matched_sites["lat"]) + 0.5).map(lambda x: f"{x:.1f}")
            + "_"
            + (np.floor(matched_sites["lon360"]) + 0.5).map(lambda x: f"{x:.1f}")
        )

        # 按同站位×半球生态年日最大 DHW 统一计算 1986-2014 与 2016-2020 暴露命中
        site_yr_rows: list[tuple[int, str, int, float]] = []
        for sid, lat_v, cid_v in zip(matched_sites["Site_ID"], matched_sites["lat"], matched_sites["cell_id"]):
            raw_b = zi.read(member_by_sid[int(sid)])
            if not raw_b.strip():
                continue
            df_s = pd.read_csv(io.BytesIO(raw_b), usecols=["Date", "DHW"])
            df_s["DHW"] = pd.to_numeric(df_s["DHW"], errors="coerce")
            df_s = df_s[df_s["DHW"] >= 4.0].copy()
            if df_s.empty:
                continue
            dts = pd.to_datetime(df_s["Date"], errors="coerce")
            ok = dts.notna()
            if not ok.any():
                continue
            df_s = df_s[ok].copy()
            dts = dts[ok]
            eco_yr = dts.dt.year + (dts.dt.month >= 7).astype(int) if lat_v < 0 else dts.dt.year
            df_s["eco_yr"] = eco_yr.to_numpy(dtype=int)
            df_s = df_s[df_s["eco_yr"].isin(years_eval_set)]
            if df_s.empty:
                continue
            for yr_k, max_v in df_s.groupby("eco_yr")["DHW"].max().items():
                site_yr_rows.append((int(sid), cid_v, int(yr_k), float(max_v)))

    site_yr = pd.DataFrame(site_yr_rows, columns=["Site_ID", "cell_id", "eco_yr", "max_dhw"])

    # 同站位等权基准（严格统一分子/分母为同一 8,170 个匹配站位）
    n_matched = len(matched_sites)
    ev_hist = site_yr[site_yr["eco_yr"].between(1986, 2014)]
    ev_rec = site_yr[site_yr["eco_yr"].between(2016, 2020)]
    site_hist_p4 = float((ev_hist["max_dhw"] >= 4.0).sum() / (n_matched * 29.0))
    site_hist_p8 = float((ev_hist["max_dhw"] >= 8.0).sum() / (n_matched * 29.0))
    site_rec_p4 = float((ev_rec["max_dhw"] >= 4.0).sum() / (n_matched * 5.0))
    site_rec_p8 = float((ev_rec["max_dhw"] >= 8.0).sum() / (n_matched * 5.0))

    # 1° 格点等权：先按格点-年计算发生率，并用 AIMS 144 礁 NOAA CoralTemp 补齐 Walker 缺失的 3 个 GBR 格点
    n_per_cell = matched_sites.groupby("cell_id")["Site_ID"].nunique().to_dict()
    walker_cells = set(n_per_cell.keys())
    extra_cells = set(grid["cell_id"]) - walker_cells

    extra_rates: dict[tuple[str, int], tuple[float, float]] = {}
    if extra_cells:
        aims_sites = load_reef_sites()[["reef_key", "latitude", "longitude"]].copy()
        aims_sites["lon360"] = np.mod(aims_sites["longitude"], 360.0)
        aims_sites["cell_id"] = (
            (np.floor(aims_sites["latitude"]) + 0.5).map(lambda x: f"{x:.1f}")
            + "_"
            + (np.floor(aims_sites["lon360"]) + 0.5).map(lambda x: f"{x:.1f}")
        )
        aims_sub = aims_sites[aims_sites["cell_id"].isin(extra_cells)].copy()
        dhw_aims = load_noaa_daily_dhw()
        dhw_aims = dhw_aims[dhw_aims["reef_key"].isin(set(aims_sub["reef_key"]))].copy()
        dhw_aims["eco_yr"] = dhw_aims["date"].dt.year + (dhw_aims["date"].dt.month >= 7).astype(int)
        dhw_aims = dhw_aims[dhw_aims["eco_yr"].between(1986, 2020)]
        reef_yr = dhw_aims.groupby(["reef_key", "eco_yr"], as_index=False)["DHW"].max().merge(aims_sub[["reef_key", "cell_id"]], on="reef_key")
        reef_yr["h4"] = (reef_yr["DHW"] >= 4.0).astype(float)
        reef_yr["h8"] = (reef_yr["DHW"] >= 8.0).astype(float)
        for (cid, yr), g in reef_yr.groupby(["cell_id", "eco_yr"]):
            extra_rates[(cid, int(yr))] = (float(g["h4"].mean()), float(g["h8"].mean()))

    ev_eval = site_yr[site_yr["eco_yr"].isin(years_eval_set)]
    h4_hits = ev_eval[ev_eval["max_dhw"] >= 4.0].groupby(["cell_id", "eco_yr"])["Site_ID"].nunique().to_dict()
    h8_hits = ev_eval[ev_eval["max_dhw"] >= 8.0].groupby(["cell_id", "eco_yr"])["Site_ID"].nunique().to_dict()

    cell_rows = []
    for cid in sorted(grid["cell_id"].unique()):
        n_c = n_per_cell.get(cid, 0)
        for yr in years_eval:
            period = "hist" if yr <= 2014 else "rec"
            if n_c > 0:
                p4_val = float(h4_hits.get((cid, yr), 0) / n_c)
                p8_val = float(h8_hits.get((cid, yr), 0) / n_c)
            else:
                p4_val, p8_val = extra_rates.get((cid, yr), (0.0, 0.0))
            cell_rows.append(dict(cell_id=cid, eco_yr=yr, period=period, p4=p4_val, p8=p8_val))

    cell_obs = pd.DataFrame(cell_rows)
    obs_meta = dict(
        n_walker_cover_sites=int(len(sites_w)),
        n_walker_dhw_sites=int(len(dhw_ids)),
        n_walker_matched_sites=int(n_matched),
        n_calibrated_grid_cells=int(cell_obs["cell_id"].nunique()),
        n_extra_gbr_cells_aims=int(len(extra_cells)),
        gl_hist_p4=float(cell_obs[cell_obs["period"] == "hist"]["p4"].mean()),
        gl_hist_p8=float(cell_obs[cell_obs["period"] == "hist"]["p8"].mean()),
        gl_rec_p4=float(cell_obs[cell_obs["period"] == "rec"]["p4"].mean()),
        gl_rec_p8=float(cell_obs[cell_obs["period"] == "rec"]["p8"].mean()),
        gl_hist_site_p4=site_hist_p4,
        gl_hist_site_p8=site_hist_p8,
        gl_rec_site_p4=site_rec_p4,
        gl_rec_site_p8=site_rec_p8,
    )
    return cell_obs, obs_meta


def compute_empirical_thresholds(grid: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    sh = pd.read_csv(AUDIT / "shifting_baseline_persistence.csv")
    comp = pd.read_csv(PROCESSED / "reef_year_compound_exposure.csv")
    comp = comp[(comp["aims_year"] >= 1986) & (comp["aims_year"] <= 2025)].copy()

    rec_unint = float(
        sh[
            (sh["platform"] == "Photo (92 reefs)")
            & (sh["audit_type"] == "Observed Recovery Duration (yr)")
            & (sh["stratum"].str.startswith("Uninterrupted"))
        ]["pct_or_rate"].iloc[0]
    )
    rec_full = float(
        sh[
            (sh["platform"] == "Photo (92 reefs)")
            & (sh["audit_type"] == "Observed Recovery Duration (yr)")
            & (sh["stratum"].str.startswith("All Returned"))
        ]["pct_or_rate"].iloc[0]
    )

    comp["non_thermal_acute"] = ((comp["cyclone_exp"] == 1) | (comp["cots_incipient"].fillna(0) == 1)).astype(float)
    comp["non_thermal_sev"] = ((comp["cyclone_severe"] == 1) | (comp["cots_outbreak"].fillna(0) == 1)).astype(float)
    h_nontherm_40yr = float(comp["non_thermal_acute"].mean())
    h_nontherm_sev_40yr = float(comp["non_thermal_sev"].mean())

    cell_obs, obs_meta = build_observed_grid_rates(grid)

    comp_hist = comp[comp["aims_year"] <= 2014]
    comp_rec = comp[comp["aims_year"] >= 2016]

    thresholds = dict(
        rec_unint=rec_unint,
        rec_full=rec_full,
        rec_struct=10.0,
        h_nontherm_40yr=h_nontherm_40yr,
        h_nontherm_sev_40yr=h_nontherm_sev_40yr,
        **obs_meta,
        noaa_gbr_hist_p4=float(comp_hist["heat_mod"].mean()),
        noaa_gbr_hist_p8=float(comp_hist["heat_sev"].mean()),
        noaa_gbr_rec_p4=float(comp_rec["heat_mod"].mean()),
        noaa_gbr_rec_p8=float(comp_rec["heat_sev"].mean()),
    )
    return thresholds, cell_obs


def first_cross_year(years: np.ndarray, rate: np.ndarray, thresh: float) -> float:
    hit = np.where(rate >= thresh)[0]
    return float(years[hit[0]]) if len(hit) else np.nan


def analyze_mcwhorter_gbr(thresholds: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """处理 McWhorter et al. (2022) 10 km GBR 降尺度 CMIP6（衔接 2005-2013 实测物理基线以消除 2015 端点截断，含非热背景复合）。"""
    sites = pd.read_csv(PROCESSED / "reef_sites.csv")
    comp = pd.read_csv(PROCESSED / "reef_year_compound_exposure.csv")
    hist_gbr = comp[comp["aims_year"].between(1986, 2013)].copy()
    p4_hist = hist_gbr.pivot(index="aims_year", columns="reef_key", values="heat_mod").sort_index()
    p8_hist = hist_gbr.pivot(index="aims_year", columns="reef_key", values="heat_sev").sort_index()

    mc = pd.read_csv(
        RAW / "mcwhorter2022_gbr_cmip6_dhw.csv",
        header=None,
        names=["dhw", "lat", "lon", "model_id", "ssp", "year"],
    )
    cells = mc[["lat", "lon"]].drop_duplicates().reset_index(drop=True)
    cells["mc_cell_id"] = np.arange(len(cells))
    tree = cKDTree(_latlon_xyz(cells["lat"].to_numpy(), cells["lon"].to_numpy()))
    chord, nn = tree.query(_latlon_xyz(sites["latitude"].to_numpy(), sites["longitude"].to_numpy()))

    site_map = pd.DataFrame(
        dict(
            reef_key=sites["reef_key"],
            mc_cell_id=cells.loc[nn, "mc_cell_id"].to_numpy(),
            dist_km=2.0 * 6371.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0)),
        )
    )
    mc = mc.merge(cells, on=["lat", "lon"], how="inner")
    mc_sub = mc.merge(site_map[["reef_key", "mc_cell_id"]], on="mc_cell_id", how="inner")
    mc_sub["model"] = mc_sub["model_id"].map(MCWHORTER_MODEL_MAP)
    mc_sub["ssp_label"] = mc_sub["ssp"].map(SSP_LABEL_MAP)
    mc_sub["h4"] = (mc_sub["dhw"] >= 4.0).astype(float)
    mc_sub["h8"] = (mc_sub["dhw"] >= 8.0).astype(float)

    t_struct = 1.0 / thresholds["rec_struct"]
    t_full = 1.0 / thresholds["rec_full"]
    t_fast = 1.0 / thresholds["rec_unint"]
    h_nt_sev = thresholds["h_nontherm_sev_40yr"]
    h_nt_all = thresholds["h_nontherm_40yr"]

    ts_rows = []
    cross_rows = []
    for (model, ssp_lbl), grp in mc_sub.groupby(["model", "ssp_label"], sort=True):
        piv4_fut = grp.pivot(index="year", columns="reef_key", values="h4").sort_index()[p4_hist.columns]
        piv8_fut = grp.pivot(index="year", columns="reef_key", values="h8").sort_index()[p8_hist.columns]
        piv4 = pd.concat([p4_hist, piv4_fut])
        piv8 = pd.concat([p8_hist, piv8_fut])
        yrs = piv4.index.to_numpy(dtype=int)
        h8_raw = piv8.to_numpy(dtype=float)
        p4_sm = causal_gaussian_smooth_matrix(yrs, piv4.to_numpy(dtype=float), sigma=5.0)
        p8_sm = causal_gaussian_smooth_matrix(yrs, h8_raw, sigma=5.0)
        free4_raw = np.zeros_like(h8_raw)
        for t in range(3, len(yrs)):
            free4_raw[t] = (h8_raw[t - 3 : t + 1].sum(axis=0) == 0.0).astype(float)
        p_free4_sm = np.full_like(h8_raw, np.nan)
        p_free4_sm[3:] = causal_gaussian_smooth_matrix(yrs[3:], free4_raw[3:], sigma=5.0)
        p8_comp = 1.0 - (1.0 - p8_sm) * (1.0 - h_nt_sev)
        p4_comp = 1.0 - (1.0 - p4_sm) * (1.0 - h_nt_all)

        sub_idx = np.where((yrs >= 2015) & (yrs <= 2100))[0]
        y_sub = yrs[sub_idx]
        for yi in sub_idx:
            yr = int(yrs[yi])
            r4 = p4_sm[yi]
            r8 = p8_sm[yi]
            rc8 = p8_comp[yi]
            rc4 = p4_comp[yi]
            ts_rows.append(
                dict(
                    scale="GBR_10km_Downscaled",
                    basin="Great Barrier Reef",
                    model=model,
                    ssp=ssp_lbl,
                    year=yr,
                    mean_p4=float(r4.mean()),
                    mean_p8=float(r8.mean()),
                    pct_struct_lock=float((r4 >= t_struct).mean() * 100.0),
                    pct_full_close=float((r4 >= t_full).mean() * 100.0),
                    pct_fast_close=float((r4 >= t_fast).mean() * 100.0),
                    pct_trap_zone=float(((r4 >= t_struct) & (r4 < t_fast)).mean() * 100.0),
                    pct_sev_struct_lock=float((r8 >= t_struct).mean() * 100.0),
                    pct_sev_full_close=float((r8 >= t_full).mean() * 100.0),
                    pct_sev_fast_close=float((r8 >= t_fast).mean() * 100.0),
                    pct_sev_asb=float((r8 >= 0.80).mean() * 100.0),
                    pct_sev_trap_zone=float(((r8 >= t_struct) & (r8 < t_fast)).mean() * 100.0),
                    pct_comp_sev_fast_close=float((rc8 >= t_fast).mean() * 100.0),
                    pct_comp_fast_close=float((rc4 >= t_fast).mean() * 100.0),
                    pct_free4_opportunity=float(p_free4_sm[yi].mean() * 100.0),
                )
            )

        c8_lock = np.array([first_cross_year(y_sub, p8_sm[sub_idx, j], t_struct) for j in range(p8_sm.shape[1])])
        c8_fast = np.array([first_cross_year(y_sub, p8_sm[sub_idx, j], t_fast) for j in range(p8_sm.shape[1])])
        c4_lock = np.array([first_cross_year(y_sub, p4_sm[sub_idx, j], t_struct) for j in range(p4_sm.shape[1])])
        c4_fast = np.array([first_cross_year(y_sub, p4_sm[sub_idx, j], t_fast) for j in range(p4_sm.shape[1])])

        sh4_lock = (p4_sm[sub_idx] >= t_struct).mean(axis=1)
        sh4_full = (p4_sm[sub_idx] >= t_full).mean(axis=1)
        sh4_fast = (p4_sm[sub_idx] >= t_fast).mean(axis=1)
        sh8_lock = (p8_sm[sub_idx] >= t_struct).mean(axis=1)
        sh8_8y = (p8_sm[sub_idx] >= (1.0 / 8.0)).mean(axis=1)
        sh8_full = (p8_sm[sub_idx] >= t_full).mean(axis=1)
        sh8_fast = (p8_sm[sub_idx] >= t_fast).mean(axis=1)
        sh8_3y = (p8_sm[sub_idx] >= (1.0 / 3.0)).mean(axis=1)
        sh8_2in5 = (p8_sm[sub_idx] >= 0.40).mean(axis=1)
        sh8_asb = (p8_sm[sub_idx] >= 0.80).mean(axis=1)
        sh8_comp = (p8_comp[sub_idx] >= t_fast).mean(axis=1)

        ent8 = np.isfinite(c8_lock)
        trap8_cens = np.where(ent8, np.where(np.isfinite(c8_fast), c8_fast, 2100.0) - c8_lock, np.nan)
        ent4 = np.isfinite(c4_lock)
        trap4_cens = np.where(ent4, np.where(np.isfinite(c4_f := c4_fast), c4_f, 2100.0) - c4_lock, np.nan)

        yr50_8_lock = first_cross_year(y_sub, sh8_lock, 0.50)
        yr50_8_8y = first_cross_year(y_sub, sh8_8y, 0.50)
        yr50_8_full = first_cross_year(y_sub, sh8_full, 0.50)
        yr50_8_fast = first_cross_year(y_sub, sh8_fast, 0.50)
        yr50_8_2in5 = first_cross_year(y_sub, sh8_2in5, 0.50)
        yr50_8_asb = first_cross_year(y_sub, sh8_asb, 0.50)

        cross_rows.append(
            dict(
                scale="GBR_10km_Downscaled",
                basin="Great Barrier Reef",
                model=model,
                ssp=ssp_lbl,
                yr50_struct_lock=first_cross_year(y_sub, sh4_lock, 0.50),
                yr50_full_close=first_cross_year(y_sub, sh4_full, 0.50),
                yr50_fast_close=first_cross_year(y_sub, sh4_fast, 0.50),
                yr50_sev_struct_lock=yr50_8_lock,
                yr50_sev_8yr_close=yr50_8_8y,
                yr50_sev_full_close=yr50_8_full,
                yr50_sev_fast_close=yr50_8_fast,
                yr50_sev_3yr_close=first_cross_year(y_sub, sh8_3y, 0.50),
                yr50_sev_2in5=yr50_8_2in5,
                yr50_asb=yr50_8_asb,
                asb_lead_fast_yr=((yr50_8_asb if np.isfinite(yr50_8_asb) else 2101.0) - yr50_8_fast) if np.isfinite(yr50_8_fast) else np.nan,
                asb_lead_struct_yr=((yr50_8_asb if np.isfinite(yr50_8_asb) else 2101.0) - yr50_8_lock) if np.isfinite(yr50_8_lock) else np.nan,
                lead_2in5_fast_yr=((yr50_8_2in5 if np.isfinite(yr50_8_2in5) else 2101.0) - yr50_8_fast) if np.isfinite(yr50_8_fast) else np.nan,
                lead_2in5_full_yr=((yr50_8_2in5 if np.isfinite(yr50_8_2in5) else 2101.0) - yr50_8_full) if np.isfinite(yr50_8_full) else np.nan,
                lead_2in5_8yr_yr=((yr50_8_2in5 if np.isfinite(yr50_8_2in5) else 2101.0) - yr50_8_8y) if np.isfinite(yr50_8_8y) else np.nan,
                lead_2in5_struct_yr=((yr50_8_2in5 if np.isfinite(yr50_8_2in5) else 2101.0) - yr50_8_lock) if np.isfinite(yr50_8_lock) else np.nan,
                yr50_comp_sev_fast_close=first_cross_year(y_sub, sh8_comp, 0.50),
                yr75_sev_fast_close=first_cross_year(y_sub, sh8_fast, 0.75),
                med_trap_dur_cens_yr=float(np.nanmedian(trap4_cens)) if np.isfinite(trap4_cens).any() else np.nan,
                med_sev_trap_dur_cens_yr=float(np.nanmedian(trap8_cens)) if np.isfinite(trap8_cens).any() else np.nan,
                pct_reefs_fast_close_2050=float(sh4_fast[y_sub == 2050][0] * 100.0),
                pct_reefs_fast_close_2100=float(sh4_fast[y_sub == 2100][0] * 100.0),
                pct_reefs_sev_fast_2050=float(sh8_fast[y_sub == 2050][0] * 100.0),
                pct_reefs_sev_fast_2100=float(sh8_fast[y_sub == 2100][0] * 100.0),
                pct_reefs_asb_2050=float(sh8_asb[y_sub == 2050][0] * 100.0),
                pct_reefs_comp_sev_2050=float(sh8_comp[y_sub == 2050][0] * 100.0),
                pct_free4_2015=float(p_free4_sm[sub_idx][y_sub == 2015][0].mean() * 100.0),
                pct_free4_2050=float(p_free4_sm[sub_idx][y_sub == 2050][0].mean() * 100.0),
                pct_free4_2100=float(p_free4_sm[sub_idx][y_sub == 2100][0].mean() * 100.0),
            )
        )

    return mc_sub, pd.DataFrame(ts_rows), pd.DataFrame(cross_rows)


def calibrate_global_cmip6_on_historical(
    cmip6: pd.DataFrame, grid: pd.DataFrame, mc_sub: pd.DataFrame, thresholds: dict, cell_obs: pd.DataFrame
) -> tuple[dict[str, tuple[float, float]], pd.DataFrame]:
    """按历史期 (1986-2014) 逐模式自身有效海洋格点集合上的 NOAA 1° 格点等权观测频率分位数定标，并做 2016-2020 及 McWhorter 10 km 交叉核验。"""
    hist = cmip6[cmip6["ssp"] == "historical"].copy()
    cal_map: dict[str, tuple[float, float]] = {}

    model_cal_rows = []
    fut = cmip6[cmip6["ssp"] != "historical"].copy()
    fut["ssp_label"] = fut["ssp"].map(lambda s: SSP_LABEL_MAP.get(s, s))

    for m, g in hist.groupby("model"):
        m_cells = set(g["cell_id"].unique())
        obs_m = cell_obs[cell_obs["cell_id"].isin(m_cells)]
        obs_hist_m = obs_m[obs_m["period"] == "hist"]
        obs_rec_m = obs_m[obs_m["period"] == "rec"]
        p4_hist_m = float(obs_hist_m["p4"].mean())
        p8_hist_m = float(obs_hist_m["p8"].mean())
        p4_rec_m = float(obs_rec_m["p4"].mean())
        p8_rec_m = float(obs_rec_m["p8"].mean())

        t4 = float(g["dhw_eq"].quantile(1.0 - p4_hist_m))
        t8 = float(g["dhw_eq"].quantile(1.0 - p8_hist_m))
        cal_map[m] = (t4, t8)
        oos = fut[(fut["model"] == m) & (fut["ssp_label"] == "SSP2-4.5") & (fut["year"].between(2016, 2020))]
        p4_oos = float((oos["dhw_eq"] >= t4).mean()) if len(oos) else np.nan
        p8_oos = float((oos["dhw_eq"] >= t8).mean()) if len(oos) else np.nan
        model_cal_rows.append(
            dict(
                check_type="Per-ESM Historical Quantile Calibration & 2016-2020 OOS Check",
                model=m,
                n_cells=len(m_cells),
                t4_dhw_eq=t4,
                t8_dhw_eq=t8,
                hist_p4=p4_hist_m,
                hist_p8=p8_hist_m,
                oos_2016_2020_p4=p4_oos,
                obs_2016_2020_p4=p4_rec_m,
                oos_2016_2020_p8=p8_oos,
                obs_2016_2020_p8=p8_rec_m,
                corr_mcwhorter_p4=np.nan,
                corr_mcwhorter_p8=np.nan,
                shared_corr_p4=np.nan,
                shared_corr_p8=np.nan,
            )
        )

    # Cross-check shared ESMs & ensemble means against McWhorter 10km GBR decadal rates (2015-2100)
    gbr_ids = set(grid[grid["is_gbr"]]["cell_id"])
    g_gbr = fut[fut["cell_id"].isin(gbr_ids)].copy()
    g_gbr["t4"] = g_gbr["model"].map(lambda m: cal_map[m][0])
    g_gbr["t8"] = g_gbr["model"].map(lambda m: cal_map[m][1])
    g_gbr["h4"] = (g_gbr["dhw_eq"] >= g_gbr["t4"]).astype(float)
    g_gbr["h8"] = (g_gbr["dhw_eq"] >= g_gbr["t8"]).astype(float)
    g_gbr["decade"] = (g_gbr["year"] // 10) * 10

    mc_dec = (
        mc_sub.assign(decade=lambda d: (d["year"] // 10) * 10)
        .groupby(["model", "ssp_label", "decade"], as_index=False)
        .agg(mc_p4=("h4", "mean"), mc_p8=("h8", "mean"))
    )
    g_dec = (
        g_gbr[g_gbr["ssp_label"].isin(["SSP1-2.6", "SSP3-7.0", "SSP5-8.5"])]
        .groupby(["model", "ssp_label", "decade"], as_index=False)
        .agg(g_p4=("h4", "mean"), g_p8=("h8", "mean"))
    )
    merged = g_dec.merge(mc_dec, on=["model", "ssp_label", "decade"])
    ens_g = g_dec.groupby(["ssp_label", "decade"], as_index=False)[["g_p4", "g_p8"]].mean()
    ens_m = mc_dec.groupby(["ssp_label", "decade"], as_index=False)[["mc_p4", "mc_p8"]].mean()
    ens_merged = ens_g.merge(ens_m, on=["ssp_label", "decade"])
    save(ens_merged, AUDIT / "cmip6_mcwhorter_decadal_check.csv")

    d4_ens = ens_merged["g_p4"] - ens_merged["mc_p4"]
    d8_ens = ens_merged["g_p8"] - ens_merged["mc_p8"]
    no_miroc = [r for r in model_cal_rows if r["model"] != "MIROC6"]
    model_cal_rows.append(
        dict(
            check_type="Ensemble & Shared-ESM Correlation vs McWhorter 10km (GBR)",
            model="Shared+Ensemble",
            n_cells=int(grid["cell_id"].nunique()),
            t4_dhw_eq=np.nan,
            t8_dhw_eq=np.nan,
            hist_p4=thresholds["gl_hist_p4"],
            hist_p8=thresholds["gl_hist_p8"],
            oos_2016_2020_p4=float(np.mean([r["oos_2016_2020_p4"] for r in model_cal_rows])),
            obs_2016_2020_p4=thresholds["gl_rec_p4"],
            oos_2016_2020_p8=float(np.mean([r["oos_2016_2020_p8"] for r in model_cal_rows])),
            obs_2016_2020_p8=thresholds["gl_rec_p8"],
            corr_mcwhorter_p4=float(ens_merged["g_p4"].corr(ens_merged["mc_p4"])),
            corr_mcwhorter_p8=float(ens_merged["g_p8"].corr(ens_merged["mc_p8"])),
            shared_corr_p4=float(merged["g_p4"].corr(merged["mc_p4"])) if len(merged) else np.nan,
            shared_corr_p8=float(merged["g_p8"].corr(merged["mc_p8"])) if len(merged) else np.nan,
            rmse_mcwhorter_p4=float(np.sqrt(np.mean(d4_ens**2))),
            bias_mcwhorter_p4=float(np.mean(d4_ens)),
            rmse_mcwhorter_p8=float(np.sqrt(np.mean(d8_ens**2))),
            bias_mcwhorter_p8=float(np.mean(d8_ens)),
        )
    )
    model_cal_rows.append(
        dict(
            check_type="Ensemble Excl. MIROC6 OOS Check (7 ESMs)",
            model="Ensemble_excl_MIROC6",
            n_cells=int(grid["cell_id"].nunique()),
            t4_dhw_eq=float(np.mean([r["t4_dhw_eq"] for r in no_miroc])),
            t8_dhw_eq=float(np.mean([r["t8_dhw_eq"] for r in no_miroc])),
            hist_p4=float(np.mean([r["hist_p4"] for r in no_miroc])),
            hist_p8=float(np.mean([r["hist_p8"] for r in no_miroc])),
            oos_2016_2020_p4=float(np.mean([r["oos_2016_2020_p4"] for r in no_miroc])),
            obs_2016_2020_p4=thresholds["gl_rec_p4"],
            oos_2016_2020_p8=float(np.mean([r["oos_2016_2020_p8"] for r in no_miroc])),
            obs_2016_2020_p8=thresholds["gl_rec_p8"],
            corr_mcwhorter_p4=np.nan,
            corr_mcwhorter_p8=np.nan,
            shared_corr_p4=np.nan,
            shared_corr_p8=np.nan,
        )
    )
    cal_df = pd.DataFrame(model_cal_rows)
    save(cal_df, AUDIT / "cmip6_calibration_check.csv")
    return cal_map, cal_df


def analyze_global_cmip6(cmip6: pd.DataFrame, grid: pd.DataFrame, thresholds: dict, cal_map: dict[str, tuple[float, float]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    grid = grid.copy()
    grid["basin"] = assign_realm_bucket(grid)
    cm = cmip6.merge(grid[["cell_id", "lat", "lon", "realm", "is_gbr", "basin"]], on="cell_id", how="inner")
    cm["ssp_label"] = cm["ssp"].map(lambda s: SSP_LABEL_MAP.get(s, s))

    cm["t4"] = cm["model"].map(lambda m: cal_map[m][0])
    cm["t8"] = cm["model"].map(lambda m: cal_map[m][1])
    cm["h4"] = (cm["dhw_eq"] >= cm["t4"]).astype(float)
    cm["h8"] = (cm["dhw_eq"] >= cm["t8"]).astype(float)

    t_struct = 1.0 / thresholds["rec_struct"]
    t_full = 1.0 / thresholds["rec_full"]
    t_fast = 1.0 / thresholds["rec_unint"]

    hist_tail = cm[(cm["ssp"] == "historical") & (cm["year"] >= 1986)].copy()
    fut = cm[cm["ssp"] != "historical"].copy()

    ts_rows = []
    cross_rows = []
    cell_map_rows = []

    models = sorted(fut["model"].unique())
    ssps = ["SSP1-2.6", "SSP2-4.5", "SSP3-7.0", "SSP5-8.5"]
    basins_eval = ["Global (All Reefs)", "Tropical Atlantic", "Western Indo-Pacific", "Central Indo-Pacific (excl. GBR)", "Eastern Indo-Pacific & TEP", "Great Barrier Reef"]

    for model in models:
        hm = hist_tail[hist_tail["model"] == model]
        for ssp_lbl in ssps:
            fm = fut[(fut["model"] == model) & (fut["ssp_label"] == ssp_lbl)]
            if fm.empty:
                continue
            comb = pd.concat([hm, fm], ignore_index=True)
            piv4 = comb.pivot(index="year", columns="cell_id", values="h4").sort_index()
            piv8 = comb.pivot(index="year", columns="cell_id", values="h8").sort_index()
            yrs = piv4.index.to_numpy(dtype=int)
            cells = piv4.columns.to_numpy()
            cell_basin = grid.set_index("cell_id").loc[cells, "basin"].to_numpy()

            h8_raw = piv8.to_numpy(dtype=float)
            p4_sm = causal_gaussian_smooth_matrix(yrs, piv4.to_numpy(dtype=float), sigma=5.0)
            p8_sm = causal_gaussian_smooth_matrix(yrs, h8_raw, sigma=5.0)
            free4_raw = np.zeros_like(h8_raw)
            for t in range(3, len(yrs)):
                free4_raw[t] = (h8_raw[t - 3 : t + 1].sum(axis=0) == 0.0).astype(float)
            p_free4_sm = np.full_like(h8_raw, np.nan)
            p_free4_sm[3:] = causal_gaussian_smooth_matrix(yrs[3:], free4_raw[3:], sigma=5.0)
            sub_idx = np.where((yrs >= 2015) & (yrs <= 2100))[0]
            y_sub = yrs[sub_idx]

            if ssp_lbl in ("SSP1-2.6", "SSP2-4.5", "SSP5-8.5"):
                c4_lock = np.array([first_cross_year(y_sub, p4_sm[sub_idx, j], t_struct) for j in range(len(cells))])
                c4_fast = np.array([first_cross_year(y_sub, p4_sm[sub_idx, j], t_fast) for j in range(len(cells))])
                c8_lock = np.array([first_cross_year(y_sub, p8_sm[sub_idx, j], t_struct) for j in range(len(cells))])
                c8_fast = np.array([first_cross_year(y_sub, p8_sm[sub_idx, j], t_fast) for j in range(len(cells))])
                c8_trap = np.where(np.isfinite(c8_lock), np.where(np.isfinite(c8_fast), c8_fast, 2100.0) - c8_lock, 0.0)
                cell_map_rows.append(
                    pd.DataFrame(
                        dict(
                            model=model,
                            ssp=ssp_lbl,
                            cell_id=cells,
                            yr_struct_lock=c4_lock,
                            yr_fast_close=c4_fast,
                            yr_sev_struct_lock=c8_lock,
                            yr_sev_fast_close=c8_fast,
                            sev_trap_dur_cens=c8_trap,
                            p8_2050=p8_sm[sub_idx][y_sub == 2050][0],
                        )
                    )
                )

            for bname in basins_eval:
                bmask = np.ones(len(cells), dtype=bool) if bname == "Global (All Reefs)" else (cell_basin == bname)
                if not bmask.any():
                    continue
                b4 = p4_sm[:, bmask]
                b8 = p8_sm[:, bmask]
                b_free4 = p_free4_sm[:, bmask]

                for yi in sub_idx:
                    yr = int(yrs[yi])
                    r4 = b4[yi]
                    r8 = b8[yi]
                    ts_rows.append(
                        dict(
                            scale="Global_CMIP6_1deg",
                            basin=bname,
                            model=model,
                            ssp=ssp_lbl,
                            year=yr,
                            mean_p4=float(r4.mean()),
                            mean_p8=float(r8.mean()),
                            pct_struct_lock=float((r4 >= t_struct).mean() * 100.0),
                            pct_full_close=float((r4 >= t_full).mean() * 100.0),
                            pct_fast_close=float((r4 >= t_fast).mean() * 100.0),
                            pct_trap_zone=float(((r4 >= t_struct) & (r4 < t_fast)).mean() * 100.0),
                            pct_sev_struct_lock=float((r8 >= t_struct).mean() * 100.0),
                            pct_sev_full_close=float((r8 >= t_full).mean() * 100.0),
                            pct_sev_fast_close=float((r8 >= t_fast).mean() * 100.0),
                            pct_sev_asb=float((r8 >= 0.80).mean() * 100.0),
                            pct_sev_trap_zone=float(((r8 >= t_struct) & (r8 < t_fast)).mean() * 100.0),
                            pct_comp_sev_fast_close=np.nan,
                            pct_comp_fast_close=np.nan,
                            pct_free4_opportunity=float(b_free4[yi].mean() * 100.0),
                        )
                    )

                sh4_lock = (b4[sub_idx] >= t_struct).mean(axis=1)
                sh4_full = (b4[sub_idx] >= t_full).mean(axis=1)
                sh4_fast = (b4[sub_idx] >= t_fast).mean(axis=1)
                sh8_lock = (b8[sub_idx] >= t_struct).mean(axis=1)
                sh8_full = (b8[sub_idx] >= t_full).mean(axis=1)
                sh8_fast = (b8[sub_idx] >= t_fast).mean(axis=1)
                sh8_asb = (b8[sub_idx] >= 0.80).mean(axis=1)

                c4_l = np.array([first_cross_year(y_sub, b4[sub_idx, j], t_struct) for j in range(b4.shape[1])])
                c4_f = np.array([first_cross_year(y_sub, b4[sub_idx, j], t_fast) for j in range(b4.shape[1])])
                c8_l = np.array([first_cross_year(y_sub, b8[sub_idx, j], t_struct) for j in range(b8.shape[1])])
                c8_f = np.array([first_cross_year(y_sub, b8[sub_idx, j], t_fast) for j in range(b8.shape[1])])
                trap4 = np.where(np.isfinite(c4_l), np.where(np.isfinite(c4_f), c4_f, 2100.0) - c4_l, np.nan)
                trap8 = np.where(np.isfinite(c8_l), np.where(np.isfinite(c8_f), c8_f, 2100.0) - c8_l, np.nan)

                yr50_8_l = first_cross_year(y_sub, sh8_lock, 0.50)
                yr50_8_f = first_cross_year(y_sub, sh8_fast, 0.50)
                yr50_8_a = first_cross_year(y_sub, sh8_asb, 0.50)
                sh8_3y = (b8[sub_idx] >= (1.0 / 3.0)).mean(axis=1)
                sh8_8y = (b8[sub_idx] >= (1.0 / 8.0)).mean(axis=1)
                sh8_2in5 = (b8[sub_idx] >= 0.40).mean(axis=1)
                yr50_8_8y = first_cross_year(y_sub, sh8_8y, 0.50)
                yr50_8_full = first_cross_year(y_sub, sh8_full, 0.50)
                yr50_8_2in5 = first_cross_year(y_sub, sh8_2in5, 0.50)

                cross_rows.append(
                    dict(
                        scale="Global_CMIP6_1deg",
                        basin=bname,
                        model=model,
                        ssp=ssp_lbl,
                        yr50_struct_lock=first_cross_year(y_sub, sh4_lock, 0.50),
                        yr50_full_close=first_cross_year(y_sub, sh4_full, 0.50),
                        yr50_fast_close=first_cross_year(y_sub, sh4_fast, 0.50),
                        yr50_sev_struct_lock=yr50_8_l,
                        yr50_sev_8yr_close=yr50_8_8y,
                        yr50_sev_full_close=yr50_8_full,
                        yr50_sev_fast_close=yr50_8_f,
                        yr50_sev_3yr_close=first_cross_year(y_sub, sh8_3y, 0.50),
                        yr50_sev_2in5=yr50_8_2in5,
                        yr50_asb=yr50_8_a,
                        asb_lead_fast_yr=((yr50_8_a if np.isfinite(yr50_8_a) else 2101.0) - yr50_8_f) if np.isfinite(yr50_8_f) else np.nan,
                        asb_lead_struct_yr=((yr50_8_a if np.isfinite(yr50_8_a) else 2101.0) - yr50_8_l) if np.isfinite(yr50_8_l) else np.nan,
                        lead_2in5_fast_yr=((yr50_8_2in5 if np.isfinite(yr50_8_2in5) else 2101.0) - yr50_8_f) if np.isfinite(yr50_8_f) else np.nan,
                        lead_2in5_full_yr=((yr50_8_2in5 if np.isfinite(yr50_8_2in5) else 2101.0) - yr50_8_full) if np.isfinite(yr50_8_full) else np.nan,
                        lead_2in5_8yr_yr=((yr50_8_2in5 if np.isfinite(yr50_8_2in5) else 2101.0) - yr50_8_8y) if np.isfinite(yr50_8_8y) else np.nan,
                        lead_2in5_struct_yr=((yr50_8_2in5 if np.isfinite(yr50_8_2in5) else 2101.0) - yr50_8_l) if np.isfinite(yr50_8_l) else np.nan,
                        yr75_sev_fast_close=first_cross_year(y_sub, sh8_fast, 0.75),
                        med_trap_dur_cens_yr=float(np.nanmedian(trap4)) if np.isfinite(trap4).any() else np.nan,
                        med_sev_trap_dur_cens_yr=float(np.nanmedian(trap8)) if np.isfinite(trap8).any() else np.nan,
                        pct_reefs_fast_close_2050=float(sh4_fast[y_sub == 2050][0] * 100.0),
                        pct_reefs_fast_close_2100=float(sh4_fast[y_sub == 2100][0] * 100.0),
                        pct_reefs_sev_fast_2050=float(sh8_fast[y_sub == 2050][0] * 100.0),
                        pct_reefs_sev_fast_2100=float(sh8_fast[y_sub == 2100][0] * 100.0),
                        pct_reefs_asb_2050=float(sh8_asb[y_sub == 2050][0] * 100.0),
                        pct_reefs_comp_sev_2050=np.nan,
                        pct_free4_2015=float(b_free4[sub_idx][y_sub == 2015][0].mean() * 100.0),
                        pct_free4_2050=float(b_free4[sub_idx][y_sub == 2050][0].mean() * 100.0),
                        pct_free4_2100=float(b_free4[sub_idx][y_sub == 2100][0].mean() * 100.0),
                    )
                )

    cell_map_df = pd.concat(cell_map_rows, ignore_index=True)
    cell_summary = (
        cell_map_df.groupby(["ssp", "cell_id"], as_index=False)
        .agg(
            yr_struct_lock_med=("yr_struct_lock", "median"),
            yr_fast_close_med=("yr_fast_close", "median"),
            yr_sev_struct_lock_med=("yr_sev_struct_lock", "median"),
            yr_sev_fast_close_med=("yr_sev_fast_close", "median"),
            sev_trap_dur_cens_med=("sev_trap_dur_cens", "median"),
            p8_2050_med=("p8_2050", "median"),
        )
        .merge(grid[["cell_id", "lat", "lon", "realm", "basin", "is_gbr", "n_sites"]], on="cell_id", how="left")
    )
    save(cell_summary, AUDIT / "cmip6_global_cell_summary.csv")
    return pd.DataFrame(ts_rows), pd.DataFrame(cross_rows), cell_summary


def summarize_ensemble(cross_df: pd.DataFrame, cal_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in cal_df.itertuples(index=False):
        rows.append(
            dict(
                section="CMIP6 Calibration & Out-of-Sample Validation",
                scale="Global_CrossVal",
                basin=r.check_type,
                ssp=str(r.model),
                metric="OOS_2016_2020_P4 / Corr_McWhorter",
                n_models=1,
                median=r.oos_2016_2020_p4 if pd.notna(r.oos_2016_2020_p4) else np.nan,
                iqr_low=r.obs_2016_2020_p4,
                iqr_high=r.corr_mcwhorter_p4,
                secondary=r.corr_mcwhorter_p8,
                note=(
                    f"T4={r.t4_dhw_eq:.2f}, T8={r.t8_dhw_eq:.2f}"
                    if pd.notna(r.t4_dhw_eq)
                    else (
                        f"Ensemble r4={r.corr_mcwhorter_p4:.3f} (RMSE={r.rmse_mcwhorter_p4:.3f}, bias={r.bias_mcwhorter_p4:+.3f}), "
                        f"r8={r.corr_mcwhorter_p8:.3f} (RMSE={r.rmse_mcwhorter_p8:.3f}, bias={r.bias_mcwhorter_p8:+.3f}); "
                        f"Shared-ESM r4={r.shared_corr_p4:.3f}, r8={r.shared_corr_p8:.3f}"
                    )
                ),
            )
        )

    def agg_med_iqr(sub: pd.DataFrame, col: str) -> tuple[float, float, float, int]:
        vals = sub[col].dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            return np.nan, np.nan, np.nan, 0
        return float(np.median(vals)), float(np.quantile(vals, 0.25)), float(np.quantile(vals, 0.75)), int(len(vals))

    def agg_censored_yr(sub: pd.DataFrame, col: str) -> tuple[float, float, float, int]:
        raw = sub[col].to_numpy(dtype=float)
        n_hit = int(np.isfinite(raw).sum())
        if n_hit == 0:
            return np.nan, np.nan, np.nan, 0
        # Right-censor non-crossing models at 2101.0 to eliminate survivor bias & threshold inversion
        cens = np.where(np.isfinite(raw), raw, 2101.0)
        med = float(np.median(cens))
        q25 = float(np.quantile(cens, 0.25))
        q75 = float(np.quantile(cens, 0.75))
        return (
            np.nan if med > 2100.0 else med,
            np.nan if q25 > 2100.0 else q25,
            np.nan if q75 > 2100.0 else q75,
            n_hit,
        )

    metrics = [
        ("yr50_struct_lock", "50% Reefs Mod+ Structural Lockout Year (RI_4 < 10.0 yr)"),
        ("yr50_full_close", "50% Reefs Mod+ Full-Cycle Closure Year (RI_4 < 6.23 yr)"),
        ("yr50_fast_close", "50% Reefs Mod+ Fast Cover Closure Year (RI_4 < 4.09 yr)"),
        ("yr50_sev_struct_lock", "50% Reefs Severe Bleaching Structural Lockout Year (RI_8 < 10.0 yr)"),
        ("yr50_sev_8yr_close", "50% Reefs Severe Bleaching 8-Yr Recovery Closure Year (RI_8 < 8.0 yr)"),
        ("yr50_sev_full_close", "50% Reefs Severe Bleaching Full-Cycle Closure Year (RI_8 < 6.23 yr)"),
        ("yr50_sev_fast_close", "50% Reefs Severe Bleaching Fast Closure Year (RI_8 < 4.09 yr)"),
        ("yr50_sev_3yr_close", "50% Reefs Severe Bleaching 3-Yr Reproductive Window Closure Year (RI_8 < 3.0 yr)"),
        ("yr50_sev_2in5", "50% Reefs High-Frequency 2-in-5-Yr Severe Heat Year (lambda_8 >= 0.40 yr^-1)"),
        ("yr50_asb", "50% Reefs Near-Annual Severe Heat Exposure Year (lambda_8 >= 0.80 yr^-1)"),
        ("asb_lead_fast_yr", "Lead Time of Fast Closure Over Near-Annual Severe Heat Exposure (yr)"),
        ("asb_lead_struct_yr", "Lead Time of Structural Lockout Over Near-Annual Severe Heat Exposure (yr)"),
        ("lead_2in5_fast_yr", "Lead Time of Fast Closure Over 2-in-5-Yr Severe Heat Exposure (yr)"),
        ("lead_2in5_full_yr", "Lead Time of Full-Cycle Closure Over 2-in-5-Yr Severe Heat Exposure (yr)"),
        ("lead_2in5_8yr_yr", "Lead Time of 8-Yr Recovery Closure Over 2-in-5-Yr Severe Heat Exposure (yr)"),
        ("lead_2in5_struct_yr", "Lead Time of Structural Lockout Over 2-in-5-Yr Severe Heat Exposure (yr)"),
        ("yr50_comp_sev_fast_close", "50% Reefs Compound (DHW>=8 + Non-Thermal) Fast Closure Year"),
        ("med_trap_dur_cens_yr", "Apparent Resilience Trap Residence (Mod+ RI 10->4.1 yr, censored @2100)"),
        ("med_sev_trap_dur_cens_yr", "Apparent Resilience Trap Residence (Severe RI 10->4.1 yr, censored @2100)"),
        ("pct_reefs_fast_close_2050", "Share Mod+ Fast Cover Closed at 2050 (%)"),
        ("pct_reefs_sev_fast_2050", "Share Severe Bleaching Fast Closed at 2050 (%)"),
        ("pct_reefs_sev_fast_2100", "Share Severe Bleaching Fast Closed at 2100 (%)"),
        ("pct_reefs_asb_2050", "Share Reaching Near-Annual Severe Heat Exposure at 2050 (%)"),
        ("pct_free4_2015", "4-Yr Severe-Bleaching-Free Recovery Opportunity at 2015 (%)"),
        ("pct_free4_2050", "4-Yr Severe-Bleaching-Free Recovery Opportunity at 2050 (%)"),
        ("pct_free4_2100", "4-Yr Severe-Bleaching-Free Recovery Opportunity at 2100 (%)"),
    ]
    lead_targets = {
        "asb_lead_fast_yr": ("yr50_asb", "yr50_sev_fast_close", "lambda_8 >= 0.80"),
        "asb_lead_struct_yr": ("yr50_asb", "yr50_sev_struct_lock", "lambda_8 >= 0.80"),
        "lead_2in5_fast_yr": ("yr50_sev_2in5", "yr50_sev_fast_close", "lambda_8 >= 0.40"),
        "lead_2in5_full_yr": ("yr50_sev_2in5", "yr50_sev_full_close", "lambda_8 >= 0.40"),
        "lead_2in5_8yr_yr": ("yr50_sev_2in5", "yr50_sev_8yr_close", "lambda_8 >= 0.40"),
        "lead_2in5_struct_yr": ("yr50_sev_2in5", "yr50_sev_struct_lock", "lambda_8 >= 0.40"),
    }
    for (scale, basin, ssp), grp in cross_df.groupby(["scale", "basin", "ssp"], sort=False):
        n_mod = int(grp["model"].nunique())
        for col, mname in metrics:
            if col not in grp.columns:
                continue
            # Non-thermal hazards are only modelled for the 10 km GBR series.
            if scale == "Global_CMIP6_1deg" and col == "yr50_comp_sev_fast_close":
                continue
            if col in lead_targets:
                ref_col, base_col, ref_lbl = lead_targets[col]
                n_asb = int(grp[ref_col].notna().sum())
                n_base = int(grp[base_col].notna().sum())
                if n_asb == 0:
                    med, q25, q75, n_hit = np.nan, np.nan, np.nan, 0
                    sec_pct = 0.0
                    note_str = f"{ref_lbl} not reached by 2100 (0/{n_mod} ESMs; closed={n_base}/{n_mod})"
                else:
                    med, q25, q75, n_hit = agg_med_iqr(grp, col)
                    exact_paired = (grp[ref_col] - grp[base_col]).dropna()
                    sec_pct = float(n_hit / n_mod * 100.0)
                    n_uncens = int(len(exact_paired))
                    med_lbl = (
                        f"uncensored_{n_uncens}model_med={exact_paired.median():.1f}yr"
                        if n_asb < n_hit
                        else f"paired_med={exact_paired.median():.1f}yr"
                    )
                    note_str = f"n_closed={n_hit}/{n_mod}, n_ref={n_asb}/{n_mod}; {med_lbl}" + (
                        "; cens>=2101" if n_asb < n_hit else ""
                    )
            else:
                is_yr = col.startswith("yr50_") or col.startswith("yr75_")
                med, q25, q75, n_hit = agg_censored_yr(grp, col) if is_yr else agg_med_iqr(grp, col)
                sec_pct = float(n_hit / n_mod * 100.0)
                note_str = f"n_crossed={n_hit}/{n_mod}" + ("; >2100 right-censored" if (is_yr and 0 < n_hit < n_mod) else "") + ("; left-censored @2015" if (is_yr and np.isfinite(med) and abs(med - 2015.0) < 1e-6) else "")
            rows.append(
                dict(
                    section="CMIP6 Recovery-Window Closure Summary",
                    scale=scale,
                    basin=basin,
                    ssp=ssp,
                    metric=mname,
                    n_models=n_mod,
                    median=med,
                    iqr_low=q25,
                    iqr_high=q75,
                    secondary=sec_pct,
                    note=note_str,
                )
            )
    return pd.DataFrame(rows)


def _summarize_censored_bound_median(vals: np.ndarray, *, censor_floor: float | None = None, allow_half_censored_lb: bool = False) -> tuple[float, int, str]:
    """Compute ensemble median cleanly without fabricating finite upper bounds for >2100 right-censored ESMs."""
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    n_cens = int(np.sum(~np.isfinite(arr)))
    s = np.sort(np.where(np.isfinite(arr), arr, np.inf))
    lo_i, hi_i = (n - 1) // 2, n // 2
    if np.isfinite(s[hi_i]):
        return float(0.5 * (s[lo_i] + s[hi_i])), n_cens, "exact"
    if allow_half_censored_lb and censor_floor is not None and np.isfinite(s[lo_i]):
        return float(0.5 * (s[lo_i] + censor_floor)), n_cens, f">={n_cens}/{n}_censored"
    return np.nan, n_cens, f"unidentified_>{int(censor_floor - 1) if censor_floor else '2100'}({n_cens}/{n})"


def _run_tolerance_scenario_bounds(
    subset: pd.DataFrame,
    cal_map: dict[str, tuple[float, float]],
    *,
    section: str,
    scenario_label: str,
    recovery_yr: float,
    shift_val: float,
    mode: str,
    scale_by_thr: bool,
    base_note: str,
) -> list[dict]:
    """Evaluate 1-month and 3-month annual-peak bounds without using 2101 sentinels as finite upper bounds."""
    rec_psi_lo, rec_psi_hi = [], []
    rec_asb_lo, rec_asb_hi = [], []
    rec_lead_lo, rec_lead_hi = [], []
    n_cens_asb_lo_used = 0
    for model, grp in subset.groupby("model", sort=True):
        annual = grp.pivot(index="year", columns="cell_id", values="dhw_eq").sort_index()
        years = annual.index.to_numpy(dtype=int)
        future = years >= 2015
        peak = annual.to_numpy(dtype=float)
        thr = cal_map[model][1]
        scale_f = (thr / 8.0) if scale_by_thr else 1.0
        s_vec = (
            np.where(future, shift_val * (years - 2014) / 10.0, 0.0)[:, None]
            if mode == "progressive"
            else np.where(future, shift_val, 0.0)[:, None]
        )
        raw_dates = []
        for months, rnd in ((1, 0.00005), (3, -0.00005)):
            bound = peak.copy()
            bound[future] = np.maximum(0.0, peak[future] - 4.345 * months * scale_f * s_vec[future] + rnd)
            p = causal_gaussian_smooth_matrix(years, (bound >= thr).astype(float))[future]
            raw_dates.append([
                first_cross_year(years[future], (p >= thr_p).mean(axis=1), 0.50)
                for thr_p in (1.0 / recovery_yr, 0.80)
            ])
        (psi_lo, asb_lo), (psi_hi, asb_hi) = raw_dates
        rec_psi_lo.append(psi_lo)
        rec_psi_hi.append(psi_hi)
        rec_asb_lo.append(asb_lo)
        rec_asb_hi.append(asb_hi)
        if np.isfinite(psi_hi):
            if np.isfinite(asb_lo):
                rec_lead_lo.append(max(0.0, asb_lo - psi_hi))
            else:
                n_cens_asb_lo_used += 1
                rec_lead_lo.append(max(0.0, 2101.0 - psi_hi))
        else:
            rec_lead_lo.append(0.0)
        if np.isfinite(asb_hi) and np.isfinite(psi_lo):
            rec_lead_hi.append(max(0.0, asb_hi - psi_lo))
        else:
            rec_lead_hi.append(np.nan)

    n_mod = len(rec_psi_lo)
    psi_med_lo, nc_pl, st_pl = _summarize_censored_bound_median(np.array(rec_psi_lo), censor_floor=2101.0, allow_half_censored_lb=True)
    psi_med_hi, nc_ph, st_ph = _summarize_censored_bound_median(np.array(rec_psi_hi), censor_floor=2101.0, allow_half_censored_lb=True)
    asb_med_lo, nc_al, st_al = _summarize_censored_bound_median(np.array(rec_asb_lo), censor_floor=2101.0, allow_half_censored_lb=True)
    asb_med_hi, nc_ah, st_ah = _summarize_censored_bound_median(np.array(rec_asb_hi), censor_floor=2101.0, allow_half_censored_lb=True)
    lead_med_lo = float(np.median(rec_lead_lo))
    lead_med_hi, nc_lh, st_lh = _summarize_censored_bound_median(np.array(rec_lead_hi), censor_floor=None, allow_half_censored_lb=False)

    lead_lb_tag = "exact" if (nc_ph == 0 and n_cens_asb_lo_used == 0) else f">=lb(asb_lo_cens={nc_al}/{n_mod},psi_hi_cens={nc_ph}/{n_mod})"
    specs = [
        ("50% Psi crossing year", psi_med_lo, psi_med_hi, f"1mo={st_pl}; 3mo={st_ph}"),
        ("50% lambda_8 >= 0.80 yr^-1 crossing year", asb_med_lo, asb_med_hi, f"1mo={st_al}; 3mo={st_ah}"),
        ("Paired lead (yr)", lead_med_lo, lead_med_hi, f"lead_lo={lead_lb_tag}; lead_hi={st_lh}"),
    ]
    return [
        dict(
            section=section,
            scale="Global_CMIP6_1deg",
            basin="Global (All Reefs)",
            ssp="SSP2-4.5",
            metric=f"{scenario_label} | {m_lbl}",
            n_models=n_mod,
            median=float(lo_v) if np.isfinite(lo_v) else np.nan,
            secondary=float(hi_v) if np.isfinite(hi_v) else np.nan,
            note=f"{base_note}; {c_note}; no 2101 finite upper fabrication",
        )
        for m_lbl, lo_v, hi_v, c_note in specs
    ]


def summarize_tolerance_bounds(
    cmip6: pd.DataFrame, grid: pd.DataFrame, recovery_yr: float, cal_map: dict[str, tuple[float, float]]
) -> pd.DataFrame:
    """利用年度峰值为逐月升高热耐受基准的情景提供跨越年界限。"""
    use_years = ((cmip6["ssp"] == "historical") & (cmip6["year"] >= 1986)) | (cmip6["ssp"] == "ssp245")
    subset = cmip6[use_years & cmip6["cell_id"].isin(grid["cell_id"])]
    rows = []
    for shift in (0.5, 1.0):
        rows.extend(_run_tolerance_scenario_bounds(
            subset,
            cal_map,
            section="Annual-peak bounds for assumed thermal tolerance",
            scenario_label=f"+{shift:.1f} C",
            recovery_yr=recovery_yr,
            shift_val=shift,
            mode="fixed",
            scale_by_thr=False,
            base_note="historical calibration fixed",
        ))
    return pd.DataFrame(rows)


def summarize_calibration_mask_sensitivity(
    cmip6: pd.DataFrame,
    grid: pd.DataFrame,
    cell_obs: pd.DataFrame,
    thresholds: dict,
    primary_cal_map: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    """对比 1° 格点等权逐模式掩码对齐（主口径）、同站位等权（8,170站）及 8 模式严格公共 534 格点在 SSP2-4.5 下的定标敏感性。"""
    grid_b = grid.copy()
    grid_b["basin"] = assign_realm_bucket(grid_b)
    basin_map = grid_b.set_index("cell_id")["basin"]

    models = sorted(cmip6[cmip6["ssp"] == "ssp245"]["model"].unique())
    common_cells = set.intersection(*[set(cmip6[cmip6["model"] == m]["cell_id"].unique()) for m in models])
    obs_534_p8 = float(cell_obs[(cell_obs["cell_id"].isin(common_cells)) & (cell_obs["period"] == "hist")]["p8"].mean())

    hist = cmip6[cmip6["ssp"] == "historical"]
    hist_tail = cmip6[(cmip6["ssp"] == "historical") & (cmip6["year"] >= 1986)]
    fut245 = cmip6[cmip6["ssp"] == "ssp245"]
    t_fast = 1.0 / thresholds["rec_unint"]

    site_cal_map = {
        m: (float(g["dhw_eq"].quantile(1.0 - thresholds["gl_hist_site_p4"])), float(g["dhw_eq"].quantile(1.0 - thresholds["gl_hist_site_p8"])))
        for m, g in hist.groupby("model")
    }
    common_cal_map = {
        m: (np.nan, float(g[g["cell_id"].isin(common_cells)]["dhw_eq"].quantile(1.0 - obs_534_p8)))
        for m, g in hist.groupby("model")
    }
    obs_b = cell_obs.merge(grid_b[["cell_id", "basin"]], on="cell_id", how="inner")
    hist_b = hist.merge(grid_b[["cell_id", "basin"]], on="cell_id", how="inner")
    basin_cal_map = {}
    for (m, b), gb in hist_b.groupby(["model", "basin"]):
        mc = set(gb["cell_id"].unique())
        ob = obs_b[(obs_b["cell_id"].isin(mc)) & (obs_b["period"] == "hist")]
        p4_b, p8_b = float(ob["p4"].mean()), float(ob["p8"].mean())
        t4_b = float(gb["dhw_eq"].quantile(1.0 - p4_b)) if p4_b > 0 else float(gb["dhw_eq"].max() + 1e-6)
        t8_b = float(gb["dhw_eq"].quantile(1.0 - p8_b)) if p8_b > 0 else float(gb["dhw_eq"].max() + 1e-6)
        basin_cal_map[(m, b)] = (t4_b, t8_b)

    regimes = [
        ("Grid-Weighted Mask-Aligned (586 cells, primary)", primary_cal_map, None, f"hist_p8={thresholds['gl_hist_p8']*100:.2f}%"),
        ("Basin-Stratified Quantile Calibration (5 regions + 1 subtropical stratum)", "BASIN", None, "per-ESM x stratum 1986-2014 quantile matching (6 strata)"),
        ("Site-Weighted Equal-Site (8,170 sites)", site_cal_map, None, f"hist_p8={thresholds['gl_hist_site_p8']*100:.2f}% (matched 8,170 sites)"),
        ("Common 534-Cell Mask (8 ESMs aligned)", common_cal_map, common_cells, f"hist_p8={obs_534_p8*100:.2f}% (excl. 52 cells missing in >=1 ESM)"),
        ("7-ESM Excl. MIROC6 (50 missing cells: 47 WIP, 3 CIP)", primary_cal_map, None, "excl. MIROC6 (leaves 7 ESMs with 583-586 active cells)"),
    ]

    rows = []
    for reg_lbl, cmap, cell_subset, note_base in regimes:
        per_b: dict[str, list[dict]] = {"Global (All Reefs)": [], "Western Indo-Pacific": []}
        reg_models = [m for m in models if m != "MIROC6"] if reg_lbl.startswith("7-ESM Excl.") else models
        for m in reg_models:
            hm = hist_tail[hist_tail["model"] == m]
            fm = fut245[fut245["model"] == m]
            if cell_subset is not None:
                hm = hm[hm["cell_id"].isin(cell_subset)]
                fm = fm[fm["cell_id"].isin(cell_subset)]
            comb = pd.concat([hm, fm], ignore_index=True)
            if cmap == "BASIN":
                comb["t8_m"] = comb["cell_id"].map(basin_map).map(lambda b: basin_cal_map[(m, b)][1])
                comb["h8"] = (comb["dhw_eq"] >= comb["t8_m"]).astype(float)
            else:
                comb["h8"] = (comb["dhw_eq"] >= cmap[m][1]).astype(float)
            piv8 = comb.pivot(index="year", columns="cell_id", values="h8").sort_index()
            yrs = piv8.index.to_numpy(dtype=int)
            cells = piv8.columns.to_numpy()
            c_bas = basin_map.loc[cells].to_numpy()
            h8_raw = piv8.to_numpy(dtype=float)
            p8_sm = causal_gaussian_smooth_matrix(yrs, h8_raw, sigma=5.0)
            free4 = np.zeros_like(h8_raw)
            for t in range(3, len(yrs)):
                free4[t] = (h8_raw[t - 3 : t + 1].sum(axis=0) == 0.0).astype(float)
            p_free4 = np.full_like(h8_raw, np.nan)
            p_free4[3:] = causal_gaussian_smooth_matrix(yrs[3:], free4[3:], sigma=5.0)
            si = np.where((yrs >= 2015) & (yrs <= 2100))[0]
            ys = yrs[si]

            for bname in ("Global (All Reefs)", "Western Indo-Pacific"):
                bmask = np.ones(len(cells), dtype=bool) if bname == "Global (All Reefs)" else (c_bas == bname)
                sh_fast = (p8_sm[si][:, bmask] >= t_fast).mean(axis=1)
                sh_asb = (p8_sm[si][:, bmask] >= 0.80).mean(axis=1)
                yf = first_cross_year(ys, sh_fast, 0.50)
                ya = first_cross_year(ys, sh_asb, 0.50)
                lead = (ya if np.isfinite(ya) else 2101.0) - yf if np.isfinite(yf) else np.nan
                per_b[bname].append(
                    dict(
                        yr50_fast=yf if np.isfinite(yf) else 2101.0,
                        yr50_asb=ya if np.isfinite(ya) else 2101.0,
                        lead=lead,
                        opp50=float(p_free4[si][:, bmask][ys == 2050][0].mean() * 100.0),
                        cls50=float(sh_fast[ys == 2050][0] * 100.0),
                    )
                )

        for bname, recs in per_b.items():
            rdf = pd.DataFrame(recs)
            for col, mlbl in [
                ("yr50_fast", "50% Reefs Severe Bleaching Fast Closure Year (RI_8 < 4.09 yr)"),
                ("yr50_asb", "50% Reefs Near-Annual Severe Heat Exposure Year (lambda_8 >= 0.80 yr^-1)"),
                ("lead", "Lead Time of Fast Closure Over Near-Annual Severe Heat Exposure (yr)"),
                ("opp50", "4-Yr Severe-Bleaching-Free Recovery Opportunity at 2050 (%)"),
                ("cls50", "Share Severe Bleaching Fast Closed at 2050 (%)"),
            ]:
                vals = rdf[col].dropna().to_numpy(dtype=float)
                med = float(np.median(vals)) if len(vals) else np.nan
                q25 = float(np.quantile(vals, 0.25)) if len(vals) else np.nan
                q75 = float(np.quantile(vals, 0.75)) if len(vals) else np.nan
                is_yr = col.startswith("yr50_")
                if is_yr:
                    med = np.nan if med > 2100.0 else med
                    q25 = np.nan if q25 > 2100.0 else q25
                    q75 = np.nan if q75 > 2100.0 else q75
                rows.append(
                    dict(
                        section="Calibration & Mask Sensitivity (SSP2-4.5 Global & WIP)",
                        scale=reg_lbl,
                        basin=bname,
                        ssp="SSP2-4.5",
                        metric=mlbl,
                        n_models=len(reg_models),
                        median=med,
                        iqr_low=q25,
                        iqr_high=q75,
                        secondary=np.nan,
                        note=note_base,
                    )
                )
    return pd.DataFrame(rows)


def summarize_progressive_and_tradeoff_bounds(
    cmip6: pd.DataFrame, grid: pd.DataFrame, rec_unint: float, cal_map: dict[str, tuple[float, float]]
) -> pd.DataFrame:
    """时间演化渐进热适应（+0.1 °C/decade）及热耐受—生长代价耦合（恢复期延至 6.23 / 8.0 年）包络界限。"""
    use_years = ((cmip6["ssp"] == "historical") & (cmip6["year"] >= 1986)) | (cmip6["ssp"] == "ssp245")
    subset = cmip6[use_years & cmip6["cell_id"].isin(grid["cell_id"])]
    specs = [
        ("Progressive +0.1 C/decade", "progressive", 0.1, rec_unint, False),
        ("Progressive +0.1 C/decade + Slow Growth (6.23 yr)", "progressive", 0.1, 6.234086, False),
        ("Progressive +0.1 C/decade + Slow Growth (8.00 yr)", "progressive", 0.1, 8.0, False),
        ("Calibration-scaled +0.1 C/decade", "progressive", 0.1, rec_unint, True),
        ("Calibration-scaled +0.1 C/decade + Slow Growth (8.00 yr)", "progressive", 0.1, 8.0, True),
        ("Fixed +0.5 C + Slow Growth (8.00 yr)", "fixed", 0.5, 8.0, False),
        ("Fixed +1.0 C + Slow Growth (8.00 yr)", "fixed", 1.0, 8.0, False),
    ]
    rows = []
    for slbl, mode, shift_val, r_yr, scale_by_thr in specs:
        rows.extend(_run_tolerance_scenario_bounds(
            subset,
            cal_map,
            section="Progressive & Coupled Adaptation-Growth Trade-Off Bounds",
            scenario_label=slbl,
            recovery_yr=r_yr,
            shift_val=shift_val,
            mode=mode,
            scale_by_thr=scale_by_thr,
            base_note=f"T_rec={r_yr:.2f} yr; mode={mode}; {'scaled_by_thr8/8' if scale_by_thr else 'direct_4.345'}",
        ))
    return pd.DataFrame(rows)


def summarize_smoothing_and_statistic_sensitivity(
    cmip6: pd.DataFrame,
    grid: pd.DataFrame,
    rec_unint: float,
    cal_map: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    """检验因果半高斯主口径、前向 4 年恢复窗口失败概率、非平稳样条趋势及双侧敏感性核在 SSP2-4.5 全球 8 模式下的稳健性。"""
    from patsy import bs
    from scipy.ndimage import gaussian_filter1d

    hist_tail = cmip6[(cmip6["ssp"] == "historical") & (cmip6["year"] >= 1986)]
    fut245 = cmip6[cmip6["ssp"] == "ssp245"]
    valid_cells = set(grid["cell_id"].unique())
    models = sorted(fut245["model"].unique())
    t_fast = 1.0 / rec_unint

    configs = [
        ("Causal one-sided Gaussian (sigma=5.0 yr, 1986+ hist, primary)", 5.0, True, "causal_gauss"),
        ("Causal one-sided Gaussian (sigma=4.0 yr, 1986+ hist, s<=t)", 4.0, True, "causal_gauss"),
        ("Causal 10-yr backward moving average (padded, [t-9, t])", 5.0, True, "causal_ma10"),
        ("Forward 4-yr waiting-window disruption ([t, t+3] >= 63.2%)", 5.0, True, "fwd_poisson4"),
        ("Non-stationary cubic B-spline trend (df=5, full span)", 5.0, True, "spline5"),
        ("Centered two-sided sensitivity (sigma=5.0 yr, 1986+ hist)", 5.0, True, "norm"),
        ("Wide centered two-sided sensitivity (sigma=7.0 yr, padded)", 7.0, True, "norm"),
        ("Centered 11-yr moving average sensitivity (padded)", 5.0, True, "ma11"),
        ("Reflect boundary centered sensitivity (sigma=5.0 yr)", 5.0, True, "reflect"),
    ]

    rows = []
    for cfg_lbl, sigma_val, pad_hist, bmode in configs:
        recs = []
        for m in models:
            hm = hist_tail[(hist_tail["model"] == m) & (hist_tail["cell_id"].isin(valid_cells))]
            fm = fut245[(fut245["model"] == m) & (fut245["cell_id"].isin(valid_cells))]
            comb = pd.concat([hm, fm], ignore_index=True) if pad_hist else fm.copy()
            comb["h8"] = (comb["dhw_eq"] >= cal_map[m][1]).astype(float)
            piv8 = comb.pivot(index="year", columns="cell_id", values="h8").sort_index()
            yrs = piv8.index.to_numpy(dtype=int)
            h8_raw = piv8.to_numpy(dtype=float)
            si = np.where((yrs >= 2015) & (yrs <= 2100))[0]
            ys = yrs[si]

            if bmode == "fwd_poisson4":
                hit4 = np.zeros_like(h8_raw)
                for ti in range(len(yrs) - 3):
                    hit4[ti] = (h8_raw[ti : ti + 4].max(axis=0) > 0).astype(float)
                sh_fast = hit4[si[:-3]].mean(axis=1)
                yf = first_cross_year(ys[:-3], sh_fast, 1.0 - np.exp(-1.0))
                h5 = np.array([h8_raw[ti : ti + 5].mean(axis=0) for ti in range(len(yrs) - 4)])
                si5 = np.where((yrs[:-4] >= 2015) & (yrs[:-4] <= 2096))[0]
                ya = first_cross_year(yrs[si5], (h5[si5] >= 0.80).mean(axis=1), 0.50)
                c_first = np.array([first_cross_year(ys[:-3], hit4[si[:-3], j], 1.0 - np.exp(-1.0)) for j in range(h8_raw.shape[1])])
            else:
                if bmode == "causal_gauss":
                    p8_sm = causal_gaussian_smooth_matrix(yrs, h8_raw, sigma=sigma_val)
                elif bmode == "norm":
                    p8_sm = gaussian_smooth_matrix(yrs, h8_raw, sigma=sigma_val)
                elif bmode in ("reflect", "nearest"):
                    p8_sm = gaussian_filter1d(h8_raw, sigma=sigma_val, axis=0, mode=bmode)
                elif bmode == "causal_ma10":
                    p8_sm = pd.DataFrame(h8_raw).rolling(10, center=False, min_periods=1).mean().to_numpy()
                elif bmode == "spline5":
                    B = bs(yrs, df=5, degree=3, include_intercept=True)
                    H = B @ np.linalg.solve(B.T @ B + 1e-2 * np.eye(B.shape[1]), B.T)
                    p8_sm = np.clip(H @ h8_raw, 0.0, 1.0)
                else:
                    p8_sm = pd.DataFrame(h8_raw).rolling(11, center=True, min_periods=1).mean().to_numpy()

                b8 = p8_sm[si]
                sh_fast = (b8 >= t_fast).mean(axis=1)
                sh_asb = (b8 >= 0.80).mean(axis=1)
                yf = first_cross_year(ys, sh_fast, 0.50)
                ya = first_cross_year(ys, sh_asb, 0.50)
                c_first = np.array([first_cross_year(ys, b8[:, j], t_fast) for j in range(b8.shape[1])])

            y_cell_med = float(np.median(np.where(np.isfinite(c_first), c_first, 2101.0)))
            lead = (ya if np.isfinite(ya) else 2101.0) - yf if np.isfinite(yf) else np.nan

            free4_raw = np.zeros_like(h8_raw)
            for t in range(3, len(yrs)):
                free4_raw[t] = (h8_raw[t - 3 : t + 1].sum(axis=0) == 0.0).astype(float)
            dec_idx = np.where((yrs >= 2046) & (yrs <= 2055))[0]
            raw_opp_4655 = float(free4_raw[dec_idx].mean() * 100.0)
            recs.append(dict(yr_share=yf, yr_cell_med=y_cell_med, lead=lead, raw_opp_4655=raw_opp_4655))

        rdf = pd.DataFrame(recs)
        if bmode == "fwd_poisson4":
            metric_specs = [
                ("yr_share", "First year with >=63.2% of reef cells exposed >=1 time in [t, t+3]"),
                ("lead", "Lead time over 5-yr benchmark (>=50% cells >=4/5 severe years in [t, t+4]) (yr)"),
            ]
        else:
            metric_specs = [
                ("yr_share", "Crossing year (50% simultaneous share >= threshold)"),
                ("lead", "Lead time over near-annual (yr)"),
            ]
        if "primary" in cfg_lbl:
            metric_specs.extend([
                ("yr_cell_med", "Per-cell first-crossing median year"),
                ("raw_opp_4655", "Unsmoothed 2046-2055 4-yr free opportunity (%)"),
            ])
        for col, mlbl in metric_specs:
            vals = rdf[col].dropna().to_numpy(dtype=float)
            rows.append(
                dict(
                    section="Smoothing Bandwidth, Boundary & Statistic Sensitivity (SSP2-4.5 Global)",
                    scale=cfg_lbl,
                    basin="Global (All Reefs)",
                    ssp="SSP2-4.5",
                    metric=mlbl,
                    n_models=len(models),
                    median=float(np.median(vals)) if len(vals) else np.nan,
                    iqr_low=float(np.quantile(vals, 0.25)) if len(vals) else np.nan,
                    iqr_high=float(np.quantile(vals, 0.75)) if len(vals) else np.nan,
                    secondary=np.nan,
                    note="Right-censored at 2101 for lead/per-cell crossing; unsmoothed 4-yr free averaged over 2046-2055",
                )
            )
    return pd.DataFrame(rows)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    grid = pd.read_csv(RAW / "global_reef_grid_1deg.csv")
    thresholds, cell_obs = compute_empirical_thresholds(grid)
    cmip6 = pd.read_csv(RAW / "cmip6_global_reef_annual.csv.gz")

    print("1. 运行 McWhorter 10 km GBR 降尺度 CMIP6 复合扰动与窗口关闭建模...", flush=True)
    mc_sub, ts_mc, cross_mc = analyze_mcwhorter_gbr(thresholds)

    print("2. 历史 1986-2014 逐模式有效格点掩码对齐定标并在 2016-2020 及 McWhorter 10 km 上交叉验证...", flush=True)
    cal_map, cal_df = calibrate_global_cmip6_on_historical(cmip6, grid, mc_sub, thresholds, cell_obs)
    print(cal_df.to_string(index=False), flush=True)

    print("3. 运行全球多模式 CMIP6 恢复窗口关闭与多十年陷阱期分析...", flush=True)
    ts_gl, cross_gl, cell_summary = analyze_global_cmip6(cmip6, grid, thresholds, cal_map)

    ts_all = pd.concat([ts_mc, ts_gl], ignore_index=True)
    save(ts_all, PROCESSED / "cmip6_window_closure.csv")

    cross_all = pd.concat([cross_mc, cross_gl], ignore_index=True)
    save(cross_all, AUDIT / "cmip6_model_crossing_years.csv")

    s10 = pd.concat([
        summarize_ensemble(cross_all, cal_df),
        summarize_tolerance_bounds(cmip6, grid, thresholds["rec_unint"], cal_map),
        summarize_progressive_and_tradeoff_bounds(cmip6, grid, thresholds["rec_unint"], cal_map),
        summarize_calibration_mask_sensitivity(cmip6, grid, cell_obs, thresholds, cal_map),
        summarize_smoothing_and_statistic_sensitivity(cmip6, grid, thresholds["rec_unint"], cal_map),
    ], ignore_index=True)
    save(s10, TABLES / "table_S10.csv")
    json_dump(thresholds, AUDIT / "cmip6_empirical_thresholds.json")
    print(f"完成！cmip6_window_closure.csv ({len(ts_all)} 行), table_S10.csv ({len(s10)} 行)")


if __name__ == "__main__":
    main()
