"""全球多海盆实证复现分析（基于 Walker et al. 2024 全球珊瑚库 + 逐站日度 NOAA DHW 与强气旋匹配）。"""
from __future__ import annotations

import calendar
import io
import sys
import zipfile

import numpy as np
import pandas as pd

from data_sources import AUDIT, PROCESSED, RAW, SEED, TABLES, save
from model_core import fit_twfe, reef_bootstrap_mean


def _load_walker_daily_dhw(needed_sids: set[int]) -> tuple[set[int], dict[int, tuple[np.ndarray, np.ndarray]]]:
    """流式读取 DHW by Site.zip：返回全量覆盖站点 ID 集合及目标站点的逐日 (Date, DHW) 序列。"""
    zpath = RAW / "walker2024_code_data_v2.zip"
    if not zpath.exists():
        return set(), {}
    covered_ids: set[int] = set()
    daily_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    with zipfile.ZipFile(zpath, "r") as zouter:
        dhw_bytes = zouter.read("DHW by Site.zip")
    with zipfile.ZipFile(io.BytesIO(dhw_bytes), "r") as zinner:
        for name in zinner.namelist():
            if not name.lower().endswith(".csv"):
                continue
            parts = name.split("/")[-1].split("_")
            if len(parts) < 2 or not parts[1].isdigit():
                continue
            sid = int(parts[1])
            covered_ids.add(sid)
            if sid not in needed_sids:
                continue
            raw_b = zinner.read(name)
            if not raw_b.strip():
                daily_map[sid] = (np.array([], dtype="datetime64[ns]"), np.array([], dtype=float))
                continue
            df_s = pd.read_csv(io.BytesIO(raw_b), usecols=["Date", "DHW"])
            dts = pd.to_datetime(df_s["Date"], errors="coerce")
            vals = pd.to_numeric(df_s["DHW"], errors="coerce")
            ok = dts.notna() & vals.notna()
            daily_map[sid] = (dts[ok].to_numpy(dtype="datetime64[ns]"), vals[ok].to_numpy(dtype=float))
    return covered_ids, daily_map


def assign_basin_group(df: pd.DataFrame) -> pd.Series:
    realm = df["realm"].astype(str)
    is_gbr = df["is_gbr"].astype(bool)
    conds = [
        is_gbr,
        realm == "Tropical Atlantic",
        realm == "Western Indo-Pacific",
        (realm == "Central Indo-Pacific") & (~is_gbr),
        realm.isin(["Eastern Indo-Pacific", "Tropical Eastern Pacific"]),
    ]
    choices = [
        "GBR (Walker subset)",
        "Tropical Atlantic",
        "Western Indo-Pacific",
        "Central Indo-Pacific (excl. GBR)",
        "Eastern Indo-Pacific & TEP",
    ]
    return pd.Series(np.select(conds, choices, default="Other Temperate/Subtropical"), index=df.index)


def build_global_intervals() -> pd.DataFrame:
    w = pd.read_csv(RAW / "global_coral_walker2024.csv", encoding="latin1", low_memory=False)
    w["Site_ID"] = pd.to_numeric(w["Site_ID"], errors="coerce").astype("Int64")
    w["lat"] = pd.to_numeric(w["Latitude_Degrees"], errors="coerce")
    w["lon"] = pd.to_numeric(w["Longitude_Degrees"], errors="coerce")
    w["Date_Year"] = pd.to_numeric(w["Date_Year"], errors="coerce")
    raw_month = pd.to_numeric(w["Date_Month"], errors="coerce")
    w["month_imp"] = raw_month.isna().astype(int)
    w["Date_Month"] = raw_month.fillna(6).clip(1, 12).astype(int)
    raw_day = pd.to_numeric(w["Date_Day"], errors="coerce").fillna(15)
    w["hc"] = pd.to_numeric(w["%Hard_Coral_Cover"], errors="coerce")
    w = w.dropna(subset=["Site_ID", "lat", "lon", "Date_Year", "hc"]).copy()
    w["Site_ID"] = w["Site_ID"].astype(int)
    w["Date_Year"] = w["Date_Year"].astype(int)
    # 按实际年月当月天数限制日期，保留 29/30/31 日不截断
    max_days = np.array([calendar.monthrange(y, m)[1] for y, m in zip(w["Date_Year"], w["Date_Month"])], dtype=int)
    w["Date_Day"] = np.minimum(np.maximum(raw_day.loc[w.index].to_numpy(dtype=int), 1), max_days)
    w["dt"] = pd.to_datetime(
        dict(year=w["Date_Year"], month=w["Date_Month"], day=w["Date_Day"]),
        errors="coerce",
    )
    w = w.dropna(subset=["dt"]).sort_values(["Site_ID", "dt"])

    # Aggregate multiple subsamples within the same Site_ID and calendar year
    w_yr = (
        w.groupby(["Site_ID", "Date_Year"], as_index=False)
        .agg(
            dt=("dt", "mean"),
            hc=("hc", "mean"),
            lat=("lat", "first"),
            lon=("lon", "first"),
            realm=("Realm_Name", "first"),
            ocean=("Ocean_Name", "first"),
            ecoregion=("Ecoregion_Name", "first"),
            country=("Country_Name", "first"),
            month_imp=("month_imp", "max"),
        )
        .sort_values(["Site_ID", "dt"])
        .reset_index(drop=True)
    )
    w_yr["is_gbr"] = w_yr["ecoregion"].astype(str).str.contains("Great Barrier Reef", case=False, na=False) | (
        (w_yr["country"].astype(str) == "Australia")
        & w_yr["lat"].between(-25.5, -9.5)
        & np.mod(w_yr["lon"], 360.0).between(142.0, 155.0)
    )
    w_yr["basin_group"] = assign_basin_group(w_yr)

    # Previous and lagged-2 cover within each Site_ID (only retain prev_hc0 when prior interval is also in [0.5, 5.0] yr)
    g = w_yr.groupby("Site_ID", sort=False)
    w_yr["dt0"] = g["dt"].shift(1)
    w_yr["yr0"] = g["Date_Year"].shift(1)
    w_yr["hc0"] = g["hc"].shift(1)
    prev_dt0 = g["dt"].shift(2)
    prev_dt_yr = (w_yr["dt0"] - prev_dt0).dt.days / 365.25
    w_yr["prev_hc0"] = g["hc"].shift(2).where(prev_dt_yr.between(0.5, 5.0))
    w_yr["dt_yr"] = (w_yr["dt"] - w_yr["dt0"]).dt.days / 365.25
    w_yr["iv_month_imp"] = np.maximum(w_yr["month_imp"].to_numpy(dtype=float), g["month_imp"].shift(1).fillna(1.0).to_numpy(dtype=float))

    iv = w_yr.dropna(subset=["dt0", "hc0", "dt_yr"]).copy()
    iv = iv[(iv["dt_yr"] >= 0.5) & (iv["dt_yr"] <= 5.0)].copy()
    iv["yr1"] = iv["Date_Year"].astype(int)
    iv["abs_loss"] = iv["hc0"] - iv["hc"]
    iv["prop_loss"] = np.where(iv["hc0"] > 0, iv["abs_loss"] / iv["hc0"], np.nan)
    iv["hc1"] = iv["hc"]

    # Match exact in-interval daily NOAA DHW (preserving 0 < DHW < 4) and severe cyclones
    cyc = pd.read_csv(RAW / "walker2024_severe_cyclones.csv", encoding="latin1", low_memory=False)
    cyc["Site_ID"] = pd.to_numeric(cyc["Site_ID"], errors="coerce")
    cyc["dt_cyc"] = pd.to_datetime(cyc["Full_Date"], errors="coerce")
    cyc["ms"] = pd.to_numeric(cyc["m_per_s"], errors="coerce")
    cyc = cyc.dropna(subset=["Site_ID", "dt_cyc"]).copy()
    cyc["Site_ID"] = cyc["Site_ID"].astype(int)

    needed_sids = set(iv["Site_ID"].unique())
    dhw_covered_sites, daily_dhw_map = _load_walker_daily_dhw(needed_sids)
    cyc_by_site = {sid: grp for sid, grp in cyc.groupby("Site_ID", sort=False)}

    max_dhw = np.full(len(iv), np.nan, dtype=float)
    prior_5yr_heat4 = np.full(len(iv), np.nan, dtype=float)
    cyc_ms = np.zeros(len(iv), dtype=float)
    cyc_count = np.zeros(len(iv), dtype=int)

    for i, row in enumerate(iv.itertuples(index=False)):
        sid = int(row.Site_ID)
        t0 = pd.Timestamp(row.dt0)
        t1 = pd.Timestamp(row.dt)
        # Filter intervals inside NOAA CRW historical period (1985-04-01 onwards)
        if t0 >= pd.Timestamp("1985-04-01") and (not dhw_covered_sites or sid in dhw_covered_sites):
            pair = daily_dhw_map.get(sid)
            if pair is None or len(pair[0]) == 0:
                max_dhw[i] = 0.0
                prior_5yr_heat4[i] = 0.0
            else:
                dts, vals = pair
                m_iv = (dts > np.datetime64(t0)) & (dts <= np.datetime64(t1))
                max_dhw[i] = float(vals[m_iv].max()) if m_iv.any() else 0.0
                p_start = np.datetime64(t0 - pd.Timedelta(days=int(round(5 * 365.25))))
                m_pr = (dts >= p_start) & (dts <= np.datetime64(t0)) & (vals >= 4.0)
                prior_5yr_heat4[i] = int(pd.DatetimeIndex(dts[m_pr]).year.nunique()) if m_pr.any() else 0
        sc = cyc_by_site.get(sid)
        if sc is not None:
            mc = (sc["dt_cyc"] > t0) & (sc["dt_cyc"] <= t1)
            if mc.any():
                cyc_count[i] = int(mc.sum())
                cyc_ms[i] = float(sc.loc[mc, "ms"].max())

    iv["max_dhw"] = max_dhw
    iv["prior_5yr_heat4"] = prior_5yr_heat4
    iv["cyc_ms"] = cyc_ms
    iv["cyc_count"] = cyc_count
    iv["heat4"] = (iv["max_dhw"] >= 4.0).astype(float)
    iv["heat8"] = (iv["max_dhw"] >= 8.0).astype(float)
    iv["cyclone_sev"] = (iv["cyc_count"] >= 1).astype(float)
    iv["any_acute"] = ((iv["max_dhw"] >= 4.0) | (iv["cyc_count"] >= 1)).astype(float)
    iv["reef_key"] = iv["Site_ID"].astype(str)

    save(iv, PROCESSED / "global_intervals.csv")
    site_lookup = w_yr[["Site_ID", "realm", "is_gbr", "basin_group"]].drop_duplicates("Site_ID")
    return iv, site_lookup


def cluster_boot_prop(df: pd.DataFrame, cond_num: np.ndarray, seed: int = SEED) -> dict:
    """按 Site_ID 整群自助法计算二元发生率均值及 95% CI。"""
    n_obs = len(df)
    n_sites = int(df["Site_ID"].nunique()) if n_obs else 0
    if n_obs == 0:
        return dict(n_obs=0, n_sites=0, n_hit=0, pct=np.nan, ci_low=np.nan, ci_high=np.nan)
    tmp = pd.DataFrame(dict(Site_ID=df["Site_ID"].to_numpy(), hit=np.asarray(cond_num, dtype=float)))
    pct = float(tmp["hit"].mean() * 100.0)
    n_hit = int(tmp["hit"].sum())
    if n_sites < 8:
        return dict(n_obs=n_obs, n_sites=n_sites, n_hit=n_hit, pct=pct, ci_low=np.nan, ci_high=np.nan)
    g = tmp.groupby("Site_ID")["hit"].agg(["sum", "count"])
    sums = g["sum"].to_numpy(dtype=float)
    cnts = g["count"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(10000, len(sums)))
    draws = 100.0 * sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return dict(
        n_obs=n_obs,
        n_sites=n_sites,
        n_hit=n_hit,
        pct=pct,
        ci_low=float(np.quantile(draws, 0.025)),
        ci_high=float(np.quantile(draws, 0.975)),
    )


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    iv, site_realm = build_global_intervals()
    sc = pd.read_csv(RAW / "global_recovery_coeffs_walker2024.csv", encoding="latin1", low_memory=False)
    sc["Site_ID"] = pd.to_numeric(sc["Site_ID"], errors="coerce")
    sc = sc.merge(site_realm, on="Site_ID", how="left")
    sc_gbr = sc["Ecoregion_Name"].astype(str).str.contains("GBR|Great Barrier Reef", case=False, na=False) | (
        (sc["Country_Name"].astype(str) == "Australia")
        & pd.to_numeric(sc["Latitude_Degrees"], errors="coerce").between(-25.5, -9.5)
        & np.mod(pd.to_numeric(sc["Longitude_Degrees"], errors="coerce"), 360.0).between(142.0, 155.0)
    )
    sc["is_gbr"] = sc["is_gbr"].where(sc["is_gbr"].notna(), sc_gbr).astype(bool)
    fallback_grp = pd.Series(np.where(sc["is_gbr"], "GBR (Walker subset)", "Other"), index=sc.index)
    sc["basin_group"] = sc["basin_group"].fillna(fallback_grp)

    strata = [
        ("Global (excl. GBR)", iv[~iv["is_gbr"]].copy()),
        ("Tropical Atlantic", iv[iv["basin_group"] == "Tropical Atlantic"].copy()),
        ("Western Indo-Pacific", iv[iv["basin_group"] == "Western Indo-Pacific"].copy()),
        ("Central Indo-Pacific (excl. GBR)", iv[iv["basin_group"] == "Central Indo-Pacific (excl. GBR)"].copy()),
        ("Eastern Indo-Pacific & TEP", iv[iv["basin_group"] == "Eastern Indo-Pacific & TEP"].copy()),
        ("Global (All incl. GBR)", iv.copy()),
    ]

    rows: list[dict] = []

    # 1. Global Basin Structure & Exposure
    for label, df in strata:
        dhw_ok = df.dropna(subset=["max_dhw"])
        bm_hc0 = reef_bootstrap_mean(df, "hc0", reef_col="Site_ID", n_boot=10000)
        bm_h4 = cluster_boot_prop(dhw_ok, dhw_ok["heat4"] > 0.5)
        bm_h8 = cluster_boot_prop(dhw_ok, dhw_ok["heat8"] > 0.5)
        rows.append(
            dict(
                section="Basin Structure & Baseline",
                basin=label,
                metric="low_baseline_lt25_pct",
                n_obs=int(len(df)),
                n_sites=int(df["Site_ID"].nunique()),
                estimate=float((df["hc0"] < 25.0).mean() * 100.0),
                ci_low=np.nan,
                ci_high=np.nan,
                secondary=float(df["hc0"].median()),
                secondary_label="median_hc0_pct",
                p=np.nan,
                extra_info=f"mean_hc0={bm_hc0['estimate']:.2f}%; heat4={bm_h4['pct']:.1f}%; heat8={bm_h8['pct']:.1f}%",
            )
        )

    # 2. Global IUCN Blind Spot (<10 p.p. absolute loss masking >=30% / >=50% proportional loss)
    for label, df in strata:
        for thresh, tname in [(0.30, "Prop Loss >= 30%"), (0.50, "Prop Loss >= 50%")]:
            sub_all = df[df["prop_loss"] >= thresh].copy()
            b_all = cluster_boot_prop(sub_all, sub_all["abs_loss"] < 10.0)
            sub_low = sub_all[sub_all["hc0"] < 25.0].copy()
            b_low = cluster_boot_prop(sub_low, sub_low["abs_loss"] < 10.0)
            sub_heat = df[(df["max_dhw"] >= 4.0) & (df["prop_loss"] >= thresh)].copy()
            b_heat = cluster_boot_prop(sub_heat, sub_heat["abs_loss"] < 10.0)
            rows.append(
                dict(
                    section="Absolute vs Proportional Loss (<10 pp)",
                    basin=label,
                    metric=f"{tname} | All",
                    n_obs=b_all["n_obs"],
                    n_sites=b_all["n_sites"],
                    estimate=b_all["pct"],
                    ci_low=b_all["ci_low"],
                    ci_high=b_all["ci_high"],
                    secondary=b_low["pct"],
                    secondary_label="low_baseline_lt25_masked_pct",
                    p=np.nan,
                    extra_info=f"all={b_all['n_hit']}/{b_all['n_obs']}; lt25={b_low['n_hit']}/{b_low['n_obs']} [{b_low['ci_low']:.1f},{b_low['ci_high']:.1f}]; heat4={b_heat['pct']:.1f}% ({b_heat['n_hit']}/{b_heat['n_obs']})",
                )
            )
            if label in ("Global (excl. GBR)", "Tropical Atlantic"):
                for nf in (2.0, 3.0):
                    sub_nf = sub_all[sub_all["abs_loss"] >= nf].copy()
                    b_nf = cluster_boot_prop(sub_nf, sub_nf["abs_loss"] < 10.0)
                    sub_low_nf = sub_nf[sub_nf["hc0"] < 25.0]
                    b_low_nf = cluster_boot_prop(sub_low_nf, sub_low_nf["abs_loss"] < 10.0)
                    rows.append(
                        dict(
                            section="Minimum Absolute Loss Sensitivity",
                            basin=label,
                            metric=f"{tname} (|loss|>={nf:.0f}pp)",
                            n_obs=b_nf["n_obs"],
                            n_sites=b_nf["n_sites"],
                            estimate=b_nf["pct"],
                            ci_low=b_nf["ci_low"],
                            ci_high=b_nf["ci_high"],
                            secondary=b_low_nf["pct"],
                            secondary_label="low_baseline_lt25_masked_pct",
                            p=np.nan,
                            extra_info=(f"all={b_nf['n_hit']}/{b_nf['n_obs']}; "
                                        f"lt25={b_low_nf['n_hit']}/{b_low_nf['n_obs']} "
                                        f"[{b_low_nf['ci_low']:.1f},{b_low_nf['ci_high']:.1f}]"),
                        )
                    )

    for gbr_lbl, iv_name in [("GBR Photo (92 reefs)", "photo_intervals.csv"), ("GBR Manta (117 reefs)", "manta_intervals.csv")]:
        g_iv = pd.read_csv(PROCESSED / iv_name)
        g_dec = g_iv[(g_iv["max_dhw"] >= 4.0) & (g_iv["abs_loss"] > 0)].dropna(subset=["abs_loss", "prop_loss", "hc0"]).copy()
        g_dec["Site_ID"] = g_dec["reef_key"]
        for thresh, tname in [(0.30, "Prop Loss >= 30%"), (0.50, "Prop Loss >= 50%")]:
            sub_all = g_dec[g_dec["prop_loss"] >= thresh].copy()
            b_all = cluster_boot_prop(sub_all, sub_all["abs_loss"] < 10.0)
            sub_low = sub_all[sub_all["hc0"] < 25.0].copy()
            b_low = cluster_boot_prop(sub_low, sub_low["abs_loss"] < 10.0)
            rows.append(
                dict(
                    section="Absolute vs Proportional Loss (<10 pp)",
                    basin=gbr_lbl,
                    metric=f"{tname} | Heatwave Decline",
                    n_obs=b_all["n_obs"],
                    n_sites=b_all["n_sites"],
                    estimate=b_all["pct"],
                    ci_low=b_all["ci_low"],
                    ci_high=b_all["ci_high"],
                    secondary=b_low["pct"],
                    secondary_label="low_baseline_lt25_masked_pct",
                    p=np.nan,
                    extra_info=f"all={b_all['n_hit']}/{b_all['n_obs']}; lt25={b_low['n_hit']}/{b_low['n_obs']} [{b_low['ci_low']:.1f},{b_low['ci_high']:.1f}]",
                )
            )

    # 3. Global Stock-Ceiling & Anti-RTM TWFE Replication (Site FE + Year FE + Site-cluster SE)
    for label, df in strata:
        d = df.dropna(subset=["hc0", "abs_loss", "max_dhw", "dt_yr", "yr1"]).copy()
        d["hc0_x_dhw"] = d["hc0"] * d["max_dhw"]
        _, _, r_all = fit_twfe(
            d,
            "abs_loss",
            ["hc0", "max_dhw", "hc0_x_dhw", "cyclone_sev", "dt_yr"],
            ["hc0", "max_dhw", "hc0_x_dhw"],
            f"Global TWFE | {label}",
        )
        for rr in r_all:
            rows.append(
                dict(
                    section="Global Stock-Ceiling & Anti-RTM TWFE",
                    basin=label,
                    metric=f"All_Intervals | {rr['term']}",
                    n_obs=rr["n_obs"],
                    n_sites=rr["n_reefs"],
                    estimate=rr["beta"],
                    ci_low=rr["ci_low"],
                    ci_high=rr["ci_high"],
                    secondary=rr["se"],
                    secondary_label="cluster_se",
                    p=rr["p"],
                    extra_info=f"R2={rr['r2']:.4f}",
                )
            )

        # Heatwave subset (max_dhw >= 4): check hc0 slope
        d_hw = d[d["max_dhw"] >= 4.0].copy()
        if len(d_hw) >= 20:
            _, _, r_hw = fit_twfe(
                d_hw,
                "abs_loss",
                ["hc0", "max_dhw", "cyclone_sev", "dt_yr"],
                ["hc0", "max_dhw"],
                f"Global Heatwave >=4 | {label}",
                add_reef_fe=(d_hw["Site_ID"].nunique() >= 10 and len(d_hw) >= d_hw["Site_ID"].nunique() * 2),
                add_year_fe=True,
            )
            for rr in r_hw:
                rows.append(
                    dict(
                        section="Global Heatwave (DHW>=4) Stock Ceiling",
                        basin=label,
                        metric=f"Heat4 | {rr['term']}",
                        n_obs=rr["n_obs"],
                        n_sites=rr["n_reefs"],
                        estimate=rr["beta"],
                        ci_low=rr["ci_low"],
                        ci_high=rr["ci_high"],
                        secondary=rr["se"],
                        secondary_label="cluster_se",
                        p=rr["p"],
                        extra_info=f"R2={rr['r2']:.4f}",
                    )
                )

        # Lagged-baseline Anti-RTM check (using t-1 prev_hc0 to predict t -> t+1 loss)
        d_lag = d.dropna(subset=["prev_hc0"]).copy()
        d_lag["prev_hc0_x_dhw"] = d_lag["prev_hc0"] * d_lag["max_dhw"]
        if len(d_lag) >= 40:
            _, _, r_lag = fit_twfe(
                d_lag,
                "abs_loss",
                ["prev_hc0", "max_dhw", "prev_hc0_x_dhw", "cyclone_sev", "dt_yr"],
                ["prev_hc0", "prev_hc0_x_dhw"],
                f"Global Lagged Anti-RTM | {label}",
            )
            for rr in r_lag:
                rows.append(
                    dict(
                        section="Global Lagged Anti-RTM Check",
                        basin=label,
                        metric=f"Lagged | {rr['term']}",
                        n_obs=rr["n_obs"],
                        n_sites=rr["n_reefs"],
                        estimate=rr["beta"],
                        ci_low=rr["ci_low"],
                        ci_high=rr["ci_high"],
                        secondary=rr["se"],
                        secondary_label="cluster_se",
                        p=rr["p"],
                        extra_info=f"R2={rr['r2']:.4f}",
                    )
                )

        # 剔除缺失月份填补（6月15日）并严格对齐 GBR 0.5–4.0 年间隔窗口的敏感性检验
        if label in ("Global (excl. GBR)", "Tropical Atlantic"):
            d_ex = df[(df["iv_month_imp"] == 0) & (df["dt_yr"] <= 4.0)].copy()
            b_ex_lt25 = float((d_ex["hc0"] < 25.0).mean() * 100.0) if len(d_ex) else np.nan
            rows.append(
                dict(
                    section="Exact-Month & Aligned 0.5-4.0 yr Sensitivity",
                    basin=label,
                    metric="low_baseline_lt25_pct (exact_month_4yr)",
                    n_obs=int(len(d_ex)),
                    n_sites=int(d_ex["Site_ID"].nunique()),
                    estimate=b_ex_lt25,
                    ci_low=np.nan,
                    ci_high=np.nan,
                    secondary=float(d_ex["hc0"].median()) if len(d_ex) else np.nan,
                    secondary_label="median_hc0_pct",
                    p=np.nan,
                    extra_info="excl_month_imputed & dt_yr<=4.0",
                )
            )
            sub30_ex = d_ex[d_ex["prop_loss"] >= 0.30]
            b30_ex = cluster_boot_prop(sub30_ex, sub30_ex["abs_loss"] < 10.0)
            b30_ex_low = cluster_boot_prop(sub30_ex[sub30_ex["hc0"] < 25.0], sub30_ex[sub30_ex["hc0"] < 25.0]["abs_loss"] < 10.0)
            rows.append(
                dict(
                    section="Exact-Month & Aligned 0.5-4.0 yr Sensitivity",
                    basin=label,
                    metric="Prop Loss >= 30% | <10pp (exact_month_4yr)",
                    n_obs=b30_ex["n_obs"],
                    n_sites=b30_ex["n_sites"],
                    estimate=b30_ex["pct"],
                    ci_low=b30_ex["ci_low"],
                    ci_high=b30_ex["ci_high"],
                    secondary=b30_ex_low["pct"],
                    secondary_label="low_baseline_lt25_masked_pct",
                    p=np.nan,
                    extra_info=f"lt25={b30_ex_low['n_hit']}/{b30_ex_low['n_obs']}",
                )
            )
            d_ex_m = d_ex.dropna(subset=["hc0", "abs_loss", "max_dhw", "dt_yr", "yr1"]).copy()
            d_ex_m["hc0_x_dhw"] = d_ex_m["hc0"] * d_ex_m["max_dhw"]
            _, _, r_ex = fit_twfe(
                d_ex_m,
                "abs_loss",
                ["hc0", "max_dhw", "hc0_x_dhw", "cyclone_sev", "dt_yr"],
                ["hc0", "max_dhw", "hc0_x_dhw"],
                f"Global ExactMonth 4yr | {label}",
            )
            for rr in r_ex:
                rows.append(
                    dict(
                        section="Exact-Month & Aligned 0.5-4.0 yr Sensitivity",
                        basin=label,
                        metric=f"ExactMonth4yr | {rr['term']}",
                        n_obs=rr["n_obs"],
                        n_sites=rr["n_reefs"],
                        estimate=rr["beta"],
                        ci_low=rr["ci_low"],
                        ci_high=rr["ci_high"],
                        secondary=rr["se"],
                        secondary_label="cluster_se",
                        p=rr["p"],
                        extra_info=f"R2={rr['r2']:.4f}",
                    )
                )

    # 4. Global Recovery Rate (Site_Coeff r_coeff) & Empirical Full-Return Recovery Time Benchmark
    sc_valid = sc.dropna(subset=["r_coeff"]).copy()
    sc_valid = sc_valid[sc_valid["r_coeff"] > 0].copy()
    # In exponential growth ln((C1+1)/(C0+1))/dt = r_coeff, doubling time from low state is ln(2)/r_coeff;
    # recovery from a -40% proportional decline (C0=0.6*C_ref to C_ref) takes -ln(0.6)/r = 0.511/r;
    # from -50% decline takes ln(2)/r = 0.693/r.
    sc_valid["implied_rec_50pct_yr"] = np.log(2.0) / sc_valid["r_coeff"]
    for label, mask in [
        ("Global Recovery Trajectories (excl. GBR)", ~sc_valid["is_gbr"]),
        ("Tropical Atlantic", sc_valid["basin_group"] == "Tropical Atlantic"),
        ("Western Indo-Pacific", sc_valid["basin_group"] == "Western Indo-Pacific"),
        ("Central Indo-Pacific (excl. GBR)", sc_valid["basin_group"] == "Central Indo-Pacific (excl. GBR)"),
        ("Eastern Indo-Pacific & TEP", sc_valid["basin_group"] == "Eastern Indo-Pacific & TEP"),
        ("Global Recovery Trajectories (All incl. GBR)", np.ones(len(sc_valid), dtype=bool)),
        ("Walker GBR Trajectories", sc_valid["is_gbr"]),
    ]:
        sub = sc_valid[mask]
        if sub.empty:
            continue
        rows.append(
            dict(
                section="Global Empirical Recovery Benchmark",
                basin=label,
                metric="walker_r_coeff_and_doubling_yr",
                n_obs=int(len(sub)),
                n_sites=int(sub["Site_ID"].nunique()),
                estimate=float(sub["r_coeff"].median()),
                ci_low=float(sub["r_coeff"].quantile(0.25)),
                ci_high=float(sub["r_coeff"].quantile(0.75)),
                secondary=float(sub["implied_rec_50pct_yr"].median()),
                secondary_label="median_rec_50pct_drop_yr",
                p=np.nan,
                extra_info=f"rec50_IQR=[{sub['implied_rec_50pct_yr'].quantile(0.25):.2f}, {sub['implied_rec_50pct_yr'].quantile(0.75):.2f}] yr",
            )
        )

    out_df = pd.DataFrame(rows)
    save(out_df, TABLES / "table_S5.csv")
    print(f"已生成全球多海盆复现结果: table_S5.csv ({len(out_df)} 行), global_intervals.csv ({len(iv)} 条间隔)")
    # Print concise key findings
    for sec in out_df["section"].unique():
        print(f"\n=== {sec} ===")
        print(out_df[out_df["section"] == sec][["basin", "metric", "n_obs", "n_sites", "estimate", "secondary", "p", "extra_info"]].to_string(index=False))


if __name__ == "__main__":
    main()
