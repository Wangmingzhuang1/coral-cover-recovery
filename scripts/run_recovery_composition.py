"""步骤4后半部分：Acropora暴涨暴跌与同礁配对结构偏转(S5)、多营养级精确对数驱动(S6)、递进三轴审计(S7)及全套审稿防线敏感性(S8)。"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sp_stats
from scipy.linalg import qr
from scipy.spatial.distance import braycurtis

from data_sources import (
    AUDIT,
    PROCESSED,
    SEED,
    TABLES,
    TAXA_6,
    aims_year,
    load_compound_exposure,
    load_cots_surveys,
    load_noaa_daily_dhw,
    load_photo_surveys,
    load_storms,
    save,
)
from model_core import (
    bh_fdr,
    compare_aj_periods,
    fit_fractional_logit_doubling,
    fit_twfe,
    reef_bootstrap_mean,
    reef_bootstrap_ratio_sum,
)


def taxon_contributions(photo_iv: pd.DataFrame, common: bool = False) -> list[dict]:
    """Use identical exposure filters, reef bootstrap and seeds for both Fig. 5A samples."""
    rows = []
    if common:
        photo_iv = photo_iv.dropna(subset=["d" + t.lower() for t in TAXA_6])
    # 1. 6 大类群在无扰动恢复期 vs 重度热浪损失期的贡献占比
    rec_iv = photo_iv[
        (photo_iv["max_dhw"] < 4.0)
        & (photo_iv["dhc"] > 0)
        & (photo_iv["cyclone_exp"] != 1)
        & (photo_iv["cots_outbreak"] != 1)
    ].copy()
    sev_iv = photo_iv[(photo_iv["max_dhw"] >= 8.0) & (photo_iv["abs_loss"] > 0)].copy()

    for t in TAXA_6:
        tl = t.lower()
        sev_iv[f"loss_{tl}"] = -sev_iv[f"d{tl}"]
        b_gain = reef_bootstrap_ratio_sum(rec_iv, f"d{tl}", "dhc", seed=SEED + TAXA_6.index(t))
        b_loss = reef_bootstrap_ratio_sum(sev_iv, f"loss_{tl}", "abs_loss", seed=SEED + 100 + TAXA_6.index(t))
        rows.append(
            dict(
                section="Taxon Gain vs Loss Contribution",
                item=t,
                stratum="Recovery (DHW<4, dHC>0) vs Severe Heat (DHW>=8, loss>0)",
                n_obs=b_gain["n_obs"],
                n_reefs=b_gain["n_reefs"],
                estimate=b_gain["share"] * 100.0,
                ci_low=b_gain["ci_low"] * 100.0,
                ci_high=b_gain["ci_high"] * 100.0,
                secondary_n=b_loss["n_obs"],
                secondary_est=b_loss["share"] * 100.0,
                secondary_ci_low=b_loss["ci_low"] * 100.0,
                secondary_ci_high=b_loss["ci_high"] * 100.0,
                p=np.nan,
            )
        )
        if common:
            rows[-1]["secondary_n_reefs"] = b_loss["n_reefs"]
    return rows


def export_taxon_check(photo_iv: pd.DataFrame) -> list[dict]:
    """Write the matched-interval check without altering the primary Table S6a schema."""
    primary = taxon_contributions(photo_iv)
    common = pd.DataFrame(taxon_contributions(photo_iv, common=True))
    common = common.rename(columns={
        "item": "taxon", "n_obs": "gain_intervals", "n_reefs": "gain_reefs",
        "estimate": "gain_pct", "ci_low": "gain_ci_low", "ci_high": "gain_ci_high",
        "secondary_n": "loss_intervals", "secondary_n_reefs": "loss_reefs",
        "secondary_est": "loss_pct", "secondary_ci_low": "loss_ci_low",
        "secondary_ci_high": "loss_ci_high",
    })
    fields = ["taxon", "gain_intervals", "gain_reefs", "gain_pct", "gain_ci_low", "gain_ci_high",
              "loss_intervals", "loss_reefs", "loss_pct", "loss_ci_low", "loss_ci_high"]
    save(common[fields], AUDIT / "taxon_contributions_common.csv")
    return primary


def build_table_s5(
    photo: pd.DataFrame,
    photo_iv: pd.DataFrame,
    manta: pd.DataFrame,
    bg: pd.DataFrame,
    dhw_by_reef: dict,
    storms_by_reef: dict,
    cots_by_reef: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = export_taxon_check(photo_iv)

    # 2. 年代际底栖格局与植食鱼变迁（严格使用 aims_year，Reef FE 线性年代检验）
    p = photo[photo["aims_year"] <= 2025].copy()
    p["acr_share"] = np.where(p["hc"] > 0, p["Acropora"] / p["hc"], np.nan)
    p["por_share"] = np.where(p["hc"] > 0, p["Porites"] / p["hc"], np.nan)
    p["era3"] = pd.cut(p["aims_year"], [1990, 2005, 2015, 2025], labels=["1992-2005", "2006-2015", "2016-2025"])
    p["decade_num"] = (p["aims_year"] - 2000.0) / 10.0

    for var, lbl in [
        ("hc", "Hard Coral (%)"),
        ("Acropora", "Acropora (%)"),
        ("acr_share", "Acropora Share of HC"),
        ("Porites", "Porites (%)"),
        ("por_share", "Porites Share of HC"),
        ("turf_algae", "Turf Algae (%)"),
        ("macroalgae", "Macroalgae (%)"),
        ("coralline_algae", "Coralline Algae (%)"),
        ("soft_coral", "Soft Coral (%)"),
        ("herbivores_restricted", "Herbivores (restricted)"),
    ]:
        e1 = reef_bootstrap_mean(p[p["era3"] == "1992-2005"], var, seed=SEED)
        e3 = reef_bootstrap_mean(p[p["era3"] == "2016-2025"], var, seed=SEED + 1)
        _, _, r_tr = fit_twfe(p, var, ["decade_num"], ["decade_num"], f"Decadal Trend {var}", add_reef_fe=True, add_year_fe=False)
        tr = r_tr[0]
        rows.append(
            dict(
                section="Decadal Benthic Shift",
                item=lbl,
                stratum="1992-2005 vs 2016-2025 (slope per decade)",
                n_obs=e1["n_obs"],
                n_reefs=e1["n_reefs"],
                estimate=e1["estimate"],
                ci_low=e1["ci_low"],
                ci_high=e1["ci_high"],
                secondary_n=e3["n_obs"],
                secondary_est=e3["estimate"],
                secondary_ci_low=e3["ci_low"],
                secondary_ci_high=e3["ci_high"],
                trend_beta=tr["beta"],
                trend_ci_low=tr["ci_low"],
                trend_ci_high=tr["ci_high"],
                p=tr["p"],
            )
        )

    # 3. 覆盖返回早期参照时的 Bray-Curtis 对比 + 时间跨度控制配对周转 + 同礁配对结构偏转
    b_bg = reef_bootstrap_mean(bg, "bc_background", seed=SEED + 5)
    abv = photo_iv[(photo_iv["post_early_ref"] == 1) & (photo_iv["above_early_ref1"] == 1)].dropna(subset=["bc_early"])
    b_abv = reef_bootstrap_mean(abv, "bc_early", seed=SEED + 6)
    abv_late = abv[abv["yr1"].between(2016, 2025)]
    b_abv_l = reef_bootstrap_mean(abv_late, "bc_early", seed=SEED + 7)
    rows.append(
        dict(
            section="Compositional Turnover vs Background",
            item="Bray-Curtis When Cover >= Early Ref (All Post-Ref)",
            stratum="Compared vs No-Disturbance Reef Background (<=5 yr)",
            n_obs=b_abv["n_obs"],
            n_reefs=b_abv["n_reefs"],
            estimate=b_abv["estimate"],
            ci_low=b_abv["ci_low"],
            ci_high=b_abv["ci_high"],
            secondary_n=b_bg["n_obs"],
            secondary_est=b_bg["estimate"],
            secondary_ci_low=b_bg["ci_low"],
            secondary_ci_high=b_bg["ci_high"],
            p=np.nan,
        )
    )
    rows.append(
        dict(
            section="Compositional Turnover vs Background",
            item="Bray-Curtis When Cover >= Early Ref (2016-2025)",
            stratum="2016-2025 Recovered Cover vs Background (<=5 yr)",
            n_obs=b_abv_l["n_obs"],
            n_reefs=b_abv_l["n_reefs"],
            estimate=b_abv_l["estimate"],
            ci_low=b_abv_l["ci_low"],
            ci_high=b_abv_l["ci_high"],
            secondary_n=b_bg["n_obs"],
            secondary_est=b_bg["estimate"],
            secondary_ci_low=b_bg["ci_low"],
            secondary_ci_high=b_bg["ci_high"],
            p=np.nan,
        )
    )

    # 时间跨度匹配的同礁相似覆盖（|hc1-hc0|<=5 pp, 1-15 yr）配对周转检验
    pair_rows = []
    for rk, g in p.dropna(subset=TAXA_6).sort_values("survey_dt").groupby("reef_key"):
        g = g.reset_index(drop=True)
        rd, rs, rc = dhw_by_reef.get(rk), storms_by_reef.get(rk), cots_by_reef.get(rk)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                r0, r1 = g.iloc[i], g.iloc[j]
                dt0, dt1 = pd.Timestamp(r0["survey_dt"]), pd.Timestamp(r1["survey_dt"])
                dt_yr = (dt1 - dt0).days / 365.25
                if dt_yr < 1.0 or dt_yr > 15.0 or abs(float(r1["hc"]) - float(r0["hc"])) > 5.0:
                    continue
                v0, v1 = r0[TAXA_6].to_numpy(float), r1[TAXA_6].to_numpy(float)
                if v0.sum() <= 0 or v1.sum() <= 0:
                    continue
                bc = float(braycurtis(np.sqrt(v0 / v0.sum()), np.sqrt(v1 / v1.sum())))
                mid_hc = g.iloc[i + 1 : j]["hc"]
                dropped = int((len(mid_hc) > 0) and (mid_hc.min() <= min(r0["hc"], r1["hc"]) - 5.0))
                max_d = float(rd.loc[(rd["date"] >= dt0) & (rd["date"] <= dt1), "DHW"].max()) if rd is not None and ((rd["date"] >= dt0) & (rd["date"] <= dt1)).any() else 0.0
                cyc_hit = int(rs is not None and ((rs["peak_date"] >= dt0) & (rs["peak_date"] <= dt1) & rs["wind_status"].eq("known") & rs["wind_ms"].ge(17.5)).any())
                cots_hit = int(rc is not None and ((rc["survey_dt"] >= dt0) & (rc["survey_dt"] <= dt1) & rc["cotsptow"].ge(0.22)).any())
                any_dist = int((max_d >= 4.0) or cyc_hit or cots_hit)
                pair_rows.append(dict(reef_key=rk, dt_yr=dt_yr, bc=bc, any_dist=any_dist, dropped=dropped))
    pair_df = pd.DataFrame(pair_rows)
    if len(pair_df) >= 30:
        _, _, r_lag = fit_twfe(pair_df, "bc", ["any_dist", "dropped", "dt_yr"], ["any_dist", "dropped", "dt_yr"], "BC_TimeLag_Matched", add_reef_fe=True, add_year_fe=False)
        for tr_row in r_lag:
            rows.append(
                dict(
                    section="Time-Lag Matched Turnover",
                    item=tr_row["term"],
                    stratum="Same-reef pairs |dHC|<=5pp (1-15 yr, Reef FE)",
                    n_obs=tr_row["n_obs"],
                    n_reefs=tr_row["n_reefs"],
                    estimate=tr_row["beta"],
                    ci_low=tr_row["ci_low"],
                    ci_high=tr_row["ci_high"],
                    secondary_n=np.nan,
                    secondary_est=np.nan,
                    secondary_ci_low=np.nan,
                    secondary_ci_high=np.nan,
                    p=tr_row["p"],
                )
            )

    # 同礁配对“2016-2025 盖度复原后的结构偏转”（彻底剥离时间与空间跨礁抽样混杂）
    paired_struct = []
    for rk, g in p.sort_values("survey_dt").groupby("reef_key"):
        g_e = g.head(3)
        early_end = pd.Timestamp(g_e["survey_dt"].max())
        g_rec = g[(g["aims_year"].between(2016, 2025)) & (g["survey_dt"] > early_end) & (g["hc"] >= g["early_ref_hc"])]
        if len(g_e) < 2 or len(g_rec) < 1:
            continue
        rec_dict = dict(
            reef_key=rk,
            n_late_recovered=len(g_rec),
            d_hc=float(g_rec["hc"].mean() - g_e["hc"].mean()),
        )
        for var, outk in [
            ("acr_share", "d_acr_share_pp"),
            ("por_share", "d_por_share_pp"),
            ("soft_coral", "d_soft_coral"),
            ("turf_algae", "d_turf_algae"),
            ("macroalgae", "d_macroalgae"),
            ("coralline_algae", "d_coralline_algae"),
        ]:
            v_e = g_e[var].dropna()
            v_r = g_rec[var].dropna()
            scale = 100.0 if var.endswith("_share") else 1.0
            rec_dict[outk] = float((v_r.mean() - v_e.mean()) * scale) if (len(v_e) and len(v_r)) else np.nan
        # Non-Acropora share (算术互补) 与 非-Acropora 绝对硬珊瑚盖度变化（用于 Fig. 3B）
        rec_dict["d_non_acr_share_pp"] = -rec_dict["d_acr_share_pp"] if pd.notna(rec_dict["d_acr_share_pp"]) else np.nan
        v_non_e = (g_e["hc"] - g_e["Acropora"]).dropna()
        v_non_r = (g_rec["hc"] - g_rec["Acropora"]).dropna()
        rec_dict["d_non_acr_cover_pp"] = float(v_non_r.mean() - v_non_e.mean()) if (len(v_non_e) and len(v_non_r)) else np.nan
        paired_struct.append(rec_dict)
    paired_df = pd.DataFrame(paired_struct)
    save(paired_df, AUDIT / "paired_recovery_structure_shift.csv")
    for col, lbl in [
        ("d_hc", "Hard Coral Cover Change (pp)"),
        ("d_acr_share_pp", "Acropora Share Change (pp)"),
        ("d_non_acr_share_pp", "Non-Acropora Share Change (pp)"),
        ("d_non_acr_cover_pp", "Non-Acropora Cover Change (pp)"),
        ("d_por_share_pp", "Porites Share Change (pp)"),
        ("d_soft_coral", "Soft Coral Cover Change (pp)"),
        ("d_turf_algae", "Turf Algae Cover Change (pp)"),
        ("d_macroalgae", "Macroalgae Cover Change (pp)"),
        ("d_coralline_algae", "Coralline Algae Cover Change (pp)"),
    ]:
        bm = reef_bootstrap_mean(paired_df, col, seed=SEED + 30)
        rows.append(
            dict(
                section="Paired Structural Shift Upon Cover Return",
                item=lbl,
                stratum="2016-2025 (HC >= Early Ref) minus Reef Early Ref (n=reefs)",
                n_obs=bm["n_obs"],
                n_reefs=bm["n_reefs"],
                estimate=bm["estimate"],
                ci_low=bm["ci_low"],
                ci_high=bm["ci_high"],
                secondary_n=np.nan,
                secondary_est=np.nan,
                secondary_ci_low=np.nan,
                secondary_ci_high=np.nan,
                p=np.nan,
            )
        )

    # 4. 2020-2024 反弹 -> 2024-2025 崩溃实证审计（严格使用 aims_year）
    crash_rows = []
    for rk, g in photo.sort_values("survey_dt").groupby("reef_key"):
        g_reb = g[g["aims_year"].between(2020, 2024)]
        g_post = g[g["aims_year"] == 2025]
        if len(g_reb) < 2 or len(g_post) == 0:
            continue
        r_start = g_reb.iloc[0]
        r_peak = g_reb.loc[g_reb["hc"].idxmax()]
        r_end = g_post.iloc[-1]
        if r_peak["aims_year"] <= r_start["aims_year"]:
            continue
        dt_pk, dt_end = pd.Timestamp(r_peak["survey_dt"]), pd.Timestamp(r_end["survey_dt"])
        rd = dhw_by_reef.get(rk)
        if rd is not None:
            m_dhw = (rd["date"] >= dt_pk) & (rd["date"] <= dt_end)
            dhw_2425 = float(rd.loc[m_dhw, "DHW"].max()) if m_dhw.any() else 0.0
        else:
            dhw_2425 = np.nan
        crash_rows.append(
            dict(
                reef_key=rk,
                hc_2020=float(r_start["hc"]),
                hc_peak24=float(r_peak["hc"]),
                acropora_peak24=float(r_peak["Acropora"]) if pd.notna(r_peak["Acropora"]) else np.nan,
                non_acropora_peak24=float(r_peak["hc"] - r_peak["Acropora"]) if pd.notna(r_peak["Acropora"]) else np.nan,
                hc_2025=float(r_end["hc"]),
                rebound_pp=float(r_peak["hc"] - r_start["hc"]),
                rebound_acr_pp=float(r_peak["Acropora"] - r_start["Acropora"]) if pd.notna(r_peak["Acropora"]) and pd.notna(r_start["Acropora"]) else np.nan,
                acr_share_peak=float(r_peak["Acropora"] / r_peak["hc"]) if pd.notna(r_peak["Acropora"]) and r_peak["hc"] > 0 else np.nan,
                crash_pp=float(r_peak["hc"] - r_end["hc"]),
                crash_acr_pp=float(r_peak["Acropora"] - r_end["Acropora"]) if pd.notna(r_peak["Acropora"]) and pd.notna(r_end["Acropora"]) else np.nan,
                dhw_2425=dhw_2425,
            )
        )
    crash_df = pd.DataFrame(crash_rows)
    if len(crash_df) >= 10:
        b_reb = reef_bootstrap_mean(crash_df, "rebound_pp", seed=SEED + 20)
        b_cr = reef_bootstrap_mean(crash_df, "crash_pp", seed=SEED + 21)
        b_ra = reef_bootstrap_ratio_sum(crash_df[crash_df["rebound_pp"] > 0], "rebound_acr_pp", "rebound_pp", seed=SEED + 22)
        b_ca = reef_bootstrap_ratio_sum(crash_df[crash_df["crash_pp"] > 0], "crash_acr_pp", "crash_pp", seed=SEED + 23)
        rows.append(dict(section="2020-2025 Boom-and-Bust Audit", item="Photo 2020-2024 Rebound (pp)", stratum="All tracked reefs (AIMS yr)", n_obs=b_reb["n_obs"], n_reefs=b_reb["n_reefs"], estimate=b_reb["estimate"], ci_low=b_reb["ci_low"], ci_high=b_reb["ci_high"], secondary_n=b_ra["n_obs"], secondary_est=b_ra["share"] * 100.0, secondary_ci_low=b_ra["ci_low"] * 100.0, secondary_ci_high=b_ra["ci_high"] * 100.0, p=np.nan))
        rows.append(dict(section="2020-2025 Boom-and-Bust Audit", item="Photo 2024->2025 Crash (pp)", stratum="All tracked reefs (AIMS yr)", n_obs=b_cr["n_obs"], n_reefs=b_cr["n_reefs"], estimate=b_cr["estimate"], ci_low=b_cr["ci_low"], ci_high=b_cr["ci_high"], secondary_n=b_ca["n_obs"], secondary_est=b_ca["share"] * 100.0, secondary_ci_low=b_ca["ci_low"] * 100.0, secondary_ci_high=b_ca["ci_high"] * 100.0, p=np.nan))

        sub_c = crash_df.dropna(subset=["crash_pp", "acropora_peak24", "non_acropora_peak24", "dhw_2425"])
        if len(sub_c) >= 15:
            X = sm.add_constant(sub_c[["acropora_peak24", "non_acropora_peak24", "dhw_2425"]])
            mod = sm.OLS(sub_c["crash_pp"], X).fit(cov_type="HC3", use_t=True)
            for k in ["acropora_peak24", "non_acropora_peak24", "dhw_2425"]:
                ci = mod.conf_int().loc[k]
                rows.append(dict(section="2024-2025 Crash Predictor", item=k, stratum="OLS crash_pp ~ acropora_peak24 + non_acropora_peak24 + dhw_2425", n_obs=len(sub_c), n_reefs=len(sub_c), estimate=float(mod.params[k]), ci_low=float(ci[0]), ci_high=float(ci[1]), secondary_n=np.nan, secondary_est=float(mod.rsquared), secondary_ci_low=np.nan, secondary_ci_high=np.nan, p=float(mod.pvalues[k])))
            sub_c_no2 = sub_c[sub_c["acropora_peak24"] < 50.0]
            if len(sub_c_no2) >= 15:
                X_no2 = sm.add_constant(sub_c_no2[["acropora_peak24", "non_acropora_peak24", "dhw_2425"]])
                mod_no2 = sm.OLS(sub_c_no2["crash_pp"], X_no2).fit(cov_type="HC3", use_t=True)
                ci_no2 = mod_no2.conf_int().loc["acropora_peak24"]
                rows.append(dict(section="2024-2025 Crash Predictor (Excl. >50%)", item="acropora_peak24", stratum="OLS excl. >50% Acropora outliers", n_obs=len(sub_c_no2), n_reefs=len(sub_c_no2), estimate=float(mod_no2.params["acropora_peak24"]), ci_low=float(ci_no2[0]), ci_high=float(ci_no2[1]), secondary_n=np.nan, secondary_est=float(mod_no2.rsquared), secondary_ci_low=np.nan, secondary_ci_high=np.nan, p=float(mod_no2.pvalues["acropora_peak24"])))

    # 拖曳法 2024->2025 完整年与 2024->2025/26 延伸随访对照
    for lbl_m, yr_cond in [
        ("Manta 2024->2025 Crash (pp)", lambda s: s == 2025),
        ("Manta 2024->2025/26 Crash (pp)", lambda s: s >= 2025),
    ]:
        m_rows = []
        for rk, g in manta.sort_values("survey_dt").groupby("reef_key"):
            g_reb = g[g["aims_year"].between(2020, 2024)]
            g_post = g[yr_cond(g["aims_year"])]
            if len(g_reb) < 1 or len(g_post) == 0:
                continue
            r0 = g_reb.iloc[0]
            r_pk = g_reb.loc[g_reb["hc"].idxmax()]
            r_end = g_post.iloc[-1]
            m_rows.append(dict(reef_key=rk, rebound_pp=float(r_pk["hc"] - r0["hc"]), crash_pp=float(r_pk["hc"] - r_end["hc"])))
        m_df = pd.DataFrame(m_rows)
        if len(m_df) >= 10:
            b_mc = reef_bootstrap_mean(m_df, "crash_pp", seed=SEED + 24)
            rows.append(dict(section="2020-2025 Boom-and-Bust Audit", item=lbl_m, stratum="Tracked manta reefs (AIMS yr)", n_obs=b_mc["n_obs"], n_reefs=b_mc["n_reefs"], estimate=b_mc["estimate"], ci_low=b_mc["ci_low"], ci_high=b_mc["ci_high"], secondary_n=np.nan, secondary_est=np.nan, secondary_ci_low=np.nan, secondary_ci_high=np.nan, p=np.nan))

    df_s5 = pd.DataFrame(rows)
    # 5. 严格相邻生态年（2024 -> 2025）组成回归主检验（控制起始总盖度与区间最大 DHW）
    adj_rows = []
    for rk, g in photo.sort_values("survey_dt").groupby("reef_key"):
        g24 = g[g["aims_year"] == 2024]
        g25 = g[g["aims_year"] == 2025]
        if len(g24) == 0 or len(g25) == 0:
            continue
        r24, r25 = g24.iloc[-1], g25.iloc[-1]
        if pd.isna(r24["hc"]) or pd.isna(r24["Acropora"]) or pd.isna(r25["hc"]) or float(r24["hc"]) <= 0:
            continue
        dt24, dt25 = pd.Timestamp(r24["survey_dt"]), pd.Timestamp(r25["survey_dt"])
        rd = dhw_by_reef.get(rk)
        dhw_span = float(rd.loc[(rd["date"] >= dt24) & (rd["date"] <= dt25), "DHW"].max()) if (rd is not None and ((rd["date"] >= dt24) & (rd["date"] <= dt25)).any()) else np.nan
        hc24, acr24, hc25 = float(r24["hc"]), float(r24["Acropora"]), float(r25["hc"])
        acr25 = float(r25["Acropora"]) if pd.notna(r25["Acropora"]) else np.nan
        adj_rows.append(
            dict(
                reef_key=rk,
                dt_2024=dt24,
                dt_2025=dt25,
                hc_2024=hc24,
                hc_2025=hc25,
                acr_2024=acr24,
                non_acr_2024=hc24 - acr24,
                acr_share_2024_pct=100.0 * acr24 / hc24,
                acr_2025=acr25,
                loss_2425_pp=hc24 - hc25,
                loss_acr_2425_pp=(acr24 - acr25) if pd.notna(acr25) else np.nan,
                dhw_2425=dhw_span,
            )
        )
    adj_df = pd.DataFrame(adj_rows)
    save(adj_df, AUDIT / "adjacent_2024_2025_reefs.csv")
    adj_sub = adj_df.dropna(subset=["loss_2425_pp", "acr_share_2024_pct", "hc_2024", "dhw_2425"]).copy()
    if len(adj_sub) >= 15:
        nrm_map = photo[["reef_key", "nrm_region"]].dropna().drop_duplicates("reef_key")
        adj_sub = adj_sub.merge(nrm_map, on="reef_key", how="left")
        adj_sub["acr_c"] = adj_sub["acr_2024"] - adj_sub["acr_2024"].mean()
        adj_sub["dhw_c"] = adj_sub["dhw_2425"] - adj_sub["dhw_2425"].mean()
        adj_sub["acr_c_x_dhw_c"] = adj_sub["acr_c"] * adj_sub["dhw_c"]
        adj_sub["acr_share_c"] = adj_sub["acr_share_2024_pct"] - adj_sub["acr_share_2024_pct"].mean()
        adj_sub["hc_c"] = adj_sub["hc_2024"] - adj_sub["hc_2024"].mean()
        adj_sub["share_c_x_dhw_c"] = adj_sub["acr_share_c"] * adj_sub["dhw_c"]
        b_adj_loss = reef_bootstrap_mean(adj_sub, "loss_2425_pp", seed=SEED + 25)
        b_adj_sh = reef_bootstrap_ratio_sum(adj_sub[adj_sub["loss_2425_pp"] > 0], "loss_acr_2425_pp", "loss_2425_pp", seed=SEED + 26)
        extra_s5 = [
            dict(
                section="2024-2025 Adjacent Survey Loss",
                item="Photo Adjacent 2024->2025 Loss (pp)",
                stratum="Exact AIMS yr 2024 to 2025 reefs",
                n_obs=b_adj_loss["n_obs"],
                n_reefs=b_adj_loss["n_reefs"],
                estimate=b_adj_loss["estimate"],
                ci_low=b_adj_loss["ci_low"],
                ci_high=b_adj_loss["ci_high"],
                secondary_n=b_adj_sh["n_obs"],
                secondary_est=b_adj_sh["share"] * 100.0,
                secondary_ci_low=b_adj_sh["ci_low"] * 100.0,
                secondary_ci_high=b_adj_sh["ci_high"] * 100.0,
                p=np.nan,
            )
        ]
        adj_specs = [
            ("2024-2025 Adjacent Composition Predictor", adj_sub, ["acr_share_2024_pct", "hc_2024", "dhw_2425"], "OLS loss_2425_pp ~ acr_share_2024_pct + hc_2024 + dhw_2425", "hc3"),
            ("2024-2025 Adjacent Composition (Huber Robust M-Reg)", adj_sub, ["acr_share_2024_pct", "hc_2024", "dhw_2425"], "Huber RLM (all n=61 reefs)", "rlm"),
            ("2024-2025 Adjacent Composition (Excl. HC>=55% Outliers)", adj_sub[adj_sub["hc_2024"] < 55.0], ["acr_share_2024_pct", "hc_2024", "dhw_2425"], "OLS excl. 3 Capricorn-Bunker HC>=55% reefs", "hc3"),
            ("2024-2025 Adjacent Stock Predictor", adj_sub, ["acr_2024", "non_acr_2024", "dhw_2425"], "OLS loss_2425_pp ~ acr_2024 + non_acr_2024 + dhw_2425", "hc3"),
            ("2024-2025 Adjacent Stock (Excl. HC>=55%)", adj_sub[adj_sub["hc_2024"] < 55.0], ["acr_2024", "non_acr_2024", "dhw_2425"], "OLS stock excl. 3 Capricorn-Bunker HC>=55% reefs", "hc3"),
            ("2024-2025 Adjacent Stock x DHW Synergy", adj_sub, ["acr_c", "non_acr_2024", "dhw_c", "acr_c_x_dhw_c"], "OLS centered acr_c * dhw_c (multiplicative synergy)", "hc3"),
            ("2024-2025 Adjacent Stock x DHW (Wild-Bootstrap)", adj_sub, ["acr_c", "non_acr_2024", "dhw_c", "acr_c_x_dhw_c"], "Rademacher Wild Bootstrap (B=10,000, reef-level)", "wild_boot"),
            ("2024-2025 Adjacent Share x DHW Synergy", adj_sub, ["acr_share_c", "hc_c", "dhw_c", "share_c_x_dhw_c"], "OLS centered share_c * dhw_c + hc_c", "hc3"),
            ("2024-2025 Adjacent Stock x DHW (Excl. HC>=55%)", adj_sub[adj_sub["hc_2024"] < 55.0], ["acr_c", "non_acr_2024", "dhw_c", "acr_c_x_dhw_c"], "Same centered stock interaction, excluding HC >= 55%", "hc3"),
            ("2024-2025 Adjacent Share x DHW (Excl. HC>=55%)", adj_sub[adj_sub["hc_2024"] < 55.0], ["acr_share_c", "hc_c", "dhw_c", "share_c_x_dhw_c"], "Same centered share interaction, excluding HC >= 55%", "hc3"),
        ]
        for lbl_m, df_m, cols_m, strat_m, fit_mode in adj_specs:
            if len(df_m) < 15:
                continue
            X_m = sm.add_constant(df_m[cols_m].astype(float))
            y_m = df_m["loss_2425_pp"].astype(float)
            if fit_mode == "rlm":
                mod_a = sm.RLM(y_m, X_m, M=sm.robust.norms.HuberT()).fit()
            elif fit_mode == "wild_boot":
                mod_a = sm.OLS(y_m, X_m).fit(cov_type="HC3", use_t=True)
                X_np = X_m.to_numpy(dtype=float)
                y_np = y_m.to_numpy(dtype=float)
                b_hat = mod_a.params.to_numpy(dtype=float)
                resid_w = mod_a.resid.to_numpy(dtype=float) / np.sqrt(np.maximum(1.0 - mod_a.get_influence().hat_matrix_diag, 0.1))
                pinv_X = np.linalg.pinv(X_np)
                rng_w = np.random.default_rng(SEED + 77)
                signs = rng_w.choice([-1.0, 1.0], size=(10000, len(y_np)))
                y_stars = (X_np @ b_hat)[None, :] + signs * resid_w[None, :]
                b_stars = y_stars @ pinv_X.T
                wb_ci = {col_k: (float(np.quantile(b_stars[:, ci_j + 1], 0.025)), float(np.quantile(b_stars[:, ci_j + 1], 0.975))) for ci_j, col_k in enumerate(cols_m)}
                wb_p = {}
                for ci_j, col_k in enumerate(cols_m):
                    diffs = b_stars[:, ci_j + 1] - b_hat[ci_j + 1]
                    wb_p[col_k] = float(min(1.0, max(1e-4, np.mean(np.abs(diffs) >= abs(b_hat[ci_j + 1])))))
            else:
                mod_a = sm.OLS(y_m, X_m).fit(cov_type="HC3", use_t=True)
            ci_tbl = mod_a.conf_int()
            r2_val = np.nan if fit_mode == "rlm" else float(mod_a.rsquared)
            for k in cols_m:
                ci_a = wb_ci[k] if fit_mode == "wild_boot" else ci_tbl.loc[k]
                p_out = wb_p[k] if fit_mode == "wild_boot" else float(mod_a.pvalues[k])
                extra_s5.append(
                    dict(
                        section=lbl_m,
                        item=k,
                        stratum=strat_m,
                        n_obs=len(df_m),
                        n_reefs=len(df_m),
                        estimate=float(mod_a.params[k]),
                        ci_low=float(ci_a[0]),
                        ci_high=float(ci_a[1]),
                        secondary_n=np.nan,
                        secondary_est=r2_val,
                        secondary_ci_low=np.nan,
                        secondary_ci_high=np.nan,
                        p=p_out,
                    )
                )
        df_s5 = pd.concat([df_s5, pd.DataFrame(extra_s5)], ignore_index=True)

    # 5. 1992-2025 全序列多年面板 Acropora vs Non-Acropora × DHW TWFE 检验（解决单年极值局限）
    piv_mp = photo_iv.dropna(subset=["abs_loss", "acropora0", "hc0", "max_dhw", "cyclone_wind_max", "prior_5yr_heat4", "dt_yr", "yr1"]).copy()
    piv_mp["non_acr0"] = piv_mp["hc0"] - piv_mp["acropora0"]
    piv_mp["cots_out_f"] = piv_mp["cots_outbreak"].fillna(0.0)
    piv_mp["cots_miss"] = 1.0 - piv_mp["cots_observed"].astype(float)
    piv_mp["acr_c"] = piv_mp["acropora0"] - piv_mp["acropora0"].mean()
    piv_mp["non_c"] = piv_mp["non_acr0"] - piv_mp["non_acr0"].mean()
    piv_mp["dhw_c"] = piv_mp["max_dhw"] - piv_mp["max_dhw"].mean()
    piv_mp["acr_x_dhw"] = piv_mp["acr_c"] * piv_mp["dhw_c"]
    piv_mp["non_x_dhw"] = piv_mp["non_c"] * piv_mp["dhw_c"]
    fit_mp, _, r_mp = fit_twfe(
        piv_mp,
        "abs_loss",
        ["acr_c", "non_c", "dhw_c", "acr_x_dhw", "non_x_dhw", "cyclone_wind_max", "cots_out_f", "cots_miss", "prior_5yr_heat4", "dt_yr"],
        ["acr_c", "non_c", "acr_x_dhw", "non_x_dhw"],
        "1992-2025 Multi-Year Panel Taxon x DHW (TWFE)",
    )
    mp_rows = [
        dict(
            section="1992-2025 Multi-Year Panel Taxon x DHW (TWFE)",
            item=r["term"],
            stratum="All photo intervals controlling Reef + Year FE",
            n_obs=r["n_obs"],
            n_reefs=r["n_reefs"],
            estimate=r["beta"],
            ci_low=r["ci_low"],
            ci_high=r["ci_high"],
            secondary_n=np.nan,
            secondary_est=r["r2"],
            secondary_ci_low=np.nan,
            secondary_ci_high=np.nan,
            p=r["p"],
        )
        for r in r_mp
    ]
    if fit_mp is not None and r_mp:
        tt_mp = fit_mp.t_test("acr_x_dhw - non_x_dhw = 0")
        ci_tt = tt_mp.conf_int()
        mp_rows.append(
            dict(
                section="1992-2025 Multi-Year Panel Taxon x DHW (TWFE)",
                item="acr_vs_non_x_dhw_diff",
                stratum="Formal Wald contrast: beta(acr_x_dhw) - beta(non_x_dhw)",
                n_obs=r_mp[0]["n_obs"],
                n_reefs=r_mp[0]["n_reefs"],
                estimate=float(np.asarray(tt_mp.effect).item()),
                ci_low=float(ci_tt[0, 0]),
                ci_high=float(ci_tt[0, 1]),
                secondary_n=np.nan,
                secondary_est=r_mp[0]["r2"],
                secondary_ci_low=np.nan,
                secondary_ci_high=np.nan,
                p=float(np.asarray(tt_mp.pvalue).item()),
            )
        )
    df_s5 = pd.concat([df_s5, pd.DataFrame(mp_rows)], ignore_index=True)

    # 6. 分属/生活史类群热浪比例损失 & 多年期比例敏感性 TWFE（解决异质类群绝对盖度混池掩盖）
    tax_rows = []
    piv_tx = photo_iv.copy()
    piv_tx["cots_out_f"] = piv_tx["cots_outbreak"].fillna(0.0)
    piv_tx["cots_miss"] = 1.0 - piv_tx["cots_observed"].astype(float)
    piv_tx["cyclone_wind"] = piv_tx["cyclone_wind_max"].fillna(0.0)
    m_sens3 = piv_tx[["acropora0", "pocilloporidae0", "montipora0", "acropora1", "pocilloporidae1", "montipora1"]].notna().all(axis=1)
    m_tol2 = piv_tx[["porites0", "merulinidae0", "porites1", "merulinidae1"]].notna().all(axis=1)
    piv_tx["sens3_0"] = np.where(m_sens3, piv_tx["acropora0"] + piv_tx["pocilloporidae0"] + piv_tx["montipora0"], np.nan)
    piv_tx["sens3_1"] = np.where(m_sens3, piv_tx["acropora1"] + piv_tx["pocilloporidae1"] + piv_tx["montipora1"], np.nan)
    piv_tx["tol2_0"] = np.where(m_tol2, piv_tx["porites0"] + piv_tx["merulinidae0"], np.nan)
    piv_tx["tol2_1"] = np.where(m_tol2, piv_tx["porites1"] + piv_tx["merulinidae1"], np.nan)

    taxon_groups = [
        ("acropora0", "acropora1", "Acropora"),
        ("pocilloporidae0", "pocilloporidae1", "Pocilloporidae"),
        ("montipora0", "montipora1", "Montipora"),
        ("porites0", "porites1", "Porites"),
        ("merulinidae0", "merulinidae1", "Merulinidae"),
        ("sens3_0", "sens3_1", "Sensitive (Acr+Poc+Mon)"),
        ("tol2_0", "tol2_1", "Stress-Tolerant (Por+Mer)"),
    ]
    for slbl, cond_t in [("Severe Heatwave (DHW >= 8, tax0 >= 1%)", piv_tx["max_dhw"] >= 8.0), ("Heatwave (DHW >= 4, tax0 >= 1%)", piv_tx["max_dhw"] >= 4.0)]:
        sub_t = piv_tx[cond_t]
        for idx_g, (c0, c1, gname) in enumerate(taxon_groups):
            s_g = sub_t.dropna(subset=[c0, c1]).copy()
            s_g = s_g[s_g[c0] >= 1.0].copy()
            if len(s_g) < 10:
                continue
            s_g["prop_loss_pct"] = 100.0 * (s_g[c0] - s_g[c1]) / s_g[c0]
            s_g["log_ratio"] = np.log((s_g[c1] + 0.5) / (s_g[c0] + 0.5))
            bp = reef_bootstrap_mean(s_g, "prop_loss_pct", seed=SEED + 200 + idx_g)
            bl = reef_bootstrap_mean(s_g, "log_ratio", seed=SEED + 300 + idx_g)
            tax_rows.append(
                dict(
                    section="Taxon Heatwave Proportional Loss",
                    item=gname,
                    stratum=slbl,
                    n_obs=bp["n_obs"],
                    n_reefs=bp["n_reefs"],
                    estimate=bp["estimate"],
                    ci_low=bp["ci_low"],
                    ci_high=bp["ci_high"],
                    secondary_n=bl["n_obs"],
                    secondary_est=bl["estimate"],
                    secondary_ci_low=bl["ci_low"],
                    secondary_ci_high=bl["ci_high"],
                    p=np.nan,
                )
            )

    covs_tx = ["tax0", "max_dhw", "prior_5yr_heat4", "cyclone_wind", "cots_out_f", "cots_miss", "dt_yr"]
    for c0, c1, gname in taxon_groups:
        for slbl, df_in in [("All Intervals (tax0 >= 1%)", piv_tx), ("Heatwave DHW >= 4 (tax0 >= 1%)", piv_tx[piv_tx["max_dhw"] >= 4.0])]:
            s_g = df_in.dropna(subset=[c0, c1, "max_dhw", "prior_5yr_heat4", "dt_yr", "yr1"]).copy()
            s_g = s_g[s_g[c0] >= 1.0].copy()
            s_g["tax0"] = s_g[c0]
            s_g["prop_loss_tax"] = (s_g[c0] - s_g[c1]) / s_g[c0]
            s_g["log_ratio_tax"] = np.log((s_g[c1] + 0.5) / (s_g[c0] + 0.5))
            for ycol in ["prop_loss_tax", "log_ratio_tax"]:
                _, _, r_tx = fit_twfe(s_g, ycol, covs_tx, ["max_dhw", "prior_5yr_heat4"], f"{gname} | {ycol} | {slbl}")
                for r in r_tx:
                    tax_rows.append(
                        dict(
                            section="1992-2025 Taxon Proportional TWFE",
                            item=f"{gname} | {ycol} | {r['term']}",
                            stratum=slbl,
                            n_obs=r["n_obs"],
                            n_reefs=r["n_reefs"],
                            estimate=r["beta"],
                            ci_low=r["ci_low"],
                            ci_high=r["ci_high"],
                            secondary_n=np.nan,
                            secondary_est=r["r2"],
                            secondary_ci_low=np.nan,
                            secondary_ci_high=np.nan,
                            p=r["p"],
                        )
                    )

    s_pair = piv_tx.dropna(subset=["acropora0", "acropora1", "tol2_0", "tol2_1", "max_dhw", "prior_5yr_heat4", "dt_yr", "yr1"]).copy()
    s_pair = s_pair[(s_pair["acropora0"] >= 1.0) & (s_pair["tol2_0"] >= 1.0)].copy()
    s_pair["diff_prop_loss"] = (s_pair["acropora0"] - s_pair["acropora1"]) / s_pair["acropora0"] - (s_pair["tol2_0"] - s_pair["tol2_1"]) / s_pair["tol2_0"]
    s_pair["diff_log_ratio"] = np.log((s_pair["acropora1"] + 0.5) / (s_pair["acropora0"] + 0.5)) - np.log((s_pair["tol2_1"] + 0.5) / (s_pair["tol2_0"] + 0.5))
    covs_pair = ["max_dhw", "prior_5yr_heat4", "cyclone_wind", "cots_out_f", "cots_miss", "dt_yr"]
    for slbl, df_p in [("All Paired Intervals (1992-2025)", s_pair), ("Heatwave Paired Intervals (DHW >= 4)", s_pair[s_pair["max_dhw"] >= 4.0])]:
        for ycol in ["diff_prop_loss", "diff_log_ratio"]:
            _, _, r_p = fit_twfe(df_p, ycol, covs_pair, ["max_dhw", "prior_5yr_heat4"], f"Paired (Acropora - Porites+Merulinidae) | {ycol}")
            for r in r_p:
                tax_rows.append(
                    dict(
                        section="1992-2025 Paired Taxon Differential TWFE",
                        item=f"Acropora_minus_PorMer | {ycol} | {r['term']}",
                        stratum=slbl,
                        n_obs=r["n_obs"],
                        n_reefs=r["n_reefs"],
                        estimate=r["beta"],
                        ci_low=r["ci_low"],
                        ci_high=r["ci_high"],
                        secondary_n=np.nan,
                        secondary_est=r["r2"],
                        secondary_ci_low=np.nan,
                        secondary_ci_high=np.nan,
                        p=r["p"],
                    )
                )

    df_s5 = pd.concat([df_s5, pd.DataFrame(tax_rows)], ignore_index=True)

    save(df_s5, TABLES / "table_S6.csv")
    save(crash_df, AUDIT / "boom_bust_2020_2025_reefs.csv")
    return df_s5, crash_df, paired_df


def build_table_s6(photo_iv: pd.DataFrame) -> pd.DataFrame:
    """多营养级恢复驱动与瓶颈：精确自然对数TWFE、属级分数Logit（零偏差翻倍AME）及COTS缺失控制交互。"""
    rows = []
    d = photo_iv.copy()
    juv_pos = d["juv0"].dropna()
    assert juv_pos.gt(0).all(), f"juv0 存在非正值: min={juv_pos.min()}"
    herb_pos = d["herb0"].dropna()
    assert herb_pos.gt(0).all(), f"herb0 存在非正值: min={herb_pos.min()}"
    d["log_juv0"] = np.log(d["juv0"])
    d["log_herb0"] = np.log(d["herb0"])
    d["cots_miss"] = 1.0 - d["cots_observed"].astype(float)

    # 1. 无热浪/无风暴/无棘冠海星急性扰动（<0.22 ind./tow）恢复期 TWFE 模型
    rec = d[(d["max_dhw"] < 4.0) & (d["cyclone_exp"] != 1) & (d["cots_incipient"] != 1)].copy()
    covs_full = ["hc0", "log_juv0", "acropora_share0", "macro0", "turf0", "log_herb0", "cots_miss", "dt_yr"]
    focus_full = ["hc0", "log_juv0", "acropora_share0", "macro0", "turf0", "log_herb0"]
    _, _, r_full = fit_twfe(rec, "rate", covs_full, focus_full, "Non-Disturbance Recovery Rate (Full TWFE)", year_col="yr0")
    pvals = [r["p"] for r in r_full]
    qvals = bh_fdr(pvals)
    for r, q in zip(r_full, qvals):
        r["section"] = "TWFE Annualized Recovery Rate"
        r["q_bh"] = float(q)
        rows.append(r)

    # 仅含 juv0 + hc0 + dt_yr 的高样本验证模型
    _, _, r_juv = fit_twfe(rec, "rate", ["hc0", "log_juv0", "cots_miss", "dt_yr"], ["hc0", "log_juv0"], "Non-Disturbance Recovery Rate (Juvenile Core)", year_col="yr0")
    for r in r_juv:
        r["section"] = "TWFE Recovery Core (Larger Sample)"
        r["q_bh"] = np.nan
        rows.append(r)

    # 2. 六大造礁类群分数 Logit 幼体密度精确翻倍边际效应（共同完整类群样本）
    gen_need = [f"{t.lower()}{s}" for t in TAXA_6 for s in ("0", "1")] + ["hc0", "log_juv0", "dt_yr"]
    gen_sub = d.dropna(subset=gen_need).copy()
    gen_sub["cots_out"] = gen_sub["cots_outbreak"].fillna(0.0)
    gen_sub["cyc_w"] = gen_sub["cyclone_wind_max"].fillna(0.0)
    gen_covs = [f"{t.lower()}0" for t in TAXA_6] + ["max_dhw", "cyc_w", "cots_out", "cots_miss", "dt_yr"]
    gen_rows = []
    for glbl in TAXA_6:
        gcol = f"{glbl.lower()}1"
        _, res_g = fit_fractional_logit_doubling(gen_sub, gcol, "log_juv0", gen_covs, year_col="yr0")
        base_mean = float(gen_sub[gcol].mean())
        rel_eff = float(res_g["ame_pp"] / base_mean * 100.0) if base_mean > 0 else np.nan
        gen_rows.append(
            dict(
                section="Genus Fractional Logit (Juv Doubling)",
                model=f"Fractional Logit {glbl}",
                outcome=gcol,
                term="juvenile_doubling_pp",
                n_obs=res_g["n_obs"],
                n_reefs=res_g["n_reefs"],
                status="estimated",
                beta=res_g["ame_pp"],
                se=res_g["se_pp"],
                ci_low=res_g["ci_low"],
                ci_high=res_g["ci_high"],
                p=res_g["p"],
                r2=np.nan,
                baseline_mean_pct=base_mean,
                rel_effect_pct=rel_eff,
            )
        )
    gq = bh_fdr([r["p"] for r in gen_rows])
    for r, q in zip(gen_rows, gq):
        r["q_bh"] = float(q)
        rows.append(r)

    # 2b. Mundlak CRE（Papke & Wooldridge 2008）分数 Logit 稳健性对照（消除无条件礁哑变量附随参数偏倚）
    cre_sub = gen_sub[gen_sub.groupby("reef_key")["reef_key"].transform("size").ge(2)].copy()
    cre_x = ["log_juv0"] + gen_covs
    for c_name in cre_x:
        cre_sub[f"{c_name}_m"] = cre_sub.groupby("reef_key")[c_name].transform("mean")
    cre_rows = []
    for glbl in TAXA_6:
        gcol = f"{glbl.lower()}1"
        y_c = np.clip(cre_sub[gcol].to_numpy(dtype=float) / 100.0, 0.0, 1.0)
        blocks_c = [pd.Series(1.0, index=cre_sub.index, name="const")] + [cre_sub[c].astype(float) for c in cre_x] + [cre_sub[f"{c}_m"].astype(float) for c in cre_x] + [pd.get_dummies(cre_sub["yr0"].astype(int), prefix="yr", drop_first=True, dtype=float)]
        X_full_c = pd.concat(blocks_c, axis=1)
        names_c = list(X_full_c.columns)
        X_arr_c = X_full_c.to_numpy(dtype=float)
        f_idx_c = names_c.index("log_juv0")
        o_idx_c = [i for i in range(len(names_c)) if i != f_idx_c]
        rank_c = np.linalg.matrix_rank(X_arr_c[:, o_idx_c])
        _, _, piv_c = qr(X_arr_c[:, o_idx_c], mode="economic", pivoting=True)
        sel_c = [f_idx_c] + [o_idx_c[i] for i in piv_c[:rank_c]]
        des_c = pd.DataFrame(X_arr_c[:, sel_c], index=cre_sub.index, columns=[names_c[i] for i in sel_c])
        fit_c = sm.GLM(y_c, des_c, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": cre_sub["reef_key"]})
        b_c = fit_c.params.to_numpy(dtype=float)
        cov_c = fit_c.cov_params().to_numpy(dtype=float)
        X0_c = des_c.to_numpy(dtype=float)
        X1_c = X0_c.copy()
        X1_c[:, 0] += np.log(2.0)
        def _ame_c(bv):
            return float(np.mean(1.0 / (1.0 + np.exp(-np.clip(X1_c @ bv, -30, 30))) - 1.0 / (1.0 + np.exp(-np.clip(X0_c @ bv, -30, 30)))) * 100.0)
        est_c = _ame_c(b_c)
        grad_c = np.zeros(len(b_c))
        for k_i in range(len(b_c)):
            bp, bm = b_c.copy(), b_c.copy()
            bp[k_i] += 1e-6; bm[k_i] -= 1e-6
            grad_c[k_i] = (_ame_c(bp) - _ame_c(bm)) / 2e-6
        se_c = float(np.sqrt(max(0.0, float(grad_c @ cov_c @ grad_c))))
        df_tc = max(1, cre_sub["reef_key"].nunique() - 1)
        t_cc = float(sp_stats.t.ppf(0.975, df_tc))
        p_c = float(2 * sp_stats.t.sf(abs(est_c / se_c), df_tc)) if se_c > 0 else np.nan
        base_m_c = float(cre_sub[gcol].mean())
        cre_rows.append(
            dict(
                section="Genus Fractional Logit CRE (Mundlak)",
                model=f"Mundlak CRE {glbl}",
                outcome=gcol,
                term="juvenile_doubling_pp",
                n_obs=len(cre_sub),
                n_reefs=int(cre_sub["reef_key"].nunique()),
                status="estimated",
                beta=est_c,
                se=se_c,
                ci_low=est_c - t_cc * se_c,
                ci_high=est_c + t_cc * se_c,
                p=p_c,
                r2=np.nan,
                baseline_mean_pct=base_m_c,
                rel_effect_pct=float(est_c / base_m_c * 100.0) if base_m_c > 0 else np.nan,
            )
        )
    cq = bh_fdr([r["p"] for r in cre_rows])
    for r, q in zip(cre_rows, cq):
        r["q_bh"] = float(q)
        rows.append(r)

    # 3. 复合扰动与藻类背景对幼体转化效率的调节交互检验（全间隔 TWFE）
    int_df = d.dropna(subset=["hc1", "hc0", "log_juv0", "max_dhw", "turf0", "macro0", "dt_yr", "yr0"]).copy()
    int_df["cots_inc"] = int_df["cots_incipient"].fillna(0.0)
    int_df["cyc_exp"] = int_df["cyclone_exp"].fillna(0.0)
    int_df["lj_c"] = int_df["log_juv0"] - int_df["log_juv0"].mean()
    int_df["heat_flag"] = (int_df["max_dhw"] >= 4.0).astype(float)
    int_df["turf_z"] = (int_df["turf0"] - int_df["turf0"].mean()) / max(int_df["turf0"].std(), 1e-6)
    int_df["macro_z"] = (int_df["macro0"] - int_df["macro0"].mean()) / max(int_df["macro0"].std(), 1e-6)
    int_df["lj_x_heat"] = int_df["lj_c"] * int_df["heat_flag"]
    int_df["lj_x_turf"] = int_df["lj_c"] * int_df["turf_z"]
    int_df["lj_x_macro"] = int_df["lj_c"] * int_df["macro_z"]
    int_df["lj_x_cots"] = int_df["lj_c"] * int_df["cots_inc"]
    int_df["lj_x_miss"] = int_df["lj_c"] * int_df["cots_miss"]

    covs_i = ["hc0", "lj_c", "heat_flag", "turf_z", "macro_z", "cots_inc", "cots_miss", "cyc_exp", "dt_yr", "lj_x_heat", "lj_x_turf", "lj_x_macro", "lj_x_cots", "lj_x_miss"]
    focus_i = ["lj_c", "lj_x_heat", "lj_x_turf", "lj_x_macro", "lj_x_cots"]
    _, _, r_int = fit_twfe(int_df, "rate", covs_i, focus_i, "Juvenile Conversion Moderation (TWFE)", year_col="yr0")
    iq = bh_fdr([r["p"] for r in r_int[1:]])
    for idx, r in enumerate(r_int):
        r["section"] = "Juvenile Conversion Interaction"
        r["q_bh"] = float(iq[idx - 1]) if idx > 0 else np.nan
        rows.append(r)

    df_s6 = pd.DataFrame(rows)
    save(df_s6, TABLES / "table_S7.csv")
    return df_s6


def _classify_three_axis(
    hc_now: float,
    pre16: float,
    early_ref: float,
    bc_val: float,
    acr_sh: float,
    sev_recent: int,
    use_structure: bool,
    acr_cap: float,
    bg_q75: float,
) -> tuple[str, int, int, int]:
    """统一执行三轴审计分类，绝不允许结构指标缺失者通过结构完整性轴。"""
    pass_ax1 = int(hc_now >= 0.90 * pre16)
    cover_ax2 = hc_now >= 0.90 * early_ref
    pass_ax3 = int(sev_recent == 0)

    if not use_structure:
        pass_ax2 = int(cover_ax2)
        if not pass_ax1:
            cat = "Persistent Degradation"
        elif pass_ax2 and pass_ax3:
            cat = "True Recovery"
        elif pass_ax2 and not pass_ax3:
            cat = "Exposure-Threatened Intact"
        else:
            cat = "Apparent Resilience Trap"
        return cat, pass_ax1, pass_ax2, pass_ax3

    # 完整三轴口径：已知 Acropora > 50% 即必不满足轴 2（先于 BC 缺失判别）；其余缺 BC/类群者单列为结构资料不足
    if not pass_ax1:
        return "Persistent Degradation", pass_ax1, 0, pass_ax3
    if not cover_ax2:
        return "Apparent Resilience Trap", pass_ax1, 0, pass_ax3
    if pd.notna(acr_sh) and (acr_sh > acr_cap):
        return "Apparent Resilience Trap", pass_ax1, 0, pass_ax3
    if pd.isna(bc_val) or pd.isna(acr_sh):
        return "Insufficient Structural Data", pass_ax1, 0, pass_ax3
    struct_ok = (bc_val <= bg_q75) and (acr_sh <= acr_cap)
    pass_ax2 = int(struct_ok)
    if struct_ok and pass_ax3:
        cat = "True Recovery"
    elif struct_ok and not pass_ax3:
        cat = "Exposure-Threatened Intact"
    else:
        cat = "Apparent Resilience Trap"
    return cat, pass_ax1, pass_ax2, pass_ax3


def build_table_s7(
    photo: pd.DataFrame,
    photo_iv: pd.DataFrame,
    manta: pd.DataFrame,
    manta_iv: pd.DataFrame,
    comp: pd.DataFrame,
    bg: pd.DataFrame,
    dhw_by_reef: dict,
    storms_by_reef: dict,
    cots_by_reef: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """递进三轴韧性审计（2016-2025 完整生态年，严格截断至末次调查日消除未来泄漏，严控 2016 年前基线，缺失结构单列）。"""
    bg_q75 = float(bg["bc_background"].quantile(0.75)) if len(bg) else 0.15
    cats_order = ["True Recovery", "Exposure-Threatened Intact", "Apparent Resilience Trap", "Insufficient Structural Data", "Persistent Degradation"]

    def _exact_5yr_severe_count(rk: str, last_dt: pd.Timestamp) -> int:
        win_start = last_dt - pd.Timedelta(days=int(round(5 * 365.25)))
        rd = dhw_by_reef.get(rk)
        n_heat = 0
        if rd is not None:
            mh = (rd["date"] > win_start) & (rd["date"] <= last_dt) & (rd["DHW"] >= 8.0)
            if mh.any():
                ays = rd.loc[mh, "date"].dt.year + (rd.loc[mh, "date"].dt.month >= 7).astype(int)
                n_heat = int(ays.nunique())
        rs = storms_by_reef.get(rk)
        n_cyc = 0
        if rs is not None:
            ms = (rs["peak_date"] > win_start) & (rs["peak_date"] <= last_dt) & rs["wind_status"].eq("known") & rs["wind_ms"].ge(33.0)
            if ms.any():
                n_cyc = int(rs.loc[ms, "track_id"].nunique())
        rc = cots_by_reef.get(rk)
        n_cots = 0
        if rc is not None:
            mc = (rc["survey_dt"] > win_start) & (rc["survey_dt"] <= last_dt) & rc["cotsptow"].ge(1.0)
            if mc.any():
                ays_c = rc.loc[mc, "survey_dt"].dt.year + (rc.loc[mc, "survey_dt"].dt.month >= 7).astype(int)
                n_cots = int(ays_c.nunique())
        return n_heat + n_cyc + n_cots

    n_manta_pre = manta[manta["aims_year"] <= 2015]["reef_key"].nunique()
    n_photo_pre = photo[photo["aims_year"] <= 2015]["reef_key"].nunique()
    manta_pre_set = set(manta[manta["aims_year"] <= 2015]["reef_key"].unique())
    manta_post_set = set(manta[manta["aims_year"].between(2016, 2025)]["reef_key"].unique())
    n_manta_both = len(manta_pre_set & manta_post_set)
    photo_pre_set = set(photo[photo["aims_year"] <= 2015]["reef_key"].unique())
    photo_post_set = set(photo[photo["aims_year"].between(2016, 2025)]["reef_key"].unique())
    n_photo_both = len(photo_pre_set & photo_post_set)

    # 前置计算早期 Acropora 基线与经过调查间隔时长校正后的背景 Bray–Curtis 阈值 q75(Δt)
    early_photo_pre = photo.sort_values("survey_dt").groupby("reef_key").head(3).copy()
    early_acr_sh_map = early_photo_pre.assign(sh=lambda x: x["Acropora"] / x["hc"].replace(0, np.nan)).groupby("reef_key")["sh"].mean().to_dict()
    early_end_dt_map = early_photo_pre.groupby("reef_key")["survey_dt"].max().to_dict()
    bc_drift_rate = 0.004810
    med_bg_dt = float(bg["dt_yr"].median()) if ("dt_yr" in bg.columns and len(bg)) else 1.84

    audit_specs = [
        (f"Manta Cover-Only ({n_manta_both} pre-2016 reefs)", manta, manta_iv, False, True, "Ax1>=90% pre-2016; Ax2>=90% early_ref; Ax3=0 sev dist in exact 5yr <= last survey (pre-2016 reefs only)"),
        (f"Photo Cover-Only ({n_photo_both} pre-2016 reefs)", photo, photo_iv, False, True, "Cover-only + exact <=last_dt 5yr severe-exposure rule on reefs with pre-2016 baseline"),
        (f"Photo Full 3-Axis ({n_photo_both} pre-2016 reefs)", photo, photo_iv, True, True, "Unadjusted fixed bg_q75 3-axis audit on reefs with pre-2016 baseline; exact <=last_dt 5yr exposure; missing structure isolated"),
        ("Photo Full 3-Axis (All 92 reefs, fallback)", photo, photo_iv, True, False, "Sensitivity including 9 post-2016 entry reefs using early_ref as pre-2016 fallback; exact <=last_dt 5yr exposure"),
    ]

    primary_full_lbl = f"Photo Full 3-Axis ({n_photo_both} pre-2016 reefs)"
    primary_cov_lbl = f"Photo Cover-Only ({n_photo_both} pre-2016 reefs)"

    audit_reefs = []
    summary_rows = []
    for plat_lbl, surv, iv, use_structure, require_pre16, note_str in audit_specs:
        pre = surv[surv["aims_year"] <= 2015].groupby("reef_key")["hc"].mean().to_dict()
        post_iv_exact = (
            iv[iv["yr1"].between(2016, 2025)]
            .drop_duplicates(["reef_key", "dt1"], keep="last")
            .set_index(["reef_key", "dt1"])["bc_early"]
            if "bc_early" in iv.columns
            else None
        )

        counts = {c: 0 for c in cats_order}
        for rk, g in surv[surv["aims_year"].between(2016, 2025)].sort_values("survey_dt").groupby("reef_key"):
            if require_pre16 and rk not in pre:
                continue
            last = g.iloc[-1]
            last_dt = pd.Timestamp(last["survey_dt"])
            hc_now = float(last["hc"])
            early_ref = float(last["early_ref_hc"])
            pre16 = pre.get(rk, early_ref)
            bc_val = (
                float(post_iv_exact.loc[(rk, last_dt)])
                if (post_iv_exact is not None and (rk, last_dt) in post_iv_exact.index)
                else np.nan
            )
            acr_sh = float(last["Acropora"] / hc_now) if ("Acropora" in last and pd.notna(last.get("Acropora")) and hc_now > 0) else np.nan
            obs_yr = int(last["aims_year"])
            sev_recent = _exact_5yr_severe_count(rk, last_dt)
            cat, pass_ax1, pass_ax2, pass_ax3 = _classify_three_axis(
                hc_now, pre16, early_ref, bc_val, acr_sh, sev_recent, use_structure, 0.50, bg_q75
            )
            counts[cat] += 1
            audit_reefs.append(
                dict(
                    audit_tier=plat_lbl,
                    reef_key=rk,
                    has_pre2016=int(rk in pre),
                    last_survey_dt=last_dt.strftime("%Y-%m-%d"),
                    last_aims_yr=obs_yr,
                    hc_now=hc_now,
                    pre2016_hc=pre16,
                    early_ref_hc=early_ref,
                    bc_early=bc_val,
                    acr_share=acr_sh,
                    sev_dist_5yr=sev_recent,
                    pass_ax1=pass_ax1,
                    pass_ax2=pass_ax2,
                    pass_ax3=pass_ax3,
                    archetype=cat,
                )
            )
        tot = sum(counts.values())
        for k in cats_order:
            v = counts[k]
            summary_rows.append(
                dict(
                    section="Three-Axis Resilience Audit (2016-2025)",
                    platform=plat_lbl,
                    category=k,
                    n_reefs=v,
                    total_reefs=tot,
                    pct=100.0 * v / tot if tot else np.nan,
                    low_baseline_missed_n=np.nan,
                    low_baseline_total_n=np.nan,
                    low_baseline_missed_pct=np.nan,
                    notes=note_str,
                )
            )

    # 分队列与时滞校正阈值：独立拆分 2025 共同时相队列 (n=55) 与 2024 前停测队列 (n=28)，并核算 q75(Δt) 与相对基线变化 ΔAcropora <= +15 pp
    df_reefs_tmp = pd.DataFrame(audit_reefs)
    n_2025_pre = int(((df_reefs_tmp["audit_tier"] == primary_full_lbl) & (df_reefs_tmp["last_aims_yr"] == 2025)).sum())
    n_pre25_pre = int(((df_reefs_tmp["audit_tier"] == primary_full_lbl) & (df_reefs_tmp["last_aims_yr"] < 2025)).sum())
    for sens_lbl, filt_df in [
        (f"Photo 3-Axis (Common 2025 Yr, {n_2025_pre} reefs)", df_reefs_tmp[(df_reefs_tmp["audit_tier"] == primary_full_lbl) & (df_reefs_tmp["last_aims_yr"] == 2025)]),
        (f"Photo Cover-Only (Common 2025 Yr, {n_2025_pre} reefs)", df_reefs_tmp[(df_reefs_tmp["audit_tier"] == primary_cov_lbl) & (df_reefs_tmp["last_aims_yr"] == 2025)]),
        (f"Photo 3-Axis (Pre-2025 Cohort, {n_pre25_pre} reefs)", df_reefs_tmp[(df_reefs_tmp["audit_tier"] == primary_full_lbl) & (df_reefs_tmp["last_aims_yr"] < 2025)]),
        (f"Photo Cover-Only (Pre-2025 Cohort, {n_pre25_pre} reefs)", df_reefs_tmp[(df_reefs_tmp["audit_tier"] == primary_cov_lbl) & (df_reefs_tmp["last_aims_yr"] < 2025)]),
    ]:
        tot_f = len(filt_df)
        for k in cats_order:
            v = int((filt_df["archetype"] == k).sum())
            summary_rows.append(
                dict(
                    section="Three-Axis Audit Common-Year 2025 Sensitivity",
                    platform=sens_lbl,
                    category=k,
                    n_reefs=v,
                    total_reefs=tot_f,
                    pct=100.0 * v / tot_f if tot_f else np.nan,
                    low_baseline_missed_n=np.nan,
                    low_baseline_total_n=np.nan,
                    low_baseline_missed_pct=np.nan,
                    notes="Exact-cohort audit (unadjusted bg_q75): 2025 post-bleaching cohort (n=55) vs pre-2025 last-survey cohort (n=28)",
                )
            )

    pf_full_base = df_reefs_tmp[df_reefs_tmp["audit_tier"] == primary_full_lbl].copy()
    pf_full_base["early_acr_sh"] = pf_full_base["reef_key"].map(early_acr_sh_map)
    pf_full_base["d_acr_sh"] = pf_full_base["acr_share"] - pf_full_base["early_acr_sh"]
    pf_full_base["dt_elapsed"] = (pd.to_datetime(pf_full_base["last_survey_dt"]) - pd.to_datetime(pf_full_base["reef_key"].map(early_end_dt_map))).dt.days / 365.25
    pf_full_base["adj_bc_thr"] = bg_q75 + bc_drift_rate * np.maximum(0.0, pf_full_base["dt_elapsed"] - med_bg_dt)

    def _classify_adj_row(row, use_rel_acr: bool = False) -> str:
        if row["pass_ax1"] == 0:
            return "Persistent Degradation"
        if row["hc_now"] < 0.90 * row["early_ref_hc"]:
            return "Apparent Resilience Trap"
        if use_rel_acr:
            if pd.notna(row["d_acr_sh"]) and row["d_acr_sh"] > 0.15:
                return "Apparent Resilience Trap"
            if pd.isna(row["bc_early"]) or pd.isna(row["d_acr_sh"]):
                return "Insufficient Structural Data"
            sh_ok = row["d_acr_sh"] <= 0.15
        else:
            if pd.notna(row["acr_share"]) and row["acr_share"] > 0.50:
                return "Apparent Resilience Trap"
            if pd.isna(row["bc_early"]) or pd.isna(row["acr_share"]):
                return "Insufficient Structural Data"
            sh_ok = row["acr_share"] <= 0.50
        ok = (row["bc_early"] <= row["adj_bc_thr"]) and sh_ok
        if ok and row["pass_ax3"] == 1:
            return "True Recovery"
        if ok and row["pass_ax3"] == 0:
            return "Exposure-Threatened Intact"
        return "Apparent Resilience Trap"

    pf_full_base["arch_q75dt_acr50"] = pf_full_base.apply(lambda r: _classify_adj_row(r, False), axis=1)
    pf_full_base["arch_q75dt_dacr15"] = pf_full_base.apply(lambda r: _classify_adj_row(r, True), axis=1)
    for col_arch, specs_adj in [
        ("arch_q75dt_acr50", [
            (f"Photo Full 3-Axis Time-Adj q75(dt) ({n_photo_both} pre-2016 reefs)", pf_full_base, f"Primary time-adjusted bg_q75(dt) = {bg_q75:.4f} + 0.00481*(dt-{med_bg_dt:.2f}yr) & Acropora<=50%"),
            (f"Photo 3-Axis Time-Adj q75(dt) (Common 2025 Yr, {n_2025_pre} reefs)", pf_full_base[pf_full_base["last_aims_yr"] == 2025], "Common 2025 post-bleaching cohort under time-adjusted q75(dt) & Acropora<=50%"),
            (f"Photo 3-Axis Time-Adj q75(dt) (Pre-2025 Cohort, {n_pre25_pre} reefs)", pf_full_base[pf_full_base["last_aims_yr"] < 2025], "Pre-2025 stopped cohort (n=28) isolated from 2025 cohort under time-adjusted q75(dt)"),
        ]),
        ("arch_q75dt_dacr15", [
            (f"Photo 3-Axis Time-Adj q75(dt) + dAcropora<=+15pp ({n_photo_both} reefs)", pf_full_base, "Baseline-relative composition shift: BC<=q75(dt) & (Acropora - early_ref)<=+15 pp"),
            (f"Photo 3-Axis Time-Adj q75(dt) + dAcropora<=+15pp (2025, {n_2025_pre} reefs)", pf_full_base[pf_full_base["last_aims_yr"] == 2025], "Common 2025 cohort under baseline-relative shift <=+15 pp & q75(dt)"),
        ]),
    ]:
        for pl_lbl, sub_df_a, nt_a in specs_adj:
            tot_a = len(sub_df_a)
            for k in cats_order:
                v_a = int((sub_df_a[col_arch] == k).sum())
                summary_rows.append(
                    dict(
                        section="Three-Axis Time-Adjusted Primary Audit (q75(dt))",
                        platform=pl_lbl,
                        category=k,
                        n_reefs=v_a,
                        total_reefs=tot_a,
                        pct=100.0 * v_a / tot_a if tot_a else np.nan,
                        low_baseline_missed_n=np.nan,
                        low_baseline_total_n=np.nan,
                        low_baseline_missed_pct=np.nan,
                        notes=nt_a,
                    )
                )

    pf_full = df_reefs_tmp[df_reefs_tmp["audit_tier"] == primary_full_lbl]
    cov_pass_mask = (pf_full["pass_ax1"] == 1) & (pf_full["hc_now"] >= 0.90 * pf_full["early_ref_hc"])
    pf_cov_pass = pf_full[cov_pass_mask]
    tot_cp = len(pf_cov_pass)
    for k in ["True Recovery", "Exposure-Threatened Intact", "Apparent Resilience Trap", "Insufficient Structural Data"]:
        v = int((pf_cov_pass["archetype"] == k).sum())
        summary_rows.append(
            dict(
                section="Three-Axis Cover-Passing Reclassification",
                platform="Reefs passing both cover thresholds (Photo pre-2016)",
                category=k,
                n_reefs=v,
                total_reefs=tot_cp,
                pct=100.0 * v / tot_cp if tot_cp else np.nan,
                low_baseline_missed_n=np.nan,
                low_baseline_total_n=np.nan,
                low_baseline_missed_pct=np.nan,
                notes="Strict within-reef fate of pre-2016 baseline reefs passing Ax1 & cover Ax2 once structure is audited",
            )
        )

    # 三轴审计 Acropora 占比阈值敏感性（40% / 50% / 60%，主 83 pre-2016 队列）
    post_iv_exact_s = (
        photo_iv[photo_iv["yr1"].between(2016, 2025)]
        .drop_duplicates(["reef_key", "dt1"], keep="last")
        .set_index(["reef_key", "dt1"])["bc_early"]
        if "bc_early" in photo_iv.columns
        else None
    )
    pre_s = photo[photo["aims_year"] <= 2015].groupby("reef_key")["hc"].mean().to_dict()
    for acr_cap, cap_lbl in [(0.40, "Acropora<=40%"), (0.50, "Acropora<=50% (primary)"), (0.60, "Acropora<=60%")]:
        c_sens = {c: 0 for c in cats_order}
        for rk, g in photo[photo["aims_year"].between(2016, 2025)].sort_values("survey_dt").groupby("reef_key"):
            if rk not in pre_s:
                continue
            last = g.iloc[-1]
            last_dt = pd.Timestamp(last["survey_dt"])
            hc_now = float(last["hc"])
            early_ref = float(last["early_ref_hc"])
            pre16 = pre_s[rk]
            bc_val = float(post_iv_exact_s.loc[(rk, last_dt)]) if (post_iv_exact_s is not None and (rk, last_dt) in post_iv_exact_s.index) else np.nan
            acr_sh = float(last["Acropora"] / hc_now) if pd.notna(last.get("Acropora")) and hc_now > 0 else np.nan
            sev_recent = _exact_5yr_severe_count(rk, last_dt)
            cat, _, _, _ = _classify_three_axis(
                hc_now, pre16, early_ref, bc_val, acr_sh, sev_recent, True, acr_cap, bg_q75
            )
            c_sens[cat] += 1
        tot_s = sum(c_sens.values())
        for k in cats_order:
            v = c_sens[k]
            summary_rows.append(
                dict(
                    section=f"Three-Axis Audit Threshold Sensitivity ({n_photo_both} reefs)",
                    platform=f"Photo 3-Axis ({cap_lbl})",
                    category=k,
                    n_reefs=v,
                    total_reefs=tot_s,
                    pct=100.0 * v / tot_s if tot_s else np.nan,
                    low_baseline_missed_n=np.nan,
                    low_baseline_total_n=np.nan,
                    low_baseline_missed_pct=np.nan,
                    notes=f"Observed BC<=Q75 & {cap_lbl} (pre-2016 reefs, missing structure isolated)",
                )
            )

    # 补充：表观韧性陷阱的 2016 年前 Acropora>50% 先导占比及“结构资料不足”礁区缺失成因拆解
    trapped_rks = pf_full.loc[pf_full["archetype"] == "Apparent Resilience Trap", "reef_key"].tolist()
    ps_pre = photo[photo["aims_year"] < 2016].copy()
    ps_pre["acr_sh"] = ps_pre["Acropora"] / ps_pre["hc"].replace(0, np.nan)
    pre16_sh = ps_pre.groupby("reef_key")["acr_sh"].mean()
    trap_with_pre = [rk for rk in trapped_rks if rk in pre16_sh.index and pd.notna(pre16_sh.loc[rk])]
    trap_gt50 = sum(1 for rk in trap_with_pre if float(pre16_sh.loc[rk]) > 0.50)
    insuff_rks = pf_full.loc[pf_full["archetype"] == "Insufficient Structural Data", "reef_key"].tolist()
    min_yrs = photo.groupby("reef_key")["aims_year"].min()
    n_late_entry = sum(1 for rk in insuff_rks if int(min_yrs.get(rk, 9999)) >= 2019)
    summary_rows.append(
        dict(
            section="Three-Axis Structural Audit Sensitivity",
            platform=primary_full_lbl,
            category="Early Acropora>50% Prevalence in Trapped Reefs",
            n_reefs=int(trap_gt50),
            total_reefs=int(len(trap_with_pre)),
            pct=100.0 * trap_gt50 / max(1, len(trap_with_pre)),
            low_baseline_missed_n=int(n_late_entry),
            low_baseline_total_n=int(len(insuff_rks)),
            low_baseline_missed_pct=100.0 * n_late_entry / max(1, len(insuff_rks)),
            notes=f"Pre-2016 baseline shift check: only {trap_gt50}/{len(trap_with_pre)} trapped reefs >50% pre-2016; Insufficient n={len(insuff_rks)} (9 post-2016 entry reefs isolated from primary tier)",
        )
    )

    reclassified_keys = pf_cov_pass.loc[
        pf_cov_pass["archetype"] == "Apparent Resilience Trap", "reef_key"
    ]
    early = photo[photo["reef_key"].isin(reclassified_keys)].sort_values("survey_dt").groupby("reef_key").head(3).copy()
    early["acr_share"] = early["Acropora"] / early["hc"].replace(0, np.nan)
    early_share = early.groupby("reef_key")["acr_share"].mean().dropna()
    early_cover = early.dropna(subset=["Acropora", "hc"]).groupby("reef_key")[["Acropora", "hc"]].mean()
    early_reference_share = (early_cover["Acropora"] / early_cover["hc"].replace(0, np.nan)).dropna()
    for label, shares, definition in (
        ("Acropora>50% in first three surveys of reclassified reefs", early_share, "Mean of survey-level shares"),
        ("Acropora>50% in mean early cover of reclassified reefs", early_reference_share, "Ratio of mean covers"),
    ):
        summary_rows.append(dict(
            section="Three-Axis Structural Audit Sensitivity",
            platform=primary_full_lbl,
            category=label,
            n_reefs=int(shares.gt(0.50).sum()),
            total_reefs=len(shares),
            pct=100.0 * shares.gt(0.50).mean(),
            notes=f"{definition} in the first three surveys, among cover-passing reefs reclassified by structure.",
        ))

    # 新增 1: 25 个双覆盖达标新增陷阱礁的方向拆解（Acropora>50% vs 仅BC向Acropora偏转 vs 仅BC向耐热类群偏转）
    early_all = photo[photo["reef_key"].isin(pf_cov_pass["reef_key"])].sort_values("survey_dt").groupby("reef_key")
    early_sh_map = early_all.head(3).assign(sh=lambda x: x["Acropora"] / x["hc"].replace(0, np.nan)).groupby("reef_key")["sh"].mean().to_dict()
    early_end_map = early_all.head(3).groupby("reef_key")["survey_dt"].max().to_dict()
    lat_map = photo.drop_duplicates("reef_key").set_index("reef_key")["latitude"].to_dict()
    recl_cp = pf_cov_pass[pf_cov_pass["archetype"] == "Apparent Resilience Trap"].copy()
    recl_cp["early_acr_sh"] = recl_cp["reef_key"].map(early_sh_map)
    recl_cp["d_acr_sh"] = recl_cp["acr_share"] - recl_cp["early_acr_sh"]
    n_acr50 = int((recl_cp["acr_share"] > 0.50).sum())
    n_both = int(((recl_cp["acr_share"] > 0.50) & (recl_cp["bc_early"] > bg_q75)).sum())
    n_acr_only = int(((recl_cp["acr_share"] > 0.50) & (~(recl_cp["bc_early"] > bg_q75))).sum())
    n_bc_only = int(((recl_cp["acr_share"] <= 0.50) & (recl_cp["bc_early"] > bg_q75)).sum())
    n_bc_to_acr = int(((recl_cp["acr_share"] <= 0.50) & (recl_cp["d_acr_sh"] > 0)).sum())
    n_bc_away_acr = int(((recl_cp["acr_share"] <= 0.50) & (recl_cp["d_acr_sh"] <= 0)).sum())
    n_tot_to_acr = int((recl_cp["d_acr_sh"] > 0).sum())
    n_early_gt50_acr_only_sh = int(((recl_cp["acr_share"] > 0.50) & (~(recl_cp["bc_early"] > bg_q75)) & (recl_cp["early_acr_sh"] > 0.50)).sum())
    early_cov_ratio_map = (
        early_all.head(3)
        .dropna(subset=["Acropora", "hc"])
        .groupby("reef_key")[["Acropora", "hc"]]
        .mean()
        .pipe(lambda d: d["Acropora"] / d["hc"].replace(0, np.nan))
        .to_dict()
    )
    recl_cp["early_acr_ratio"] = recl_cp["reef_key"].map(early_cov_ratio_map)
    n_early_gt50_acr_only_rat = int(((recl_cp["acr_share"] > 0.50) & (~(recl_cp["bc_early"] > bg_q75)) & (recl_cp["early_acr_ratio"] > 0.50)).sum())
    for cat_b, n_b, denom_b, nt_b in [
        ("Acropora > 50% Triggered", n_acr50, len(recl_cp), "Directional shift relative to first-three-survey mean Acropora share"),
        ("Both Acropora > 50% and BC > Q75", n_both, len(recl_cp), "Both last-survey Acropora > 50% and observed BC > background Q75"),
        ("Acropora > 50% Only (BC <= Q75 or missing)", n_acr_only, len(recl_cp), "6 reefs missing 6-taxon early BC + 1 reef with BC <= Q75 (0.0351)"),
        ("BC > Q75 Only (Acropora <= 50%)", n_bc_only, len(recl_cp), "Triggered solely by Bray-Curtis > background Q75"),
        ("Early Ref Acropora > 50% Among Acropora-Only (mean share)", n_early_gt50_acr_only_sh, max(1, n_acr_only), "First-three-survey mean Acropora share > 50% among 7 Acropora-only traps"),
        ("Early Ref Acropora > 50% Among Acropora-Only (cover ratio)", n_early_gt50_acr_only_rat, max(1, n_acr_only), "Ratio of mean early Acropora to HC cover > 50% among 7 Acropora-only traps"),
        ("BC-Only Shift Toward Higher Acropora", n_bc_to_acr, len(recl_cp), "Directional shift relative to first-three-survey mean Acropora share"),
        ("BC-Only Shift Away From Acropora", n_bc_away_acr, len(recl_cp), "Directional shift relative to first-three-survey mean Acropora share"),
        ("Total Directional Shift Toward Acropora", n_tot_to_acr, len(recl_cp), "Directional shift relative to first-three-survey mean Acropora share"),
    ]:
        summary_rows.append(dict(
            section="Three-Axis Directional Breakdown (25 reclassified reefs)",
            platform="Reclassified cover-passing traps (n=25)",
            category=cat_b,
            n_reefs=n_b,
            total_reefs=denom_b,
            pct=100.0 * n_b / max(1, denom_b),
            notes=nt_b,
        ))

    # 新增 2: 时间跨度校正后 Bray-Curtis 阈值（控制 table_S6 自然漂移率 +0.00481/yr）
    pf_adj = pf_full.copy()
    pf_adj["dt_elapsed"] = (pd.to_datetime(pf_adj["last_survey_dt"]) - pd.to_datetime(pf_adj["reef_key"].map(early_end_map))).dt.days / 365.25
    bc_drift_rate = 0.004810
    med_bg_dt = float(bg["dt_yr"].median()) if ("dt_yr" in bg.columns and len(bg)) else 1.84
    pf_adj["adj_bc_thr"] = bg_q75 + bc_drift_rate * np.maximum(0.0, pf_adj["dt_elapsed"] - med_bg_dt)
    cp_adj = pf_adj[(pf_adj["pass_ax1"] == 1) & (pf_adj["hc_now"] >= 0.90 * pf_adj["early_ref_hc"])]
    n_adj_cp_trap = int(((cp_adj["acr_share"] > 0.50) | (cp_adj["bc_early"] > cp_adj["adj_bc_thr"])).sum())
    n_adj_full_trap = int(((pf_adj["pass_ax1"] == 1) & (pf_adj["hc_now"] < 0.90 * pf_adj["early_ref_hc"])).sum() + n_adj_cp_trap)
    for sec_lb, n_v, tot_v, nt in [
        ("Cover-Passing Traps (Time-Adjusted BC)", n_adj_cp_trap, len(cp_adj), f"bg_q75={bg_q75:.4f} + 0.00481*(dt-{med_bg_dt:.2f}yr)"),
        ("Full-Cohort Traps (Time-Adjusted BC)", n_adj_full_trap, len(pf_adj), "Includes 6 recent-only cover-passing + excess-drift/Acropora traps (excl. missing)"),
    ]:
        summary_rows.append(dict(
            section="Three-Axis Time-Lag Adjusted BC Sensitivity (83 pre-2016 reefs)",
            platform=primary_full_lbl,
            category=sec_lb,
            n_reefs=n_v,
            total_reefs=tot_v,
            pct=100.0 * n_v / max(1, tot_v),
            notes=nt,
        ))

    # 新增 3: 纬度分区敏感性（移除循环论证的无历史基线 >40% Acropora 筛查检验）
    pf_lat = pf_full.copy()
    pf_lat["lat_zone"] = pd.cut(pf_lat["reef_key"].map(lat_map), bins=[-26, -20, -16, -9], labels=["Southern (<-20S)", "Central (-20 to -16S)", "Northern (>-16S)"])
    for zl, zg in pf_lat.groupby("lat_zone", observed=False):
        n_tr = int((zg["archetype"] == "Apparent Resilience Trap").sum())
        summary_rows.append(
            dict(
                section="Three-Axis Latitude-Zone Stratification (83 pre-2016 reefs)",
                platform=str(zl),
                category="Apparent Resilience Trap",
                n_reefs=n_tr,
                total_reefs=len(zg),
                pct=100.0 * n_tr / max(1, len(zg)),
                notes="Regional stratification across Great Barrier Reef latitudes",
            )
        )

    df_s7 = pd.DataFrame(summary_rows)
    df_reefs = pd.DataFrame(audit_reefs)
    save(df_s7, TABLES / "table_S9.csv")
    save(df_reefs, AUDIT / "three_axis_reef_audit.csv")
    return df_s7, df_reefs


def build_table_s8(photo_iv: pd.DataFrame, manta_iv: pd.DataFrame, rec_photo: pd.DataFrame, rec_manta: pd.DataFrame, storms: pd.DataFrame, dhw_by_reef) -> pd.DataFrame:
    """全面敏感性与审稿防线稳健性审计：非重叠、仅COTS实测、滞后基线抗RTM、竞争风险多阈值、近岸MMP及逐礁剔除。"""
    rows = []

    # 1. 非重叠间隔子集验证 TWFE 基线受限与热历史系数
    covs = ["hc0", "max_dhw", "prior_5yr_heat4", "cyclone_wind", "cots_out", "cots_miss", "dt_yr"]
    for plat, iv in [("Photo", photo_iv), ("Manta", manta_iv)]:
        d = iv[iv["non_overlap_pair"] == 1].copy()
        d["cots_out"] = d["cots_outbreak"].fillna(0.0)
        d["cots_miss"] = 1.0 - d["cots_observed"].astype(float)
        d["cyclone_wind"] = d["cyclone_wind_max"].fillna(0.0)
        _, _, res = fit_twfe(d, "abs_loss", covs, ["hc0", "max_dhw", "prior_5yr_heat4"], f"{plat} Non-Overlapping Intervals")
        for r in res:
            r["section"] = "Non-Overlapping Interval Check"
            rows.append(r)

    # 2. 仅限 COTS 实测完整样本（cots_observed == 1）TWFE 检验
    covs_cots = ["hc0", "max_dhw", "prior_5yr_heat4", "cyclone_wind", "cots_out", "dt_yr"]
    for plat, iv in [("Photo", photo_iv), ("Manta", manta_iv)]:
        dc = iv[(iv["cots_observed"] == 1) & (iv["max_dhw"] >= 4.0)].copy()
        dc["cots_out"] = dc["cots_outbreak"].astype(float)
        dc["cyclone_wind"] = dc["cyclone_wind_max"].fillna(0.0)
        _, _, res_c = fit_twfe(dc, "abs_loss", covs_cots, ["hc0", "max_dhw", "prior_5yr_heat4", "cots_out"], f"{plat} COTS-Observed Heatwave")
        for r in res_c:
            r["section"] = "COTS-Observed Complete-Case Check"
            rows.append(r)

    # 3. 滞后一期基线 prev_hc0 替代 hc0（消除同一调查日测量误差引起的机械 RTM 嫌疑）
    covs_lag = ["prev_hc0", "max_dhw", "prior_5yr_heat4", "cyclone_wind", "cots_out", "cots_miss", "dt_yr"]
    for plat, iv in [("Photo", photo_iv), ("Manta", manta_iv)]:
        dl = iv[iv["max_dhw"] >= 4.0].dropna(subset=["prev_hc0"]).copy()
        dl["cots_out"] = dl["cots_outbreak"].fillna(0.0)
        dl["cots_miss"] = 1.0 - dl["cots_observed"].astype(float)
        dl["cyclone_wind"] = dl["cyclone_wind_max"].fillna(0.0)
        _, _, res_l = fit_twfe(dl, "abs_loss", covs_lag, ["prev_hc0", "max_dhw", "prior_5yr_heat4"], f"{plat} Lagged Baseline prev_hc0")
        for r in res_l:
            r["section"] = "Lagged-Baseline Anti-RTM Check"
            rows.append(r)

    # 4. 竞争风险敏感性。各期可包含同一礁区，合计样本量按 reef_key 去重。
    for plat, rec in [("Photo", rec_photo), ("Manta", rec_manta)]:
        for defn in ["any_decline", "primary", "severe_10pp"]:
            sub = rec[(rec["definition"] == defn) & (rec["era"].isin(["1986-2015", "2016-2025"]))].copy()

            pairs_cr = [
                ("Severe(Cat3+)", "time_base_severe_yr", "status_base_severe"),
                ("AnyAcute", "time_base_any_yr", "status_base_any"),
            ]
            if defn == "primary":
                pairs_cr.extend([
                    ("DeclineMatched", "time_base_bio_yr", "status_base_bio"),
                    ("HeatOnly", "time_base_heat_yr", "status_base_heat"),
                ])

            for rtype, tcol, scol in pairs_cr:
                cmp = compare_aj_periods(sub, tcol, scol, eval_times=(3.0, 5.0))
                n_unique_reefs = sub.dropna(subset=[tcol, scol])["reef_key"].nunique()
                if not cmp.empty:
                    for row in cmp.itertuples():
                        rows.append(
                            dict(
                                section="Competing-Risks Threshold Sensitivity",
                                model=f"{plat} / {defn} / {rtype} / t={row.time_yr}yr",
                                outcome="cif_truncated_diff",
                                term="2016-2025_minus_1986-2015",
                                n_obs=row.n_early + row.n_late,
                                n_reefs=n_unique_reefs,
                                n_reefs_early=row.reefs_early,
                                n_reefs_late=row.reefs_late,
                                bootstrap_reps=row.bootstrap_reps,
                                status="estimated",
                                beta=row.diff_trn,
                                se=np.nan,
                                ci_low=row.diff_trn_low,
                                ci_high=row.diff_trn_high,
                                p=row.p_trn,
                                r2=np.nan,
                                diff_ret=row.diff_ret,
                                p_ret=row.p_ret,
                                ret_early=row.ret_early,
                                ret_late=row.ret_late,
                            )
                        )

    # 4b. 竞争风险随访延拓至末次盖度调查之后暴露的敏感性核查（primary 定义，t=5.0yr）
    for plat, rec in [("Photo", rec_photo), ("Manta", rec_manta)]:
        sub_obs = rec[(rec["definition"] == "primary") & (rec["era"].isin(["1986-2015", "2016-2025"]))]
        for rtype, tcol, scol in [
            ("Severe(Cat3+)_PostObs", "time_base_severe_post_obs_yr", "status_base_severe_post_obs"),
            ("AnyAcute_PostObs", "time_base_any_post_obs_yr", "status_base_any_post_obs"),
            ("AnyAcute_Buf90d", "time_base_any_buf90d_yr", "status_base_any_buf90d"),
        ]:
            if tcol not in sub_obs.columns or scol not in sub_obs.columns:
                continue
            cmp_o = compare_aj_periods(sub_obs, tcol, scol, eval_times=(5.0,))
            n_unique_reefs = sub_obs.dropna(subset=[tcol, scol])["reef_key"].nunique()
            sec_lbl_o = "Competing-Risks Post-Trough Buffer Sensitivity" if "Buf90d" in rtype else "Competing-Risks Follow-Up Censoring Sensitivity"
            if not cmp_o.empty:
                for row in cmp_o.itertuples():
                    rows.append(
                        dict(
                            section=sec_lbl_o,
                            model=f"{plat} / primary / {rtype} / t={row.time_yr}yr",
                            outcome=f"ret_early={row.ret_early:.4f};ret_late={row.ret_late:.4f};trn_late={row.trn_late:.4f}",
                            term="2016-2025_minus_1986-2015",
                            n_obs=row.n_early + row.n_late,
                            n_reefs=n_unique_reefs,
                            n_reefs_early=row.reefs_early,
                            n_reefs_late=row.reefs_late,
                            bootstrap_reps=row.bootstrap_reps,
                            status="estimated",
                            beta=row.diff_trn,
                            se=np.nan,
                            ci_low=row.diff_trn_low,
                            ci_high=row.diff_trn_high,
                            p=row.p_trn,
                            r2=np.nan,
                            diff_ret=row.diff_ret,
                            p_ret=row.p_ret,
                            ret_early=row.ret_early,
                            ret_late=row.ret_late,
                        )
                    )

    # 4b-2. 竞争风险时段边界敏感性：早期随访截断于 2015-06-30 且晚期限定 2016–2020 年起始轨迹（primary 定义，t=5.0yr）
    sub_bnd_early = rec_photo[(rec_photo["definition"] == "primary") & (rec_photo["era"] == "1986-2015")].copy()
    sub_bnd_late = rec_photo[
        (rec_photo["definition"] == "primary") & (rec_photo["era"] == "2016-2025") & (rec_photo["trough_yr"] <= 2020)
    ].copy()
    if not sub_bnd_early.empty and not sub_bnd_late.empty:
        cutoff_2015 = pd.Timestamp("2015-06-30")
        max_yr_2015 = (cutoff_2015 - pd.to_datetime(sub_bnd_early["trough_dt"])).dt.days / 365.25
        sub_bnd_early["t_bound"] = np.minimum(sub_bnd_early["time_base_any_yr"], max_yr_2015)
        sub_bnd_early["s_bound"] = np.where(
            sub_bnd_early["time_base_any_yr"] <= max_yr_2015, sub_bnd_early["status_base_any"], 0
        )
        sub_bnd_late["t_bound"] = sub_bnd_late["time_base_any_yr"]
        sub_bnd_late["s_bound"] = sub_bnd_late["status_base_any"]
        sub_bnd = pd.concat([sub_bnd_early, sub_bnd_late], ignore_index=True)
        cmp_bnd = compare_aj_periods(sub_bnd, "t_bound", "s_bound", eval_times=(5.0,))
        n_unique_bnd = sub_bnd.dropna(subset=["t_bound", "s_bound"])["reef_key"].nunique()
        if not cmp_bnd.empty:
            for row in cmp_bnd.itertuples():
                rows.append(
                    dict(
                        section="Competing-Risks Period-Boundary Sensitivity",
                        model=f"Photo / primary_2015trunc_2016to2020 / AnyAcute / t={row.time_yr}yr",
                        outcome=f"ret_early={row.ret_early:.4f};ret_late={row.ret_late:.4f};trn_late={row.trn_late:.4f}",
                        term="2015-06-30_trunc_and_2016-2020_starts",
                        n_obs=row.n_early + row.n_late,
                        n_reefs=n_unique_bnd,
                        n_reefs_early=row.reefs_early,
                        n_reefs_late=row.reefs_late,
                        bootstrap_reps=row.bootstrap_reps,
                        status="estimated",
                        beta=row.diff_trn,
                        se=np.nan,
                        ci_low=row.diff_trn_low,
                        ci_high=row.diff_trn_high,
                        p=row.p_trn,
                        r2=np.nan,
                        diff_ret=row.diff_ret,
                        p_ret=row.p_ret,
                        ret_early=row.ret_early,
                        ret_late=row.ret_late,
                    )
                )

    # 4c. 补充方法学稳健性：GBR prev_hc0 × max_dhw 交互、控制 Acropora 份额的热史检验、Split-Panel Jackknife 抗 Nickell 校正
    for plat, iv in [("Photo", photo_iv), ("Manta", manta_iv)]:
        d_lag_i = iv.dropna(subset=["abs_loss", "prev_hc0", "max_dhw", "prior_5yr_heat4", "dt_yr", "yr1"]).copy()
        d_lag_i["cots_out"] = d_lag_i["cots_outbreak"].fillna(0.0)
        d_lag_i["cots_miss"] = 1.0 - d_lag_i["cots_observed"].astype(float)
        d_lag_i["cyclone_wind"] = d_lag_i["cyclone_wind_max"].fillna(0.0)
        d_lag_i["prev_hc0_c"] = d_lag_i["prev_hc0"] - d_lag_i["prev_hc0"].mean()
        d_lag_i["dhw_c"] = d_lag_i["max_dhw"] - d_lag_i["max_dhw"].mean()
        d_lag_i["prev_hc0_x_dhw"] = d_lag_i["prev_hc0_c"] * d_lag_i["dhw_c"]
        _, _, res_li = fit_twfe(
            d_lag_i,
            "abs_loss",
            ["prev_hc0_c", "dhw_c", "prev_hc0_x_dhw", "prior_5yr_heat4", "cyclone_wind", "cots_out", "cots_miss", "dt_yr"],
            ["prev_hc0_c", "prev_hc0_x_dhw"],
            f"{plat} Lagged Anti-RTM Interaction",
        )
        for r in res_li:
            r["section"] = "Lagged-Baseline Anti-RTM Interaction (GBR)"
            rows.append(r)

        # Split-Panel Jackknife (Dhaene & Jochmans 2015) 校正短 T 动态面板 Nickell 偏倚
        d_sp = iv.dropna(subset=["abs_loss", "hc0", "max_dhw", "prior_5yr_heat4", "dt_yr", "yr1"]).copy()
        d_sp["cots_out"] = d_sp["cots_outbreak"].fillna(0.0)
        d_sp["cots_miss"] = 1.0 - d_sp["cots_observed"].astype(float)
        d_sp["cyclone_wind"] = d_sp["cyclone_wind_max"].fillna(0.0)
        d_sp["hc0_c"] = d_sp["hc0"] - d_sp["hc0"].mean()
        d_sp["dhw_c"] = d_sp["max_dhw"] - d_sp["max_dhw"].mean()
        d_sp["hc0_x_dhw"] = d_sp["hc0_c"] * d_sp["dhw_c"]
        sp_covs = ["hc0_c", "dhw_c", "hc0_x_dhw", "prior_5yr_heat4", "cyclone_wind", "cots_out", "cots_miss", "dt_yr"]
        med_yr = float(d_sp["yr1"].median())
        _, _, r_full_sp = fit_twfe(d_sp, "abs_loss", sp_covs, ["hc0_c", "hc0_x_dhw"], f"{plat} Full")
        _, _, r_h1_sp = fit_twfe(d_sp[d_sp["yr1"] <= med_yr], "abs_loss", sp_covs, ["hc0_c", "hc0_x_dhw"], f"{plat} H1")
        _, _, r_h2_sp = fit_twfe(d_sp[d_sp["yr1"] > med_yr], "abs_loss", sp_covs, ["hc0_c", "hc0_x_dhw"], f"{plat} H2")
        for r_f, r_1, r_2 in zip(r_full_sp, r_h1_sp, r_h2_sp):
            b_spj = 2.0 * r_f["beta"] - 0.5 * (r_1["beta"] + r_2["beta"])
            rows.append(
                dict(
                    section="Split-Panel Jackknife Anti-Nickell Check",
                    model=f"{plat} Split-Panel Jackknife (2*full - avg_halves)",
                    outcome="abs_loss",
                    term=r_f["term"],
                    n_obs=r_f["n_obs"],
                    n_reefs=r_f["n_reefs"],
                    status="estimated",
                    beta=float(b_spj),
                    se=np.nan,
                    ci_low=np.nan,
                    ci_high=np.nan,
                    p=np.nan,
                    r2=r_f["r2"],
                )
            )

    # Photo Heatwave 额外控制 acropora_share0 检验既往热史
    d_ac = photo_iv[photo_iv["max_dhw"] >= 4.0].dropna(subset=["abs_loss", "hc0", "acropora_share0", "max_dhw", "prior_5yr_heat4", "dt_yr"]).copy()
    d_ac["cots_out"] = d_ac["cots_outbreak"].fillna(0.0)
    d_ac["cots_miss"] = 1.0 - d_ac["cots_observed"].astype(float)
    d_ac["cyclone_wind"] = d_ac["cyclone_wind_max"].fillna(0.0)
    _, _, r_ac = fit_twfe(
        d_ac,
        "abs_loss",
        ["hc0", "acropora_share0", "max_dhw", "prior_5yr_heat4", "cyclone_wind", "cots_out", "cots_miss", "dt_yr"],
        ["hc0", "acropora_share0", "prior_5yr_heat4"],
        "Photo Heatwave + Acropora Share Control",
    )
    for r in r_ac:
        r["section"] = "Taxonomic-Controlled Prior-Heat Check"
        rows.append(r)

    # 5. 13 个近岸 MMP 礁区（2m & 5m 分开）独立验证（严格使用 aims_year）
    mmp_path = PROCESSED / "mmp_photo_surveys.csv"
    if mmp_path.exists():
        mmp = pd.read_csv(mmp_path, parse_dates=["survey_dt"])
        mmp = mmp.sort_values(["reef_key", "depth", "survey_dt"]).reset_index(drop=True)
        mmp_ivs = []
        for (rk, dp), g in mmp.groupby(["reef_key", "depth"]):
            g = g.reset_index(drop=True)
            rdhw = dhw_by_reef.get(rk)
            early_ref = float(g.head(3)["hc"].mean())
            early_end = pd.Timestamp(g.head(3)["survey_dt"].max())
            for i in range(len(g) - 1):
                r0, r1 = g.iloc[i], g.iloc[i + 1]
                dt0, dt1 = pd.Timestamp(r0["survey_dt"]), pd.Timestamp(r1["survey_dt"])
                dt_yr = (dt1 - dt0).days / 365.25
                if dt_yr <= 0 or dt_yr > 4.0:
                    continue
                max_d = np.nan
                if rdhw is not None:
                    m = (rdhw["date"] >= dt0) & (rdhw["date"] <= dt1)
                    if m.any():
                        max_d = float(rdhw.loc[m, "DHW"].max())
                hc0, hc1 = float(r0["hc"]), float(r1["hc"])
                mmp_ivs.append(
                    dict(
                        reef_key=f"{rk}_{int(dp)}m",
                        yr1=int(aims_year(dt1)),
                        dt_yr=dt_yr,
                        hc0=hc0,
                        hc1=hc1,
                        abs_loss=hc0 - hc1,
                        prop_loss=(hc0 - hc1) / hc0 if hc0 > 0 else np.nan,
                        max_dhw=max_d,
                        below_early=int(hc1 < early_ref) if dt1 > early_end else np.nan,
                    )
                )
        mmp_df = pd.DataFrame(mmp_ivs)
        _, _, r_mmp = fit_twfe(mmp_df, "abs_loss", ["hc0", "max_dhw", "dt_yr"], ["hc0", "max_dhw"], "Inshore MMP Sensitivity (2m/5m)")
        for r in r_mmp:
            r["section"] = "Inshore MMP External Replication"
            rows.append(r)

    # 6. 逐礁剔除（Leave-one-reef-out）检验核心 hc0 与既往热史稳定性
    for plat, iv in [("Photo", photo_iv), ("Manta", manta_iv)]:
        d = iv[iv["max_dhw"] >= 4.0].copy()
        d["cots_out"] = d["cots_outbreak"].fillna(0.0)
        d["cots_miss"] = 1.0 - d["cots_observed"].astype(float)
        d["cyclone_wind"] = d["cyclone_wind_max"].fillna(0.0)
        reefs = sorted(d["reef_key"].unique())
        betas_hc0, betas_hist = [], []
        for rk in reefs:
            _, _, res = fit_twfe(d[d["reef_key"] != rk], "abs_loss", covs, ["hc0", "prior_5yr_heat4"], f"{plat} LOO")
            for r in res:
                if r["term"] == "hc0" and pd.notna(r["beta"]):
                    betas_hc0.append(r["beta"])
                if r["term"] == "prior_5yr_heat4" and pd.notna(r["beta"]):
                    betas_hist.append(r["beta"])
        if betas_hc0:
            rows.append(dict(section="Leave-One-Reef-Out Range", model=f"{plat} Heatwave (DHW>=4)", outcome="abs_loss", term="hc0", n_obs=len(d), n_reefs=len(reefs), status="estimated", beta=float(np.median(betas_hc0)), se=np.nan, ci_low=float(np.min(betas_hc0)), ci_high=float(np.max(betas_hc0)), p=np.nan, r2=np.nan))
        if betas_hist:
            rows.append(dict(section="Leave-One-Reef-Out Range", model=f"{plat} Heatwave (DHW>=4)", outcome="abs_loss", term="prior_5yr_heat4", n_obs=len(d), n_reefs=len(reefs), status="estimated", beta=float(np.median(betas_hist)), se=np.nan, ci_low=float(np.min(betas_hist)), ci_high=float(np.max(betas_hist)), p=np.nan, r2=np.nan))

    # 7. 完整随访期（最长 17.2 年）严格非重叠条件恢复耗时敏感性（primary 口径）
    for plat, rec_df in [("Photo", rec_photo), ("Manta", rec_manta)]:
        rp_p = rec_df[rec_df["definition"] == "primary"].copy()
        rp_p["t0_dt"] = pd.to_datetime(rp_p["trough_dt"])
        rp_p = rp_p.sort_values(["reef_key", "t0_dt"]).copy()
        rp_p["end_sev_dt"] = rp_p["t0_dt"] + pd.to_timedelta(rp_p["time_base_severe_yr"] * 365.25, unit="D")
        drop_sev = []
        for _, g_r in rp_p.groupby("reef_key"):
            prev_end = pd.Timestamp("1900-01-01")
            for idx_r, rr in g_r.iterrows():
                if rr["t0_dt"] < prev_end - pd.Timedelta(days=1):
                    drop_sev.append(idx_r)
                else:
                    prev_end = rr["end_sev_dt"]
        rp_strict_sev = rp_p.drop(index=drop_sev)
        u_s = rp_strict_sev[rp_strict_sev["status_base_severe"] == 1]
        if len(u_s):
            rows.append(dict(
                section="Full-Followup Strict Non-Overlapping Recovery Duration",
                model=f"{plat} / primary / StrictFullFollowup / UninterruptedSevere",
                outcome="duration_yr",
                term="median_iqr",
                n_obs=len(u_s),
                n_reefs=int(u_s["reef_key"].nunique()),
                status="estimated",
                beta=float(u_s["time_base_severe_yr"].median()),
                se=float(len(drop_sev)),
                ci_low=float(u_s["time_base_severe_yr"].quantile(0.25)),
                ci_high=float(u_s["time_base_severe_yr"].quantile(0.75)),
                p=np.nan,
                r2=np.nan,
            ))
        rp_p["end_ret_dt"] = pd.to_datetime(rp_p["return_dt"]).fillna(rp_p["end_sev_dt"])
        drop_all = []
        for _, g_r in rp_p.groupby("reef_key"):
            prev_end = pd.Timestamp("1900-01-01")
            for idx_r, rr in g_r.iterrows():
                if rr["t0_dt"] < prev_end - pd.Timedelta(days=1):
                    drop_all.append(idx_r)
                else:
                    prev_end = rr["end_ret_dt"]
        rp_strict_all = rp_p.drop(index=drop_all)
        u_a = rp_strict_all[rp_strict_all["returned_anytime"] == 1].copy()
        if len(u_a):
            u_a["dur_yr"] = (pd.to_datetime(u_a["return_dt"]) - u_a["t0_dt"]).dt.days / 365.25
            rows.append(dict(
                section="Full-Followup Strict Non-Overlapping Recovery Duration",
                model=f"{plat} / primary / StrictFullFollowup / AllReturnedAnytime",
                outcome="duration_yr",
                term="median_iqr",
                n_obs=len(u_a),
                n_reefs=int(u_a["reef_key"].nunique()),
                status="estimated",
                beta=float(u_a["dur_yr"].median()),
                se=float(len(drop_all)),
                ci_low=float(u_a["dur_yr"].quantile(0.25)),
                ci_high=float(u_a["dur_yr"].quantile(0.75)),
                p=np.nan,
                r2=np.nan,
            ))

    # 8. AIMS 层次贝叶斯后验置信区间误差传播检验（Monte Carlo n_sim=200，追加于 S4a 末行以保持既有行索引 41-44 不变）
    photo_sv = load_photo_surveys().sort_values(["reef_key", "survey_dt"]).reset_index(drop=True)
    manta_sv = pd.read_csv(PROCESSED / "manta_surveys.csv", parse_dates=["survey_dt"]).sort_values(["reef_key", "survey_dt"]).reset_index(drop=True)
    for plat_mc, surv_mc, iv_mc, seed_mc in [("Photo", photo_sv, photo_iv, SEED + 501), ("Manta", manta_sv, manta_iv, SEED + 502)]:
        if not {"hc_lower", "hc_upper", "hc"}.issubset(surv_mc.columns):
            continue
        sm_df = surv_mc.copy()
        sm_df["sd"] = np.maximum(0.05, (sm_df["hc_upper"] - sm_df["hc_lower"]) / 3.919928)
        sm_df["skey"] = list(zip(sm_df["reef_key"], sm_df["survey_dt"]))
        hc_map = dict(zip(sm_df["skey"], sm_df["hc"]))
        sd_map = dict(zip(sm_df["skey"], sm_df["sd"]))
        d_mc = iv_mc.dropna(subset=["abs_loss", "hc0", "hc1", "max_dhw", "prior_5yr_heat4", "dt_yr", "yr1"]).copy()
        d_mc["cots_out"] = d_mc["cots_outbreak"].fillna(0.0)
        d_mc["cots_miss"] = 1.0 - d_mc["cots_observed"].astype(float)
        d_mc["cyclone_wind"] = d_mc["cyclone_wind_max"].fillna(0.0)
        k0 = list(zip(d_mc["reef_key"], d_mc["dt0"]))
        k1 = list(zip(d_mc["reef_key"], d_mc["dt1"]))
        ukeys = sorted(set(k0) | set(k1))
        k2i = {k: i for i, k in enumerate(ukeys)}
        idx0 = np.array([k2i[k] for k in k0])
        idx1 = np.array([k2i[k] for k in k1])
        u_hc = np.array([hc_map.get(k, np.nan) for k in ukeys])
        u_sd = np.array([sd_map.get(k, 1.5) for k in ukeys])
        hw_mask = d_mc["max_dhw"].to_numpy() >= 4.0
        covs_all_mc = ["hc0_c", "dhw_c", "hc0_x_dhw", "prior_5yr_heat4", "cyclone_wind", "cots_out", "cots_miss", "dt_yr"]
        covs_hw_mc = ["hc0", "max_dhw", "prior_5yr_heat4", "cyclone_wind", "cots_out", "cots_miss", "dt_yr"]
        rng_mc = np.random.default_rng(seed_mc)
        b_int_l, b_hc_l, b_pr_l = [], [], []
        n_sim_mc = 200
        n_obs_all, n_reefs_all = len(d_mc), int(d_mc["reef_key"].nunique())
        n_obs_hw, n_reefs_hw = int(hw_mask.sum()), int(d_mc.loc[hw_mask, "reef_key"].nunique())
        for sim_i in range(n_sim_mc):
            sim_u = np.clip(u_hc + rng_mc.normal(0.0, u_sd), 0.0, 100.0)
            s_cur = d_mc.copy()
            s_cur["hc0"] = sim_u[idx0]
            s_cur["hc1"] = sim_u[idx1]
            s_cur["abs_loss"] = s_cur["hc0"] - s_cur["hc1"]
            s_cur["hc0_c"] = s_cur["hc0"] - s_cur["hc0"].mean()
            s_cur["dhw_c"] = s_cur["max_dhw"] - s_cur["max_dhw"].mean()
            s_cur["hc0_x_dhw"] = s_cur["hc0_c"] * s_cur["dhw_c"]
            _, _, r_all_mc = fit_twfe(s_cur, "abs_loss", covs_all_mc, ["hc0_x_dhw"], f"{plat_mc} MC All")
            b_int_l.append(r_all_mc[0]["beta"])
            _, _, r_hw_mc = fit_twfe(s_cur[hw_mask], "abs_loss", covs_hw_mc, ["hc0", "prior_5yr_heat4"], f"{plat_mc} MC HW")
            b_hc_l.append(next(x for x in r_hw_mc if x["term"] == "hc0")["beta"])
            b_pr_l.append(next(x for x in r_hw_mc if x["term"] == "prior_5yr_heat4")["beta"])
            if sim_i == 0:
                n_obs_all = int(r_all_mc[0]["n_obs"])
                n_reefs_all = int(r_all_mc[0]["n_reefs"])
                n_obs_hw = int(r_hw_mc[0]["n_obs"])
                n_reefs_hw = int(r_hw_mc[0]["n_reefs"])
        for mod_lbl, term_lbl, arr_mc, no_m, nr_m in [
            (f"{plat_mc} Bayesian CI MC (n_sim={n_sim_mc}, All Intervals)", "hc0_x_dhw", b_int_l, n_obs_all, n_reefs_all),
            (f"{plat_mc} Bayesian CI MC (n_sim={n_sim_mc}, DHW >= 4)", "hc0", b_hc_l, n_obs_hw, n_reefs_hw),
            (f"{plat_mc} Bayesian CI MC (n_sim={n_sim_mc}, DHW >= 4)", "prior_5yr_heat4", b_pr_l, n_obs_hw, n_reefs_hw),
        ]:
            a_mc = np.asarray(arr_mc, dtype=float)
            med_v = float(np.median(a_mc))
            p_mc = float((2 * min(np.sum(a_mc <= 0), np.sum(a_mc >= 0)) + 1) / (len(a_mc) + 1))
            rows.append(
                dict(
                    section="Bayesian Posterior Measurement-Error MC",
                    model=mod_lbl,
                    outcome="abs_loss",
                    term=term_lbl,
                    n_obs=no_m,
                    n_reefs=nr_m,
                    status="estimated",
                    beta=med_v,
                    se=float(np.std(a_mc, ddof=1)),
                    ci_low=float(np.quantile(a_mc, 0.025)),
                    ci_high=float(np.quantile(a_mc, 0.975)),
                    p=p_mc,
                    r2=np.nan,
                )
            )

    df_s8 = pd.DataFrame(rows)
    save(df_s8, TABLES / "table_S4.csv")
    return df_s8


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    import argparse
    parser = argparse.ArgumentParser(description="Run the recovery and composition analyses.")
    parser.add_argument("--taxon-check", action="store_true",
                        help="Reproduce Fig. 5A and the six-group check from archived intervals.")
    if parser.parse_args().taxon_check:
        intervals = pd.read_csv(PROCESSED / "photo_intervals.csv")
        primary = pd.DataFrame(export_taxon_check(intervals))
        ref = pd.read_csv(TABLES / "table_S6.csv")
        ref = ref.loc[ref.section == "Taxon Gain vs Loss Contribution"].set_index("item")
        fields = ["n_obs", "n_reefs", "estimate", "ci_low", "ci_high",
                  "secondary_n", "secondary_est", "secondary_ci_low", "secondary_ci_high"]
        np.testing.assert_allclose(primary[fields].to_numpy(),
                                   ref.loc[primary.item, fields].to_numpy(), rtol=1e-9, atol=1e-9)
        print("Primary estimates match Table S6a. All six taxa, common intervals:")
        print(pd.read_csv(AUDIT / "taxon_contributions_common.csv").round(3).to_string(index=False))
        return
    photo = load_photo_surveys()
    manta = pd.read_csv(PROCESSED / "manta_surveys.csv", parse_dates=["survey_dt"])
    cots = load_cots_surveys()
    photo_iv = pd.read_csv(PROCESSED / "photo_intervals.csv", parse_dates=["dt0", "dt1"])
    manta_iv = pd.read_csv(PROCESSED / "manta_intervals.csv", parse_dates=["dt0", "dt1"])
    rec_photo = pd.read_csv(PROCESSED / "recovery_trajectories_photo.csv", parse_dates=["baseline_dt", "trough_dt"])
    rec_manta = pd.read_csv(PROCESSED / "recovery_trajectories_manta.csv", parse_dates=["baseline_dt", "trough_dt"])
    comp = load_compound_exposure()
    bg = pd.read_csv(PROCESSED / "background_turnover.csv")
    storms = load_storms()
    dhw = load_noaa_daily_dhw()
    dhw_by_reef = {rk: g[["date", "DHW"]].reset_index(drop=True) for rk, g in dhw.groupby("reef_key")}
    storms_by_reef = {rk: g.reset_index(drop=True) for rk, g in storms.groupby("reef_key")}
    cots_by_reef = {rk: g.reset_index(drop=True) for rk, g in cots.groupby("reef_key")}

    build_table_s5(photo, photo_iv, manta, bg, dhw_by_reef, storms_by_reef, cots_by_reef)
    build_table_s6(photo_iv)
    build_table_s7(photo, photo_iv, manta, manta_iv, comp, bg, dhw_by_reef, storms_by_reef, cots_by_reef)
    build_table_s8(photo_iv, manta_iv, rec_photo, rec_manta, storms, dhw_by_reef)
    print("补充表 S4, S6, S7, S9 生成完成。", flush=True)


if __name__ == "__main__":
    main()
