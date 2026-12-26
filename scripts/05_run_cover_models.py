"""步骤4前半部分：40完整生态年(1986-2025)复合扰动格局(S1-S2)、双平台表观损害衰减与抗RTM分解(S3)及竞争风险恢复窗口关闭(S4)。"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from scipy import stats as sp_stats
from data_sources import (
    AUDIT,
    PROCESSED,
    SEED,
    TABLES,
    load_compound_exposure,
    load_cots_surveys,
    load_manta_surveys,
    load_photo_surveys,
    load_reef_sites,
    save,
)
from model_core import (
    aalen_johansen_cif,
    bh_fdr,
    boot_two_sided_p,
    compare_aj_periods,
    fit_twfe,
    reef_bootstrap_mean,
)


def build_table_s1(sites: pd.DataFrame, photo: pd.DataFrame, manta: pd.DataFrame, cots: pd.DataFrame) -> pd.DataFrame:
    rows = [
        dict(dataset="LTMP Reef Master", n_rows=len(sites), n_reefs=int(sites["reef_key"].nunique()), start="1986", end="2025 (2026 ext.)", notes="144 independent LTMP reefs (6 NRM aggregates & 12 MMP-only reefs excluded); primary era comparisons use complete AIMS yrs 1986-2025"),
        dict(dataset="Photo-transect (LTMP 9m)", n_rows=len(photo), n_reefs=int(photo["reef_key"].nunique()), start=str(photo["survey_dt"].min().date()), end=str(photo["survey_dt"].max().date()), notes="Fixed-site 9m photographic hard coral; aligned by strict AIMS yr (Jul-Jun); merged by exact survey date with benthic, juvenile, herbivores"),
        dict(dataset="Manta-tow (LTMP)", n_rows=len(manta), n_reefs=int(manta["reef_key"].nunique()), start=str(manta["survey_dt"].min().date()), end=str(manta["survey_dt"].max().date()), notes="Reef-perimeter manta-tow hard coral; 209 intervals lacked five years of heat history. The full TWFE model excluded four more intervals from reefs with only one eligible observation each; 2026 partial yr excluded from era incidence"),
        dict(dataset="COTS Manta-tow", n_rows=len(cots), n_reefs=int(cots["reef_key"].nunique()), start=str(cots["survey_dt"].min().date()), end=str(cots["survey_dt"].max().date()), notes="Crown-of-thorns starfish density (cots/tow); unobserved intervals tracked via explicit cots_missing indicator"),
        dict(dataset="Juvenile Coral (LTMP 9m)", n_rows=int(photo["juvenile_density"].notna().sum()), n_reefs=int(photo.loc[photo["juvenile_density"].notna(), "reef_key"].nunique()), start=str(photo.loc[photo["juvenile_density"].notna(), "survey_dt"].min().date()), end=str(photo.loc[photo["juvenile_density"].notna(), "survey_dt"].max().date()), notes="Juvenile (<5 cm) density per m2 settleable substrate (0% zeros, min 0.011 ind./m2)"),
        dict(dataset="Herbivorous Fish (Restricted)", n_rows=int(photo["herbivores_restricted"].notna().sum()), n_reefs=int(photo.loc[photo["herbivores_restricted"].notna(), "reef_key"].nunique()), start=str(photo.loc[photo["herbivores_restricted"].notna(), "survey_dt"].min().date()), end=str(photo.loc[photo["herbivores_restricted"].notna(), "survey_dt"].max().date()), notes="Strictly restricted count_group only (excludes 2022+ expanded break)"),
    ]
    cv_path = AUDIT / "noaa_dhw_cross_validation.csv"
    if cv_path.exists():
        cv = pd.read_csv(cv_path)
        s = cv[cv["reef_key"] == "__OVERALL_SUMMARY__"].iloc[0]
        rows.append(
            dict(
                dataset="NOAA CoralTemp v3.1 Cross-Validation",
                n_rows=int(s["n_matched_days"]),
                n_reefs=len(cv) - 1,
                start="1985-04",
                end="2026-06",
                notes=f"Daily r={s['corr']:.5f}, median_abs_diff={s['median_abs_diff']:.4f}; Monthly max r={s['max_dhw_new']:.5f}",
            )
        )
    df = pd.DataFrame(rows)
    save(df, TABLES / "table_S1.csv")
    return df


def build_table_s2(comp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # 严格截断至完整生态年 1986-2025（排除未完整观测的 2026 截断年）
    comp = comp[comp["aims_year"] <= 2025].copy()
    comp["era"] = np.where(comp["aims_year"] <= 2015, "1986-2015", "2016-2025")
    comp["multi_stressor"] = ((comp["heat_mod"].fillna(0) + comp["cyclone_exp"].fillna(0) + comp["cots_incipient"].fillna(0)) >= 2).astype(int)

    metrics = [
        ("heat_mod", "Moderate+ Heatwave (DHW >= 4)"),
        ("heat_sev", "Severe Heatwave (DHW >= 8)"),
        ("cyclone_exp", "Cyclone Exposure (>= 17.5 m/s)"),
        ("cyclone_severe", "Severe Cyclone (Cat 3+, >= 33.0 m/s)"),
        ("cots_incipient", "COTS Incipient+ (>= 0.22/tow)"),
        ("cots_outbreak", "COTS Outbreak (>= 1.0/tow)"),
        ("any_physical_disturbance", "Any Physical Acute (144-reef complete)"),
        ("severe_physical_disturbance", "Severe Physical Disturbance (144-reef complete)"),
        ("any_acute_disturbance", "Any Acute Disturbance"),
        ("severe_disturbance", "Severe Disturbance (DHW>=8/Cat3+/COTS>=1)"),
        ("multi_stressor", "Compound Multi-Stressor Year (>=2)"),
    ]

    rows = []
    rng = np.random.default_rng(SEED)
    for col, label in metrics:
        sub = comp.dropna(subset=[col])
        e1 = sub[sub["era"] == "1986-2015"]
        e2 = sub[sub["era"] == "2016-2025"]
        b1 = reef_bootstrap_mean(e1, col, seed=SEED)
        b2 = reef_bootstrap_mean(e2, col, seed=SEED + 1)
        paired = sub.groupby(["reef_key", "era"])[col].mean().unstack().dropna()
        if len(paired) >= 10:
            diff_arr = (paired["2016-2025"] - paired["1986-2015"]).to_numpy()
            draws = rng.choice(diff_arr, size=(10000, len(diff_arr)), replace=True).mean(axis=1)
            d_est = float(diff_arr.mean())
            d_low, d_high = float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))
            d_p = boot_two_sided_p(draws)
        else:
            d_est = d_low = d_high = d_p = np.nan

        rows.append(
            dict(
                section="Annual Incidence",
                metric=label,
                n_reefs_early=b1["n_reefs"],
                rate_early=b1["estimate"],
                early_ci_low=b1["ci_low"],
                early_ci_high=b1["ci_high"],
                n_reefs_late=b2["n_reefs"],
                rate_late=b2["estimate"],
                late_ci_low=b2["ci_low"],
                late_ci_high=b2["ci_high"],
                paired_diff=d_est,
                diff_ci_low=d_low,
                diff_ci_high=d_high,
                p_boot=d_p,
            )
        )

    # 重访间隔（含均值重访周期 1/rate 及中位数/IQR）与 3年/5年再扰动概率
    revisit_rows = []
    for col, label in [
        ("any_acute_disturbance", "Any Acute Disturbance"),
        ("severe_disturbance", "Severe Disturbance (DHW>=8/Cat3+/COTS>=1)"),
        ("any_physical_disturbance", "Any Physical Acute (144-reef complete)"),
        ("severe_physical_disturbance", "Severe Physical Disturbance (144-reef complete)"),
    ]:
        gaps = []
        reexp = []
        for rk, g in comp.sort_values(["reef_key", "aims_year"]).groupby("reef_key"):
            yrs = g.loc[g[col] == 1, "aims_year"].to_numpy()
            for i in range(len(yrs)):
                yr = int(yrs[i])
                era = "1986-2015" if yr <= 2015 else "2016-2025"
                gap = float(yrs[i + 1] - yr) if i + 1 < len(yrs) else np.nan
                if pd.notna(gap):
                    gaps.append(dict(reef_key=rk, era=era, gap_yr=gap))
                # 严格要求在完整生态年 2025 之前具有完整 3 年/5 年观察窗口
                if yr + 3 <= 2025:
                    hit3 = int(np.any((yrs > yr) & (yrs <= yr + 3)))
                    reexp.append(dict(reef_key=rk, era=era, horizon=3, reexposed=hit3))
                if yr + 5 <= 2025:
                    hit5 = int(np.any((yrs > yr) & (yrs <= yr + 5)))
                    reexp.append(dict(reef_key=rk, era=era, horizon=5, reexposed=hit5))
        gdf = pd.DataFrame(gaps)
        rdf = pd.DataFrame(reexp)
        if col in ("any_acute_disturbance", "severe_disturbance"):
            for h in [3, 5]:
                sub_r = rdf[rdf["horizon"] == h]
                b1 = reef_bootstrap_mean(sub_r[sub_r["era"] == "1986-2015"], "reexposed", seed=SEED + h)
                b2 = reef_bootstrap_mean(sub_r[sub_r["era"] == "2016-2025"], "reexposed", seed=SEED + h + 10)
                paired = sub_r.groupby(["reef_key", "era"])["reexposed"].mean().unstack().dropna()
                if len(paired) >= 10:
                    diff_arr = (paired["2016-2025"] - paired["1986-2015"]).to_numpy()
                    draws = rng.choice(diff_arr, size=(10000, len(diff_arr)), replace=True).mean(axis=1)
                    d_est = float(diff_arr.mean())
                    d_low, d_high = float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))
                    d_p = boot_two_sided_p(draws)
                else:
                    d_est = d_low = d_high = d_p = np.nan
                rows.append(
                    dict(
                        section=f"{h}-Yr Re-Exposure",
                        metric=label,
                        n_reefs_early=b1["n_reefs"],
                        rate_early=b1["estimate"],
                        early_ci_low=b1["ci_low"],
                        early_ci_high=b1["ci_high"],
                        n_reefs_late=b2["n_reefs"],
                        rate_late=b2["estimate"],
                        late_ci_low=b2["ci_low"],
                        late_ci_high=b2["ci_high"],
                        paired_diff=d_est,
                        diff_ci_low=d_low,
                        diff_ci_high=d_high,
                        p_boot=d_p,
                    )
                )
        for era in ["1986-2015", "2016-2025"]:
            ge = gdf[gdf["era"] == era]
            sub_e = comp[comp["era"] == era]
            ann_rate = float(sub_e.groupby("reef_key")[col].mean().mean())
            mean_ri = (1.0 / ann_rate) if ann_rate > 0 else np.nan
            revisit_rows.append(
                dict(
                    disturbance=label,
                    era=era,
                    annual_rate=ann_rate,
                    mean_revisit_yr=mean_ri,
                    n_events=len(ge),
                    n_reefs=int(ge["reef_key"].nunique()) if len(ge) else 0,
                    median_gap_yr=float(ge["gap_yr"].median()) if len(ge) else np.nan,
                    iqr_low=float(ge["gap_yr"].quantile(0.25)) if len(ge) else np.nan,
                    iqr_high=float(ge["gap_yr"].quantile(0.75)) if len(ge) else np.nan,
                )
            )

    df_s2 = pd.DataFrame(rows)
    df_gap = pd.DataFrame(revisit_rows)
    save(df_s2, TABLES / "table_S2.csv")
    save(df_gap, AUDIT / "revisit_interval_summary.csv")
    return df_s2, df_gap


def build_table_s3(photo_iv: pd.DataFrame, manta_iv: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """双平台表观损害衰减分解：抗RTM交互检验、存量约束 vs 热历史对照、DHW分层响应与排序倒置。"""
    model_rows = []
    diag_frames = []

    for plat, df in [("Photo (92 reefs)", photo_iv), ("Manta (117 reefs)", manta_iv)]:
        d = df.copy()
        d["cots_out"] = d["cots_outbreak"].fillna(0.0)
        d["cots_miss"] = 1.0 - d["cots_observed"].astype(float)
        d["cyclone_wind"] = d["cyclone_wind_max"].fillna(0.0)

        subsets = [
            ("All Intervals", d, True),
            ("Heatwave (DHW >= 4)", d[d["max_dhw"] >= 4.0], True),
            ("Moderate-Severe (DHW >= 6)", d[d["max_dhw"] >= 6.0], True),
            ("Severe Heatwave (DHW >= 8)", d[d["max_dhw"] >= 8.0], True),
            ("Severe Heatwave (DHW >= 8, Year FE all reefs)", d[d["max_dhw"] >= 8.0], False),
        ]
        covs = ["hc0", "max_dhw", "prior_5yr_heat4", "cyclone_wind", "cots_out", "cots_miss", "dt_yr"]
        focus = ["hc0", "max_dhw", "prior_5yr_heat4", "cyclone_wind", "cots_out"]

        for sname, sub_df, use_reef_fe in subsets:
            y_targets = ["abs_loss", "prop_loss", "log_ratio", "hc1"] if use_reef_fe else ["abs_loss", "prop_loss"]
            for ycol in y_targets:
                fit, used, rows = fit_twfe(
                    sub_df, ycol, covs, focus, f"{plat} | {sname} | {ycol}", add_reef_fe=use_reef_fe, add_year_fe=True
                )
                for r in rows:
                    r["platform"] = plat
                    r["subset"] = sname
                    model_rows.append(r)
                if fit is not None and sname == "All Intervals" and ycol == "abs_loss":
                    diag = used[["reef_key", "yr1", "abs_loss", "hc0", "max_dhw", "prior_5yr_heat4"]].copy()
                    diag["platform"] = plat
                    diag["fitted"] = fit.fittedvalues
                    diag["resid"] = fit.resid
                    diag_frames.append(diag)

        # 无 hc0 vs 有 hc0 对照（量化起始存量压缩对“既往热史减损”的解释占比）
        hw_df = d[d["max_dhw"] >= 4.0]
        covs_no_hc0 = ["max_dhw", "prior_5yr_heat4", "cyclone_wind", "cots_out", "cots_miss", "dt_yr"]
        for ycol in ["abs_loss", "prop_loss"]:
            _, _, rows_nh = fit_twfe(
                hw_df, ycol, covs_no_hc0, ["max_dhw", "prior_5yr_heat4"], f"{plat} | Heatwave (DHW >= 4, No hc0) | {ycol}"
            )
            for r in rows_nh:
                r["platform"] = plat
                r["subset"] = "Heatwave (DHW >= 4, No hc0)"
                model_rows.append(r)

        # 全样本抗 RTM 核心交互检验：hc0_c * dhw_c（在 abs_loss 检出存量缩放，并同步在 prop_loss / log_ratio 检验是否存在超比例交互）
        d_rtm = d.dropna(subset=["abs_loss", "hc0", "max_dhw", "prior_5yr_heat4", "dt_yr", "yr1"]).copy()
        d_rtm["hc0_c"] = d_rtm["hc0"] - d_rtm["hc0"].mean()
        d_rtm["dhw_c"] = d_rtm["max_dhw"] - d_rtm["max_dhw"].mean()
        d_rtm["hc0_x_dhw"] = d_rtm["hc0_c"] * d_rtm["dhw_c"]
        for ycol in ["abs_loss", "prop_loss", "log_ratio"]:
            _, _, rows_rtm = fit_twfe(
                d_rtm,
                ycol,
                ["hc0_c", "dhw_c", "hc0_x_dhw", "prior_5yr_heat4", "cyclone_wind", "cots_out", "cots_miss", "dt_yr"],
                ["hc0_c", "dhw_c", "hc0_x_dhw"],
                f"{plat} | All Intervals (hc0 x max_dhw Anti-RTM) | {ycol}",
            )
            for r in rows_rtm:
                r["platform"] = plat
                r["subset"] = "Anti-RTM Interaction (hc0 x max_dhw)"
                model_rows.append(r)

        # 热剂量层内边际 hc0 斜率（DHW < 2 vs 4 <= DHW < 8 vs DHW >= 8，Year FE 保留全量礁）
        for blbl, cond in [
            ("RTM Stratum: DHW < 2", d["max_dhw"] < 2.0),
            ("RTM Stratum: 4 <= DHW < 8", (d["max_dhw"] >= 4.0) & (d["max_dhw"] < 8.0)),
            ("RTM Stratum: DHW >= 8", d["max_dhw"] >= 8.0),
        ]:
            _, _, rows_st = fit_twfe(
                d[cond],
                "abs_loss",
                covs,
                ["hc0", "max_dhw"],
                f"{plat} | {blbl}",
                add_reef_fe=False,
                add_year_fe=True,
            )
            for r in rows_st:
                r["platform"] = plat
                r["subset"] = blbl
                model_rows.append(r)

        # 热剂量与既往热暴露交互（0 vs 1 vs 2+）
        d_int = d[d["max_dhw"] >= 4.0].dropna(subset=["prior_5yr_heat4", "hc0", "max_dhw", "dt_yr", "yr1"]).copy()
        d_int = d_int[d_int.groupby("reef_key")["reef_key"].transform("size").ge(2)].copy()
        if len(d_int) >= 30:
            d_int["h_grp"] = np.select([d_int["prior_5yr_heat4"] == 0, d_int["prior_5yr_heat4"] == 1], [0, 1], default=2)
            d_int["dhw_x_h1"] = d_int["max_dhw"] * (d_int["h_grp"] == 1).astype(float)
            d_int["dhw_x_h2"] = d_int["max_dhw"] * (d_int["h_grp"] == 2).astype(float)
            d_int["h1"] = (d_int["h_grp"] == 1).astype(float)
            d_int["h2"] = (d_int["h_grp"] == 2).astype(float)
            fit_i, _, rows_i = fit_twfe(
                d_int,
                "abs_loss",
                ["hc0", "max_dhw", "h1", "h2", "dhw_x_h1", "dhw_x_h2", "cyclone_wind", "cots_out", "cots_miss", "dt_yr"],
                ["max_dhw", "dhw_x_h1", "dhw_x_h2"],
                f"{plat} | DHW x PriorHeat Interaction",
            )
            if fit_i is not None:
                try:
                    wt = fit_i.f_test("dhw_x_h1 = 0, dhw_x_h2 = 0")
                    wald_p = float(wt.pvalue)
                    wald_f = float(wt.fvalue)
                except Exception:
                    wald_p = wald_f = np.nan
            else:
                wald_p = wald_f = np.nan
            for r in rows_i:
                r["platform"] = plat
                r["subset"] = f"Interaction (Wald F={wald_f:.3f}, P={wald_p:.4g})"
                model_rows.append(r)

        # 绝对损失 vs 比例损失严重度排序倒置率（所有下降事件）
        dec = d[d["abs_loss"] > 0].dropna(subset=["abs_loss", "prop_loss"]).reset_index(drop=True)
        a = dec["abs_loss"].to_numpy()
        p = dec["prop_loss"].to_numpy()
        da = a[:, None] - a[None, :]
        dp = p[:, None] - p[None, :]
        tri = np.triu_indices(len(dec), k=1)
        discord = int(np.sum((da[tri] * dp[tri]) < 0))
        total_pairs = int(len(tri[0]))
        model_rows.append(
            dict(
                model=f"{plat} | Severity Rank Reversal",
                outcome="abs_vs_prop_rank",
                term="discordant_pairs_pct",
                n_obs=len(dec),
                n_reefs=int(dec["reef_key"].nunique()),
                status="computed",
                beta=100.0 * discord / total_pairs if total_pairs else np.nan,
                se=float(discord),
                ci_low=float(total_pairs),
                ci_high=np.nan,
                p=np.nan,
                r2=np.nan,
                platform=plat,
                subset="Declining Intervals",
            )
        )

    df_s3 = pd.DataFrame(model_rows)
    save(df_s3, TABLES / "table_S3.csv")
    if diag_frames:
        save(pd.concat(diag_frames, ignore_index=True), AUDIT / "loss_model_diagnostics.csv")
    return df_s3, pd.concat(diag_frames, ignore_index=True) if diag_frames else pd.DataFrame()


def build_table_s4(rec_photo: pd.DataFrame, rec_manta: pd.DataFrame, photo: pd.DataFrame, manta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """竞争风险恢复窗口关闭(S4)、严格嵌套联合参照、基线错位与恢复时间/保持率。"""
    comp_rows = []
    curve_rows = []
    eval_grid = np.linspace(0.5, 5.0, 19)

    for plat, rec in [("Photo (92 reefs)", rec_photo), ("Manta (117 reefs)", rec_manta)]:
        rp = rec[(rec["definition"] == "primary") & (rec["era"].isin(["1986-2015", "2016-2025"]))].copy()
        for target_label, st_base in [
            ("Recent Baseline | Severe Competing", "severe"),
            ("Recent Baseline | Any Acute Competing", "any"),
        ]:
            tcol = f"time_base_{st_base}_yr"
            scol = f"status_base_{st_base}"
            cmp = compare_aj_periods(rp, tcol, scol, eval_times=(3.0, 5.0))
            if not cmp.empty:
                cmp["platform"] = plat
                cmp["target"] = target_label
                rp_late_sub = rp[rp["era"] == "2016-2025"].dropna(subset=[tcol, scol])
                cmp["n_at_risk_late_t"] = [int((rp_late_sub[tcol] >= t_ev).sum()) for t_ev in cmp["time_yr"]]
                cmp["ret_late_cp_upper"] = [
                    float(sp_stats.beta.ppf(0.975, int(((rp_late_sub[scol] == 1) & (rp_late_sub[tcol] <= t_ev)).sum()) + 1, max(1, len(rp_late_sub) - int(((rp_late_sub[scol] == 1) & (rp_late_sub[tcol] <= t_ev)).sum()))))
                    for t_ev in cmp["time_yr"]
                ]
                comp_rows.append(cmp)
            for era in ["1986-2015", "2016-2025"]:
                aj = aalen_johansen_cif(rp[rp["era"] == era], tcol, scol, eval_times=eval_grid)
                if not aj.empty:
                    aj["platform"] = plat
                    aj["target"] = target_label
                    aj["era"] = era
                    curve_rows.append(aj)

        # 严格嵌套联合参照目标 max(baseline_hc, early_ref_hc)
        for st_base, tname in [
            ("severe", "Joint Target (Recent & Early Ref) | Severe Competing"),
            ("any", "Joint Target (Recent & Early Ref) | Any Acute Competing"),
        ]:
            tcol = f"time_joint_{st_base}_yr"
            scol = f"status_joint_{st_base}"
            sub_jnt = rp.dropna(subset=[tcol, scol])
            cmp = compare_aj_periods(sub_jnt, tcol, scol, eval_times=(3.0, 5.0))
            if not cmp.empty:
                cmp["platform"] = plat
                cmp["target"] = tname
                rp_late_sub = sub_jnt[sub_jnt["era"] == "2016-2025"].dropna(subset=[tcol, scol])
                cmp["n_at_risk_late_t"] = [int((rp_late_sub[tcol] >= t_ev).sum()) for t_ev in cmp["time_yr"]]
                cmp["ret_late_cp_upper"] = [
                    float(sp_stats.beta.ppf(0.975, int(((rp_late_sub[scol] == 1) & (rp_late_sub[tcol] <= t_ev)).sum()) + 1, max(1, len(rp_late_sub) - int(((rp_late_sub[scol] == 1) & (rp_late_sub[tcol] <= t_ev)).sum()))))
                    for t_ev in cmp["time_yr"]
                ]
                comp_rows.append(cmp)
            for era in ["1986-2015", "2016-2025"]:
                aj = aalen_johansen_cif(sub_jnt[sub_jnt["era"] == era], tcol, scol, eval_times=eval_grid)
                if not aj.empty:
                    aj["platform"] = plat
                    aj["target"] = tname
                    aj["era"] = era
                    curve_rows.append(aj)

    # 基线与返回后保持、以及恢复中位时间审计
    shift_rows = []
    for plat, surv, rec in [("Photo (92 reefs)", photo, rec_photo), ("Manta (117 reefs)", manta, rec_manta)]:
        s_post = surv[(surv["survey_dt"] > surv["early_ref_end_dt"]) & (surv["aims_year"] <= 2025)].copy()
        s_post["below_early"] = (s_post["hc"] < s_post["early_ref_hc"]).astype(int)
        s_post["gap_early"] = s_post["hc"] - s_post["early_ref_hc"]
        s_post["era3"] = pd.cut(s_post["aims_year"], [1985, 2005, 2015, 2025], labels=["1986-2005", "2006-2015", "2016-2025"])
        for era_lbl, g in s_post.groupby("era3", observed=False):
            b_below = reef_bootstrap_mean(g, "below_early", seed=SEED)
            b_gap = reef_bootstrap_mean(g, "gap_early", seed=SEED + 1)
            shift_rows.append(
                dict(
                    platform=plat,
                    audit_type="Post-Ref Surveys Below Early Ref",
                    stratum=str(era_lbl),
                    n_obs=b_below["n_obs"],
                    n_reefs=b_below["n_reefs"],
                    pct_or_rate=b_below["estimate"] * 100.0,
                    ci_low=b_below["ci_low"] * 100.0,
                    ci_high=b_below["ci_high"] * 100.0,
                    mean_gap_pp=b_gap["estimate"],
                    gap_ci_low=b_gap["ci_low"],
                    gap_ci_high=b_gap["ci_high"],
                )
            )
        rp = rec[(rec["definition"] == "primary") & (rec["era"].isin(["1986-2015", "2016-2025"]))].copy()
        ret_valid = rp[rp["returned_anytime"] == 1].dropna(subset=["return_below_early_ref"])
        b_rb = reef_bootstrap_mean(ret_valid, "return_below_early_ref", seed=SEED + 2)
        b_rg = reef_bootstrap_mean(ret_valid, "return_early_gap_pp", seed=SEED + 3)
        shift_rows.append(
            dict(
                platform=plat,
                audit_type="Observed Returns Still Below Early Ref",
                stratum="All Returns",
                n_obs=b_rb["n_obs"],
                n_reefs=b_rb["n_reefs"],
                pct_or_rate=b_rb["estimate"] * 100.0,
                ci_low=b_rb["ci_low"] * 100.0,
                ci_high=b_rb["ci_high"] * 100.0,
                mean_gap_pp=b_rg["estimate"],
                gap_ci_low=b_rg["ci_low"],
                gap_ci_high=b_rg["ci_high"],
            )
        )
        # 实测所需恢复中位时间（无重度中断 vs 全口径所有返回）
        ret_unint = rp[rp["status_base_severe"] == 1]
        shift_rows.append(
            dict(
                platform=plat,
                audit_type="Observed Recovery Duration (yr)",
                stratum="Uninterrupted Severe Return (median & IQR)",
                n_obs=len(ret_unint),
                n_reefs=int(ret_unint["reef_key"].nunique()),
                pct_or_rate=float(ret_unint["time_base_severe_yr"].median()) if len(ret_unint) else np.nan,
                ci_low=float(ret_unint["time_base_severe_yr"].quantile(0.25)) if len(ret_unint) else np.nan,
                ci_high=float(ret_unint["time_base_severe_yr"].quantile(0.75)) if len(ret_unint) else np.nan,
                mean_gap_pp=np.nan,
                gap_ci_low=np.nan,
                gap_ci_high=np.nan,
            )
        )
        ret_all = rp[rp["returned_anytime"] == 1].copy()
        ret_all["dur_yr"] = (pd.to_datetime(ret_all["return_dt"]) - pd.to_datetime(ret_all["trough_dt"])).dt.days / 365.25
        shift_rows.append(
            dict(
                platform=plat,
                audit_type="Observed Recovery Duration (yr)",
                stratum="All Returned Anytime (median & IQR)",
                n_obs=len(ret_all),
                n_reefs=int(ret_all["reef_key"].nunique()),
                pct_or_rate=float(ret_all["dur_yr"].median()) if len(ret_all) else np.nan,
                ci_low=float(ret_all["dur_yr"].quantile(0.25)) if len(ret_all) else np.nan,
                ci_high=float(ret_all["dur_yr"].quantile(0.75)) if len(ret_all) else np.nan,
                mean_gap_pp=np.nan,
                gap_ci_low=np.nan,
                gap_ci_high=np.nan,
            )
        )

        # 返回后下一次调查保持率（按完整生态年代）
        fol = rp[rp["has_post_return_followup"] == 1].copy()
        for era in ["All", "1986-2015", "2016-2025"]:
            sub_f = fol if era == "All" else fol[fol["era"] == era]
            b_m = reef_bootstrap_mean(sub_f, "maintained_baseline", seed=SEED + 4)
            shift_rows.append(
                dict(
                    platform=plat,
                    audit_type="Post-Return Persistence Rate",
                    stratum=era,
                    n_obs=b_m["n_obs"],
                    n_reefs=b_m["n_reefs"],
                    pct_or_rate=b_m["estimate"] * 100.0 if pd.notna(b_m["estimate"]) else np.nan,
                    ci_low=b_m["ci_low"] * 100.0 if pd.notna(b_m["ci_low"]) else np.nan,
                    ci_high=b_m["ci_high"] * 100.0 if pd.notna(b_m["ci_high"]) else np.nan,
                    mean_gap_pp=np.nan,
                    gap_ci_low=np.nan,
                    gap_ci_high=np.nan,
                )
            )

    df_comp = pd.concat(comp_rows, ignore_index=True) if comp_rows else pd.DataFrame()
    df_curves = pd.concat(curve_rows, ignore_index=True) if curve_rows else pd.DataFrame()
    df_shift = pd.DataFrame(shift_rows)
    save(df_comp, TABLES / "table_S8.csv")
    save(df_curves, AUDIT / "competing_risks_curves.csv")
    save(df_shift, AUDIT / "shifting_baseline_persistence.csv")
    return df_comp, df_shift


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sites = load_reef_sites()
    photo = load_photo_surveys()
    manta = load_manta_surveys()
    cots = load_cots_surveys()
    comp = load_compound_exposure()
    photo_iv = pd.read_csv(PROCESSED / "photo_intervals.csv", parse_dates=["dt0", "dt1"])
    manta_iv = pd.read_csv(PROCESSED / "manta_intervals.csv", parse_dates=["dt0", "dt1"])
    rec_photo = pd.read_csv(PROCESSED / "recovery_trajectories_photo.csv", parse_dates=["baseline_dt", "trough_dt"])
    rec_manta = pd.read_csv(PROCESSED / "recovery_trajectories_manta.csv", parse_dates=["baseline_dt", "trough_dt"])

    build_table_s1(sites, photo, manta, cots)
    build_table_s2(comp)
    build_table_s3(photo_iv, manta_iv)
    build_table_s4(rec_photo, rec_manta, photo, manta)
    print("补充表 S1-S3, S8 生成完成。", flush=True)


if __name__ == "__main__":
    main()
