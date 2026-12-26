"""构建双平台（照片法 92 礁 & 拖曳法 117 礁）连续调查间隔矩阵与竞争风险恢复轨迹。"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import braycurtis

from data_sources import (
    AUDIT,
    CUTOFF,
    PROCESSED,
    TAXA_6,
    aims_year,
    json_dump,
    load_compound_exposure,
    load_cots_surveys,
    load_manta_surveys,
    load_noaa_daily_dhw,
    load_photo_surveys,
    load_storms,
    save,
)


def add_early_reference(surveys: pd.DataFrame, is_photo: bool) -> tuple[pd.DataFrame, dict]:
    drop_cols = [c for c in surveys.columns if c.startswith(("early_ref_", "n_early_surveys"))]
    if drop_cols:
        surveys = surveys.drop(columns=drop_cols)
    surveys = surveys.sort_values(["reef_key", "survey_dt"]).reset_index(drop=True)
    ref_rows = []
    comp_refs: dict[str, tuple[np.ndarray, pd.Timestamp]] = {}
    for rk, g in surveys.groupby("reef_key"):
        g3 = g.head(3)
        ref_hc = float(g3["hc"].mean())
        ref_end_dt = pd.Timestamp(g3["survey_dt"].max())
        ref_rows.append({"reef_key": rk, "early_ref_hc": ref_hc, "early_ref_end_dt": ref_end_dt, "n_early_surveys": len(g3)})
        if is_photo:
            gc = g.dropna(subset=TAXA_6).head(3)
            if len(gc) >= 2:
                comp_refs[rk] = (gc[TAXA_6].mean().to_numpy(dtype=float), pd.Timestamp(gc["survey_dt"].max()))
    ref_df = pd.DataFrame(ref_rows)
    out = surveys.merge(ref_df, on="reef_key", how="left")
    return out, comp_refs


def build_intervals(
    surveys: pd.DataFrame,
    dhw_by_reef: dict[str, pd.DataFrame],
    storms_by_reef: dict[str, pd.DataFrame],
    cots_by_reef: dict[str, pd.DataFrame],
    comp_exp: pd.DataFrame,
    is_photo: bool,
    comp_refs: dict | None = None,
) -> pd.DataFrame:
    exp_lookup = comp_exp.set_index(["reef_key", "aims_year"])
    exp_by_reef = {rk: g.set_index("aims_year") for rk, g in comp_exp.groupby("reef_key")}
    rows = []
    for rk, g in surveys.sort_values(["reef_key", "survey_dt"]).groupby("reef_key"):
        g = g.reset_index(drop=True)
        rdhw = dhw_by_reef.get(rk)
        rst = storms_by_reef.get(rk)
        rct = cots_by_reef.get(rk)
        rexp = exp_by_reef.get(rk)
        cref = comp_refs.get(rk) if comp_refs else None

        for i in range(len(g) - 1):
            r0, r1 = g.iloc[i], g.iloc[i + 1]
            dt0, dt1 = pd.Timestamp(r0["survey_dt"]), pd.Timestamp(r1["survey_dt"])
            dt_yr = (dt1 - dt0).days / 365.25
            if dt_yr <= 0 or dt_yr > 4.0:
                continue

            # 热暴露精确对齐
            max_dhw = np.nan
            dhw_ge4_days = np.nan
            dhw_ge8_days = np.nan
            prior_5yr_heat4 = np.nan
            prior_5yr_heat8 = np.nan
            prior_5yr_cum_dhw = np.nan
            if rdhw is not None:
                m = (rdhw["date"] >= dt0) & (rdhw["date"] <= dt1)
                if m.any():
                    vals = rdhw.loc[m, "DHW"].to_numpy()
                    max_dhw = float(np.max(vals))
                    dhw_ge4_days = int(np.sum(vals >= 4.0))
                    dhw_ge8_days = int(np.sum(vals >= 8.0))
                if dt0 >= pd.Timestamp("1990-04-01"):
                    p5_start = dt0 - pd.Timedelta(days=int(round(5 * 365.25)))
                    mp5 = (rdhw["date"] >= p5_start) & (rdhw["date"] < dt0)
                    if mp5.any():
                        sub_p5 = rdhw.loc[mp5]
                        ays = sub_p5["date"].dt.year + (sub_p5["date"].dt.month >= 7).astype(int)
                        ay_max = sub_p5["DHW"].groupby(ays).max()
                        prior_5yr_heat4 = float((ay_max >= 4.0).sum())
                        prior_5yr_heat8 = float((ay_max >= 8.0).sum())
                        prior_5yr_cum_dhw = float(ay_max.sum())
                    else:
                        prior_5yr_heat4 = 0.0
                        prior_5yr_heat8 = 0.0
                        prior_5yr_cum_dhw = 0.0

            # 气旋精确对齐
            cyclone_wind_max = 0.0
            if rst is not None:
                ms = (rst["peak_date"] >= dt0) & (rst["peak_date"] <= dt1)
                if ms.any():
                    sub_s = rst.loc[ms]
                    if sub_s["wind_status"].ne("known").any() and not sub_s[sub_s["wind_status"].eq("known")]["wind_ms"].ge(17.5).any():
                        cyclone_wind_max = np.nan
                    else:
                        known_s = sub_s[sub_s["wind_status"].eq("known")]
                        cyclone_wind_max = float(known_s["wind_ms"].max()) if len(known_s) else 0.0

            # COTS 精确对齐（允许同航次 ±7 天）
            cots_max = np.nan
            if rct is not None:
                mc = (rct["survey_dt"] >= dt0 - pd.Timedelta(days=7)) & (rct["survey_dt"] <= dt1 + pd.Timedelta(days=7))
                if mc.any():
                    cots_max = float(rct.loc[mc, "cotsptow"].max())

            # 严格按南半球珊瑚礁生态年（7月–次年6月）计算起止年份，彻底消除 report_year 跨年错位
            yr0 = int(aims_year(dt0))
            yr1 = int(aims_year(dt1))
            hist = exp_lookup.loc[(rk, yr0)] if (rk, yr0) in exp_lookup.index else None

            early_end_ts = pd.Timestamp(r0["early_ref_end_dt"])
            post_early = int(dt1 > early_end_ts)
            dt_since_early = float((dt1 - early_end_ts).days / 365.25) if post_early else np.nan
            if post_early and rexp is not None:
                early_end_ay = int(aims_year(early_end_ts))
                sub_cum = rexp.loc[(rexp.index > early_end_ay) & (rexp.index <= yr1)]
                cum_dist_early = float(sub_cum["any_acute_disturbance"].sum())
                cum_heat_early = float(sub_cum["heat_mod"].fillna(0).sum())
            else:
                cum_dist_early = np.nan
                cum_heat_early = np.nan

            hc0, hc1 = float(r0["hc"]), float(r1["hc"])
            abs_loss = hc0 - hc1
            prop_loss = abs_loss / hc0 if hc0 > 0 else np.nan
            log_ratio = float(np.log((hc1 + 0.5) / (hc0 + 0.5)))

            rec = dict(
                reef_key=rk,
                nrm_region=r0["nrm_region"],
                shelf=r0.get("shelf", "Unknown"),
                latitude=r0["latitude"],
                longitude=r0["longitude"],
                survey_idx=i,
                non_overlap_pair=int(i % 2 == 0),
                dt0=dt0,
                dt1=dt1,
                yr0=yr0,
                yr1=yr1,
                dt_yr=float(dt_yr),
                hc0=hc0,
                hc1=hc1,
                dhc=hc1 - hc0,
                rate=(hc1 - hc0) / dt_yr,
                abs_loss=abs_loss,
                prop_loss=prop_loss,
                log_ratio=log_ratio,
                early_ref_hc=r0["early_ref_hc"],
                post_early_ref=post_early,
                dt_since_early_ref_yr=dt_since_early,
                cum_dist_since_early=cum_dist_early,
                cum_heat_since_early=cum_heat_early,
                above_early_ref1=int(hc1 >= r0["early_ref_hc"]) if post_early else np.nan,
                max_dhw=max_dhw,
                dhw_ge4_days=dhw_ge4_days,
                dhw_ge8_days=dhw_ge8_days,
                cyclone_wind_max=cyclone_wind_max,
                cyclone_exp=int(cyclone_wind_max >= 17.5) if pd.notna(cyclone_wind_max) else np.nan,
                cyclone_severe=int(cyclone_wind_max >= 33.0) if pd.notna(cyclone_wind_max) else np.nan,
                cots_max=cots_max,
                cots_observed=int(pd.notna(cots_max)),
                cots_incipient=int(cots_max >= 0.22) if pd.notna(cots_max) else np.nan,
                cots_outbreak=int(cots_max >= 1.0) if pd.notna(cots_max) else np.nan,
                prior_5yr_heat4=prior_5yr_heat4,
                prior_5yr_heat8=prior_5yr_heat8,
                prior_5yr_cyclone=float(hist["prior_5yr_cyclone"]) if hist is not None else np.nan,
                prior_5yr_cots_inc=float(hist["prior_5yr_cots_inc"]) if hist is not None else np.nan,
                prior_5yr_cots_out=float(hist["prior_5yr_cots_out"]) if hist is not None else np.nan,
                prior_5yr_any=float(hist["prior_5yr_any"]) if hist is not None else np.nan,
                prior_5yr_cum_dhw=prior_5yr_cum_dhw,
            )

            if is_photo:
                for t in TAXA_6:
                    t_low = t.lower()
                    v0 = float(r0[t]) if pd.notna(r0.get(t)) else np.nan
                    v1 = float(r1[t]) if pd.notna(r1.get(t)) else np.nan
                    rec[f"{t_low}0"] = v0
                    rec[f"{t_low}1"] = v1
                    rec[f"d{t_low}"] = v1 - v0 if (pd.notna(v0) and pd.notna(v1)) else np.nan
                    rec[f"{t_low}_share0"] = v0 / hc0 if (pd.notna(v0) and hc0 > 0) else np.nan
                    rec[f"{t_low}_share1"] = v1 / hc1 if (pd.notna(v1) and hc1 > 0) else np.nan

                rec["juv0"] = r0.get("juvenile_density", np.nan)
                rec["juv1"] = r1.get("juvenile_density", np.nan)
                rec["herb0"] = r0.get("herbivores_restricted", np.nan)
                rec["herb1"] = r1.get("herbivores_restricted", np.nan)
                rec["macro0"] = r0.get("macroalgae", np.nan)
                rec["macro1"] = r1.get("macroalgae", np.nan)
                rec["turf0"] = r0.get("turf_algae", np.nan)
                rec["turf1"] = r1.get("turf_algae", np.nan)
                rec["cca0"] = r0.get("coralline_algae", np.nan)
                rec["soft0"] = r0.get("soft_coral", np.nan)

                bc_early = np.nan
                if cref is not None:
                    e_vec, e_end = cref
                    c1 = np.array([r1.get(t, np.nan) for t in TAXA_6], dtype=float)
                    if dt1 > e_end and np.all(np.isfinite(c1)) and c1.sum() > 0 and e_vec.sum() > 0:
                        bc_early = float(braycurtis(np.sqrt(e_vec / e_vec.sum()), np.sqrt(c1 / c1.sum())))
                rec["bc_early"] = bc_early

            rows.append(rec)

    df = pd.DataFrame(rows).sort_values(["reef_key", "dt0"]).reset_index(drop=True)
    # 上一间隔覆盖与变化（仅限严格相邻间隔，避免跨 >4 年空窗跳接）
    prev_dt1 = df.groupby("reef_key")["dt1"].shift(1)
    is_adj = prev_dt1.notna() & (df["dt0"] == prev_dt1)
    df["prev_hc0"] = df.groupby("reef_key")["hc0"].shift(1).where(is_adj)
    df["prev_dhc"] = df.groupby("reef_key")["dhc"].shift(1).where(is_adj)
    df["prev_max_dhw"] = df.groupby("reef_key")["max_dhw"].shift(1).where(is_adj)
    df["prev_dt_yr"] = df.groupby("reef_key")["dt_yr"].shift(1).where(is_adj)
    if is_photo:
        df["prev_dacropora"] = df.groupby("reef_key")["dacropora"].shift(1).where(is_adj)
    return df


def build_disturbance_events(dhw_by_reef, storms_by_reef, cots_by_reef, reefs: list[str]) -> dict[str, dict[str, list[pd.Timestamp]]]:
    """为竞争风险恢复窗口预提取各礁区重度(DHW>=8/Cat3+>=33m/s/COTS>=1)与任意急性(DHW>=4/Cyc>=17.5/COTS>=0.22)扰动日期序列。"""
    out = {}
    for rk in reefs:
        sev_dates: list[pd.Timestamp] = []
        any_dates: list[pd.Timestamp] = []
        heat_dates: list[pd.Timestamp] = []

        rdhw = dhw_by_reef.get(rk)
        if rdhw is not None:
            # 按 AIMS 年取暖季峰值日，避免同一热浪多天重复记
            tmp = rdhw.copy()
            tmp["ay"] = tmp["date"].map(aims_year)
            for _, g in tmp.groupby("ay"):
                mx = g["DHW"].max()
                if mx >= 4.0:
                    pk = pd.Timestamp(g.loc[g["DHW"].idxmax(), "date"])
                    any_dates.append(pk)
                    heat_dates.append(pk)
                    if mx >= 8.0:
                        sev_dates.append(pk)

        rst = storms_by_reef.get(rk)
        if rst is not None:
            hits = rst[rst["wind_status"].eq("known") & rst["wind_ms"].ge(17.5)]
            for row in hits.itertuples():
                ts = pd.Timestamp(row.peak_date)
                any_dates.append(ts)
                if float(row.wind_ms) >= 33.0:
                    sev_dates.append(ts)

        rct = cots_by_reef.get(rk)
        if rct is not None:
            for row in rct.itertuples():
                if row.cotsptow >= 0.22:
                    ts = pd.Timestamp(row.survey_dt)
                    any_dates.append(ts)
                    if row.cotsptow >= 1.0:
                        sev_dates.append(ts)

        out[rk] = {"severe": sorted(sev_dates), "any": sorted(any_dates), "heat": sorted(heat_dates)}
    return out


def build_recovery_trajectories(
    surveys: pd.DataFrame,
    intervals: pd.DataFrame,
    dist_events: dict[str, dict[str, list[pd.Timestamp]]],
    min_abs_loss: float = 5.0,
    min_prop_loss: float = 0.20,
    tag: str = "primary",
) -> pd.DataFrame:
    """构建 5 年主评估窗内非重叠竞争风险恢复轨迹（随访边界对称截止于末次盖度调查，并保留末次调查后暴露敏感性口径）。"""
    rows = []
    n_dropped_no_followup = 0
    surv_by_reef = {rk: g.sort_values("survey_dt").reset_index(drop=True) for rk, g in surveys.groupby("reef_key")}

    for rk, g_iv in intervals.sort_values(["reef_key", "dt0"]).groupby("reef_key"):
        gs = surv_by_reef[rk]
        de = dist_events[rk]
        last_obs_dt = pd.Timestamp(gs["survey_dt"].max())
        decline_intervals = g_iv.loc[g_iv["dhc"] < 0, ["dt0", "dt1"]]
        severe_dates = set(de["severe"])
        window_blocked_until = pd.Timestamp("1900-01-01")

        # 筛选有效覆盖下降事件
        cands = g_iv[(g_iv["abs_loss"] >= min_abs_loss) & (g_iv["prop_loss"] >= min_prop_loss)]
        for ev in cands.itertuples():
            t_trough = pd.Timestamp(ev.dt1)
            if pd.Timestamp(ev.dt0) < window_blocked_until:
                continue

            post_surv = gs[gs["survey_dt"] > t_trough].reset_index(drop=True)
            if len(post_surv) == 0:
                n_dropped_no_followup += 1
                continue

            base_hc = float(ev.hc0)
            trough_hc = float(ev.hc1)
            early_hc = float(ev.early_ref_hc)
            joint_hc = max(base_hc, early_hc)
            trough_yr = int(ev.yr1)
            era = "1986-2015" if trough_yr <= 2015 else ("2016-2025" if trough_yr <= 2025 else "2026_partial")

            # 分别按“重度复合扰动”和“任意急性复合扰动”计算竞争风险终点
            res_dict = dict(
                reef_key=rk,
                nrm_region=ev.nrm_region,
                shelf=ev.shelf,
                definition=tag,
                era=era,
                baseline_dt=pd.Timestamp(ev.dt0),
                trough_dt=t_trough,
                baseline_yr=int(ev.yr0),
                trough_yr=trough_yr,
                baseline_hc=base_hc,
                trough_hc=trough_hc,
                abs_loss=float(ev.abs_loss),
                prop_loss=float(ev.prop_loss),
                early_ref_hc=early_hc,
                joint_ref_hc=joint_hc,
                is_early_deficit=int(base_hc < early_hc),
                trigger_dhw=float(ev.max_dhw) if pd.notna(ev.max_dhw) else np.nan,
                trigger_wind=float(ev.cyclone_wind_max) if pd.notna(ev.cyclone_wind_max) else np.nan,
                trigger_cots=float(ev.cots_max) if pd.notna(ev.cots_max) else np.nan,
            )

            # 1) 返回近期事件前基线
            ret_rows = post_surv[post_surv["hc"] >= base_hc]
            t_ret = pd.Timestamp(ret_rows.iloc[0]["survey_dt"]) if len(ret_rows) else pd.NaT
            ret_hc = float(ret_rows.iloc[0]["hc"]) if len(ret_rows) else np.nan

            for dtype in ["severe", "any", "heat"]:
                d_after_post = [d for d in de[dtype] if d > t_trough]
                d_after_obs = [d for d in d_after_post if d <= last_obs_dt]

                # 主口径：生态返回与暴露截断对称截止于末次盖度调查日期 last_obs_dt
                t_dist = d_after_obs[0] if d_after_obs else pd.NaT
                if pd.notna(t_ret) and (pd.isna(t_dist) or t_ret <= t_dist):
                    status = 1  # 返回成功
                    t_end = t_ret
                elif pd.notna(t_dist):
                    status = 2  # 被下一次复合扰动截断
                    t_end = t_dist
                else:
                    status = 0  # 右删失
                    t_end = last_obs_dt
                res_dict[f"status_base_{dtype}"] = status
                res_dict[f"time_base_{dtype}_yr"] = max(0.01, float((t_end - t_trough).days / 365.25))

                # 敏感性口径：允许末次盖度调查之后继续发生物理/COTS暴露截断
                t_dist_post = d_after_post[0] if d_after_post else pd.NaT
                if pd.notna(t_ret) and (pd.isna(t_dist_post) or t_ret <= t_dist_post):
                    st_post = 1
                    t_end_post = t_ret
                elif pd.notna(t_dist_post):
                    st_post = 2
                    t_end_post = t_dist_post
                else:
                    st_post = 0
                    t_end_post = last_obs_dt
                res_dict[f"status_base_{dtype}_post_obs"] = st_post
                res_dict[f"time_base_{dtype}_post_obs_yr"] = max(0.01, float((t_end_post - t_trough).days / 365.25))

                # 90 天静默缓冲敏感性口径（排除同季/同航次 90 天内疑似重复计入截断）
                if dtype == "any":
                    d_buf90 = [d for d in d_after_obs if d > t_trough + pd.Timedelta(days=90)]
                    t_dist_b90 = d_buf90[0] if d_buf90 else pd.NaT
                    if pd.notna(t_ret) and (pd.isna(t_dist_b90) or t_ret <= t_dist_b90):
                        st_b90, t_end_b90 = 1, t_ret
                    elif pd.notna(t_dist_b90):
                        st_b90, t_end_b90 = 2, t_dist_b90
                    else:
                        st_b90, t_end_b90 = 0, last_obs_dt
                    res_dict["status_base_any_buf90d"] = st_b90
                    res_dict["time_base_any_buf90d_yr"] = max(0.01, float((t_end_b90 - t_trough).days / 365.25))

            if tag == "primary":
                # 仅用低谷后的相邻调查确认非重度扰动伴随的净下降；重度事件保留原暴露定义。
                observed_declines = decline_intervals[decline_intervals["dt0"] >= t_trough]
                t_confirm = pd.NaT
                for date in de["any"]:
                    if date <= t_trough:
                        continue
                    if date > last_obs_dt or (pd.notna(t_ret) and date >= t_ret):
                        break
                    matching = observed_declines[
                        (observed_declines["dt0"] < date)
                        & (date <= observed_declines["dt1"])
                        & (observed_declines["dt1"] <= date + pd.Timedelta(days=400))
                    ]
                    if date in severe_dates or not matching.empty:
                        t_confirm = date
                        break
                if pd.notna(t_confirm):
                    status_bio, end_bio = 2, t_confirm
                elif pd.notna(t_ret):
                    status_bio, end_bio = 1, t_ret
                else:
                    status_bio, end_bio = 0, last_obs_dt
                res_dict["status_base_bio"] = status_bio
                res_dict["time_base_bio_yr"] = max(0.01, (end_bio - t_trough).days / 365.25)

            # 记录返回后随访与早期参照缺口
            res_dict["returned_anytime"] = int(pd.notna(t_ret))
            res_dict["return_dt"] = t_ret
            res_dict["return_hc"] = ret_hc
            res_dict["return_below_early_ref"] = int(ret_hc < early_hc) if (pd.notna(t_ret) and t_ret > pd.Timestamp(gs.head(3)["survey_dt"].max())) else np.nan
            res_dict["return_early_gap_pp"] = float(ret_hc - early_hc) if (pd.notna(t_ret) and t_ret > pd.Timestamp(gs.head(3)["survey_dt"].max())) else np.nan

            if pd.notna(t_ret):
                after_ret = post_surv[post_surv["survey_dt"] > t_ret]
                if len(after_ret):
                    nxt = after_ret.iloc[0]
                    t_nxt = pd.Timestamp(nxt["survey_dt"])
                    res_dict["has_post_return_followup"] = 1
                    res_dict["post_return_dt"] = t_nxt
                    res_dict["post_return_hc"] = float(nxt["hc"])
                    res_dict["maintained_baseline"] = int(float(nxt["hc"]) >= base_hc)
                    res_dict["post_return_dt_yr"] = float((t_nxt - t_ret).days / 365.25)
                    res_dict["post_return_had_any_dist"] = int(any(t_ret < d <= t_nxt for d in de["any"]))
                else:
                    res_dict["has_post_return_followup"] = 0
                    res_dict["post_return_dt"] = pd.NaT
                    res_dict["post_return_hc"] = np.nan
                    res_dict["maintained_baseline"] = np.nan
                    res_dict["post_return_dt_yr"] = np.nan
                    res_dict["post_return_had_any_dist"] = np.nan
            else:
                res_dict["has_post_return_followup"] = 0
                res_dict["post_return_dt"] = pd.NaT
                res_dict["post_return_hc"] = np.nan
                res_dict["maintained_baseline"] = np.nan
                res_dict["post_return_dt_yr"] = np.nan
                res_dict["post_return_had_any_dist"] = np.nan

            # 2) 达到早期历史参照（仅当低谷确实低于早期历史参照且晚于参照期）
            early_end = pd.Timestamp(gs.head(3)["survey_dt"].max())
            if t_trough > early_end and trough_hc < early_hc:
                ref_rows = post_surv[post_surv["hc"] >= early_hc]
                t_ref = pd.Timestamp(ref_rows.iloc[0]["survey_dt"]) if len(ref_rows) else pd.NaT
                for dtype in ["severe", "any"]:
                    d_after = [d for d in de[dtype] if t_trough < d <= last_obs_dt]
                    t_dist = d_after[0] if d_after else pd.NaT
                    if pd.notna(t_ref) and (pd.isna(t_dist) or t_ref <= t_dist):
                        st_r = 1
                        te_r = t_ref
                    elif pd.notna(t_dist):
                        st_r = 2
                        te_r = t_dist
                    else:
                        st_r = 0
                        te_r = last_obs_dt
                    res_dict[f"status_ref_{dtype}"] = st_r
                    res_dict[f"time_ref_{dtype}_yr"] = max(0.01, float((te_r - t_trough).days / 365.25))
            else:
                for dtype in ["severe", "any"]:
                    res_dict[f"status_ref_{dtype}"] = np.nan
                    res_dict[f"time_ref_{dtype}_yr"] = np.nan

            # 3) 严格嵌套联合参照目标 max(baseline_hc, early_ref_hc)：同时达到近期基线与早期历史健康参照
            if t_trough > early_end:
                jnt_rows = post_surv[post_surv["hc"] >= joint_hc]
                t_jnt = pd.Timestamp(jnt_rows.iloc[0]["survey_dt"]) if len(jnt_rows) else pd.NaT
                for dtype in ["severe", "any"]:
                    d_after_post = [d for d in de[dtype] if d > t_trough]
                    d_after = [d for d in d_after_post if d <= last_obs_dt]
                    t_dist = d_after[0] if d_after else pd.NaT
                    if pd.notna(t_jnt) and (pd.isna(t_dist) or t_jnt <= t_dist):
                        st_j = 1
                        te_j = t_jnt
                    elif pd.notna(t_dist):
                        st_j = 2
                        te_j = t_dist
                    else:
                        st_j = 0
                        te_j = last_obs_dt
                    res_dict[f"status_joint_{dtype}"] = st_j
                    res_dict[f"time_joint_{dtype}_yr"] = max(0.01, float((te_j - t_trough).days / 365.25))

                    t_dist_p = d_after_post[0] if d_after_post else pd.NaT
                    if pd.notna(t_jnt) and (pd.isna(t_dist_p) or t_jnt <= t_dist_p):
                        st_jp = 1
                        te_jp = t_jnt
                    elif pd.notna(t_dist_p):
                        st_jp = 2
                        te_jp = t_dist_p
                    else:
                        st_jp = 0
                        te_jp = last_obs_dt
                    res_dict[f"status_joint_{dtype}_post_obs"] = st_jp
                    res_dict[f"time_joint_{dtype}_post_obs_yr"] = max(0.01, float((te_jp - t_trough).days / 365.25))
            else:
                for dtype in ["severe", "any"]:
                    res_dict[f"status_joint_{dtype}"] = np.nan
                    res_dict[f"time_joint_{dtype}_yr"] = np.nan
                    res_dict[f"status_joint_{dtype}_post_obs"] = np.nan
                    res_dict[f"time_joint_{dtype}_post_obs_yr"] = np.nan

            # 5 年主评估窗内非重叠截止：直到返回或首次重度扰动或 5 年上限，下一轨迹才能起点
            d_sev = [d for d in de["severe"] if d > t_trough]
            stop_dt = min([d for d in [t_ret, d_sev[0] if d_sev else pd.NaT, t_trough + pd.DateOffset(years=5)] if pd.notna(d)])
            window_blocked_until = stop_dt
            rows.append(res_dict)

    out_df = pd.DataFrame(rows)
    out_df.attrs["n_dropped_no_followup"] = n_dropped_no_followup
    return out_df


def build_background_turnover(photo: pd.DataFrame, dhw_by_reef, storms_by_reef, cots_by_reef) -> pd.DataFrame:
    """无急性扰动且总硬珊瑚覆盖差 <= 5 pp 的同礁背景群落 Bray-Curtis 周转。"""
    rows = []
    for rk, g in photo.dropna(subset=TAXA_6).sort_values("survey_dt").groupby("reef_key"):
        g = g.reset_index(drop=True)
        rdhw = dhw_by_reef.get(rk)
        rst = storms_by_reef.get(rk)
        rct = cots_by_reef.get(rk)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                r0, r1 = g.iloc[i], g.iloc[j]
                dt0, dt1 = pd.Timestamp(r0["survey_dt"]), pd.Timestamp(r1["survey_dt"])
                dt_yr = (dt1 - dt0).days / 365.25
                if dt_yr > 5.0 or abs(float(r1["hc"]) - float(r0["hc"])) > 5.0:
                    continue
                if rdhw is not None:
                    m = (rdhw["date"] >= dt0) & (rdhw["date"] <= dt1)
                    if m.any() and rdhw.loc[m, "DHW"].max() >= 4.0:
                        continue
                if rst is not None:
                    ms = (rst["peak_date"] >= dt0) & (rst["peak_date"] <= dt1) & rst["wind_status"].eq("known") & rst["wind_ms"].ge(17.5)
                    if ms.any():
                        continue
                if rct is not None:
                    mc = (rct["survey_dt"] >= dt0) & (rct["survey_dt"] <= dt1) & rct["cotsptow"].ge(0.22)
                    if mc.any():
                        continue
                v0 = r0[TAXA_6].to_numpy(dtype=float)
                v1 = r1[TAXA_6].to_numpy(dtype=float)
                if v0.sum() > 0 and v1.sum() > 0:
                    bc = float(braycurtis(np.sqrt(v0 / v0.sum()), np.sqrt(v1 / v1.sum())))
                    rows.append({"reef_key": rk, "dt_yr": dt_yr, "bc_background": bc})
    return pd.DataFrame(rows)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    photo, comp_refs = add_early_reference(load_photo_surveys(), is_photo=True)
    manta, _ = add_early_reference(load_manta_surveys(), is_photo=False)
    save(photo, PROCESSED / "photo_surveys.csv")
    save(manta, PROCESSED / "manta_surveys.csv")

    cots = load_cots_surveys()
    storms = load_storms()
    dhw = load_noaa_daily_dhw()
    comp_exp = load_compound_exposure()

    dhw_by_reef = {rk: g[["date", "DHW"]].reset_index(drop=True) for rk, g in dhw.groupby("reef_key")}
    storms_by_reef = {rk: g.reset_index(drop=True) for rk, g in storms.groupby("reef_key")}
    cots_by_reef = {rk: g.reset_index(drop=True) for rk, g in cots.groupby("reef_key")}

    photo_iv = build_intervals(photo, dhw_by_reef, storms_by_reef, cots_by_reef, comp_exp, is_photo=True, comp_refs=comp_refs)
    manta_iv = build_intervals(manta, dhw_by_reef, storms_by_reef, cots_by_reef, comp_exp, is_photo=False)
    save(photo_iv, PROCESSED / "photo_intervals.csv")
    save(manta_iv, PROCESSED / "manta_intervals.csv")

    all_reefs = sorted(set(photo["reef_key"]) | set(manta["reef_key"]))
    dist_events = build_disturbance_events(dhw_by_reef, storms_by_reef, cots_by_reef, all_reefs)

    # 主定义 (>=5 pp & >=20%) 与敏感性定义 (>0 pp; >=10 pp)
    rec_photo_prim = build_recovery_trajectories(photo, photo_iv, dist_events, 5.0, 0.20, "primary")
    rec_photo = pd.concat(
        [
            rec_photo_prim,
            build_recovery_trajectories(photo, photo_iv, dist_events, 0.01, 0.0, "any_decline"),
            build_recovery_trajectories(photo, photo_iv, dist_events, 10.0, 0.0, "severe_10pp"),
        ],
        ignore_index=True,
    )
    rec_manta_prim = build_recovery_trajectories(manta, manta_iv, dist_events, 5.0, 0.20, "primary")
    rec_manta = pd.concat(
        [
            rec_manta_prim,
            build_recovery_trajectories(manta, manta_iv, dist_events, 0.01, 0.0, "any_decline"),
            build_recovery_trajectories(manta, manta_iv, dist_events, 10.0, 0.0, "severe_10pp"),
        ],
        ignore_index=True,
    )
    save(rec_photo, PROCESSED / "recovery_trajectories_photo.csv")
    save(rec_manta, PROCESSED / "recovery_trajectories_manta.csv")

    bg = build_background_turnover(photo, dhw_by_reef, storms_by_reef, cots_by_reef)
    save(bg, PROCESSED / "background_turnover.csv")

    summary = dict(
        photo_intervals=len(photo_iv),
        photo_interval_reefs=int(photo_iv["reef_key"].nunique()),
        manta_intervals=len(manta_iv),
        manta_interval_reefs=int(manta_iv["reef_key"].nunique()),
        photo_primary_trajectories=int((rec_photo["definition"] == "primary").sum()),
        manta_primary_trajectories=int((rec_manta["definition"] == "primary").sum()),
        photo_primary_dropped_no_followup=int(rec_photo_prim.attrs.get("n_dropped_no_followup", 0)),
        manta_primary_dropped_no_followup=int(rec_manta_prim.attrs.get("n_dropped_no_followup", 0)),
        background_turnover_pairs=len(bg),
    )
    json_dump(summary, AUDIT / "interval_trajectory_summary.json")
    print("双平台间隔与竞争风险轨迹重建完成:", summary, flush=True)


if __name__ == "__main__":
    main()
