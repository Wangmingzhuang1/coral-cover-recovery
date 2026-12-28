"""绘制 5 张主图与 5 张补充图（全英文、Times New Roman、逐图源数据）。"""
from __future__ import annotations

import importlib.util
import re
import sys

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from data_sources import (
    AUDIT,
    FIGURES,
    PROCESSED,
    ROOT,
    SEED,
    TABLES,
    load_compound_exposure,
    load_manta_surveys,
    load_photo_surveys,
)
from matplotlib.ticker import FixedLocator
from matplotlib.transforms import ScaledTranslation

from figure_helpers import (
    PALETTE,
    axes_at,
    export_figure,
    panel_label,
    restyle_legend,
    setup_rc,
    style_panel_axis,
)
from model_core import fit_twfe, reef_bootstrap_mean


def _cleanup_deprecated_figures() -> None:
    """清理重组为 5 主图 + 4 补充图后不再使用的废弃图件。"""
    for idx in (6, 7):
        for ext in ("png", "svg", "pdf", "jpg"):
            p = FIGURES / f"figure_{idx:02d}.{ext}"
            if p.exists():
                p.unlink()
        sp = TABLES / f"figure_{idx:02d}_source.csv"
        if sp.exists():
            sp.unlink()
    for idx in (6,):
        for ext in ("png", "svg", "pdf", "jpg"):
            p = FIGURES / f"si_figure_{idx:02d}.{ext}"
            if p.exists():
                p.unlink()
        sp = TABLES / f"si_figure_{idx:02d}_source.csv"
        if sp.exists():
            sp.unlink()

def figure1():
    spec = importlib.util.spec_from_file_location("study_map", ROOT / "scripts" / "07_generate_map_figure.py")
    maps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(maps)

    sites = maps.get_reef_map_data()
    comp = load_compound_exposure()
    comp = comp[comp["aims_year"] <= 2025].copy()
    photo = load_photo_surveys()
    s2 = pd.read_csv(TABLES / "table_S2.csv")
    rev = pd.read_csv(AUDIT / "revisit_interval_summary.csv")

    fig = plt.figure(figsize=(8.3, 6.55))
    fig.subplots_adjust(left=0.09, right=0.975, bottom=0.09, top=0.93)
    grid = fig.add_gridspec(3, 2, width_ratios=[0.95, 1.10], wspace=0.34, hspace=0.57)

    # Panel A: 144 LTMP reefs vertical north-up map (complete AIMS years 1986-2025)
    ax_a = fig.add_subplot(grid[:, 0], projection=ccrs.Mercator(central_longitude=148))
    maps.draw_map_panel(ax_a, sites, "severe_heat_years", "YlOrRd", "Severe heat years\n(DHW ≥ 8, 1986–2025)", "")
    panel_label(ax_a, "A", f"GBR LTMP network (n = {len(sites)} reefs)", x_offset_pt=-16, y_offset_pt=10)

    # Panel B: 40-yr annual incidence (1986-2025 complete ecological years)
    ax_b = fig.add_subplot(grid[0, 1])
    ann = comp.groupby("aims_year", as_index=False).agg(
        heat_mod=("heat_mod", lambda s: 100.0 * s.mean()),
        heat_sev=("heat_sev", lambda s: 100.0 * s.mean()),
        cyclone=("cyclone_exp", lambda s: 100.0 * s.mean()),
        cots=("cots_incipient", lambda s: 100.0 * s.mean()),
    )
    ax_b.plot(ann["aims_year"], ann["heat_mod"], color=PALETTE["gold"], lw=1.2, label="DHW ≥ 4")
    ax_b.plot(ann["aims_year"], ann["heat_sev"], color=PALETTE["crimson"], lw=1.4, label="DHW ≥ 8")
    ax_b.plot(ann["aims_year"], ann["cyclone"], color=PALETTE["blue"], lw=1.05, alpha=0.88, label="Cyclone ≥ 17.5 m/s")
    ax_b.plot(ann["aims_year"], ann["cots"], color=PALETTE["teal"], lw=1.05, ls="--", label="COTS ≥ 0.22/tow")
    ax_b.axvspan(2016, 2025.5, color=PALETTE["light_gray"], alpha=0.40, zorder=0)
    ax_b.text(2020.75, 99, "2016–2025", fontsize=5.3, color=PALETTE["slate"], ha="center", va="top")
    ax_b.set_xlim(1986, 2025.8)
    ax_b.set_ylim(-2, 108)
    ax_b.set_xticks([1990, 2000, 2010, 2020])
    ax_b.set_xlabel("AIMS ecological year")
    ax_b.set_ylabel("Exposed reefs (%)")
    ax_b.legend(frameon=False, fontsize=5.3, ncol=2, loc="upper left", handlelength=1.2, columnspacing=0.8)
    panel_label(ax_b, "B", "Annual disturbance exposure")

    # Panel C: Primary 92-reef fixed Photo-transect trajectory (1992-2025)
    ax_c = fig.add_subplot(grid[2, 1])
    yr_agg = photo.groupby("aims_year")["hc"].agg(["count", "mean", "std"]).reset_index()
    yr_agg = yr_agg[(yr_agg["count"] >= 10) & (yr_agg["aims_year"] <= 2025)].copy()
    se = yr_agg["std"] / np.sqrt(yr_agg["count"])
    ax_c.fill_between(yr_agg["aims_year"], yr_agg["mean"] - 1.96 * se, yr_agg["mean"] + 1.96 * se, color=PALETTE["vermilion"], alpha=0.18, lw=0)
    ax_c.plot(yr_agg["aims_year"], yr_agg["mean"], color=PALETTE["vermilion"], lw=1.45, label="Photo 9 m reef slope (92 reefs, ±95% CI)")
    ax_c.axvspan(2020, 2024, color=PALETTE["teal"], alpha=0.10, zorder=0)
    y24 = float(yr_agg[yr_agg["aims_year"] == 2024]["mean"].iloc[0])
    y25 = float(yr_agg[yr_agg["aims_year"] == 2025]["mean"].iloc[0])
    ax_c.annotate(
        "2024–25 decline",
        xy=(2024.55, 0.5 * (y24 + y25)),
        xytext=(2019.2, 16.5),
        arrowprops=dict(arrowstyle="->", lw=0.75, color="#333333"),
        fontsize=6.3,
        ha="center",
    )
    ax_c.set_xlim(1991, 2026)
    ax_c.set_ylim(10, 42)
    ax_c.set_xticks([1992, 2000, 2008, 2016, 2024])
    ax_c.set_xlabel("AIMS ecological year")
    ax_c.set_ylabel("Hard coral cover (%)")
    ax_c.legend(frameon=False, fontsize=5.8, loc="upper left")
    panel_label(ax_c, "D", "Hard coral cover (92 reefs)")

    # Panel D: Re-exposure jump (3-yr and 5-yr) + Mean revisit interval contraction
    ax_d = fig.add_subplot(grid[1, 1])
    sub_re = s2[s2["section"].isin(["3-Yr Re-Exposure", "5-Yr Re-Exposure"])].copy()
    sub_re["order_key"] = (
        sub_re["section"].map({"3-Yr Re-Exposure": 0, "5-Yr Re-Exposure": 2})
        + np.where(sub_re["metric"].str.startswith("Any"), 0, 1)
    )
    sub_re = sub_re.sort_values("order_key").reset_index(drop=True)
    x_pos = np.arange(len(sub_re))
    w = 0.34
    ax_d.bar(
        x_pos - w / 2,
        sub_re["rate_early"] * 100,
        width=w,
        color=PALETTE["blue"],
        label="1986–2015",
        yerr=[100 * (sub_re["rate_early"] - sub_re["early_ci_low"]), 100 * (sub_re["early_ci_high"] - sub_re["rate_early"])],
        error_kw=dict(lw=0.8, capsize=2),
    )
    ax_d.bar(
        x_pos + w / 2,
        sub_re["rate_late"] * 100,
        width=w,
        color=PALETTE["vermilion"],
        label="2016–2025",
        yerr=[100 * (sub_re["rate_late"] - sub_re["late_ci_low"]), 100 * (sub_re["late_ci_high"] - sub_re["rate_late"])],
        error_kw=dict(lw=0.8, capsize=2),
    )
    ri_any_e = rev[(rev["disturbance"] == "Any Acute Disturbance") & (rev["era"] == "1986-2015")]["mean_revisit_yr"].iloc[0]
    ri_any_l = rev[(rev["disturbance"] == "Any Acute Disturbance") & (rev["era"] == "2016-2025")]["mean_revisit_yr"].iloc[0]
    ri_sev_e = rev[(rev["disturbance"].str.startswith("Severe Disturbance")) & (rev["era"] == "1986-2015")]["mean_revisit_yr"].iloc[0]
    ri_sev_l = rev[(rev["disturbance"].str.startswith("Severe Disturbance")) & (rev["era"] == "2016-2025")]["mean_revisit_yr"].iloc[0]
    ax_d.text(
        0.99,
        1.03,
        f"Mean interval (yr)\nAny acute  {ri_any_e:.2f} → {ri_any_l:.2f}\nSevere only  {ri_sev_e:.2f} → {ri_sev_l:.2f}\n(Bars: unpaired eligible reefs)",
        transform=ax_d.transAxes,
        fontsize=7.0,
        va="top",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE["gray"], lw=0.4),
    )
    ax_d.set_xticks(x_pos, ["3-yr Any", "3-yr Sev.", "5-yr Any", "5-yr Sev."], fontsize=5.8)
    ax_d.set_ylim(0, 168)
    ax_d.set_yticks([0, 20, 40, 60, 80, 100])
    ax_d.set_ylabel("Re-disturbance (%)")
    ax_d.legend(frameon=False, fontsize=5.2, ncol=1, loc="upper left")
    panel_label(ax_d, "C", "Disturbance intervals shorten")

    src = pd.concat([sites.assign(record_type="reef_map"), ann.assign(record_type="annual_exposure"), sub_re.assign(record_type="reexposure"), yr_agg.assign(record_type="annual_cover"), rev.assign(record_type="revisit_interval")], ignore_index=True)
    fig.canvas.draw()
    fa, fb, fc_ax, fd = fig.axes
    fig.set_size_inches(7.9, 7.15)
    axes_at(fa, [.105, .490, .380, .445])
    fa.set_anchor("W")
    fig.canvas.draw()
    a_pos = fa.get_position()
    x_left = a_pos.x0
    w_left = a_pos.width
    axes_at(fd, [x_left, .095, w_left, .290])
    x_right_col = a_pos.x1 + 0.105
    w_right_col = 0.965 - x_right_col
    axes_at(fb, [x_right_col, .525, w_right_col, .410])
    axes_at(fc_ax, [x_right_col, .095, w_right_col, .290])
    for ax_i, ltr in ((fa, "A"), (fb, "B"), (fc_ax, "D"), (fd, "C")):
        style_panel_axis(ax_i, ltr)
    restyle_legend(fb, "upper left", (.022, .982), ncol=2, size=6.5)
    restyle_legend(fc_ax, "upper left", (.020, .986), size=6.7)
    restyle_legend(fd, "upper left", (.022, .978), size=6.5)
    decline_t = next(t for t in fc_ax.texts if t.get_text() == "2024–25 decline")
    decline_t.set_bbox(dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none"))
    note_t = next(t for t in fd.texts if t.get_text().startswith("Mean interval"))
    note_t.set_position((.99, .96))
    note_t.set_fontsize(6.2)
    note_t.set_horizontalalignment("right")
    note_t.set_bbox(None)
    fd.set_ylim(0, 146)
    fd.yaxis.set_major_locator(FixedLocator(range(0, 101, 20)))
    export_figure(fig, "figure_01", src)

def figure2():
    """Act 3: Time-ratio imbalance (Psi < 1), competing-risks closure & illustrative three-axis audit."""
    curves = pd.read_csv(AUDIT / "competing_risks_curves.csv")
    s4 = pd.read_csv(TABLES / "table_S8.csv")
    shift = pd.read_csv(AUDIT / "shifting_baseline_persistence.csv")
    rev = pd.read_csv(AUDIT / "revisit_interval_summary.csv")
    ri_any_l = float(rev[(rev["disturbance"] == "Any Acute Disturbance") & (rev["era"] == "2016-2025")]["mean_revisit_yr"].iloc[0])
    ri_sev_l = float(rev[(rev["disturbance"].str.startswith("Severe Disturbance")) & (rev["era"] == "2016-2025")]["mean_revisit_yr"].iloc[0])
    plat = "Photo (92 reefs)"
    med_dur = float(shift[(shift["platform"] == plat) & (shift["audit_type"] == "Observed Recovery Duration (yr)") & (shift["stratum"].str.startswith("Uninterrupted"))]["pct_or_rate"].iloc[0])

    fig = plt.figure(figsize=(8.3, 5.75))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.10, top=0.85, wspace=0.31, hspace=0.46)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.18, 0.86])

    handles_top, labels_top = [], []
    for idx, (targ, letter, title, show_ri_line) in enumerate([
        ("Recent Baseline | Any Acute Competing", "A", "All acute re-disturbance", True),
        ("Recent Baseline | Severe Competing", "B", "Severe re-disturbance only", False),
    ]):
        ax = fig.add_subplot(grid[0, idx])
        sub = curves[(curves["platform"] == plat) & (curves["target"] == targ)]
        for era, col in [("1986-2015", PALETTE["navy"]), ("2016-2025", PALETTE["vermilion"])]:
            e = sub[sub["era"] == era].sort_values("time_yr")
            if e.empty:
                continue
            ax.fill_between(e["time_yr"], e["cif_return_low"] * 100, e["cif_return_high"] * 100, color=col, alpha=0.14, lw=0, step="post")
            l1, = ax.plot(e["time_yr"], e["cif_return"] * 100, color=col, lw=1.5, ls="-", drawstyle="steps-post", label=f"{era}: Returned")
            l2, = ax.plot(e["time_yr"], e["cif_truncated"] * 100, color=col, lw=1.3, ls="--", drawstyle="steps-post", label=f"{era}: Interrupted")
            if idx == 0:
                handles_top.extend([l1, l2])
                labels_top.extend([f"{era}: Returned", f"{era}: Interrupted"])
        ax.plot([med_dur, med_dur], [0, 102], ls="-.", color=PALETTE["teal"], lw=1.0, zorder=3)
        if show_ri_line:
            ax.text(min(med_dur + 0.08, 4.18), 80, f"Fast Rec {med_dur:.2f}y", fontsize=5.3, color=PALETTE["teal"])
            ax.plot([ri_any_l, ri_any_l], [0, 102], ls=":", color=PALETTE["crimson"], lw=1.0, zorder=3)
            ax.text(0.03, 0.96, f"RI {ri_any_l:.2f} yr (Ψ = {ri_any_l/med_dur:.2f})", transform=ax.transAxes, fontsize=6.3, color=PALETTE["crimson"], va="top", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"), zorder=12)
        else:
            ax.text(med_dur - 0.12, 42, f"Fast Rec {med_dur:.2f}y", fontsize=5.3, color=PALETTE["teal"], ha="right")
            ax.text(
                0.05,
                0.92,
                f"Severe RI = {ri_sev_l:.2f} yr\nΨ = {ri_sev_l/med_dur:.2f}",
                transform=ax.transAxes,
                va="top",
                fontsize=5.2,
                color=PALETTE["crimson"],
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE["gray"], lw=0.4),
            )
        point = s4[(s4["platform"] == plat) & (s4["target"] == targ) & (s4["time_yr"] == 5)].iloc[0]
        cp_up = 100 * float(point["ret_late_cp_upper"])
        for metric, col, yoff in [("ret_early", PALETTE["navy"], 2), ("ret_late", PALETTE["vermilion"], 0)]:
            end = 100 * float(point[metric])
            ax.scatter(5, end, s=14, color=col, clip_on=False, zorder=6)
            lbl_txt = f"{end:.1f}%\n(≤{cp_up:.1f}% binomial ref.)" if (idx == 0 and metric == "ret_late") else f"{end:.1f}%"
            ax.annotate(lbl_txt, (5, end), xytext=(4, yoff), textcoords="offset points", ha="left", va="center", color=col, fontsize=5.5 if (idx == 0 and metric == "ret_late") else 6.0, weight="bold")
        ax.set_xlim(0.5, 6.12 if idx == 0 else 5.65)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_ylim(-8.0, 106)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("Years since post-decline survey")
        ax.set_ylabel("Cumulative incidence (%)")
        panel_label(ax, letter, title)
    fig.legend(handles_top, labels_top, frameon=False, fontsize=6.1, ncol=4, loc="upper center", bbox_to_anchor=(0.53, 0.975))

    # Panel C: Nested Joint Target (Recent Baseline & Early Historical Ref) by Acute vs Severe Competing Risks
    ax_c = fig.add_subplot(grid[1, :])
    sub_ref = s4[(s4["platform"] == plat) & (s4["target"].str.startswith("Joint Target"))].copy()
    sub_ref["comp_short"] = np.where(sub_ref["target"].str.contains("Any Acute"), "Any acute", "Severe only")
    sub_ref["order"] = np.where(sub_ref["comp_short"] == "Any acute", 0, 2) + np.where(sub_ref["time_yr"] == 3, 0, 1)
    sub_ref = sub_ref.sort_values("order").reset_index(drop=True)
    sub_ref["lbl"] = sub_ref["comp_short"] + "\n" + sub_ref["time_yr"].astype(int).astype(str) + "-yr"
    x = np.arange(len(sub_ref))
    w = 0.20
    def _ci_yerr(est, lo, hi):
        lo_err = np.maximum(0.0, (est - lo) * 100.0)
        hi_err = np.maximum(0.0, (hi - est) * 100.0)
        return [lo_err, hi_err]
    ax_c.bar(
        x - 1.5 * w, sub_ref["ret_early"] * 100, width=w, color=PALETTE["navy"], edgecolor=PALETTE["navy"], lw=0.6,
        label="1986–2015: Returned",
        yerr=_ci_yerr(sub_ref["ret_early"], sub_ref["ret_early_low"], sub_ref["ret_early_high"]),
        error_kw=dict(lw=0.75, capsize=1.8, ecolor="#1a1a1a"),
    )
    ax_c.bar(x - 0.5 * w, sub_ref["ret_late"] * 100, width=w, color=PALETTE["vermilion"], edgecolor=PALETTE["vermilion"], lw=0.6, label="2016–2025: Returned")
    ax_c.bar(
        x + 0.5 * w, sub_ref["trn_early"] * 100, width=w, color="#D4DCE8", edgecolor=PALETTE["navy"], hatch="////", lw=0.6,
        label="1986–2015: Interrupted",
        yerr=_ci_yerr(sub_ref["trn_early"], sub_ref["trn_early_low"], sub_ref["trn_early_high"]),
        error_kw=dict(lw=0.75, capsize=1.8, ecolor="#1a1a1a"),
    )
    trn_late_yerr = _ci_yerr(sub_ref["trn_late"], sub_ref["trn_late_low"], sub_ref["trn_late_high"])
    ax_c.bar(
        x + 1.5 * w, sub_ref["trn_late"] * 100, width=w, color="#F9DDD0", edgecolor=PALETTE["vermilion"], hatch="////", lw=0.6,
        label="2016–2025: Interrupted",
        yerr=trn_late_yerr,
        error_kw=dict(lw=0.75, capsize=1.8, ecolor="#1a1a1a"),
    )
    for gi in range(len(sub_ref)):
        for field, hi_field, xoffset, col in [
            ("ret_early", "ret_early_high", -1.5, PALETTE["navy"]),
            ("ret_late", "ret_late_high", -0.5, PALETTE["vermilion"]),
        ]:
            yval = 100 * float(sub_ref.iloc[gi][field])
            ytop = max(yval, 100 * float(sub_ref.iloc[gi][hi_field]))
            ax_c.annotate(f"{yval:.1f}%", (x[gi] + xoffset * w, ytop), xytext=(0, 3), textcoords="offset points", ha="center", color=col, fontsize=6.0, weight="bold")
    ax_c.set_xticks(x, sub_ref["lbl"], fontsize=7.0)
    ax_c.set_ylim(0, 108)
    ax_c.set_yticks(np.arange(0, 101, 20))
    ax_c.set_ylabel("Cumulative incidence (%)")
    ax_c.legend(frameon=False, fontsize=5.4, ncol=4, loc="upper left")
    panel_label(ax_c, "C", "Return to both event and early cover references")

    src_out = pd.concat([curves.assign(record_type="cif_curve"), s4.assign(record_type="cif_comparison"),
                         shift.assign(record_type="recovery_duration"), rev.assign(record_type="revisit_interval")],
                        ignore_index=True)
    fig.canvas.draw()
    fa, fb, fc_ax = fig.axes
    axes_at(fa, [.090, .545, .395, .345])
    axes_at(fb, [.575, .545, .390, .345])
    top = fig.legends[0]
    top.set_bbox_to_anchor((.528, .972))
    for txt in top.get_texts():
        txt.set_fontsize(7.0)
    axes_at(fc_ax, [.090, .105, .875, .310])
    restyle_legend(fc_ax, "upper right", (.985, .965), ncol=2, size=6.5)
    for ax_i, ltr in ((fa, "A"), (fb, "B"), (fc_ax, "C")):
        style_panel_axis(ax_i, ltr)
    for ax_i in (fa, fb):
        for txt in ax_i.texts:
            if "Rec " in txt.get_text():
                txt.set_fontsize(6.2)
    for txt in fb.texts:
        if "Severe RI" in txt.get_text():
            txt.set_fontsize(6.2)
            txt.set_bbox(None)
    export_figure(fig, "figure_02", src_out)

def figure3_annual_input():
    """Keep only the annual model-cell values used for the Fig. 3D frequency check."""
    from data_sources import RAW
    full = RAW / "cmip6_global_reef_annual.csv.gz"
    subset = PROCESSED / "figure_03_dhw_annual.csv.gz"
    columns = ["model", "ssp", "year", "cell_id", "dhw_eq"]
    # Full pipeline refreshes the portable subset. An extracted archive needs only the subset.
    df = pd.read_csv(full if full.exists() else subset, usecols=columns)
    keep = ((df.ssp == "historical") & df.year.between(1986, 2014)) | (
        (df.ssp == "ssp245") & df.year.between(2015, 2100)
    )
    annual = df.loc[keep, columns].copy()
    if annual.isna().any().any() or annual.duplicated(["model", "year", "cell_id"]).any():
        raise ValueError("Missing or duplicate model-year-cell values for Fig. 3D")
    if full.exists():
        subset.parent.mkdir(parents=True, exist_ok=True)
        annual.to_csv(subset, index=False, lineterminator="\n",
                      compression={"method": "gzip", "mtime": 0})
    return annual


def figure3():
    """Act 4: 21st-century global Psi < 1 imbalance, rolling 4-yr recovery opportunity, ASB detection lag & threshold spectrum."""
    cell_df = pd.read_csv(AUDIT / "cmip6_global_cell_summary.csv")
    cm_ts = pd.read_csv(PROCESSED / "cmip6_window_closure.csv")
    s10 = pd.read_csv(TABLES / "table_S10.csv")
    cross_df = pd.read_csv(AUDIT / "cmip6_model_crossing_years.csv")
    # Compute 1-in-5 yr (lambda_8 >= 0.20 yr^-1) global crossing directly from calibrated annual CMIP6 records
    import run_cmip6_projection as rcp
    cal_df = pd.read_csv(AUDIT / "cmip6_calibration_check.csv")
    cal_t8 = {r["model"]: float(r["t8_dhw_eq"]) for _, r in cal_df.iterrows() if str(r["check_type"]).startswith("Per-ESM")}
    cm_ann = figure3_annual_input()
    if set(cm_ann.model) != set(cal_t8) or not np.isfinite(list(cal_t8.values())).all():
        raise ValueError("Fig. 3D model IDs and calibration thresholds do not match")
    cm_ann["h8"] = (cm_ann["dhw_eq"] >= cm_ann["model"].map(cal_t8)).astype(float)
    yrs_1in5 = []
    for mdl in sorted(cal_t8):
        sub_m = cm_ann[cm_ann["model"] == mdl]
        piv8 = sub_m.pivot(index="year", columns="cell_id", values="h8").sort_index()
        yrs_m = piv8.index.to_numpy(dtype=int)
        if piv8.isna().any().any() or not np.array_equal(yrs_m, np.arange(1986, 2101)):
            raise ValueError(f"Incomplete model-cell series for {mdl}")
        p8_m = rcp.causal_gaussian_smooth_matrix(yrs_m, piv8.to_numpy(dtype=float), sigma=5.0)
        idx_m = np.where((yrs_m >= 2015) & (yrs_m <= 2100))[0]
        sh_m = (p8_m[idx_m] >= 0.20).mean(axis=1)
        yrs_1in5.append(rcp.first_cross_year(yrs_m[idx_m], sh_m, 0.50))
    arr_1in5 = np.asarray(yrs_1in5, dtype=float)
    paired = cross_df.loc[(cross_df["basin"] == "Global (All Reefs)") &
                          (cross_df["ssp"] == "SSP2-4.5")].set_index("model")
    audit = paired.loc[sorted(cal_t8), ["yr50_sev_fast_close"]].copy()
    audit["yr50_sev_1in5"] = arr_1in5
    audit["lead_before_fast_yr"] = audit.yr50_sev_fast_close - audit.yr50_sev_1in5
    audit.to_csv(AUDIT / "figure_03_1in5_by_model.csv", float_format="%.15g")
    yr_1in5_med, yr_1in5_lo, yr_1in5_hi = float(np.median(arr_1in5)), float(np.quantile(arr_1in5, 0.25)), float(np.quantile(arr_1in5, 0.75))

    fig = plt.figure(figsize=(8.3, 7.65))
    fig.subplots_adjust(left=0.12, right=0.965, bottom=0.08, top=0.935, wspace=0.70, hspace=0.54)
    grid = fig.add_gridspec(3, 2, height_ratios=[1.10, 1, 1.04])

    # Panel A: Global Map of Median Year Crossing Psi < 1 (RI_8 < 4.09 yr) under SSP2-4.5
    ax_a = fig.add_subplot(grid[0, :], projection=ccrs.PlateCarree(central_longitude=160))
    ax_a.set_facecolor("#eef5f8")
    ax_a.set_extent([-175, 176, -35, 38], crs=ccrs.PlateCarree(central_longitude=160))
    # Use the same Natural Earth 1:110 million land layer offline, without a Cartopy cache.
    from cartopy.io.shapereader import Reader
    land = ROOT / "data/cartopy/shapefiles/natural_earth/physical/ne_110m_land.shp"
    ax_a.add_geometries(Reader(land).geometries(), ccrs.PlateCarree(),
                        facecolor="#e7ebe3", edgecolor="#6e6e6e", linewidth=0.35, zorder=1)
    c245 = cell_df[cell_df["ssp"] == "SSP2-4.5"].copy()
    open_c = c245[c245["yr_sev_fast_close_med"].isna()]
    clos_c = c245[c245["yr_sev_fast_close_med"].notna()]
    if not open_c.empty:
        ax_a.scatter(open_c["lon"], open_c["lat"], color=PALETTE["teal"], s=14, edgecolors="#222222", linewidths=0.2, transform=ccrs.PlateCarree(), zorder=3)
    sc_a = ax_a.scatter(
        clos_c["lon"],
        clos_c["lat"],
        c=clos_c["yr_sev_fast_close_med"],
        cmap="YlOrRd_r",
        vmin=2015,
        vmax=2060,
        s=15,
        edgecolors="#222222",
        linewidths=0.2,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )
    cb_a = fig.colorbar(sc_a, ax=ax_a, orientation="horizontal", pad=0.09, fraction=0.065, aspect=48)
    cb_a.set_label("Median first year with severe heat interval < 4.09 yr", fontsize=6.0)
    cb_a.ax.tick_params(labelsize=5.8)
    gl_a = ax_a.gridlines(draw_labels=True, linewidth=0.3, color="#b0bec5", alpha=0.55, linestyle=":", xlocs=[60, 120, 180, -120, -60], ylocs=[-30, 0, 30])
    gl_a.top_labels = False
    gl_a.right_labels = False
    gl_a.xlabel_style = {"size": 5.6, "color": "#333333"}
    gl_a.ylabel_style = {"size": 5.6, "color": "#333333"}
    panel_label(ax_a, "A", "First year of recovery imbalance (SSP2-4.5)")

    # Panel B: Global Multi-ESM Psi < 1 Share, 4-Yr Bleaching-Free Opportunity P(4-yr free), & Near-Annual Severe Bleaching (p8 >= 0.80)
    ax_b = fig.add_subplot(grid[2, 0])
    gl_ts = cm_ts[(cm_ts["scale"] == "Global_CMIP6_1deg") & (cm_ts["basin"] == "Global (All Reefs)")].copy()
    ssp_cfg = [
        ("SSP1-2.6", PALETTE["blue"], "SSP1-2.6 (Ψ<1)", 1.25, 0.11),
        ("SSP2-4.5", "#D55E00", "SSP2-4.5 (Ψ<1)", 1.80, 0.17),
        ("SSP5-8.5", "#7A0019", "SSP5-8.5 (Ψ<1)", 1.35, 0.10),
    ]
    for ssp_k, col_k, lbl_k, lw_k, alpha_k in ssp_cfg:
        sub = gl_ts[gl_ts["ssp"] == ssp_k]
        agg = sub.groupby("year")["pct_sev_fast_close"].agg(med="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75)).reset_index()
        ax_b.fill_between(agg["year"], agg["q25"], agg["q75"], color=col_k, alpha=alpha_k, lw=0)
        ax_b.plot(agg["year"], agg["med"], color=col_k, lw=lw_k, label=lbl_k, zorder=4 if ssp_k == "SSP2-4.5" else 3)
    sub245 = gl_ts[gl_ts["ssp"] == "SSP2-4.5"]
    asb = sub245.groupby("year")["pct_sev_asb"].median().reset_index()
    ax_b.plot(asb["year"], asb["pct_sev_asb"], color="#111111", lw=1.35, ls="--", label="Near-annual (SSP2-4.5)", zorder=5)
    f4_opp = sub245.groupby("year")["pct_free4_opportunity"].agg(med="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75)).reset_index()
    ax_b.fill_between(f4_opp["year"], f4_opp["q25"], f4_opp["q75"], color=PALETTE["teal"], alpha=0.13, lw=0)
    ax_b.plot(f4_opp["year"], f4_opp["med"], color=PALETTE["teal"], lw=1.55, ls="-.", label="4 yr free of severe heat (SSP2-4.5)", zorder=6)
    ax_b.axhline(50.0, ls=":", color=PALETTE["slate"], lw=0.8)
    ax_b.set_xlim(2015, 2100)
    ax_b.set_ylim(0, 105)
    ax_b.set_xlabel("Projection year")
    ax_b.set_ylabel("Reef cell share or window probability (%)")
    ax_b.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=4.8, loc="center right", bbox_to_anchor=(0.99, 0.30))
    panel_label(ax_b, "C", "Recovery opportunity through 2100", x_offset_pt=-22.0, y_offset_pt=12.0)

    # Panel C: Multi-Basin SSP2-4.5 Milestones (Struct Lock -> Fast Close -> Near-Annual p8 >= 0.80)
    ax_c = fig.add_subplot(grid[1, :])
    basins_c = [
        ("Global (All Reefs)", "Global (All reefs)"),
        ("Tropical Atlantic", "Tropical Atlantic"),
        ("Western Indo-Pacific", "Western Indo-Pac."),
        ("Central Indo-Pacific (excl. GBR)", "Central Indo-Pac."),
        ("Eastern Indo-Pacific & TEP", "Eastern Indo-Pac."),
        ("Great Barrier Reef", "Great Barrier Reef"),
    ]
    s245 = s10[(s10["scale"] == "Global_CMIP6_1deg") & (s10["ssp"] == "SSP2-4.5")].copy()
    yc = np.arange(len(basins_c))[::-1]

    def _s10_yr(bk: str, mname: str) -> tuple[float, float, float]:
        sub_m = s245[(s245["basin"] == bk) & (s245["metric"] == mname)]
        if len(sub_m) == 0:
            return np.nan, np.nan, np.nan
        r = sub_m.iloc[0]
        return float(r["median"]), float(r["iqr_low"]), float(r["iqr_high"])

    for yi, (bk, _) in zip(yc, basins_c):
        y_lock, _, _ = _s10_yr(bk, "50% Reefs Severe Bleaching Structural Lockout Year (RI_8 < 10.0 yr)")
        y_fast, _, _ = _s10_yr(bk, "50% Reefs Severe Bleaching Fast Closure Year (RI_8 < 4.09 yr)")
        y_asb, _, y_asb_hi = _s10_yr(bk, "50% Reefs Near-Annual Severe Heat Exposure Year (lambda_8 >= 0.80 yr^-1)")
        lead_med, _, _ = _s10_yr(bk, "Lead Time of Fast Closure Over Near-Annual Severe Heat Exposure (yr)")
        if np.isfinite(y_lock) and np.isfinite(y_fast):
            ax_c.plot([y_lock, y_fast], [yi, yi], color=PALETTE["gold"], lw=3.0, alpha=0.85, zorder=2)
        if np.isfinite(y_fast):
            asb_end = y_asb if np.isfinite(y_asb) else (y_asb_hi if np.isfinite(y_asb_hi) else 2100.0)
            ax_c.plot([y_fast, min(asb_end, 2100.0)], [yi, yi], color=PALETTE["navy"], lw=1.55, ls="--", alpha=0.75, zorder=2)
        if np.isfinite(y_lock):
            ax_c.plot(y_lock, yi, "s", color=PALETTE["gold"], mec="#222222", mew=0.4, ms=4.7, zorder=4, label=r"Slow ($\mathrm{RI}_{8}$ < 10 yr)" if yi == yc[0] else "")
        if np.isfinite(y_fast):
            ax_c.plot(y_fast, yi, "o", color=PALETTE["vermilion"], mec="#222222", mew=0.4, ms=4.9, zorder=5, label="Fast return (4.09 yr)" if yi == yc[0] else "")
        if np.isfinite(y_asb):
            ax_c.plot(y_asb, yi, "^", color=PALETTE["navy"], mec="#222222", mew=0.4, ms=4.9, zorder=4, label="Near-annual (λ₈ ≥ 0.80)" if yi == yc[0] else "")
            if np.isfinite(lead_med):
                if bk == "Global (All Reefs)":
                    y_fast_lbl = f"{y_fast:.1f}".rstrip("0").rstrip(".")
                    y_asb_lbl = f"{y_asb:.1f}".rstrip("0").rstrip(".")
                    ax_c.annotate(y_fast_lbl, (y_fast, yi), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", fontsize=7.1, color=PALETTE["crimson"], weight="bold")
                    ax_c.annotate(y_asb_lbl, (y_asb, yi), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", fontsize=7.1, color=PALETTE["navy"], weight="bold")
                # Check whether either central rank of the 8 sorted model leads is right-censored
                g_m = cross_df[(cross_df["scale"] == "Global_CMIP6_1deg") & (cross_df["ssp"] == "SSP2-4.5") & (cross_df["basin"] == bk)]
                lead_pairs = sorted(
                    (((2101.0 - float(r["yr50_sev_fast_close"])) if pd.isna(r["yr50_asb"]) else (float(r["yr50_asb"]) - float(r["yr50_sev_fast_close"])), pd.isna(r["yr50_asb"]))
                     for _, r in g_m.iterrows()),
                    key=lambda x: x[0],
                )
                mid_censored = len(lead_pairs) == 8 and (lead_pairs[3][1] or lead_pairs[4][1])
                lead_val_str = f"{lead_med:g}"
                lead_txt = f"≥{lead_val_str} yr" if mid_censored else f"{lead_val_str} yr"
                ax_c.text(2107, yi, lead_txt, va="center", ha="right", fontsize=7 if yi == yc[0] else 6, color=PALETTE["navy"], fontweight="bold")
        elif np.isfinite(y_fast):
            ax_c.plot(2100.0, yi, ">", color=PALETTE["navy"], ms=4.5, zorder=4)
            ax_c.text(2098.0, yi + 0.16, ">2100", va="bottom", ha="right", fontsize=5.0, color=PALETTE["navy"], fontweight="bold")
    ax_c.set_yticks(yc, [lbl for _, lbl in basins_c], fontsize=5.9)
    ax_c.set_xlim(2012, 2107)
    ax_c.set_ylim(-0.65, 7.1)
    ax_c.text(2107, 6.0, "Model-paired lead", ha="right", va="center", fontsize=6.6, color=PALETTE["navy"], weight="bold")
    ax_c.set_xlabel("Median year when half of reef cells cross each threshold")
    ax_c.legend(frameon=False, fontsize=6.5, loc="upper center", ncol=3, columnspacing=0.45, handletextpad=0.22)
    panel_label(ax_c, "B", "Recovery imbalance precedes near-annual exposure (SSP2-4.5)")

    # Panel D: Global SSP2-4.5 Recovery-Duration & Physical Exposure Threshold Spectrum
    ax_d = fig.add_subplot(grid[2, 1])
    spec_rows = [
        ("50% Reefs Severe Bleaching Structural Lockout Year (RI_8 < 10.0 yr)", "Slow structural (10.0 yr)", PALETTE["gold"], "o"),
        ("50% Reefs Severe Bleaching 8-Yr Recovery Closure Year (RI_8 < 8.0 yr)", "Slow recovery (8.0 yr)", PALETTE["gold"], "o"),
        ("50% Reefs Severe Bleaching Full-Cycle Closure Year (RI_8 < 6.23 yr)", "All returns (6.23 yr)", PALETTE["vermilion"], "o"),
        ("__1IN5__", "1-in-5 yr (λ₈ ≥ 0.20)", PALETTE["slate"], "D"),
        ("50% Reefs Severe Bleaching Fast Closure Year (RI_8 < 4.09 yr)", "Fast return (4.09 yr)", PALETTE["crimson"], "o"),
        ("50% Reefs Severe Bleaching 3-Yr Reproductive Window Closure Year (RI_8 < 3.0 yr)", "Fast sensitivity (3.0 yr)", PALETTE["blue"], "o"),
        ("50% Reefs High-Frequency 2-in-5-Yr Severe Heat Year (lambda_8 >= 0.40 yr^-1)", "2-in-5 yr (λ₈ ≥ 0.40)", PALETTE["slate"], "D"),
        ("50% Reefs Near-Annual Severe Heat Exposure Year (lambda_8 >= 0.80 yr^-1)", "Near-annual (λ₈ ≥ 0.80)", PALETTE["navy"], "^"),
    ]
    yd2 = np.arange(len(spec_rows))[::-1]
    for yi, (mname, lbl, col, mk) in zip(yd2, spec_rows):
        if mname == "__1IN5__":
            med, lo, hi = yr_1in5_med, yr_1in5_lo, yr_1in5_hi
        else:
            med, lo, hi = _s10_yr("Global (All Reefs)", mname)
        if np.isfinite(med):
            ax_d.errorbar(med, yi, xerr=[[med - lo], [hi - med]], fmt=mk, color=col, ms=4.5, capsize=2.0, lw=1.35)
            ax_d.text(hi + 1.5, yi, f"{med:.1f}".rstrip("0").rstrip("."), va="center", fontsize=5.5, color=col, fontweight="bold")
    ax_d.set_yticks(yd2, [lbl for _, lbl, _, _ in spec_rows], fontsize=5.8)
    ax_d.set_xlim(2020, 2102)
    ax_d.set_ylim(-0.6, len(spec_rows) - 0.3)
    ax_d.set_xlabel("50% global crossing year (SSP2-4.5)")
    panel_label(ax_d, "D", "Recovery and exposure thresholds (SSP2-4.5)", x_offset_pt=-22.0, y_offset_pt=12.0)

    one_in_five_df = pd.DataFrame([dict(scale="Global_CMIP6_1deg", basin="Global (All Reefs)", ssp="SSP2-4.5", metric="50% Reefs 1-in-5-Yr Severe Heat Year (lambda_8 >= 0.20 yr^-1)", n_models=len(arr_1in5), median=yr_1in5_med, iqr_low=yr_1in5_lo, iqr_high=yr_1in5_hi, record_type="global_summary")])
    src_out = pd.concat([cell_df.assign(record_type="cell_map"), s10[s10["scale"] == "Global_CMIP6_1deg"].assign(record_type="global_summary"), one_in_five_df, gl_ts.assign(record_type="global_timeseries")], ignore_index=True)
    fig.canvas.draw()
    fa, ac, fb, fc_ax, fd = fig.axes
    axes_at(fa, [.145, .714, .820, .227])
    fa.set_anchor("W")
    fig.canvas.draw()
    ap = fa.get_position()
    cb_w = (ap.x1 - ap.x0) * 0.74
    axes_at(ac, [ap.x0 + (ap.x1 - ap.x0 - cb_w) / 2, .695, cb_w, .016])
    axes_at(fc_ax, [ap.x0, .416, ap.x1 - ap.x0, .194])
    axes_at(fb, [ap.x0, .120, .330, .213])
    axes_at(fd, [.635, .120, ap.x1 - .635, .213])
    for ax_i, ltr in ((fa, "A"), (fc_ax, "B"), (fb, "C"), (fd, "D")):
        style_panel_axis(ax_i, ltr)
    ac.tick_params(labelsize=6.7)
    ac.xaxis.label.set_fontsize(7)
    restyle_legend(fc_ax, "upper center", (.49, 1.05), ncol=3, size=6.8)
    restyle_legend(fb, "upper left", (-.02, -.272), ncol=2, size=5.95)
    for ax_i in (fb, fd):
        ax_i.set_xticks([2020, 2040, 2060, 2080, 2100])
    export_figure(fig, "figure_03", src_out)

def figure4():
    """Act 1: Loss-side illusion — Stock ceiling, anti-RTM steepening, rank inversion & global detection-limit masking."""
    photo_iv = pd.read_csv(PROCESSED / "photo_intervals.csv")
    s3 = pd.read_csv(TABLES / "table_S3.csv")
    s9 = pd.read_csv(TABLES / "table_S5.csv")

    fig = plt.figure(figsize=(8.3, 6.38))
    fig.subplots_adjust(left=0.18, right=0.96, bottom=0.11, top=0.92, wspace=0.57, hspace=0.51)
    grid = fig.add_gridspec(2, 2)

    # Panel A: Baseline ceiling & Anti-RTM slope steepening (DHW < 4 vs DHW >= 8)
    ax_a = fig.add_subplot(grid[0, 0])
    ph = photo_iv[photo_iv["max_dhw"] >= 4.0].dropna(subset=["hc0", "abs_loss", "max_dhw"]).copy()
    ph_low = photo_iv[photo_iv["max_dhw"] < 4.0].dropna(subset=["hc0", "abs_loss"]).copy()
    ph_sev = ph[ph["max_dhw"] >= 8.0].copy()
    sc = ax_a.scatter(ph["hc0"], ph["abs_loss"], c=ph["max_dhw"], cmap="YlOrRd", s=13, alpha=0.82, edgecolors="#222222", linewidths=0.2)
    mx = ph["hc0"].max() * 1.03
    ax_a.plot([0, mx], [0, mx], ls=":", color="#333333", lw=0.9, label="1:1 ceiling")
    for sub_l, col_l, lbl_l, ls_l in [(ph_low, PALETTE["navy"], "Slope DHW < 4", "--"), (ph_sev, PALETTE["crimson"], "Slope DHW ≥ 8", "-")]:
        m_fit = sm.OLS(sub_l["abs_loss"], sm.add_constant(sub_l["hc0"])).fit()
        xg = np.linspace(sub_l["hc0"].min(), sub_l["hc0"].max(), 40)
        ax_a.plot(xg, m_fit.params["const"] + m_fit.params["hc0"] * xg, color=col_l, ls=ls_l, lw=1.4, label=f"{lbl_l} ({m_fit.params['hc0']:.2f})")
    rtm_row = s3[(s3["platform"].str.startswith("Photo")) & (s3["outcome"] == "abs_loss") & (s3["term"] == "hc0_x_dhw")].iloc[0]
    ax_a.text(
        0.97,
        0.04,
        f"Cover × DHW: β = +{rtm_row['beta']:.4f} (P = {rtm_row['p']:.3f})",
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.6,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=PALETTE["gray"], lw=0.45, alpha=0.92),
    )
    ax_a.axhline(0, color=PALETTE["gray"], lw=0.7, ls="--")
    ax_a.set_ylim(-21, 78)
    ax_a.set_xlabel("Pre-interval hard coral cover (%)")
    ax_a.set_ylabel("Absolute cover loss (p.p.)")
    ax_a.legend(frameon=False, fontsize=5.7, loc="upper left")
    cb = fig.colorbar(sc, ax=ax_a, pad=0.02, fraction=0.045)
    cb.set_label("Max DHW (°C-weeks)", fontsize=6.4)
    cb.ax.tick_params(labelsize=5.8)
    panel_label(ax_a, "A", "Initial cover constrains absolute loss")

    # Panel B: Absolute vs Proportional loss rank inversion
    ax_b = fig.add_subplot(grid[0, 1])
    dec = ph[ph["abs_loss"] > 0].copy()
    dec["prop_pct"] = 100.0 * dec["prop_loss"]
    ax_b.text(1.2, 102, "Initial cover", fontsize=5.6, color=PALETTE["slate"], ha="left")
    for cov in [10, 20, 40, 60]:
        xx = np.linspace(0, min(cov, dec["abs_loss"].max() * 1.05), 100)
        ax_b.plot(xx, 100.0 * xx / cov, ls=":", lw=0.7, color=PALETTE["gray"], zorder=0)
        if cov <= dec["abs_loss"].max() * 1.05:
            ax_b.text(cov, 102, f"{cov}%", fontsize=6.1, color=PALETTE["slate"], ha="center")
    sc2 = ax_b.scatter(dec["abs_loss"], dec["prop_pct"], c=dec["hc0"], cmap="viridis", s=15, alpha=0.85, edgecolors="#222222", linewidths=0.2)
    rev_row = s3[(s3["platform"].str.startswith("Photo")) & (s3["term"] == "discordant_pairs_pct")]
    rev_pct = float(rev_row["beta"].iloc[0]) if len(rev_row) else np.nan
    ax_b.text(0.97, 0.06, f"Rank inversions: {rev_pct:.1f}% (all declines)", transform=ax_b.transAxes, ha="right", fontsize=6.1, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PALETTE["gray"], lw=0.5, alpha=0.92))
    ax_b.set_xlim(0, dec["abs_loss"].max() * 1.08)
    ax_b.set_ylim(0, 108)
    ax_b.set_xlabel("Absolute cover loss (p.p.)")
    ax_b.set_ylabel("Proportional cover loss (%)")
    cb2 = fig.colorbar(sc2, ax=ax_b, pad=0.02, fraction=0.045)
    cb2.set_label("Initial cover (%)", fontsize=6.4)
    cb2.ax.tick_params(labelsize=5.8)
    panel_label(ax_b, "B", "Absolute and proportional loss ranks diverge")

    # Panel C: Primary 92-reef TWFE decomposition (All intervals vs Heatwave DHW >= 4)
    ax_c = fig.add_subplot(grid[1, 0])
    terms_cfg = [
        ("hc0", "Initial cover (+10 p.p.)", 10.0),
        ("hc0_x_dhw", "Cover×DHW (+10pp×5°C-wk)", 50.0),
        ("max_dhw", "Max DHW (+2 °C-wk)", 2.0),
        ("prior_5yr_heat4", "Prior heat years (+1 yr)", 1.0),
        ("cyclone_wind", "Cyclone wind (+10 m/s)", 10.0),
        ("cots_out", "COTS outbreak (≥1/tow)", 1.0),
    ]
    y_base = np.arange(len(terms_cfg))[::-1]
    x_cap = 13.2
    ax_c.axvline(0, ls=":", color=PALETTE["gray"], lw=0.8)
    ph_s3 = s3[(s3["platform"] == "Photo (92 reefs)") & (s3["outcome"] == "abs_loss")]
    series_c = [
        ("All Intervals", -0.14, PALETTE["navy"], "s", "All intervals (n=1,361)"),
        ("Heatwave (DHW >= 4)", 0.14, PALETTE["vermilion"], "o", "Heatwaves DHW≥4 (n=287)"),
    ]
    for sname, off, col, mk, slbl in series_c:
        for yi, (tkey, _, scale) in zip(y_base, terms_cfg):
            if tkey == "hc0_x_dhw":
                if sname != "All Intervals":
                    continue
                r = ph_s3[(ph_s3["subset"] == "Anti-RTM Interaction (hc0 x max_dhw)") & (ph_s3["term"] == tkey)]
                y_pos, use_col, use_mk = yi, PALETTE["crimson"], "D"
            else:
                r = ph_s3[(ph_s3["subset"] == sname) & (ph_s3["term"] == tkey)]
                y_pos, use_col, use_mk = yi + off, col, mk
            if len(r) and pd.notna(r["beta"].iloc[0]):
                b = float(r["beta"].iloc[0]) * scale
                lo = float(r["ci_low"].iloc[0]) * scale
                hi = float(r["ci_high"].iloc[0]) * scale
                lbl_arg = slbl if yi == y_base[0] else ("All-interval interaction" if tkey == "hc0_x_dhw" else "")
                if hi > x_cap:
                    ax_c.plot([lo, x_cap - 0.18], [y_pos, y_pos], color=use_col, lw=1.15)
                    ax_c.plot([lo, lo], [y_pos - 0.08, y_pos + 0.08], color=use_col, lw=1.0)
                    ax_c.plot(b, y_pos, use_mk, color=use_col, ms=4.0, label=lbl_arg)
                    ax_c.annotate("", xy=(x_cap, y_pos), xytext=(x_cap - 0.85, y_pos), arrowprops=dict(arrowstyle="->", lw=1.0, color=use_col))
                    ax_c.text(x_cap - 0.25, y_pos + 0.18, f"→ {hi:.1f}", fontsize=5.2, color=use_col, ha="right")
                else:
                    ax_c.errorbar(b, y_pos, xerr=[[b - lo], [hi - b]], fmt=use_mk, color=use_col, ms=4.0, capsize=2, lw=1.15, label=lbl_arg)
    ax_c.set_xlim(-3.8, x_cap + 0.45)
    ax_c.set_ylim(-0.6, 6.85)
    ax_c.set_yticks(y_base, [lbl for _, lbl, _ in terms_cfg], fontsize=6.3)
    ax_c.set_xlabel("TWFE effect on absolute loss (p.p.)")
    ax_c.legend(frameon=False, fontsize=5.1, ncol=2, loc="upper left", columnspacing=0.65)
    panel_label(ax_c, "C", "Initial cover, heat exposure and heat history")

    # Panel D: Walker 2024 Global Basin Prevalence of Low Baseline (<25%) vs All >=30% Declines Falling Below 10 p.p. Detection Limit
    ax_d = fig.add_subplot(grid[1, 1])
    basins_d = [
        ("Global (excl. GBR)", "Global excl. GBR"),
        ("Tropical Atlantic", "Tropical Atlantic"),
        ("Eastern Indo-Pacific & TEP", "Eastern Indo-Pac."),
        ("Western Indo-Pacific", "Western Indo-Pac."),
        ("Central Indo-Pacific (excl. GBR)", "Central Indo-Pac."),
    ]
    sub_b9 = s9[s9["section"] == "Basin Structure & Baseline"].copy()
    sub_m9 = s9[(s9["section"] == "Absolute vs Proportional Loss (<10 pp)") & (s9["metric"].str.contains("30%"))].copy()
    yd = np.arange(len(basins_d))[::-1]
    h_b = 0.23
    series = [
        (sub_b9, "estimate", PALETTE["navy"], "All intervals with initial cover <25%"),
        (sub_m9, "estimate", PALETTE["gold"], "Loss <10 p.p. among ≥30% declines"),
        (sub_m9, "secondary", PALETTE["crimson"], "Same share when initial cover is <25%"),
    ]
    for offset, (frame, col, color, label_d) in zip([h_b, 0, -h_b], series):
        values = [float(frame.loc[frame["basin"] == key, col].iloc[0]) for key, _ in basins_d]
        ax_d.barh(yd + offset, values, height=h_b * 0.90, color=color, label=label_d)
        for y, value in zip(yd, values):
            ax_d.text(value + 1.3, y + offset, f"{value:.1f}", va="center", fontsize=5.9, color="#222222")
    basin_ylabels = []
    for key, lbl in basins_d:
        n_iv = int(sub_b9.loc[sub_b9["basin"] == key, "n_obs"].iloc[0])
        basin_ylabels.append(f"{lbl}\n(n = {n_iv:,})")
    ax_d.set_yticks(yd, basin_ylabels, fontsize=5.8)
    ax_d.set_xlim(0, 108)
    ax_d.set_ylim(-0.55, len(basins_d) + 1.05)
    ax_d.set_xlabel("Share of reef intervals / declines (%)")
    ax_d.legend(frameon=False, fontsize=5.7, loc="upper left", labelspacing=0.25)
    panel_label(ax_d, "D", "Small absolute losses across basins")

    src_out = pd.concat([s3.assign(record_type="twfe_s3"), s9.assign(record_type="global_s5"), photo_iv[["hc0", "abs_loss", "max_dhw", "prop_loss"]].assign(record_type="photo_intervals")], ignore_index=True)
    fig.canvas.draw()
    fa, ac, fb, bc, fc_ax, fd = fig.axes
    axes_at(fa, [.180, .565, .298, .363])
    axes_at(ac, [.494, .568, .013, .357])
    axes_at(fb, [.627, .565, .287, .363])
    axes_at(bc, [.933, .568, .013, .357])
    axes_at(fc_ax, [.180, .105, .298, .335])
    axes_at(fd, [.627, .105, .321, .335])
    for ax_i, ltr in ((fa, "A"), (fb, "B"), (fc_ax, "C"), (fd, "D")):
        t_lbl = style_panel_axis(ax_i, ltr, tick_size=6.8)
        if ltr == "B":
            t_lbl.set_fontsize(8.25)
    for axis in (ac, bc):
        axis.tick_params(labelsize=6.35, pad=2)
        axis.yaxis.label.set_fontsize(6.5)
        axis.yaxis.labelpad = 4
    cue = next(t for t in fb.texts if t.get_text() == "Initial cover")
    cue.set_position((.37, .895))
    cue.set_transform(fb.transAxes)
    cue.set_fontsize(5.5)
    coef = next(t for t in fa.texts if t.get_text().startswith("Cover × DHW:"))
    coef.set_position((.98, -.194))
    restyle_legend(fa, "upper left", (.025, .972), size=6.1)
    key_l = restyle_legend(fc_ax, "upper left", (.04, .98), ncol=2, size=5.8)
    key_l.set_frame_on(True)
    key_l.get_frame().set(facecolor="white", edgecolor="none", alpha=1)
    restyle_legend(fd, "upper left", (.042, .975), size=6.0)
    export_figure(fig, "figure_04", src_out)

def figure5():
    """Act 3: Taxonomic boom-and-bust asymmetry and three-axis audit (time-adjusted q75(Δt), all vs 2025)."""
    s5 = pd.read_csv(TABLES / "table_S6.csv")
    s6 = pd.read_csv(TABLES / "table_S7.csv")
    s7 = pd.read_csv(TABLES / "table_S9.csv")

    fig = plt.figure(figsize=(8.3, 6.35))
    grid = fig.add_gridspec(2, 2)

    # Panel A: Taxon Gain vs Loss Contribution (%)
    ax_a = fig.add_subplot(grid[0, 0])
    tx = s5[s5["section"] == "Taxon Gain vs Loss Contribution"].copy()
    y = np.arange(len(tx))[::-1]
    ax_a.axvline(0, color="#333333", lw=0.8)
    ax_a.barh(
        y, tx["estimate"], height=0.52, color=PALETTE["teal"],
        label="Recovery gain share (DHW < 4)",
        xerr=[tx["estimate"] - tx["ci_low"], tx["ci_high"] - tx["estimate"]],
        error_kw=dict(lw=0.8, capsize=2),
    )
    ax_a.barh(
        y, -tx["secondary_est"], height=0.52, color=PALETTE["vermilion"],
        label="Severe heat loss share (DHW ≥ 8)",
        xerr=[tx["secondary_ci_high"] - tx["secondary_est"], tx["secondary_est"] - tx["secondary_ci_low"]],
        error_kw=dict(lw=0.8, capsize=2),
    )
    ax_a.set_yticks(y, tx["item"], fontsize=6.8)
    ax_a.set_xlim(-105, 105)
    ax_a.set_ylim(-1.85, len(tx) - 0.35)
    ax_a.set_xticks([-80, -40, 0, 40, 80], ["80%", "40%", "0%", "40%", "80%"])
    ax_a.set_xlabel("← Loss contribution | Recovery contribution →")
    ax_a.legend(frameon=False, fontsize=5.8, loc="lower right")
    panel_label(ax_a, "A", "Acropora dominates gains and losses")

    # Panel B: Paired Structural Shift Upon Cover Return
    ax_b = fig.add_subplot(grid[0, 1])
    ps = s5[s5["section"] == "Paired Structural Shift Upon Cover Return"].copy()
    ps_items = [
        ("Hard Coral Cover Change (pp)", "Hard coral\ncover", PALETTE["teal"]),
        ("Acropora Share Change (pp)", "Acropora share\nof HC", PALETTE["vermilion"]),
        ("Non-Acropora Cover Change (pp)", "Non-Acropora\ncover", PALETTE["navy"]),
        ("Soft Coral Cover Change (pp)", "Soft coral\ncover", PALETTE["gold"]),
        ("Macroalgae Cover Change (pp)", "Macroalgae\ncover", PALETTE["slate"]),
    ]
    yb = np.arange(len(ps_items))[::-1]
    ax_b.axvline(0, ls=":", color="#333333", lw=0.85)
    ps_ylabels = []
    for yi, (ikey, lbl, col) in zip(yb, ps_items):
        r = ps[ps["item"] == ikey].iloc[0]
        ax_b.barh(yi, r["estimate"], height=0.52, color=col, alpha=0.88,
                  xerr=[[r["estimate"] - r["ci_low"]], [r["ci_high"] - r["estimate"]]],
                  error_kw=dict(lw=0.9, capsize=2))
        ps_ylabels.append(f"{lbl}\n(n = {int(r['n_reefs'])})")
    ax_b.set_yticks(yb, ps_ylabels, fontsize=6.2)
    ax_b.set_xlabel("Paired shift vs early reference (p.p.)")
    panel_label(ax_b, "B", "Composition shifts as cover returns")

    # Panel C: 6-Taxon Fractional Logit Juvenile Doubling Effects
    ax_c = fig.add_subplot(grid[1, 0])
    sub_c = s6[s6["section"] == "Genus Fractional Logit (Juv Doubling)"].copy().sort_values("beta", ascending=False).reset_index(drop=True)
    xc = np.arange(len(sub_c))
    cols_c = [PALETTE["vermilion"], PALETTE["gold"], PALETTE["blue"], PALETTE["navy"], PALETTE["teal"], PALETTE["slate"]]
    ax_c.axhline(0, ls=":", color=PALETTE["gray"], lw=0.8)
    ax_c.bar(
        xc, sub_c["beta"], width=0.54, color=cols_c[:len(sub_c)],
        yerr=[sub_c["beta"] - sub_c["ci_low"], sub_c["ci_high"] - sub_c["beta"]],
        error_kw=dict(lw=0.85, capsize=2.0),
    )
    for idx_t, r in sub_c.iterrows():
        top_y = float(r["ci_high"])
        rel_str = f"\n({r['rel_effect_pct']:+.0f}%)" if "rel_effect_pct" in r and pd.notna(r["rel_effect_pct"]) else ""
        ax_c.text(idx_t, top_y + 0.16, f"{r['beta']:+.2f}{rel_str}", ha="center", va="bottom", fontsize=5.6, color="#222222")
    ax_c.set_xticks(xc, sub_c["outcome"].str.replace("1", "").str.title(), rotation=24, ha="right", fontsize=6.6)
    ax_c.set_ylim(-0.15, 8.2)
    ax_c.set_ylabel("Cover difference\nper doubling (p.p.)")
    panel_label(ax_c, "C", "Juvenile density and subsequent cover")

    # Panel D: Three-Axis Time-Adjusted q75(Δt) Audit — All Pre-2016 (n=83) vs Common 2025 Cohort (n=55)
    ax_d = fig.add_subplot(grid[1, 1])
    aud_cov = s7[s7["section"].isin(["Three-Axis Resilience Audit (2016-2025)", "Three-Axis Audit Common-Year 2025 Sensitivity"])].copy()
    aud_adj = s7[s7["section"] == "Three-Axis Time-Adjusted Primary Audit (q75(dt))"].copy()

    def get_row(df_src, plat_prefix, cat):
        sub = df_src[(df_src["platform"].str.startswith(plat_prefix)) & (df_src["category"] == cat)]
        assert len(sub) == 1, f"Missing/dup {plat_prefix} | {cat}"
        r = sub.iloc[0]
        return int(r["n_reefs"]), int(r["total_reefs"]), float(r["pct"])

    bars = [
        ("All: cover + exp.\n(n = 83)", aud_cov, "Photo Cover-Only (83 pre-2016 reefs)", False),
        ("All: 3-axis $q_{75}(\\Delta t)$\n(n = 83)", aud_adj, "Photo Full 3-Axis Time-Adj q75(dt) (83 pre-2016 reefs)", True),
        ("2025: cover + exp.\n(n = 55)", aud_cov, "Photo Cover-Only (Common 2025 Yr, 55 reefs)", False),
        ("2025: 3-axis $q_{75}(\\Delta t)$\n(n = 55)", aud_adj, "Photo 3-Axis Time-Adj q75(dt) (Common 2025 Yr, 55 reefs)", True),
    ]
    # y positions bottom -> top: [3, 2, 1, 0] -> group All at top (y=3.15, 2.30), 2025 at bottom (y=0.95, 0.10)
    y_d = np.array([3.15, 2.30, 0.95, 0.10])
    cat_specs = [
        ("True Recovery", "Meets criteria", PALETTE["teal"], "#ffffff"),
        ("Exposure-Threatened Intact", "Severe disturbance in prior 5 yr", PALETTE["blue"], "#ffffff"),
        ("CoverOnlyTrap", "Only pre-2016 cover ref. met", "#7e57c2", "#ffffff"),
        ("CompFlagTrap", "Composition criterion unmet", PALETTE["gold"], "#111111"),
        ("Insufficient Structural Data", "Composition data missing", "#b0bec5", "#111111"),
        ("Persistent Degradation", "Below pre-2016 cover ref.", PALETTE["vermilion"], "#ffffff"),
    ]
    seg_vals = {k[0]: [] for k in cat_specs}
    for _, df_src, pl_pfx, is_full in bars:
        n_tr_cov, tot_b, _ = get_row(aud_cov, pl_pfx.replace("Full 3-Axis Time-Adj q75(dt) (", "Cover-Only (").replace("3-Axis Time-Adj q75(dt) (Common", "Cover-Only (Common"), "Apparent Resilience Trap")
        for ckey, _, _, _ in cat_specs:
            if ckey == "CoverOnlyTrap":
                seg_vals[ckey].append(100.0 * n_tr_cov / tot_b)
            elif ckey == "CompFlagTrap":
                if is_full:
                    n_tr_full, _, _ = get_row(df_src, pl_pfx, "Apparent Resilience Trap")
                    seg_vals[ckey].append(100.0 * (n_tr_full - n_tr_cov) / tot_b)
                else:
                    seg_vals[ckey].append(0.0)
            else:
                _, _, pct_v = get_row(df_src, pl_pfx, ckey)
                seg_vals[ckey].append(pct_v)

    left_d = np.zeros(len(bars))
    for ckey, lbl_s, col, txt_col in cat_specs:
        vals = seg_vals[ckey]
        ax_d.barh(y_d, vals, left=left_d, height=0.62, color=col, edgecolor="#ffffff", lw=0.6, label=lbl_s)
        for i, v in enumerate(vals):
            if v >= 5.8:
                ax_d.text(left_d[i] + v / 2.0, y_d[i], f"{v:.1f}%", ha="center", va="center", fontsize=5.3, color=txt_col, fontweight="bold")
        left_d += np.array(vals)
    ax_d.axhline(1.625, color="#888888", lw=0.6, ls="--", alpha=0.6)
    ax_d.set_xlim(0, 100)
    ax_d.set_ylim(-0.42, 3.68)
    ax_d.set_yticks(y_d, [b[0] for b in bars], fontsize=6.2)
    ax_d.set_xlabel("Share of reefs with pre-2016 baselines (%)")
    panel_label(ax_d, "D", "Few reefs meet all three criteria ($q_{75}(\\Delta t)$)")

    # Apply precision layout matching Scheme A
    axes_list = [ax_a, ax_b, ax_c, ax_d]
    boxes = [
        [.135, .605, .345, .315],
        [.625, .605, .340, .315],
        [.135, .115, .345, .285],
        [.625, .115, .340, .275],
    ]
    for ax, box, letter in zip(axes_list, boxes, ("A", "B", "C", "D")):
        ax.set_axes_locator(None)
        ax.set_position(box)
        ax.tick_params(labelsize=6.8)
        ax.xaxis.label.set_fontsize(7.6)
        ax.yaxis.label.set_fontsize(7.6)
        for t in ax.texts:
            if t.get_text() == letter:
                t.set_fontsize(10.4)
            elif t.get_position() == (0.0, 1.0):
                t.set_fontsize(9.0)
    ax_a.legend(loc="lower right", bbox_to_anchor=(.99, .015), frameon=False, fontsize=6.2, handlelength=1.45, handletextpad=0.45)
    ax_d.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=2, frameon=False, fontsize=5.6, handlelength=1.25, columnspacing=0.85, labelspacing=0.28, handletextpad=0.4)
    for t in ax_d.texts:
        if t.get_position() == (0.0, 1.0):
            left_pt = -26 if t.get_text() == "D" else 0
            t.set_transform(ax_d.transAxes + ScaledTranslation(left_pt / 72, 34 / 72, fig.dpi_scale_trans))

    src_out = pd.concat([s5.assign(record_type="table_s6"), s6.assign(record_type="table_s7"), s7.assign(record_type="three_axis_audit")], ignore_index=True)
    export_figure(fig, "figure_05", src_out)


# ---------------------------------------------------------------------------

def si_figures() -> None:
    """Render SI Figures S1-S5 following finalized Scheme A conventions."""

    # SI Figure 1 (formerly S2): Broad-Scale Reef-Perimeter Manta-Tow Replication (117 reefs, 1985-2026) & Shared-Reef Drift
    s8 = pd.read_csv(TABLES / "table_S4.csv")
    photo_s = load_photo_surveys()
    manta_s = load_manta_surveys()
    s3_all = pd.read_csv(TABLES / "table_S3.csv")
    curves_all = pd.read_csv(AUDIT / "competing_risks_curves.csv")
    shift_all = pd.read_csv(AUDIT / "shifting_baseline_persistence.csv")
    rev_all = pd.read_csv(AUDIT / "revisit_interval_summary.csv")
    ri_any_l = float(rev_all[(rev_all["disturbance"] == "Any Acute Disturbance") & (rev_all["era"] == "2016-2025")]["mean_revisit_yr"].iloc[0])

    p_yr = photo_s[photo_s["aims_year"] <= 2025].groupby(["reef_key", "aims_year"], as_index=False)["hc"].mean().rename(columns={"hc": "hc_photo"})
    m_yr = manta_s[manta_s["aims_year"] <= 2025].groupby(["reef_key", "aims_year"], as_index=False)["hc"].mean().rename(columns={"hc": "hc_manta"})
    both_yr = p_yr.merge(m_yr, on=["reef_key", "aims_year"])
    both_yr["era3"] = pd.cut(both_yr["aims_year"], [1990, 2005, 2015, 2025], labels=["1992–2005", "2006–2015", "2016–2025"])

    fig4, ax4 = plt.subplots(2, 2, figsize=(8.4, 6.1))
    fig4.subplots_adjust(left=0.20, right=0.97, bottom=0.09, top=0.92, wspace=0.38, hspace=0.44)

    for era_lbl, col_e in [("1992–2005", PALETTE["navy"]), ("2006–2015", PALETTE["gold"]), ("2016–2025", PALETTE["vermilion"])]:
        sub_e = both_yr[both_yr["era3"] == era_lbl]
        diff_e = float((sub_e["hc_photo"] - sub_e["hc_manta"]).mean())
        ax4[0, 0].scatter(sub_e["hc_manta"], sub_e["hc_photo"], s=10, alpha=0.52, color=col_e, label=f"{era_lbl} ({diff_e:+.2f} p.p.)")
    mx4 = max(both_yr["hc_manta"].max(), both_yr["hc_photo"].max()) * 1.03
    ax4[0, 0].plot([0, mx4], [0, mx4], ls=":", color="#333333", lw=0.9)
    r_yr = both_yr["hc_photo"].corr(both_yr["hc_manta"])
    ax4[0, 0].text(0.97, 0.05, f"r = {r_yr:.3f}\nn = {len(both_yr)} reef-yr\n(65 shared reefs)", transform=ax4[0, 0].transAxes, ha="right", va="bottom", fontsize=5.6, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=PALETTE["gray"], lw=0.4))
    ax4[0, 0].set_xlabel("Manta-tow hard coral cover (%)")
    ax4[0, 0].set_ylabel("Photo 9 m hard coral cover (%)")
    ax4[0, 0].legend(frameon=False, fontsize=5.4, loc="upper left")
    panel_label(ax4[0, 0], "A", "Non-stationary protocol offset (65 shared reefs)")

    for df_s, col_s, ls_s, lbl_s in [
        (manta_s, PALETTE["navy"], "-", "Manta perimeter (117 reefs, 1986–2026)"),
        (photo_s[photo_s["aims_year"] <= 2025], PALETTE["vermilion"], "--", "Photo 9 m reef slope (92 reefs, 1993–2025)"),
    ]:
        ya = df_s.groupby("aims_year")["hc"].agg(["count", "mean", "std"]).reset_index()
        ya = ya[ya["count"] >= 10]
        ma_main = ya[ya["aims_year"] <= 2025]
        se_a = ma_main["std"] / np.sqrt(ma_main["count"])
        ax4[0, 1].fill_between(ma_main["aims_year"], ma_main["mean"] - 1.96 * se_a, ma_main["mean"] + 1.96 * se_a, color=col_s, alpha=0.14, lw=0)
        ax4[0, 1].plot(ma_main["aims_year"], ma_main["mean"], color=col_s, lw=1.35, ls=ls_s, label=lbl_s)
        ext_a = ya[ya["aims_year"] >= 2025]
        if len(ext_a) >= 2:
            ax4[0, 1].plot(ext_a["aims_year"], ext_a["mean"], color=col_s, lw=1.25, ls=":")
    ax4[0, 1].set_xlim(1985.5, 2026.5)
    ax4[0, 1].set_ylim(10, 42)
    ax4[0, 1].set_xlabel("AIMS ecological year")
    ax4[0, 1].set_ylabel("Hard coral cover (%)")
    ax4[0, 1].legend(frameon=False, fontsize=5.5, loc="upper left")
    panel_label(ax4[0, 1], "B", "Broad-scale Manta trajectory (1986–2026 ext.)")

    ma_s3 = s3_all[(s3_all["platform"] == "Manta (117 reefs)") & (s3_all["outcome"] == "abs_loss")]
    terms_m = [
        ("Heatwave (DHW >= 4)", "hc0", "Initial cover (+10 p.p.)", 10.0, PALETTE["vermilion"]),
        ("Anti-RTM Interaction (hc0 x max_dhw)", "hc0_x_dhw", "Cover×DHW (+10pp×5°C-wk)", 50.0, PALETTE["crimson"]),
        ("Heatwave (DHW >= 4)", "max_dhw", "Max DHW (+2 °C-wk)", 2.0, PALETTE["vermilion"]),
        ("Heatwave (DHW >= 4, No hc0)", "prior_5yr_heat4", "Prior heat (no init. cover)", 1.0, PALETTE["gold"]),
        ("Heatwave (DHW >= 4)", "prior_5yr_heat4", "Prior heat (with init. cover)", 1.0, PALETTE["navy"]),
        ("Heatwave (DHW >= 4)", "cyclone_wind", "Cyclone wind (+10 m/s)", 10.0, PALETTE["vermilion"]),
        ("Heatwave (DHW >= 4)", "cots_out", "COTS outbreak (≥1/tow)", 1.0, PALETTE["vermilion"]),
    ]
    ym4 = np.arange(len(terms_m))[::-1]
    ax4[1, 0].axvline(0, ls=":", color=PALETTE["gray"], lw=0.8)
    for yi, (sn, tk, _, sc, cl) in zip(ym4, terms_m):
        rm = ma_s3[(ma_s3["subset"] == sn) & (ma_s3["term"] == tk)]
        if len(rm) and pd.notna(rm["beta"].iloc[0]):
            b, lo, hi = float(rm["beta"].iloc[0]) * sc, float(rm["ci_low"].iloc[0]) * sc, float(rm["ci_high"].iloc[0]) * sc
            ax4[1, 0].errorbar(b, yi, xerr=[[b - lo], [hi - b]], fmt="s", color=cl, ms=3.8, capsize=2, lw=1.1)
    ax4[1, 0].set_yticks(ym4, [lbl for _, _, lbl, _, _ in terms_m], fontsize=6.0)
    ax4[1, 0].set_xlabel("Manta TWFE effect on absolute loss (p.p.)")
    panel_label(ax4[1, 0], "C", "Manta TWFE cover decomposition")

    ma_crv = curves_all[(curves_all["platform"] == "Manta (117 reefs)") & (curves_all["target"] == "Recent Baseline | Any Acute Competing")]
    ma_dur = float(shift_all[(shift_all["platform"] == "Manta (117 reefs)") & (shift_all["audit_type"] == "Observed Recovery Duration (yr)") & (shift_all["stratum"].str.startswith("Uninterrupted"))]["pct_or_rate"].iloc[0])
    ax_in4 = ax4[1, 1].inset_axes([0.63, 0.19, 0.34, 0.21])
    ax_in4.set_facecolor("white")
    ax_in4.patch.set_alpha(1.0)
    ax_in4.set_zorder(20)
    for era, col in [("1986-2015", PALETTE["navy"]), ("2016-2025", PALETTE["vermilion"])]:
        e = ma_crv[ma_crv["era"] == era].sort_values("time_yr")
        ax4[1, 1].fill_between(e["time_yr"], e["cif_return_low"] * 100, e["cif_return_high"] * 100, color=col, alpha=0.14, lw=0)
        ax4[1, 1].plot(e["time_yr"], e["cif_return"] * 100, color=col, lw=1.45, ls="-", label=f"{era.replace('-', '–')} Ret.")
        ax4[1, 1].plot(e["time_yr"], e["cif_truncated"] * 100, color=col, lw=1.25, ls="--", label=f"{era.replace('-', '–')} Int.")
        ax_in4.plot(e["time_yr"], e["cif_return"] * 100, color=col, lw=1.25, ls="-")
    ax4[1, 1].plot([ri_any_l, ri_any_l], [0, 102], ls=":", color=PALETTE["crimson"], lw=1.0)
    ax4[1, 1].plot([ma_dur, ma_dur], [0, 102], ls="-.", color=PALETTE["teal"], lw=1.0)
    ax4[1, 1].text(ri_any_l + 0.08, 81, f"RI {ri_any_l:.2f}y", fontsize=5.3, color=PALETTE["crimson"])
    ax4[1, 1].text(min(ma_dur - 0.10, 4.95), 81, f"Rec {ma_dur:.2f}y", fontsize=5.3, ha="right", color=PALETTE["teal"])
    ax4[1, 1].set_xlim(0.5, 5.18)
    ax4[1, 1].set_ylim(0, 118)
    ax4[1, 1].set_yticks([0, 20, 40, 60, 80, 100])
    ax4[1, 1].set_xlabel("Years since post-decline survey")
    ax4[1, 1].set_ylabel("Cumulative incidence (%)")
    ax4[1, 1].legend(frameon=False, fontsize=5.2, ncol=2, loc="upper left")
    ax_in4.set_xlim(1.0, 5.0)
    ax_in4.set_ylim(-0.8, 22.0)
    ax_in4.set_yticks([0, 10, 20])
    ax_in4.set_xticks([1, 3, 5])
    ax_in4.tick_params(labelsize=5.0, length=2)
    ax_in4.text(0.05, 0.90, "Returned (zoom)", transform=ax_in4.transAxes, ha="left", va="top", fontsize=5.0, color="#333333")
    panel_label(ax4[1, 1], "D", "Manta competing-risks replication")
    sa, sb, sc, sd = fig4.axes
    sd_in = sd.child_axes[0]
    fig4.set_size_inches(8.3, 7.25)
    axes_at(sa, [.190, .645, .305, .295])
    axes_at(sb, [.580, .645, .390, .295])
    axes_at(sc, [.190, .240, .305, .310])
    axes_at(sd, [.580, .275, .390, .275])
    axes_at(sd_in, [.580, .062, .390, .118])
    sd_in.set_xlim(0.5, 5.18)
    sd_in.set_ylim(-0.8, 22.0)
    sd_in.set_xticks([1, 2, 3, 4, 5])
    sd_in.set_xlabel("Years since post-decline survey (Returned zoom, %)", fontsize=6.6)
    sd_in.set_ylabel("Returned (%)", fontsize=6.4)
    sd_in.tick_params(labelsize=6.0, length=2.2, pad=2)
    sd.set_xlabel("Years since post-decline survey")
    for ax_i, ltr in ((sa, "A"), (sb, "B"), (sc, "C"), (sd, "D")):
        style_panel_axis(ax_i, ltr, tick_size=7.0)
    for txt in sa.texts:
        if "r =" in txt.get_text():
            txt.set_bbox(None)
            txt.set_fontsize(6.2)
    restyle_legend(sa, "upper left", (.02, .98), size=6.0)
    restyle_legend(sb, "upper left", (.02, .98), size=6.0)
    restyle_legend(sd, "upper left", (.02, .98), ncol=2, size=5.7)
    for txt in sd.texts:
        if txt.get_text().startswith("RI "):
            txt.set_position((1.96, 78))
            txt.set_ha("right")
            txt.set_fontsize(6.0)
        elif txt.get_text().startswith("Rec "):
            txt.set_position((4.95, 78))
            txt.set_ha("right")
            txt.set_fontsize(6.0)
    for txt in sd_in.texts:
        if txt.get_text() == "Returned (zoom)":
            txt.set_text("Cover return")
            txt.set_fontsize(5.5)
    export_figure(fig4, "si_figure_01", both_yr)


    # SI Figure 2 (formerly S4): Competing-Risks definition sensitivity + COTS/Lagged Anti-RTM + Inshore MMP replication
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.4))
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.18, top=0.84, wspace=0.62)
    cr_s = s8[(s8["section"] == "Competing-Risks Threshold Sensitivity") & (s8["model"].str.contains("AnyAcute")) & (s8["model"].str.contains("t=5.0yr"))].copy()
    axes[0].axvline(0, ls=":", color=PALETTE["gray"], lw=0.8)
    for i, r in enumerate(cr_s.itertuples()):
        axes[0].errorbar(r.beta * 100, i, xerr=[[100 * (r.beta - r.ci_low)], [100 * (r.ci_high - r.beta)]], fmt="o", ms=4, capsize=2, color=PALETTE["vermilion"])
    axes[0].set_yticks(range(len(cr_s)), cr_s["model"].str.replace(" / AnyAcute / t=5.0yr", "", regex=False).str.replace("any_decline", "Any decline", regex=False).str.replace("primary", "Primary", regex=False).str.replace("severe_10pp", "Severe ≥10 pp", regex=False), fontsize=6.0)
    axes[0].set_xlabel("Change in 5-yr interruption (p.p.)")
    panel_label(axes[0], "A", "Threshold sensitivity")

    rob_s = s8[s8["section"].isin(["COTS-Observed Complete-Case Check", "Lagged-Baseline Anti-RTM Check"]) & (s8["term"].isin(["hc0", "prev_hc0"]))].copy()
    axes[1].axvline(0, ls=":", color=PALETTE["gray"], lw=0.8)
    for i, r in enumerate(rob_s.itertuples()):
        col_r = PALETTE["navy"] if "COTS" in r.section else PALETTE["teal"]
        axes[1].errorbar(r.beta, i, xerr=[[r.beta - r.ci_low], [r.ci_high - r.beta]], fmt="s", ms=4.2, capsize=2, color=col_r)
    axes[1].set_yticks(range(len(rob_s)), [f"{r.model.split()[0]} {'COTS-obs (Init. cover)' if 'COTS' in r.section else 'Lag (Prior cover)'}" for r in rob_s.itertuples()], fontsize=5.8)
    axes[1].set_xlabel("Stock / lagged beta (p.p./p.p.)")
    panel_label(axes[1], "B", "COTS-complete & lag check")

    mmp_s = s8[s8["section"] == "Inshore MMP External Replication"].copy()
    mmp_lbls = {"hc0": "Initial cover", "max_dhw": "Max DHW"}
    axes[2].axvline(0, ls=":", color=PALETTE["gray"], lw=0.8)
    for i, r in enumerate(mmp_s.itertuples()):
        axes[2].errorbar(r.beta, i, xerr=[[r.beta - r.ci_low], [r.ci_high - r.beta]], fmt="^", ms=4.5, capsize=2, color=PALETTE["teal"])
    axes[2].set_yticks(range(len(mmp_s)), [mmp_lbls.get(t, t) for t in mmp_s["term"]], fontsize=6.5)
    axes[2].set_xlabel("TWFE effect (p.p.)")
    panel_label(axes[2], "C", "Inshore MMP replication")
    sa2, sb2, sc2 = fig.axes
    fig.set_size_inches(8.3, 3.35)
    axes_at(sa2, [.145, .185, .185, .660])
    axes_at(sb2, [.495, .185, .185, .660])
    axes_at(sc2, [.795, .185, .180, .660])
    sa2.set_ylim(-0.55, 5.55)
    sb2.set_ylim(-0.55, 3.55)
    sc2.set_ylim(-0.65, 1.65)
    for ax_i, ltr in ((sa2, "A"), (sb2, "B"), (sc2, "C")):
        style_panel_axis(ax_i, ltr, tick_size=6.8)
        for yt in ax_i.get_yticklabels():
            yt.set_fontsize(6.5)
    export_figure(fig, "si_figure_02", s8)


    # SI Figure 3 (formerly S5): Mechanistic & Multi-Trophic Supplementary Diagnostics
    photo_iv = pd.read_csv(PROCESSED / "photo_intervals.csv")
    s3 = pd.read_csv(TABLES / "table_S3.csv")
    s6 = pd.read_csv(TABLES / "table_S7.csv")
    s9 = pd.read_csv(TABLES / "table_S5.csv")

    fig6, ax6 = plt.subplots(2, 2, figsize=(7.8, 5.9))
    fig6.subplots_adjust(left=0.20, right=0.97, bottom=0.10, top=0.92, wspace=0.45, hspace=0.46)

    # Panel A: Conditional Thermal Dose-Response by Prior 5-Yr Heat History (0, 1, 2+ yr)
    d_int = photo_iv[photo_iv["max_dhw"] >= 4.0].dropna(subset=["hc0", "max_dhw", "prior_5yr_heat4", "dt_yr", "yr1"]).copy()
    d_int["h_grp"] = np.select([d_int["prior_5yr_heat4"] == 0, d_int["prior_5yr_heat4"] == 1], ["0", "1"], default="2+")
    d_int["cots_out"] = d_int["cots_outbreak"].fillna(0.0)
    d_int["cots_miss"] = 1.0 - d_int["cots_observed"].astype(float)
    d_int["cyclone_wind"] = d_int["cyclone_wind_max"].fillna(0.0)
    d_int["h1"] = (d_int["h_grp"] == "1").astype(float)
    d_int["h2"] = (d_int["h_grp"] == "2+").astype(float)
    d_int["dhw_x_h1"] = d_int["max_dhw"] * d_int["h1"]
    d_int["dhw_x_h2"] = d_int["max_dhw"] * d_int["h2"]
    fit_d, used_d, _ = fit_twfe(d_int, "abs_loss", ["hc0", "max_dhw", "h1", "h2", "dhw_x_h1", "dhw_x_h2", "cyclone_wind", "cots_out", "cots_miss", "dt_yr"], ["max_dhw"], "FigS5A")
    if fit_d is not None:
        cov_m = fit_d.cov_params().to_numpy()
        params = fit_d.params
        X_des = fit_d._design.copy()
        df_t = max(1, used_d["reef_key"].nunique() - 1)
        t_c = float(pd.Series(0).apply(lambda _: __import__("scipy").stats.t.ppf(0.975, df_t)).iloc[0])
        for grp, col in [("0", PALETTE["navy"]), ("1", PALETTE["gold"]), ("2+", PALETTE["vermilion"])]:
            part = used_d[used_d["h_grp"] == grp]
            if len(part) < 5:
                continue
            grid_d = np.linspace(part["max_dhw"].quantile(0.05), part["max_dhw"].quantile(0.95), 40)
            mu_l, lo_l, hi_l = [], [], []
            for dv in grid_d:
                Xm = X_des.copy()
                Xm["max_dhw"] = dv
                Xm["h1"] = 1.0 if grp == "1" else 0.0
                Xm["h2"] = 1.0 if grp == "2+" else 0.0
                Xm["dhw_x_h1"] = dv * Xm["h1"]
                Xm["dhw_x_h2"] = dv * Xm["h2"]
                xv = Xm[params.index].to_numpy().mean(axis=0)
                mu = float(xv @ params.to_numpy())
                se = float(np.sqrt(max(0.0, xv @ cov_m @ xv)))
                mu_l.append(mu)
                lo_l.append(mu - t_c * se)
                hi_l.append(mu + t_c * se)
            ax6[0, 0].fill_between(grid_d, lo_l, hi_l, color=col, alpha=0.14, lw=0)
            ax6[0, 0].plot(grid_d, mu_l, color=col, lw=1.4, label=f"{grp} prior yr (n={len(part)})")
    ph_int = s3[(s3["platform"] == "Photo (92 reefs)") & (s3["subset"].str.startswith("Interaction ("))]
    if len(ph_int):
        w_str = ph_int["subset"].iloc[0]
        m_p = re.search(r"P=([0-9.]+)", w_str)
        wp = m_p.group(1) if m_p else "0.47"
        ax6[0, 0].text(0.97, 0.05, f"Wald interaction P = {float(wp):.2f}", transform=ax6[0, 0].transAxes, ha="right", fontsize=5.5,
                       bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE["gray"], lw=0.4))
    ax6[0, 0].axhline(0, ls=":", color=PALETTE["gray"], lw=0.7)
    ax6[0, 0].set_xlabel("Max DHW (°C-weeks)")
    ax6[0, 0].set_ylabel("Adjusted absolute loss (p.p.)")
    ax6[0, 0].legend(frameon=False, fontsize=5.5, loc="upper left")
    panel_label(ax6[0, 0], "A", "Thermal dose-response by prior heat history")

    # Panel B: Global & Multi-Basin TWFE hc0 x DHW Interaction (Walker 2024)
    basins_b = [
        ("Global (All incl. GBR)", "Global (All)"),
        ("Global (excl. GBR)", "Global (excl. GBR)"),
        ("Central Indo-Pacific (excl. GBR)", "Central Indo-Pac."),
        ("Western Indo-Pacific", "Western Indo-Pac."),
        ("Tropical Atlantic", "Tropical Atlantic"),
        ("Eastern Indo-Pacific & TEP", "Eastern Indo-Pac."),
    ]
    tw = s9[s9["section"] == "Global Stock-Ceiling & Anti-RTM TWFE"].copy()
    yd6 = np.arange(len(basins_b))[::-1]
    ax6[0, 1].axvline(0, ls=":", color=PALETTE["gray"], lw=0.8)
    for idx_b, (bk, _) in enumerate(basins_b):
        r_int = tw[(tw["basin"] == bk) & (tw["metric"] == "All_Intervals | hc0_x_dhw")]
        if len(r_int):
            r = r_int.iloc[0]
            sc = 50.0
            b, lo, hi = float(r["estimate"]) * sc, float(r["ci_low"]) * sc, float(r["ci_high"]) * sc
            col = PALETTE["crimson"] if float(r["p"]) < 0.05 else PALETTE["slate"]
            ax6[0, 1].errorbar(b, yd6[idx_b], xerr=[[b - lo], [hi - b]], fmt="o", color=col, ms=4.2, capsize=2, lw=1.2)
    ax6[0, 1].set_yticks(yd6, [lbl for _, lbl in basins_b], fontsize=6.0)
    ax6[0, 1].set_xlabel("TWFE initial cover × DHW effect (+10pp×5°C-wk, p.p.)")
    panel_label(ax6[0, 1], "B", "Initial cover × heat stress by basin")

    # Panel C: Multi-trophic non-disturbance recovery drivers (full TWFE)
    sub_6c = s6[s6["section"] == "TWFE Annualized Recovery Rate"].copy()
    cfg_6c = {
        "log_juv0": ("2× juvenile density", float(np.log(2.0))),
        "acropora_share0": ("Initial Acropora (+10 p.p.)", 0.10),
        "hc0": ("Initial hard coral (+10 p.p.)", 10.0),
        "turf0": ("Turf algae (+10 p.p.)", 10.0),
        "macro0": ("Macroalgae (+10 p.p.)", 10.0),
        "log_herb0": ("2× herbivores (restricted)", float(np.log(2.0))),
    }
    sub_6c = sub_6c[sub_6c["term"].isin(cfg_6c)].copy()
    sub_6c["ord"] = sub_6c["term"].map({k: i for i, k in enumerate(cfg_6c)})
    sub_6c = sub_6c.sort_values("ord", ascending=False).reset_index(drop=True)
    ax6[1, 0].axvline(0, ls=":", color=PALETTE["gray"], lw=0.8)
    for i, r in sub_6c.iterrows():
        scale_c = cfg_6c[r["term"]][1]
        b, lo, hi = r["beta"] * scale_c, r["ci_low"] * scale_c, r["ci_high"] * scale_c
        col = PALETTE["teal"] if r["q_bh"] < 0.05 and b > 0 else (PALETTE["vermilion"] if r["q_bh"] < 0.05 else PALETTE["slate"])
        ax6[1, 0].errorbar(b, i, xerr=[[b - lo], [hi - b]], fmt="o", color=col, ms=4.2, capsize=2, lw=1.2)
    ax6[1, 0].set_yticks(range(len(sub_6c)), [cfg_6c[t][0] for t in sub_6c["term"]], fontsize=6.0)
    ax6[1, 0].set_xlabel("TWFE effect on recovery rate (p.p./yr)")
    panel_label(ax6[1, 0], "C", "Multi-trophic non-disturbance TWFE")

    # Panel D: Juvenile Conversion Moderation (TWFE across all intervals, n=788)
    sub_6d = s6[s6["section"] == "Juvenile Conversion Interaction"].copy()
    labels_6d = {
        "lj_c": "Main juvenile slope",
        "lj_x_heat": "× Heatwave (DHW ≥ 4)",
        "lj_x_turf": "× Turf algae (1 SD)",
        "lj_x_macro": "× Macroalgae (1 SD)",
        "lj_x_cots": "× COTS (≥ 0.22/tow)",
    }
    sub_6d = sub_6d[sub_6d["term"].isin(labels_6d)].copy()
    sub_6d["ord"] = sub_6d["term"].map({k: i for i, k in enumerate(labels_6d)})
    sub_6d = sub_6d.sort_values("ord", ascending=False).reset_index(drop=True)
    ax6[1, 1].axvline(0, ls=":", color=PALETTE["gray"], lw=0.8)
    scale_d = float(np.log(2.0))
    for i, r in sub_6d.iterrows():
        col = PALETTE["navy"] if r["term"] == "lj_c" else (PALETTE["vermilion"] if r["q_bh"] < 0.05 else PALETTE["slate"])
        b, lo, hi = r["beta"] * scale_d, r["ci_low"] * scale_d, r["ci_high"] * scale_d
        ax6[1, 1].errorbar(b, i, xerr=[[b - lo], [hi - b]], fmt="s", color=col, ms=4.0, capsize=2, lw=1.2)
    ax6[1, 1].set_yticks(range(len(sub_6d)), [labels_6d[t] for t in sub_6d["term"]], fontsize=6.1)
    ax6[1, 1].set_xlabel("Moderation per 2× juveniles (p.p./yr)")
    panel_label(ax6[1, 1], "D", "Factors modifying the juvenile density effect")

    src_s6 = pd.concat([s6.assign(record_type="trophic_s7"), tw.assign(record_type="global_twfe")], ignore_index=True)
    fig6.canvas.draw()
    sa3, sb3, sc3, sd3 = fig6.axes
    fig6.set_size_inches(8.3, 6.2)
    axes_at(sa3, [.190, .575, .300, .345])
    axes_at(sb3, [.635, .575, .335, .345])
    axes_at(sc3, [.190, .105, .300, .335])
    axes_at(sd3, [.635, .105, .335, .335])
    for ax_i, ltr in ((sa3, "A"), (sb3, "B"), (sc3, "C"), (sd3, "D")):
        style_panel_axis(ax_i, ltr, tick_size=7.0)
    for txt in sa3.texts:
        if "Wald" in txt.get_text():
            txt.set_bbox(None)
            txt.set_fontsize(6.2)
    restyle_legend(sa3, "upper left", (.02, .98), size=6.0)
    sb3.set_xlabel("TWFE initial cover × DHW\n(+10pp×5°C-wk, p.p.)", fontsize=7.6)
    export_figure(fig6, "si_figure_03", src_s6)

    # SI Figure 4 (formerly S6): 2x2 CMIP6 Calibration, 1 deg vs 10 km Correlation, GBR 10 km 4-SSP Validation & Inter-ESM Spread
    cal = pd.read_csv(AUDIT / "cmip6_calibration_check.csv")
    cross = pd.read_csv(AUDIT / "cmip6_model_crossing_years.csv")
    cm_ts = pd.read_csv(PROCESSED / "cmip6_window_closure.csv")
    mm = pd.read_csv(AUDIT / "cmip6_mcwhorter_decadal_check.csv")
    s10 = pd.read_csv(TABLES / "table_S10.csv")

    fig5, ax5 = plt.subplots(2, 2, figsize=(8.0, 6.0))
    fig5.subplots_adjust(left=0.14, right=0.97, bottom=0.10, top=0.91, wspace=0.38, hspace=0.46)

    # Panel A: 2016-2020 OOS Skill (both DHW >= 4 and DHW >= 8)
    cal_m = cal[cal["check_type"].str.startswith("Per-ESM")].copy().sort_values("oos_2016_2020_p8")
    x5a = np.arange(len(cal_m))
    ens_row = cal[cal["model"] == "Shared+Ensemble"].iloc[0]
    obs_p4 = float(ens_row["obs_2016_2020_p4"]) * 100.0
    obs_p8 = float(ens_row["obs_2016_2020_p8"]) * 100.0
    ens_p4 = float(ens_row["oos_2016_2020_p4"]) * 100.0
    ens_p8 = float(ens_row["oos_2016_2020_p8"]) * 100.0
    ens7_row = cal[cal["model"] == "Ensemble_excl_MIROC6"].iloc[0]
    e7_p8 = float(ens7_row["oos_2016_2020_p8"]) * 100.0
    ax5[0, 0].bar(x5a - 0.19, cal_m["oos_2016_2020_p4"] * 100.0, width=0.38, color=PALETTE["blue"], label=f"ESM DHW ≥ 4 (8-ESM {ens_p4:.1f}%)")
    ax5[0, 0].bar(x5a + 0.19, cal_m["oos_2016_2020_p8"] * 100.0, width=0.38, color=PALETTE["crimson"], label=f"ESM DHW ≥ 8 (8-ESM {ens_p8:.1f}%)")
    ax5[0, 0].axhline(obs_p4, color=PALETTE["blue"], ls="--", lw=1.1, label=f"Obs. DHW ≥ 4 ({obs_p4:.1f}%)")
    ax5[0, 0].axhline(obs_p8, color=PALETTE["crimson"], ls=":", lw=1.2, label=f"Obs. DHW ≥ 8 ({obs_p8:.1f}%)")
    ax5[0, 0].axhline(e7_p8, color=PALETTE["teal"], ls="-.", lw=1.0, label=f"7-ESM excl. MIROC6 ≥ 8 ({e7_p8:.1f}%)")
    miroc_idx = list(cal_m["model"]).index("MIROC6")
    miroc_p8 = float(cal_m.iloc[miroc_idx]["oos_2016_2020_p8"]) * 100.0
    ax5[0, 0].annotate(f"MIROC6\n{miroc_p8:.1f}%", xy=(miroc_idx + 0.19, miroc_p8), xytext=(miroc_idx + 0.35, 16.5),
                       fontsize=5.2, color=PALETTE["crimson"], fontweight="bold", ha="left",
                       arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=0.6))
    ax5[0, 0].set_xticks(x5a, cal_m["model"], rotation=32, ha="right", fontsize=5.2)
    ax5[0, 0].set_ylim(0, 56)
    ax5[0, 0].set_ylabel("Global annual exceedance (%)")
    ax5[0, 0].legend(frameon=False, fontsize=4.6, ncol=2, loc="upper left", columnspacing=0.6, handletextpad=0.35)
    panel_label(ax5[0, 0], "A", "2016–2020 out-of-sample global skill")

    # Panel B: 1 deg Global CMIP6 vs McWhorter 10 km Decadal GBR Check
    r4_v = float(mm["g_p4"].corr(mm["mc_p4"]))
    r8_v = float(mm["g_p8"].corr(mm["mc_p8"]))
    ax5[0, 1].scatter(mm["mc_p4"] * 100.0, mm["g_p4"] * 100.0, s=18, color=PALETTE["gold"], edgecolors="#222222", lw=0.3, label=f"DHW ≥ 4 (r={r4_v:.3f})")
    ax5[0, 1].scatter(mm["mc_p8"] * 100.0, mm["g_p8"] * 100.0, marker="^", s=20, color=PALETTE["crimson"], edgecolors="#222222", lw=0.3, label=f"DHW ≥ 8 (r={r8_v:.3f})")
    ax5[0, 1].plot([0, 102], [0, 102], ls=":", color="#333333", lw=0.9)
    ax5[0, 1].set_xlim(0, 104)
    ax5[0, 1].set_ylim(0, 104)
    ax5[0, 1].set_xlabel("McWhorter 10 km GBR rate (%)")
    ax5[0, 1].set_ylabel("Calibrated 1° CMIP6 GBR rate (%)")
    ax5[0, 1].legend(frameon=False, fontsize=5.5, loc="upper left")
    panel_label(ax5[0, 1], "B", "1° vs 10 km GBR decadal agreement")

    # Panel C: GBR 10 km Downscaled 4-SSP Trajectories (with 2005-2013 padding & monotonic Table S10 metrics)
    mc_ts = cm_ts[cm_ts["scale"] == "GBR_10km_Downscaled"].copy()
    for ssp_k, col_k, ls_k, lbl_k in [
        ("SSP1-2.6", PALETTE["blue"], "-", "SSP1-2.6 (2.0°C)"),
        ("SSP3-7.0", PALETTE["gold"], "-", "SSP3-7.0"),
        ("SSP5-8.5", PALETTE["crimson"], "-", "SSP5-8.5"),
    ]:
        sub_m = mc_ts[mc_ts["ssp"] == ssp_k]
        agg_m = sub_m.groupby("year")["pct_sev_fast_close"].agg(med="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75)).reset_index()
        ax5[1, 0].fill_between(agg_m["year"], agg_m["q25"], agg_m["q75"], color=col_k, alpha=0.12, lw=0)
        ax5[1, 0].plot(agg_m["year"], agg_m["med"], color=col_k, ls=ls_k, lw=1.35, label=lbl_k)
        if ssp_k == "SSP1-2.6":
            agg_c = sub_m.groupby("year")["pct_comp_sev_fast_close"].median().reset_index()
            ax5[1, 0].plot(agg_c["year"], agg_c["pct_comp_sev_fast_close"], color=PALETTE["navy"], ls="--", lw=1.1, label="SSP1-2.6 + Cycl./COTS")
    ax5[1, 0].axhline(50.0, ls=":", color=PALETTE["slate"], lw=0.8)
    ax5[1, 0].set_xlim(2015, 2100)
    ax5[1, 0].set_ylim(0, 105)
    ax5[1, 0].set_xlabel("Projection year")
    ax5[1, 0].set_ylabel("GBR reefs with Ψ < 1 (%)")
    ax5[1, 0].legend(frameon=False, fontsize=4.9, loc="lower right")
    panel_label(ax5[1, 0], "C", "GBR 10 km downscaled projections")

    # Panel D: Inter-ESM Spread (SSP2-4.5)
    sp = cross[(cross["scale"] == "Global_CMIP6_1deg") & (cross["basin"] == "Global (All Reefs)") & (cross["ssp"] == "SSP2-4.5")].sort_values("yr50_sev_fast_close").copy()
    ym = np.arange(len(sp))
    ax5[1, 1].plot(sp["yr50_sev_struct_lock"], ym, "s", color=PALETTE["gold"], ms=4.5, label=r"$\mathrm{RI}_{8}$ < 10.0 yr")
    ax5[1, 1].plot(sp["yr50_sev_fast_close"], ym, "o", color=PALETTE["vermilion"], ms=4.5, label=r"$\mathrm{RI}_{8}$ < 4.09 yr")
    ax5[1, 1].plot(sp["yr50_asb"], ym, "^", color=PALETTE["navy"], ms=4.5, label="Near-annual (λ₈ ≥ 0.80)")
    for idx_m, r in enumerate(sp.itertuples(index=False)):
        if pd.notna(r.yr50_sev_struct_lock) and pd.notna(r.yr50_sev_fast_close):
            ax5[1, 1].plot([r.yr50_sev_struct_lock, r.yr50_sev_fast_close], [idx_m, idx_m], color=PALETTE["gold"], lw=1.4, zorder=1)
        if pd.notna(r.yr50_sev_fast_close) and pd.notna(r.yr50_asb):
            ax5[1, 1].plot([r.yr50_sev_fast_close, r.yr50_asb], [idx_m, idx_m], color=PALETTE["navy"], lw=1.0, ls="--", zorder=1)
        elif pd.notna(r.yr50_sev_fast_close):
            ax5[1, 1].plot([r.yr50_sev_fast_close, 2100.0], [idx_m, idx_m], color=PALETTE["navy"], lw=1.0, ls=":", alpha=0.7, zorder=1)
            ax5[1, 1].plot(2100.0, idx_m, ">", color=PALETTE["navy"], ms=4.2, zorder=2)
            ax5[1, 1].text(2097.0, idx_m + 0.16, ">2100", fontsize=5.0, color=PALETTE["navy"], ha="right", va="bottom")
    ax5[1, 1].set_yticks(ym, sp["model"], fontsize=5.5)
    ax5[1, 1].set_xlim(2012, 2106)
    ax5[1, 1].set_ylim(-0.6, len(sp) - 0.3)
    ax5[1, 1].set_xlabel("50% global crossing year (SSP2-4.5)")
    ax5[1, 1].legend(frameon=False, fontsize=5.1, loc="lower right")
    panel_label(ax5[1, 1], "D", "Inter-ESM spread (SSP2-4.5)")

    src_s5 = pd.concat([cal.assign(record_type="calibration"), s10.assign(record_type="cmip6_summary")], ignore_index=True)
    fig5.canvas.draw()
    sa4, sb4, sc4, sd4 = fig5.axes
    fig5.set_size_inches(8.3, 6.35)
    axes_at(sa4, [.145, .595, .345, .330])
    axes_at(sb4, [.610, .595, .355, .330])
    axes_at(sc4, [.145, .095, .345, .320])
    axes_at(sd4, [.610, .095, .355, .320])
    for ax_i, ltr in ((sa4, "A"), (sb4, "B"), (sc4, "C"), (sd4, "D")):
        style_panel_axis(ax_i, ltr, tick_size=7.0)
    restyle_legend(sa4, "upper left", (.02, .98), ncol=2, size=4.9)
    restyle_legend(sb4, "upper left", (.02, .98), size=6.0)
    restyle_legend(sc4, "lower right", (.98, .02), size=5.7)
    restyle_legend(sd4, "lower right", (.98, .02), size=5.8)
    export_figure(fig5, "si_figure_04", src_s5)


    # SI Figure 5: Taxon-specific proportional heat sensitivity (A) and 2024-2025 high-cover sensitivity (B)
    s6 = pd.read_csv(TABLES / "table_S6.csv")
    adj_df = pd.read_csv(AUDIT / "adjacent_2024_2025_reefs.csv")

    fig7, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.3, 3.65))
    fig7.subplots_adjust(left=0.145, right=0.885, bottom=0.165, top=0.845, wspace=0.46)

    # Panel A: Taxon-specific proportional cover loss during severe heatwaves (DHW >= 8)
    tx_sub = s6[(s6["section"] == "Taxon Heatwave Proportional Loss") & (s6["stratum"].str.startswith("Severe Heatwave"))].copy()
    order_names = ["Pocilloporidae", "Montipora", "Acropora", "Porites", "Merulinidae", "Stress-Tolerant (Por+Mer)"]
    lbl_map = {
        "Pocilloporidae": "Pocilloporidae",
        "Montipora": "Montipora",
        "Acropora": "Acropora",
        "Porites": "Porites",
        "Merulinidae": "Merulinidae",
        "Stress-Tolerant (Por+Mer)": "Porites +\nMerulinidae",
    }
    col_map = {
        "Pocilloporidae": PALETTE["vermilion"],
        "Montipora": PALETTE["gold"],
        "Acropora": PALETTE["crimson"],
        "Porites": PALETTE["blue"],
        "Merulinidae": PALETTE["teal"],
        "Stress-Tolerant (Por+Mer)": PALETTE["navy"],
    }
    tx_sub = tx_sub.set_index("item").loc[order_names].reset_index()
    ya = np.arange(len(tx_sub))[::-1]
    ax1.axvline(0, ls=":", color=PALETTE["gray"], lw=0.9)
    for yi, r in zip(ya, tx_sub.itertuples()):
        ax1.barh(yi, r.estimate, height=0.56, color=col_map[r.item], alpha=0.88,
                 xerr=[[r.estimate - r.ci_low], [r.ci_high - r.estimate]],
                 error_kw=dict(lw=0.95, capsize=2.2))
        ax1.text(r.ci_high + 1.5, yi, f"{r.estimate:.1f}%", va="center", ha="left", fontsize=5.8, color=col_map[r.item], fontweight="bold")
    diff_row = s6[(s6["section"] == "1992-2025 Paired Taxon Differential TWFE") & (s6["item"] == "Acropora_minus_PorMer | diff_prop_loss | max_dhw") & (s6["stratum"].str.startswith("Heatwave"))].iloc[0]
    ax1.text(0.98, 0.05, f"Paired TWFE (DHW ≥ 4, Acr − Por/Mer)\nΔslope = +{diff_row['estimate']*100:.1f} pp / °C-wk\n(P = {diff_row['p']:.4f})",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=5.6,
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PALETTE["gray"], lw=0.45, alpha=0.92))
    ax1.set_yticks(ya, [lbl_map[k] for k in tx_sub["item"]], fontsize=6.8)
    ax1.set_xlim(-10, 56)
    ax1.set_xlabel("Proportional cover loss at DHW ≥ 8 (%)")
    panel_label(ax1, "A", "Taxon proportional sensitivity to severe heat")

    # Panel B: 2024-2025 high-cover sensitivity with exact HC3 t(df) CIs
    sub_a = adj_df.dropna(subset=["acr_2024", "non_acr_2024", "loss_2425_pp", "hc_2024", "dhw_2425"]).copy()
    ax2.axhline(0, ls=":", color=PALETTE["gray"], lw=0.9)
    sc = ax2.scatter(sub_a["acr_2024"], sub_a["loss_2425_pp"], c=sub_a["dhw_2425"], cmap="YlOrRd", s=26, edgecolors="#222222", lw=0.35, zorder=4)
    out_hi = sub_a[sub_a["hc_2024"] >= 55.0]
    ax2.scatter(out_hi["acr_2024"], out_hi["loss_2425_pp"], s=74, facecolors="none", edgecolors="#111111", lw=1.1, zorder=5, label="Initial cover ≥55%")
    acr_mean = sub_a["acr_2024"].mean()
    dhw_mean = sub_a["dhw_2425"].mean()
    sub_a["acr_c"] = sub_a["acr_2024"] - acr_mean
    sub_a["dhw_c"] = sub_a["dhw_2425"] - dhw_mean
    sub_a["acr_c_x_dhw_c"] = sub_a["acr_c"] * sub_a["dhw_c"]
    cols = ["acr_c", "non_acr_2024", "dhw_c", "acr_c_x_dhw_c"]
    fit = sm.OLS(sub_a["loss_2425_pp"], sm.add_constant(sub_a[cols])).fit(cov_type="HC3", use_t=True)
    for q, color, upper in [(0.25, PALETTE["navy"], False), (0.90, PALETTE["vermilion"], True)]:
        dhw = sub_a["dhw_2425"].quantile(q)
        group = sub_a[sub_a["dhw_2425"].ge(dhw_mean) if upper else sub_a["dhw_2425"].lt(dhw_mean)]
        xg = np.linspace(group["acr_2024"].min(), group["acr_2024"].max(), 60)
        pred = pd.DataFrame({"acr_c": xg - acr_mean, "non_acr_2024": sub_a["non_acr_2024"].median(),
                             "dhw_c": dhw - dhw_mean, "acr_c_x_dhw_c": (xg - acr_mean) * (dhw - dhw_mean)})
        pr = fit.get_prediction(sm.add_constant(pred, has_constant="add")).summary_frame()
        ax2.fill_between(xg, pr["mean_ci_lower"], pr["mean_ci_upper"], color=color, alpha=0.13, lw=0)
        ax2.plot(xg, pr["mean"], color=color, lw=1.4, label=f"DHW = {dhw:.1f}")
    ax2.text(0.97, 0.05, "Excl. HC ≥ 55% (n=58):\nAcr×DHW P = 0.096 (t₅₃)", transform=ax2.transAxes, ha="right", va="bottom", fontsize=5.5,
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=PALETTE["gray"], lw=0.4, alpha=0.92))
    ax2.set_xlabel("Initial Acropora cover in 2024 (%)")
    ax2.set_ylabel("2024–2025 hard coral loss (p.p.)")
    ax2.legend(frameon=False, fontsize=6.0, loc="upper left")
    panel_label(ax2, "B", "2024–2025 high-cover sensitivity")

    cax = fig7.add_axes([0.90, 0.165, 0.017, 0.68])
    cb = fig7.colorbar(sc, cax=cax)
    cb.set_label("2024–25 Max DHW", fontsize=7.0)
    cb.ax.tick_params(labelsize=6.3)

    for ax in (ax1, ax2):
        ax.tick_params(labelsize=6.8)
        ax.xaxis.label.set_fontsize(7.6)
        ax.yaxis.label.set_fontsize(7.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for t in ax.texts:
            if t.get_text() in ("A", "B"):
                t.set_fontsize(10.4)
            elif t.get_position() == (0.0, 1.0):
                t.set_fontsize(8.8)

    src_s5_2 = pd.concat([tx_sub.assign(record_type="taxon_prop_loss"), sub_a.assign(record_type="adjacent_2024_2025")], ignore_index=True)
    export_figure(fig7, "si_figure_05", src_s5_2)

def main() -> None:
    setup_rc()
    _cleanup_deprecated_figures()
    targets = sys.argv[1:]
    dispatch = {
        "1": figure1,
        "2": figure2,
        "3": figure3,
        "4": figure4,
        "5": figure5,
        "si": si_figures,
    }
    if not targets:
        for fn in (figure1, figure2, figure3, figure4, figure5, si_figures):
            fn()
    else:
        for t in targets:
            if t in dispatch:
                dispatch[t]()
            else:
                raise ValueError(f"Unknown figure target {t!r}; expected one of {sorted(dispatch)}")
    print("Generated figure targets in output/figures/:", ", ".join(targets or dispatch.keys()))


if __name__ == "__main__":
    main()
