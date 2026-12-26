"""构建全面数据字典 data/data_dictionary.csv。"""
from __future__ import annotations

import sys

import pandas as pd

from data_sources import ROOT, save


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    rows = [
        ("reef_sites.csv", "reef_key", "text", "standardized_id", "144 个独立 LTMP 监测礁区的标准化主键（不含 NRM 区域及 MMP 近岸礁）"),
        ("reef_sites.csv", "nrm_region", "text", "category", "由 NRM 空间边界匹配的自然资源管理区"),
        ("reef_sites.csv", "shelf", "text", "category", "陆架位置（Various/Offshore/Unknown；零字面空格）"),
        ("photo_surveys.csv", "aims_year", "int", "ecological year", "严格 AIMS 珊瑚礁生态年（7月1日至次年6月30日，以结束年标记）"),
        ("photo_surveys.csv", "hc", "float", "%", "LTMP 9 m 固定样带照片法活硬珊瑚发布均值（mean）"),
        ("photo_surveys.csv", "Acropora..Other", "float", "%", "6 个硬珊瑚大类发布均值，按同礁同日连接"),
        ("photo_surveys.csv", "turf_algae / coralline_algae", "float", "%", "ALGAE 层下草皮藻与珊瑚藻覆盖度"),
        ("photo_surveys.csv", "macroalgae", "float", "%", "独立 MACROALGAE 层总大型藻覆盖度（绝不与 ALGAE 相加）"),
        ("photo_surveys.csv", "juvenile_density", "float", "ind./m^2", "直径 <5 cm 幼年珊瑚每平方米可定着面积密度（0% 零值）"),
        ("photo_surveys.csv", "herbivores_restricted", "float", "ind./transect", "植食性鱼类丰度（严格仅使用 count_group='restricted'）"),
        ("manta_surveys.csv", "hc", "float", "%", "LTMP 拖曳目视法（manta tow）全礁硬珊瑚发布均值（独立平台，绝不与照片法混用）"),
        ("cots_surveys.csv", "cotsptow", "float", "ind./tow", "每拖曳样带棘冠海星密度（>=0.22 初期暴发，>=1.0 严重暴发）"),
        ("reef_year_compound_exposure.csv", "max_dhw", "float", "degC-weeks", "AIMS 生态年度（7月–次年6月）基于 NOAA CoralTemp v3.1 提取的年度最高 DHW"),
        ("reef_year_compound_exposure.csv", "cyclone_wind_max", "float", "m/s", "BOM 气旋轨迹 100 km 内径向 10 分钟持续风速代理最大值（>=17.5 m/s 急性暴露；>=33.0 m/s Cat 3+ 重度）"),
        ("reef_year_compound_exposure.csv", "cots_observed", "int", "0/1", "该礁年是否具有 COTS 实测调查（避免未测年份静默混同 0）"),
        ("reef_year_compound_exposure.csv", "severe_disturbance", "int", "0/1", "重度复合扰动：DHW>=8 或 Cat 3+ 气旋(>=33.0 m/s) 或 COTS>=1.0/tow"),
        ("photo_intervals.csv", "abs_loss", "float", "percentage points", "间隔绝对损失 hc0 - hc1（负值表示净增长）"),
        ("photo_intervals.csv", "prop_loss", "float", "proportion", "相对损失 (hc0 - hc1) / hc0"),
        ("photo_intervals.csv", "prev_hc0", "float", "%", "滞后一期起始硬珊瑚覆盖度（用于抗 RTM 稳健性检验）"),
        ("photo_intervals.csv", "bc_early", "float", "0-1 index", "平方根变换 6 类群相对组成与该礁最早 3 次调查参照之间的 Bray-Curtis 相异度"),
        ("recovery_trajectories_*.csv", "status_base_severe", "int", "0/1/2", "竞争风险终点：1=在下次重度扰动(DHW>=8/Cat3+/COTS>=1)前返回近期基线；2=被截断；0=右删失"),
        ("recovery_trajectories_*.csv", "status_base_bio / time_base_bio_yr", "int / float", "0/1/2 / yr", "主下降队列的下降匹配终点；重度暴露直接计入，非重度暴露须匹配低谷后相邻调查间实测下降"),
        ("recovery_trajectories_*.csv", "status_base_heat_obs_end / time_base_heat_obs_end_yr", "int / float", "0/1/2 / yr", "仅 DHW>=4 截断，随访截至末次覆盖度调查"),
        ("table_S4.csv", "n_obs / n_reefs / n_reefs_early / n_reefs_late", "int", "rows / reefs", "竞争风险敏感性行中依次为两期有效轨迹数之和、两期礁区并集及分期去重礁数"),
        ("table_S10.csv", "median / secondary (thermal tolerance rows)", "float", "year or yr", "年度峰值推导的跨模式中位数上下界，未跨里程碑日期以 2101 截断"),
        ("recovery_trajectories_*.csv", "status_joint_severe", "int", "0/1/2", "严格嵌套联合参照 max(baseline_hc, early_ref_hc) 的竞争风险终点（定义同上）"),
        ("recovery_trajectories_*.csv", "status_ref_severe", "int", "0/1/2", "达到早期历史参照的竞争风险终点（仅限于低谷低于早期参照的轨迹）"),
        ("global_intervals.csv", "max_dhw", "float", "degC-weeks", "Walker 等 (2024) 全球站点在调查间隔内匹配 NOAA CRW 5 km 逐日事件的最高 DHW"),
        ("global_intervals.csv", "basin_group", "text", "category", "全球海洋生物区划（含剔除大堡礁的独立样本与四大热带珊瑚海盆）"),
        ("cmip6_window_closure.csv", "pct_sev_fast_close", "float", "%", "年度重度白化（DHW>=8）高斯平滑重访周期缩短至 < 4.09 年的珊瑚礁格点占比"),
        ("cmip6_window_closure.csv", "pct_sev_trap_zone", "float", "%", "处于结构恢复锁定与速生覆盖关闭之间（4.09 <= RI < 10.0 年）的表观韧性陷阱区礁点占比"),
    ]
    df = pd.DataFrame(rows, columns=["dataset", "variable", "dtype", "unit", "definition"])
    save(df, ROOT / "data" / "data_dictionary.csv")
    print(f"数据字典已写入: {len(df)} 项", flush=True)


if __name__ == "__main__":
    main()
