"""Science Advances 级统一统计推断核心：TWFE 聚类稳健回归、分数 Logit、Aalen-Johansen 竞争风险、BH-FDR 与礁级自助重抽样。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.linalg import qr

from data_sources import SEED


def boot_two_sided_p(draws: np.ndarray) -> float:
    """Exact Monte Carlo nonzero two-sided bootstrap P-value: (2*min(k_le, k_ge) + 1) / (B + 1)."""
    arr = np.asarray(draws, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float(np.nan)
    k_le = int(np.sum(arr <= 0.0))
    k_ge = int(np.sum(arr >= 0.0))
    return float(min(1.0, (2 * min(k_le, k_ge) + 1) / (len(arr) + 1)))


def bh_fdr(p_values: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    out = np.full(n, np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return out
    pv = p[valid]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * m / (np.arange(1, m + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    res = np.empty(m)
    res[order] = q
    out[valid] = res
    return out


def reef_bootstrap_mean(
    data: pd.DataFrame,
    col: str,
    reef_col: str = "reef_key",
    n_boot: int = 10000,
    seed: int = SEED,
) -> dict:
    sub = data.dropna(subset=[col])
    if sub.empty:
        return dict(n_obs=0, n_reefs=0, estimate=np.nan, ci_low=np.nan, ci_high=np.nan)
    reef_means = sub.groupby(reef_col)[col].mean().to_numpy(dtype=float)
    n_reefs = len(reef_means)
    est = float(np.mean(reef_means))
    if n_reefs < 5:
        return dict(n_obs=len(sub), n_reefs=n_reefs, estimate=est, ci_low=np.nan, ci_high=np.nan)
    rng = np.random.default_rng(seed)
    draws = rng.choice(reef_means, size=(n_boot, n_reefs), replace=True).mean(axis=1)
    return dict(
        n_obs=len(sub),
        n_reefs=n_reefs,
        estimate=est,
        ci_low=float(np.quantile(draws, 0.025)),
        ci_high=float(np.quantile(draws, 0.975)),
    )


def reef_bootstrap_ratio_sum(
    data: pd.DataFrame,
    num_col: str,
    den_col: str,
    reef_col: str = "reef_key",
    n_boot: int = 10000,
    seed: int = SEED,
) -> dict:
    """按礁整群重抽样估计 sum(num) / sum(den) 的比例及 95% CI（用于类群净增/净损贡献占比）。"""
    sub = data.dropna(subset=[num_col, den_col])
    if sub.empty:
        return dict(n_obs=0, n_reefs=0, share=np.nan, ci_low=np.nan, ci_high=np.nan)
    g = sub.groupby(reef_col)[[num_col, den_col]].sum()
    nums = g[num_col].to_numpy(dtype=float)
    dens = g[den_col].to_numpy(dtype=float)
    n_reefs = len(nums)
    den_tot = float(dens.sum())
    est = float(nums.sum() / den_tot) if abs(den_tot) > 1e-12 else np.nan
    if n_reefs < 5:
        return dict(n_obs=len(sub), n_reefs=n_reefs, share=est, ci_low=np.nan, ci_high=np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_reefs, size=(n_boot, n_reefs))
    b_num = nums[idx].sum(axis=1)
    b_den = dens[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        draws = b_num / b_den
    draws = draws[np.isfinite(draws)]
    return dict(
        n_obs=len(sub),
        n_reefs=n_reefs,
        share=est,
        ci_low=float(np.quantile(draws, 0.025)) if len(draws) else np.nan,
        ci_high=float(np.quantile(draws, 0.975)) if len(draws) else np.nan,
    )


def fit_twfe(
    data: pd.DataFrame,
    outcome: str,
    covariates: list[str],
    focus_terms: list[str],
    label: str,
    add_reef_fe: bool = True,
    add_year_fe: bool = True,
    year_col: str = "yr1",
    cluster_col: str = "reef_key",
) -> tuple[object | None, pd.DataFrame, list[dict]]:
    """估计礁+年双向固定效应 OLS（礁级聚类 CR1 t 推断，QR 满秩处理共线 FE）。"""
    needed = list(dict.fromkeys([outcome, cluster_col] + covariates + ([year_col] if add_year_fe else [])))
    sub = data.dropna(subset=needed).copy()
    if add_reef_fe and not sub.empty:
        keep = sub.groupby(cluster_col)[cluster_col].transform("size").ge(2)
        sub = sub[keep].copy()

    if len(sub) < 15 or sub[cluster_col].nunique() < 8:
        rows = [
            dict(
                model=label,
                outcome=outcome,
                term=t,
                n_obs=len(sub),
                n_reefs=int(sub[cluster_col].nunique()) if len(sub) else 0,
                status="insufficient_support",
                beta=np.nan,
                se=np.nan,
                ci_low=np.nan,
                ci_high=np.nan,
                p=np.nan,
                r2=np.nan,
            )
            for t in focus_terms
        ]
        return None, sub, rows

    # 自动剔除当前子样本中方差为零的协变量，避免单一常数列导致整个子模型不可识别
    const_covs = [c for c in covariates if sub[c].astype(float).std(ddof=0) <= 1e-12]
    active_covs = [c for c in covariates if c not in const_covs]
    active_focus = [t for t in focus_terms if t in active_covs]

    blocks = [pd.Series(1.0, index=sub.index, name="const")]
    for c in active_covs:
        blocks.append(sub[c].astype(float))
    if add_reef_fe:
        blocks.append(pd.get_dummies(sub[cluster_col], prefix="reef", drop_first=True, dtype=float))
    if add_year_fe:
        blocks.append(pd.get_dummies(sub[year_col].astype(int), prefix="yr", drop_first=True, dtype=float))

    X_full = pd.concat(blocks, axis=1)
    names = list(X_full.columns)
    X_arr = X_full.to_numpy(dtype=float)

    # 保证焦点变量位于前部，仅对非焦点协变量和 FE 做 QR 满秩消冗
    focal_idx = [names.index(t) for t in active_focus if t in names]
    other_idx = [i for i in range(len(names)) if i not in focal_idx]
    rank_all = np.linalg.matrix_rank(X_arr)
    rank_other = np.linalg.matrix_rank(X_arr[:, other_idx]) if other_idx else 0
    if not focal_idx or rank_all < rank_other + len(focal_idx):
        rows = [
            dict(
                model=label,
                outcome=outcome,
                term=t,
                n_obs=len(sub),
                n_reefs=int(sub[cluster_col].nunique()),
                status="constant_in_subset" if t in const_covs else "collinear_focus",
                beta=np.nan,
                se=np.nan,
                ci_low=np.nan,
                ci_high=np.nan,
                p=np.nan,
                r2=np.nan,
            )
            for t in focus_terms
        ]
        return None, sub, rows

    if other_idx and rank_other > 0:
        _, _, piv = qr(X_arr[:, other_idx], mode="economic", pivoting=True)
        kept_other = [other_idx[i] for i in piv[:rank_other]]
    else:
        kept_other = []
    selected = focal_idx + kept_other
    design = pd.DataFrame(X_arr[:, selected], index=sub.index, columns=[names[i] for i in selected])
    y = sub[outcome].astype(float)
    fit = sm.OLS(y, design).fit(cov_type="cluster", cov_kwds={"groups": sub[cluster_col]}, use_t=True)
    ci = fit.conf_int()

    rows = []
    for t in focus_terms:
        if t in const_covs:
            rows.append(
                dict(
                    model=label,
                    outcome=outcome,
                    term=t,
                    n_obs=len(sub),
                    n_reefs=int(sub[cluster_col].nunique()),
                    status="constant_in_subset",
                    beta=np.nan,
                    se=np.nan,
                    ci_low=np.nan,
                    ci_high=np.nan,
                    p=np.nan,
                    r2=float(fit.rsquared),
                )
            )
        elif t in fit.params.index:
            rows.append(
                dict(
                    model=label,
                    outcome=outcome,
                    term=t,
                    n_obs=len(sub),
                    n_reefs=int(sub[cluster_col].nunique()),
                    status="estimated",
                    beta=float(fit.params[t]),
                    se=float(fit.bse[t]),
                    ci_low=float(ci.loc[t, 0]),
                    ci_high=float(ci.loc[t, 1]),
                    p=float(fit.pvalues[t]),
                    r2=float(fit.rsquared),
                )
            )
    fit._used = sub
    fit._design = design
    return fit, sub, rows


def _aj_point_estimate(times: np.ndarray, statuses: np.ndarray, eval_times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """给定数组计算 Aalen-Johansen CIF_1(t) 和 CIF_2(t) 在指定时间点的值。"""
    order = np.argsort(times)
    t_sorted = times[order]
    s_sorted = statuses[order]
    uniq_t = np.unique(t_sorted[s_sorted > 0])

    surv = 1.0
    cif1 = 0.0
    cif2 = 0.0
    t_grid = [0.0]
    c1_grid = [0.0]
    c2_grid = [0.0]

    for tj in uniq_t:
        at_risk = float(np.sum(t_sorted >= tj))
        if at_risk <= 0:
            break
        d1 = float(np.sum((t_sorted == tj) & (s_sorted == 1)))
        d2 = float(np.sum((t_sorted == tj) & (s_sorted == 2)))
        cif1 += surv * (d1 / at_risk)
        cif2 += surv * (d2 / at_risk)
        surv *= max(0.0, 1.0 - (d1 + d2) / at_risk)
        t_grid.append(float(tj))
        c1_grid.append(cif1)
        c2_grid.append(cif2)

    t_arr = np.asarray(t_grid)
    c1_arr = np.asarray(c1_grid)
    c2_arr = np.asarray(c2_grid)
    idx = np.searchsorted(t_arr, eval_times, side="right") - 1
    idx = np.clip(idx, 0, len(t_arr) - 1)
    return c1_arr[idx], c2_arr[idx]


def _aalen_johansen_with_boot(
    df: pd.DataFrame,
    time_col: str,
    status_col: str,
    eval_times: list[float] | np.ndarray = (1.0, 2.0, 3.0, 4.0, 5.0),
    reef_col: str = "reef_key",
    n_boot: int = 10000,
    seed: int = SEED,
) -> tuple[pd.DataFrame, np.ndarray | None, np.ndarray | None]:
    """计算 Aalen-Johansen 竞争风险累积发生率及 10,000 次礁级整群重抽样 95% 区间。"""
    sub = df.dropna(subset=[time_col, status_col]).copy()
    ev = np.asarray(eval_times, dtype=float)
    if len(sub) < 5:
        return pd.DataFrame(), None, None

    t_all = sub[time_col].to_numpy(dtype=float)
    s_all = sub[status_col].to_numpy(dtype=int)
    c1, c2 = _aj_point_estimate(t_all, s_all, ev)

    reef_groups = [
        (g[time_col].to_numpy(dtype=float), g[status_col].to_numpy(dtype=int))
        for _, g in sub.groupby(reef_col)
    ]
    n_reefs = len(reef_groups)
    rng = np.random.default_rng(seed)
    boot_c1 = np.empty((n_boot, len(ev)), dtype=float)
    boot_c2 = np.empty((n_boot, len(ev)), dtype=float)
    for b in range(n_boot):
        pick = rng.integers(0, n_reefs, size=n_reefs)
        bt = np.concatenate([reef_groups[i][0] for i in pick])
        bs = np.concatenate([reef_groups[i][1] for i in pick])
        boot_c1[b], boot_c2[b] = _aj_point_estimate(bt, bs, ev)

    rows = []
    for j, tj in enumerate(ev):
        rows.append(
            dict(
                time_yr=float(tj),
                n_trajectories=len(sub),
                n_reefs=n_reefs,
                cif_return=float(c1[j]),
                cif_return_low=float(np.quantile(boot_c1[:, j], 0.025)),
                cif_return_high=float(np.quantile(boot_c1[:, j], 0.975)),
                cif_truncated=float(c2[j]),
                cif_truncated_low=float(np.quantile(boot_c2[:, j], 0.025)),
                cif_truncated_high=float(np.quantile(boot_c2[:, j], 0.975)),
            )
        )
    return pd.DataFrame(rows), boot_c1, boot_c2


def aalen_johansen_cif(
    df: pd.DataFrame,
    time_col: str,
    status_col: str,
    eval_times: list[float] | np.ndarray = (1.0, 2.0, 3.0, 4.0, 5.0),
    reef_col: str = "reef_key",
    n_boot: int = 10000,
    seed: int = SEED,
) -> pd.DataFrame:
    out, _, _ = _aalen_johansen_with_boot(df, time_col, status_col, eval_times, reef_col, n_boot, seed)
    return out


def _aj_weighted_cifs(
    times: np.ndarray,
    statuses: np.ndarray,
    reef_idx: np.ndarray,
    weights: np.ndarray,
    eval_times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """用礁级抽样权重计算各次重抽样的两个累积发生率。"""
    times_grid, time_idx = np.unique(times, return_inverse=True)
    counts = np.zeros((3, weights.shape[1], len(times_grid)), dtype=float)
    np.add.at(counts, (statuses, reef_idx, time_idx), 1.0)
    at_risk = np.cumsum(counts.sum(axis=0)[:, ::-1], axis=1)[:, ::-1]
    risk = weights @ at_risk
    return_events = weights @ counts[1]
    trunc_events = weights @ counts[2]
    h_return = np.divide(return_events, risk, out=np.zeros_like(risk), where=risk > 0)
    h_trunc = np.divide(trunc_events, risk, out=np.zeros_like(risk), where=risk > 0)
    survive = np.cumprod(np.maximum(0.0, 1.0 - h_return - h_trunc)[:, :-1], axis=1)
    survive_before = np.column_stack((np.ones(len(weights)), survive))
    eval_idx = np.searchsorted(times_grid, eval_times, side="right")
    cifs = []
    for hazard in (h_return, h_trunc):
        cifs.append(np.column_stack((np.zeros(len(weights)), np.cumsum(survive_before * hazard, axis=1)))[:, eval_idx])
    return cifs[0], cifs[1]


def compare_aj_periods(
    df: pd.DataFrame,
    time_col: str,
    status_col: str,
    period_col: str = "era",
    early_era: str = "1986-2015",
    late_era: str = "2016-2025",
    eval_times: list[float] | np.ndarray = (3.0, 5.0),
    n_boot: int = 10000,
    seed: int = SEED,
) -> pd.DataFrame:
    """比较两期 CIF，按礁区出现时期分层抽样并保留跨期礁区的配对。"""
    sub = df.dropna(subset=[time_col, status_col])
    p1 = sub[sub[period_col] == early_era]
    p2 = sub[sub[period_col] == late_era]
    if len(p1) < 5 or len(p2) < 5:
        return pd.DataFrame()
    keys1, keys2 = set(p1["reef_key"]), set(p2["reef_key"])
    reef_to_idx = {key: i for i, key in enumerate(sorted(keys1 | keys2))}
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_boot + 1, len(reef_to_idx)))
    weights[0] = 1.0
    for group in (keys1 - keys2, keys2 - keys1, keys1 & keys2):
        if group:
            idx = np.array([reef_to_idx[key] for key in sorted(group)], dtype=int)
            picks = rng.choice(idx, size=(n_boot, len(idx)), replace=True)
            np.add.at(weights, (np.arange(1, n_boot + 1)[:, None], picks), 1.0)

    ev = np.asarray(eval_times, dtype=float)
    cifs = [
        _aj_weighted_cifs(
            period[time_col].to_numpy(dtype=float),
            period[status_col].to_numpy(dtype=int),
            period["reef_key"].map(reef_to_idx).to_numpy(dtype=int),
            weights,
            ev,
        )
        for period in (p1, p2)
    ]
    (r1, t1), (r2, t2) = cifs
    rows = []
    for j, tj in enumerate(ev):
        d_ret = r2[1:, j] - r1[1:, j]
        d_trn = t2[1:, j] - t1[1:, j]
        rows.append(
            dict(
                time_yr=float(tj),
                n_early=len(p1),
                reefs_early=len(keys1),
                n_late=len(p2),
                reefs_late=len(keys2),
                bootstrap_reps=n_boot,
                ret_early=float(r1[0, j]),
                ret_early_low=float(np.quantile(r1[1:, j], 0.025)),
                ret_early_high=float(np.quantile(r1[1:, j], 0.975)),
                ret_late=float(r2[0, j]),
                ret_late_low=float(np.quantile(r2[1:, j], 0.025)),
                ret_late_high=float(np.quantile(r2[1:, j], 0.975)),
                diff_ret=float(r2[0, j] - r1[0, j]),
                diff_ret_low=float(np.quantile(d_ret, 0.025)),
                diff_ret_high=float(np.quantile(d_ret, 0.975)),
                p_ret=boot_two_sided_p(d_ret),
                trn_early=float(t1[0, j]),
                trn_early_low=float(np.quantile(t1[1:, j], 0.025)),
                trn_early_high=float(np.quantile(t1[1:, j], 0.975)),
                trn_late=float(t2[0, j]),
                trn_late_low=float(np.quantile(t2[1:, j], 0.025)),
                trn_late_high=float(np.quantile(t2[1:, j], 0.975)),
                diff_trn=float(t2[0, j] - t1[0, j]),
                diff_trn_low=float(np.quantile(d_trn, 0.025)),
                diff_trn_high=float(np.quantile(d_trn, 0.975)),
                p_trn=boot_two_sided_p(d_trn),
            )
        )
    return pd.DataFrame(rows)


def fit_fractional_logit_doubling(
    data: pd.DataFrame,
    outcome_pct_col: str,
    juv_col: str,
    covariates: list[str],
    year_col: str = "yr0",
    cluster_col: str = "reef_key",
) -> tuple[object | None, dict]:
    """分数 Logit 准似然（带礁+年 FE），并计算幼体密度加倍的百分点有限差及 Delta 法 95% CI。"""
    needed = list(dict.fromkeys([outcome_pct_col, juv_col, cluster_col, year_col] + covariates))
    sub = data.dropna(subset=needed).copy()
    sub = sub[sub.groupby(cluster_col)[cluster_col].transform("size").ge(2)].copy()
    if len(sub) < 20 or sub[cluster_col].nunique() < 8:
        return None, dict(outcome=outcome_pct_col, n_obs=len(sub), n_reefs=int(sub[cluster_col].nunique()), ame_pp=np.nan, se_pp=np.nan, ci_low=np.nan, ci_high=np.nan, p=np.nan)

    y = np.clip(sub[outcome_pct_col].to_numpy(dtype=float) / 100.0, 0.0, 1.0)
    blocks = [
        pd.Series(1.0, index=sub.index, name="const"),
        sub[juv_col].astype(float),
    ]
    for c in covariates:
        blocks.append(sub[c].astype(float))
    blocks.append(pd.get_dummies(sub[cluster_col], prefix="reef", drop_first=True, dtype=float))
    blocks.append(pd.get_dummies(sub[year_col].astype(int), prefix="yr", drop_first=True, dtype=float))

    X_full = pd.concat(blocks, axis=1)
    names = list(X_full.columns)
    X_arr = X_full.to_numpy(dtype=float)
    f_idx = names.index(juv_col)
    o_idx = [i for i in range(len(names)) if i != f_idx]
    rank_o = np.linalg.matrix_rank(X_arr[:, o_idx])
    _, _, piv = qr(X_arr[:, o_idx], mode="economic", pivoting=True)
    sel = [f_idx] + [o_idx[i] for i in piv[:rank_o]]
    design = pd.DataFrame(X_arr[:, sel], index=sub.index, columns=[names[i] for i in sel])

    fit = sm.GLM(y, design, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": sub[cluster_col]})
    beta = fit.params.to_numpy(dtype=float)
    cov = fit.cov_params().to_numpy(dtype=float)

    X0 = design.to_numpy(dtype=float)
    X1 = X0.copy()
    X1[:, 0] += np.log(2.0)  # juv_col 严格为自然对数尺度 ln(juv0)（0%零值），+ln(2) 精确代表幼体密度翻倍

    def _ame(b):
        p0 = 1.0 / (1.0 + np.exp(-np.clip(X0 @ b, -30, 30)))
        p1 = 1.0 / (1.0 + np.exp(-np.clip(X1 @ b, -30, 30)))
        return float(np.mean(p1 - p0) * 100.0)

    est = _ame(beta)
    eps = 1e-6
    grad = np.zeros(len(beta))
    for k in range(len(beta)):
        bp = beta.copy()
        bm = beta.copy()
        bp[k] += eps
        bm[k] -= eps
        grad[k] = (_ame(bp) - _ame(bm)) / (2 * eps)
    se = float(np.sqrt(max(0.0, float(grad @ cov @ grad))))
    df_t = max(1, sub[cluster_col].nunique() - 1)
    t_crit = float(stats.t.ppf(0.975, df_t))
    p_val = float(2 * stats.t.sf(abs(est / se), df_t)) if se > 0 else np.nan
    return fit, dict(
        outcome=outcome_pct_col,
        n_obs=len(sub),
        n_reefs=int(sub[cluster_col].nunique()),
        ame_pp=est,
        se_pp=se,
        ci_low=est - t_crit * se,
        ci_high=est + t_crit * se,
        p=p_val,
        coef_logit=float(fit.params[juv_col]),
    )
