"""Statistical analysis & publication-quality figure generation (v3).

Fixes from 7-judge peer review:
  - J7-01: Fixed fig4(a) blank plot (explicit string normalization of kappa labels) & plots all 4 curves of 2x2 ablation.
  - J7-03: fig2 legend placed outside below x-axis, ylim=[-0.06, 1.06], median + IQR across seeds.
  - J7-04: fig5(c) labels m=1, 2, 3 directly on representative curve with proper math x-label.
  - J7-05: Unified naming ("SCP", "SS-MCP-CDF" dark navy across all figures), math labels, bar value labels on fig6(a).
  - Adds fig7_pareto_frontier.{png,pdf} (CCV vs Avg. Size & Marg. Cov across alpha).
  - STAT-04/STAT-06: Adds paired t-test 95% CIs, exact Wilcoxon p-values (when no ties), N_eff, Holm p-value floor,
    and Nemenyi CD (alpha=0.05) in statistical_tests.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT.parent / "figures"

CORE_METHODS = [
    "SCP",
    "MCP",
    "MCP_cap",
    "MCP_smax",
    "RarePoolCP",
    "ClusteredCP",
    "FuzzyCCP",
    "SS_MCP_auto",
    "SS_MCP_cv",
    "SS_MCP_CDF",
]

PALETTE = {
    "SCP": "#7f7f7f",
    "MCP": "#d55e00",
    "MCP_cap": "#e69f00",
    "MCP_smax": "#f0c808",
    "RarePoolCP": "#56b4e9",
    "ClusteredCP": "#8c564b",
    "FuzzyCCP": "#cc79a7",
    "SS_MCP_auto": "#0072b2",
    "SS_MCP_cv": "#009e73",
    "SS_MCP_CDF": "#1f4e79",          # Dark navy everywhere!
    "LS_WCP_MLLS": "#f0a30a",
    "LS_WCP_TS_MLLS": "#d95f02",
    "LS_WCP_BCTS_MLLS": "#bcbd22",
    "LS_WCP_BBSE": "#9467bd",
    "LS_WCP_Oracle": "#6b4c9a",
    "SS_MCP_LS_TS_MLLS": "#17becf",
    "SS_MCP_LS_BCTS_MLLS": "#2ca02c",
    "SS_MCP_LS_Oracle": "#000000",
    "SS_MCP_CDF_LS_MLLS": "#393b79",
    "SS_MCP_CDF_LS_TS_MLLS": "#1f4e79",
    "SS_MCP_CDF_LS_BCTS_MLLS": "#0b2545",
    "SS_MCP_CDF_LS_BBSE": "#4e79a7",
    "SS_MCP_CDF_LS_Oracle": "#000000",
}

DISPLAY_NAMES = {
    "SCP": "SCP",
    "MCP": "MCP (exact)",
    "MCP_cap": "MCP-cap",
    "MCP_smax": "MCP-smax",
    "RarePoolCP": "RarePoolCP",
    "ClusteredCP": "ClusteredCP",
    "FuzzyCCP": "FuzzyCCP",
    "SS_MCP_auto": "SS-MCP (auto)",
    "SS_MCP_cv": "SS-MCP (CV)",
    "SS_MCP_CDF": "SS-MCP-CDF",
    "LS_WCP_MLLS": "LS-WCP (MLLS)",
    "LS_WCP_TS_MLLS": "LS-WCP (TS-MLLS)",
    "LS_WCP_BCTS_MLLS": "LS-WCP (BCTS-MLLS)",
    "LS_WCP_BBSE": "LS-WCP (BBSE)",
    "LS_WCP_Oracle": "LS-WCP (Oracle)",
    "SS_MCP_LS_TS_MLLS": "SS-MCP-LS (TS-MLLS)",
    "SS_MCP_LS_BCTS_MLLS": "SS-MCP-LS (BCTS-MLLS)",
    "SS_MCP_LS_Oracle": "SS-MCP-LS (Oracle)",
    "SS_MCP_CDF_LS_TS_MLLS": "SS-MCP-CDF-LS (TS-MLLS)",
    "SS_MCP_CDF_LS_BCTS_MLLS": "SS-MCP-CDF-LS (BCTS-MLLS)",
    "SS_MCP_CDF_LS_Oracle": "SS-MCP-CDF-LS (Oracle)",
}

# Studentized range q_0.05 / sqrt(2) values for Nemenyi test (Demsar 2006)
NEMENYI_Q05 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
    7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219,
    12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426,
    17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544, 21: 3.569,
}


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    })


def studentized_ci(values: np.ndarray, ci: float = 0.95) -> Tuple[float, float]:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return float("nan"), float("nan")
    if n == 1:
        return float(v[0]), float(v[0])
    mu = float(v.mean())
    se = float(v.std(ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf((1.0 + ci) / 2.0, df=n - 1))
    return mu - t_crit * se, mu + t_crit * se


def bootstrap_ci(values: np.ndarray, n_boot: int = 10000, seed: int = 42, ci: float = 0.95) -> Tuple[float, float]:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    lo = (1.0 - ci) / 2.0 * 100.0
    hi = (1.0 + ci) / 2.0 * 100.0
    return float(np.percentile(means, lo)), float(np.percentile(means, hi))


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * p)
        running_max = max(running_max, val)
        adj[k] = float(running_max)
    return adj


def cohens_dz(diff: np.ndarray) -> float:
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return float("nan")
    sd = float(np.std(d, ddof=1))
    if sd == 0.0:
        return float("nan")
    return float(np.mean(d) / sd)


def _paired_block(piv: pd.DataFrame, ref_name: str, comparators: Sequence[str]) -> Dict[str, dict]:
    ref = piv[ref_name].to_numpy()
    m_comp = len([m for m in comparators if m != ref_name and m in piv.columns])
    p_raw: Dict[str, float] = {}
    det: Dict[str, dict] = {}
    for m in comparators:
        if m == ref_name or m not in piv.columns:
            continue
        other = piv[m].to_numpy()
        diff = ref - other
        nz = diff[np.abs(diff) > 1e-12]
        n_eff = int(len(nz))
        has_ties = len(np.unique(np.round(np.abs(nz), 12))) < len(nz)
        try:
            if n_eff == 0:
                w_stat, w_p = 0.0, 1.0
            else:
                w_method = "approx" if has_ties else "exact"
                w_stat, w_p = stats.wilcoxon(diff, zero_method="wilcox", method=w_method)
        except ValueError:
            w_stat, w_p = float("nan"), 1.0
        try:
            _, t_p = stats.ttest_rel(ref, other)
        except ValueError:
            t_p = 1.0
        t_lo, t_hi = studentized_ci(diff)
        p_floor = float(min(1.0, m_comp * 2.0 / (2.0 ** n_eff))) if n_eff > 0 else 1.0
        p_raw[m] = float(w_p)
        det[m] = {
            "mean_ref": round(float(ref.mean()), 4),
            "sd_ref": round(float(ref.std(ddof=1)), 4) if len(ref) > 1 else 0.0,
            "mean_other": round(float(other.mean()), 4),
            "sd_other": round(float(other.std(ddof=1)), 4) if len(other) > 1 else 0.0,
            "mean_diff_ref_minus_other": round(float(diff.mean()), 4),
            "ci95_t_diff": [round(t_lo, 4), round(t_hi, 4)],
            "cohens_dz": round(cohens_dz(diff), 3),
            "n_eff": n_eff,
            "holm_p_floor": round(p_floor, 5),
            "wilcoxon_stat": None if np.isnan(w_stat) else round(float(w_stat), 3),
            "wilcoxon_p": float(w_p),
            "ttest_p": float(t_p),
        }
    adj = holm_bonferroni(p_raw)
    for m in det:
        det[m]["wilcoxon_p_holm"] = adj[m]
    return det


def _exp1_stats_subset(d10: pd.DataFrame) -> dict:
    methods = [m for m in CORE_METHODS if m in d10["method"].unique()]
    metrics_cfg = [
        ("ccv", True),
        ("worst_cov", False),
        ("macro_cov", False),
        ("minority_cov", False),
        ("avg_size", True),
        ("trivial_rate", True),
        ("marg_gap", True),
    ]
    res = {}
    for metric, lower_better in metrics_cfg:
        piv = d10.groupby(["dataset", "method"])[metric].mean().unstack("method")[methods].dropna()
        if len(piv) < 3:
            continue
        k = len(methods)
        N = len(piv)
        f_stat, f_p = stats.friedmanchisquare(*[piv[m].to_numpy() for m in methods])
        rank_df = piv.rank(axis=1, ascending=lower_better, method="average")
        avg_ranks = {m: round(float(rank_df[m].mean()), 3) for m in methods}
        q_val = NEMENYI_Q05.get(k, 3.164)
        nemenyi_cd = float(q_val * np.sqrt(k * (k + 1) / (6.0 * N)))
        res[metric] = {
            "n_datasets": int(N),
            "n_methods": int(k),
            "lower_better": lower_better,
            "friedman_chi2": round(float(f_stat), 3),
            "friedman_p": float(f_p),
            "nemenyi_cd_0.05": round(nemenyi_cd, 3),
            "avg_ranks": avg_ranks,
            "paired_vs_SS_MCP_CDF": _paired_block(piv, "SS_MCP_CDF", methods),
            "paired_vs_SS_MCP_cv": _paired_block(piv, "SS_MCP_cv", methods),
            "paired_vs_MCP_smax": _paired_block(piv, "MCP_smax", methods),
        }
    return res


def run_statistical_tests(df1: pd.DataFrame, df2: pd.DataFrame) -> dict:
    out: Dict[str, dict] = {}
    d10 = df1[np.isclose(df1["alpha"], 0.10)].copy()
    out["exp1_alpha_0.10_all14"] = _exp1_stats_subset(d10)
    out["exp1_alpha_0.10_ir_ge_5"] = _exp1_stats_subset(d10[d10["imbalance_ratio"] >= 5.0])

    ls_methods = [
        "SCP", "MCP_cap", "MCP_smax", "RarePoolCP", "ClusteredCP", "FuzzyCCP",
        "LS_WCP_MLLS", "LS_WCP_TS_MLLS", "LS_WCP_BCTS_MLLS", "LS_WCP_BBSE",
        "SS_MCP_auto", "SS_MCP_CDF",
        "SS_MCP_LS_TS_MLLS", "SS_MCP_LS_BCTS_MLLS",
        "SS_MCP_CDF_LS_MLLS", "SS_MCP_CDF_LS_TS_MLLS", "SS_MCP_CDF_LS_BCTS_MLLS", "SS_MCP_CDF_LS_BBSE",
    ]
    exp2_tests = {}
    for sname in ("minor_drop_0.2x", "iid", "minor_surge_2.5x", "minor_surge_5x", "uniform"):
        sub = df2[df2["shift"] == sname]
        exp2_tests[sname] = {}
        present = [m for m in ls_methods if m in sub["method"].unique()]
        for metric, lower_better in (("marg_gap", True), ("ccv", True), ("macro_cov", False), ("avg_size", True)):
            piv = sub.groupby(["dataset", "method"])[metric].mean().unstack("method")[present].dropna()
            if len(piv) < 3:
                continue
            f_stat, f_p = stats.friedmanchisquare(*[piv[m].to_numpy() for m in present])
            k, N = len(present), len(piv)
            q_val = NEMENYI_Q05.get(k, 3.517)
            cd = float(q_val * np.sqrt(k * (k + 1) / (6.0 * N)))
            exp2_tests[sname][metric] = {
                "n_datasets": int(N),
                "friedman_chi2": round(float(f_stat), 3),
                "friedman_p": float(f_p),
                "nemenyi_cd_0.05": round(cd, 3),
                "paired_vs_SS_MCP_CDF_LS_BCTS_MLLS": _paired_block(piv, "SS_MCP_CDF_LS_BCTS_MLLS", present),
                "paired_vs_SS_MCP_CDF_LS_TS_MLLS": _paired_block(piv, "SS_MCP_CDF_LS_TS_MLLS", present),
            }
    out["exp2_label_shift"] = exp2_tests

    stat_path = RESULTS_DIR / "statistical_tests.json"
    stat_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved statistical tests -> {stat_path}")
    return out


def _agg_subset(ds_means: pd.DataFrame, metrics: Sequence[str], out_path: Path) -> None:
    agg_rows = []
    for (alpha, method), g in ds_means.groupby(["alpha", "method"]):
        row = {"alpha": alpha, "method": method, "n_datasets": len(g)}
        for m in metrics:
            v = g[m].to_numpy(dtype=np.float64)
            v = v[np.isfinite(v)]
            lo, hi = bootstrap_ci(v, n_boot=5000, seed=42)
            row[f"{m}_mean"] = round(float(v.mean()), 4)
            row[f"{m}_sd"] = round(float(v.std(ddof=1)), 4) if len(v) > 1 else 0.0
            row[f"{m}_ci_lo"] = round(lo, 4)
            row[f"{m}_ci_hi"] = round(hi, 4)
        agg_rows.append(row)
    pd.DataFrame(agg_rows).to_csv(out_path, index=False)


def _norm_kappa(val) -> str:
    s = str(val).strip()
    if s.lower() == "inf":
        return "inf"
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else str(f)
    except ValueError:
        return s


def save_summaries(df1, df2, df3a, df3b, df3c, df4a, df4b, df4c) -> None:
    metrics = [
        "marg_cov", "marg_gap", "macro_cov", "worst_cov", "ccv", "minority_cov",
        "avg_size", "norm_size", "empty_rate", "singleton_rate", "trivial_rate",
        "singleton_cov", "cal_time_ms",
    ]
    ds_means_1 = df1.groupby(["alpha", "dataset", "imbalance_ratio", "method"])[metrics].mean().reset_index()
    ds_means_1.to_csv(RESULTS_DIR / "exp1_per_dataset_means.csv", index=False)
    _agg_subset(ds_means_1, metrics, RESULTS_DIR / "exp1_summary_across_datasets.csv")
    _agg_subset(ds_means_1[ds_means_1["imbalance_ratio"] >= 5.0], metrics, RESULTS_DIR / "exp1_summary_ir_ge_5.csv")

    df1[np.isclose(df1["alpha"], 0.10)].groupby(["dataset", "imbalance_ratio", "method"])[
        ["ccv", "tv_score_all", "tv_score_minor"]
    ].mean().reset_index().to_csv(RESULTS_DIR / "exp1_tv_diagnostics.csv", index=False)

    ls_cols = [
        "marg_cov", "marg_gap", "macro_cov", "worst_cov", "ccv", "minority_cov",
        "avg_size", "trivial_rate", "temp_cal", "bcts_temp",
        "tv_err_mlls", "tv_err_ts_mlls", "tv_err_bcts_mlls", "tv_err_bbse",
    ]
    ds_means_2 = df2.groupby(["shift", "dataset", "method"])[ls_cols].mean().reset_index()
    ds_means_2.groupby(["shift", "method"])[ls_cols].mean().reset_index().to_csv(RESULTS_DIR / "exp2_summary.csv", index=False)

    m3 = [c for c in metrics if c != "cal_time_ms"]
    df3a.groupby(["classifier", "dataset", "method"])[m3].mean().groupby(["classifier", "method"])[m3].mean().reset_index().to_csv(RESULTS_DIR / "exp3a_classifiers_summary.csv", index=False)
    df3b.groupby(["score_type", "dataset", "method"])[m3].mean().groupby(["score_type", "method"])[m3].mean().reset_index().to_csv(RESULTS_DIR / "exp3b_scores_summary.csv", index=False)
    df3c.groupby(["max_set_size", "dataset", "method"])[
        ["accept_rate", "abstain_rate", "accepted_cov", "accepted_avg_size", "minority_accept_rate", "accepted_minority_cov", "aurc"]
    ].mean().groupby(["max_set_size", "method"])[
        ["accept_rate", "abstain_rate", "accepted_cov", "accepted_avg_size", "minority_accept_rate", "accepted_minority_cov", "aurc"]
    ].mean().reset_index().to_csv(RESULTS_DIR / "exp3c_selective_summary.csv", index=False)

    df4a = df4a.copy()
    df4a["kappa_str"] = df4a["kappa"].apply(_norm_kappa)
    df4a.groupby(["variant", "kappa_str", "dataset"])[["ccv", "worst_cov", "macro_cov", "marg_cov", "avg_size", "trivial_rate"]].mean().groupby(["variant", "kappa_str"])[["ccv", "worst_cov", "macro_cov", "marg_cov", "avg_size", "trivial_rate"]].mean().reset_index().rename(columns={"kappa_str": "kappa"}).to_csv(RESULTS_DIR / "exp4a_kappa_summary.csv", index=False)
    df4b.groupby(["budget", "dataset", "method"])[["ccv", "worst_cov", "macro_cov", "avg_size", "trivial_rate", "min_nc"]].mean().groupby(["budget", "method"])[["ccv", "worst_cov", "macro_cov", "avg_size", "trivial_rate", "min_nc"]].mean().reset_index().to_csv(RESULTS_DIR / "exp4b_budget_summary.csv", index=False)
    df4c.groupby(["alpha", "dataset", "method"])[["marg_cov", "macro_cov", "worst_cov", "ccv", "minority_cov", "avg_size", "trivial_rate"]].mean().groupby(["alpha", "method"])[["marg_cov", "macro_cov", "worst_cov", "ccv", "minority_cov", "avg_size", "trivial_rate"]].mean().reset_index().to_csv(RESULTS_DIR / "exp4c_pareto_summary.csv", index=False)


# ---------------------------------------------------------------------------
# Publication Figures (fig1 - fig7)
# ---------------------------------------------------------------------------

def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"  saved figure {stem}.png / .pdf")


def plot_fig1_rq1_tradeoff(df1: pd.DataFrame) -> None:
    d10 = df1[np.isclose(df1["alpha"], 0.10)]
    methods = [m for m in CORE_METHODS if m in d10["method"].unique()]
    ds_m = d10.groupby(["dataset", "method"])[["ccv", "avg_size", "trivial_rate"]].mean().reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    specs = [
        ("ccv", "CCV ↓"),
        ("avg_size", "Average Prediction Set Size ↓"),
        ("trivial_rate", "Trivial Full-Label Set Rate ↓"),
    ]
    x = np.arange(len(methods))
    for ax, (col, ylabel) in zip(axes, specs):
        means, lo_errs, hi_errs, colors = [], [], [], []
        for m in methods:
            vals = ds_m[ds_m["method"] == m][col].to_numpy()
            mu = float(vals.mean())
            lo, hi = bootstrap_ci(vals, n_boot=5000, seed=42)
            means.append(mu)
            lo_errs.append(max(0.0, mu - lo))
            hi_errs.append(max(0.0, hi - mu))
            colors.append(PALETTE[m])
        ax.bar(x, means, yerr=[lo_errs, hi_errs], capsize=2.8, color=colors, edgecolor="black", linewidth=0.5, alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels([DISPLAY_NAMES[m] for m in methods], rotation=35, ha="right", fontsize=7.6)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel.replace(" ↓", ""))
    fig.suptitle(r"RQ1: Classwise Coverage vs. Efficiency Across 14 Datasets ($\alpha = 0.10$, 95% Bootstrap CI)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig1_rq1_main_comparison")


def plot_fig2_per_dataset_worst_cov(df1: pd.DataFrame) -> None:
    d10 = df1[np.isclose(df1["alpha"], 0.10)]
    order = d10.groupby("dataset")["imbalance_ratio"].first().sort_values(ascending=False).index.tolist()
    methods = ["SCP", "MCP_cap", "MCP_smax", "ClusteredCP", "FuzzyCCP", "SS_MCP_CDF"]
    markers = {"SCP": "s", "MCP_cap": "^", "MCP_smax": "v", "ClusteredCP": "D", "FuzzyCCP": "P", "SS_MCP_CDF": "*"}

    fig, ax = plt.subplots(figsize=(12.6, 4.9))
    x = np.arange(len(order))
    offsets = np.linspace(-0.28, 0.28, len(methods))
    for off, m in zip(offsets, methods):
        g = d10[d10["method"] == m].groupby("dataset")["worst_cov"]
        med = g.median().reindex(order).to_numpy()
        q25 = g.quantile(0.25).reindex(order).to_numpy()
        q75 = g.quantile(0.75).reindex(order).to_numpy()
        yerr_lo = np.maximum(0.0, med - q25)
        yerr_hi = np.maximum(0.0, q75 - med)
        ax.errorbar(
            x + off, med, yerr=[yerr_lo, yerr_hi],
            fmt=markers[m], color=PALETTE[m], markersize=6.0, linewidth=1.1,
            capsize=2.2, label=DISPLAY_NAMES[m],
        )
    ax.axhline(0.90, color="black", linestyle="--", linewidth=1.0, label=r"Target $1 - \alpha = 0.90$")
    labels = [f"{d}\n(IR={d10[d10['dataset']==d]['imbalance_ratio'].iloc[0]:.1f})" for d in order]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("Worst-Class Coverage (median, IQR)")
    ax.set_ylim(-0.06, 1.06)
    ax.set_title(r"Per-Dataset Worst-Class Coverage Ordered by Imbalance Ratio ($\alpha = 0.10$, 20 Seeds)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=True, fontsize=8)
    fig.tight_layout()
    save_fig(fig, "fig2_per_dataset_worst_coverage")


def plot_fig3_label_shift(df2: pd.DataFrame) -> None:
    shifts = ["minor_drop_0.2x", "iid", "minor_surge_2.5x", "minor_surge_5x", "uniform"]
    shift_labels = ["Minor\n0.2×", "i.i.d.\n(1×)", "Minor\n2.5×", "Minor\n5×", "Uniform\n(1/K)"]
    methods = [
        "SCP", "MCP_cap", "MCP_smax", "LS_WCP_BCTS_MLLS",
        "SS_MCP_auto", "SS_MCP_CDF_LS_BCTS_MLLS", "SS_MCP_CDF_LS_Oracle",
    ]
    markers = {
        "SCP": "s", "MCP_cap": "^", "MCP_smax": "v", "LS_WCP_BCTS_MLLS": "P",
        "SS_MCP_auto": "o", "SS_MCP_CDF_LS_BCTS_MLLS": "*", "SS_MCP_CDF_LS_Oracle": "D",
    }

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))
    specs = [("marg_cov", "Marginal Coverage"), ("ccv", "CCV"), ("avg_size", "Average Set Size")]
    x = np.arange(len(shifts))
    for ax, (col, ylabel) in zip(axes, specs):
        for m in methods:
            if m not in df2["method"].unique():
                continue
            vals = [float(df2[(df2["shift"] == s) & (df2["method"] == m)].groupby("dataset")[col].mean().mean()) for s in shifts]
            ls = ":" if "Oracle" in m else "-"
            ax.plot(x, vals, linestyle=ls, marker=markers[m], color=PALETTE[m], linewidth=1.7, markersize=5.8, label=DISPLAY_NAMES[m])
        if col == "marg_cov":
            ax.axhline(0.90, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(shift_labels)
        ax.set_title(ylabel)
        ax.set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.10), frameon=True, fontsize=8)
    fig.suptitle(r"RQ2: Robustness Under Controlled Test-Time Label Shift (10 Datasets, $\alpha = 0.10$)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig3_rq2_label_shift")


def plot_fig4_kappa_budget(df4a: pd.DataFrame, df4b: pd.DataFrame) -> None:
    df4a = df4a.copy()
    df4a["kappa_str"] = df4a["kappa"].apply(_norm_kappa)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
    k_order = ["0", "2", "5", "10", "20", "50", "100", "inf"]
    xk = np.arange(len(k_order))
    ax1 = axes[0]
    specs = (
        ("SS_MCP_global", "#0072b2", "-", "o", "SS-MCP (global ref, $s_{\\max}$ cap)"),
        ("SS_MCP_macro", "#009e73", "--", "s", "SS-MCP (macro ref, $s_{\\max}$ cap)"),
        ("SS_MCP_CDF_global", "#e69f00", "-.", "^", "SS-MCP-CDF (global ref)"),
        ("SS_MCP_CDF_macro", "#1f4e79", "-", "*", "SS-MCP-CDF (macro ref)"),
    )
    for var, color, ls, mk, lbl in specs:
        sub = df4a[df4a["variant"] == var]
        if sub.empty:
            continue
        gk = sub.groupby(["kappa_str", "dataset"])["ccv"].mean().groupby("kappa_str").mean().reindex(k_order)
        ax1.plot(xk, gk.to_numpy(dtype=np.float64), linestyle=ls, marker=mk, color=color, linewidth=1.9, markersize=6.0, label=lbl)
    ax1.set_xticks(xk)
    ax1.set_xticklabels(["0\n(MCP-$s_{\\max}$)", "2", "5", "10\n($1/\\alpha$)", "20", "50", "100", "∞"], fontsize=8)
    ax1.set_xlabel(r"Shrinkage Strength $\kappa$")
    ax1.set_ylabel("CCV ↓")
    ax1.set_title(r"(a) $2 \times 2$ Factorial Ablation (Identical $s_{\max}$ Cap)")
    ax1.legend(frameon=True, fontsize=7.5, loc="upper left")

    b_order = ["75", "150", "300", "600", "full"]
    xb = np.arange(len(b_order))
    ax2 = axes[1]
    for m in ("SCP", "MCP_cap", "MCP_smax", "RarePoolCP", "ClusteredCP", "FuzzyCCP", "SS_MCP_CDF"):
        if m not in df4b["method"].unique():
            continue
        gb = df4b[df4b["method"] == m].groupby(["budget", "dataset"])["ccv"].mean().groupby("budget").mean().reindex(b_order)
        ax2.plot(xb, gb.to_numpy(dtype=np.float64), "-o", color=PALETTE[m], linewidth=1.7, markersize=5.2, label=DISPLAY_NAMES[m])
    ax2.set_xticks(xb)
    ax2.set_xticklabels(["75", "150", "300", "600", "Full"])
    ax2.set_xlabel(r"Stratified Calibration Budget ($n_{\mathrm{cal}}$)")
    ax2.set_ylabel("CCV ↓")
    ax2.set_title(r"(b) Small-Sample Breakdown vs. $n_{\mathrm{cal}}$")
    ax2.legend(frameon=True, fontsize=7.5, ncol=2)

    fig.suptitle(r"Ablations & Sensitivity Analyses ($\alpha = 0.10$, 6 Imbalanced Datasets)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig4_ablations_kappa_budget")


def plot_fig5_rq3(df3a: pd.DataFrame, df3b: pd.DataFrame, df3c: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    methods = ["SCP", "MCP_cap", "MCP_smax", "ClusteredCP", "FuzzyCCP", "SS_MCP_CDF"]
    present = [m for m in methods if m in df3a["method"].unique()]
    w = 0.80 / len(present)

    clfs = ["LogReg", "RF", "HGB", "MLP"]
    x = np.arange(len(clfs))
    for i, m in enumerate(present):
        vals = [float(df3a[(df3a["classifier"] == c) & (df3a["method"] == m)].groupby("dataset")["ccv"].mean().mean()) for c in clfs]
        axes[0].bar(x + (i - (len(present) - 1) / 2.0) * w, vals, width=w, color=PALETTE[m], edgecolor="black", linewidth=0.35, label=DISPLAY_NAMES[m])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(clfs)
    axes[0].set_ylabel("CCV ↓")
    axes[0].set_title("(a) Across Base Classifiers")

    scores = ["lac", "aps", "raps"]
    xs = np.arange(len(scores))
    for i, m in enumerate(present):
        vals = [float(df3b[(df3b["score_type"] == s) & (df3b["method"] == m)].groupby("dataset")["ccv"].mean().mean()) for s in scores]
        axes[1].bar(xs + (i - (len(present) - 1) / 2.0) * w, vals, width=w, color=PALETTE[m], edgecolor="black", linewidth=0.35)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(["LAC", "APS", "RAPS"])
    axes[1].set_ylabel("CCV ↓")
    axes[1].set_title("(b) Across Nonconformity Scores")

    for m in present:
        sub = df3c[df3c["method"] == m].groupby(["max_set_size", "dataset"])[["abstain_rate", "accepted_cov"]].mean().groupby("max_set_size")[["abstain_rate", "accepted_cov"]].mean().sort_index()
        axes[2].plot(sub["abstain_rate"], sub["accepted_cov"], "-o", color=PALETTE[m], linewidth=1.7, markersize=5.5, label=DISPLAY_NAMES[m])
        if m == "SS_MCP_CDF":
            for m_sz, row in sub.iterrows():
                axes[2].annotate(f"m={int(m_sz)}", (row["abstain_rate"], row["accepted_cov"]), xytext=(5, 4), textcoords="offset points", fontsize=7.5, color=PALETTE[m])
    axes[2].axhline(0.90, color="black", linestyle="--", linewidth=0.9, alpha=0.7)
    axes[2].set_xlabel(r"Abstention Rate ($|\mathcal{C}(x)| = 0$ or $> m$)")
    axes[2].set_ylabel("Accepted Coverage ↑")
    axes[2].set_title("(c) Selective Abstention ($m = 1, 2, 3$)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.10), frameon=True, fontsize=8)
    fig.suptitle(r"RQ3: Generalization Across Classifiers, Scores & Selective Abstention ($\alpha = 0.10$, 6 Datasets)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig5_rq3_generalization")


def plot_fig6_runtime_and_tv(df1: pd.DataFrame) -> None:
    d10 = df1[np.isclose(df1["alpha"], 0.10)]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))

    methods = [m for m in CORE_METHODS if m in d10["method"].unique()]
    rt = d10.groupby("method")["cal_time_ms"].mean().reindex(methods)
    x = np.arange(len(methods))
    bars = axes[0].bar(x, rt.to_numpy(), color=[PALETTE[m] for m in methods], edgecolor="black", linewidth=0.4)
    axes[0].set_yscale("log")
    for bar, val in zip(bars, rt.to_numpy()):
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, val * 1.15, f"{val:.2f}" if val >= 0.1 else f"{val:.3f}", ha="center", va="bottom", fontsize=6.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([DISPLAY_NAMES[m] for m in methods], rotation=35, ha="right", fontsize=7.6)
    axes[0].set_ylabel("Calibration Time (ms, log scale)")
    axes[0].set_title("(a) Mean Calibration Runtime per Split")

    for m, mk in (("SCP", "s"), ("SS_MCP_auto", "o"), ("SS_MCP_CDF", "*")):
        sub = d10[d10["method"] == m].groupby("dataset")[["tv_score_minor", "ccv"]].mean()
        axes[1].scatter(sub["tv_score_minor"], sub["ccv"], marker=mk, s=58, color=PALETTE[m], edgecolor="black", linewidth=0.4, label=DISPLAY_NAMES[m])
    axes[1].set_xlabel(r"Mean Minority Score TV Distance $d_{\mathrm{TV}}(P_c, P_{\mathrm{glob}})$")
    axes[1].set_ylabel("CCV ↓")
    axes[1].set_title("(b) Minority Distribution Shift vs. CCV")
    axes[1].legend(frameon=True, fontsize=8)

    fig.suptitle(r"Computational Cost & Total Variation Distance Diagnostic ($\alpha = 0.10$, 14 Datasets)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig6_runtime_and_tv_diagnostics")


def plot_fig7_pareto(df4c: pd.DataFrame) -> None:
    methods = ["SCP", "MCP_cap", "MCP_smax", "RarePoolCP", "SS_MCP_CDF"]
    markers = {"SCP": "s", "MCP_cap": "^", "MCP_smax": "v", "RarePoolCP": "D", "SS_MCP_CDF": "*"}
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    for m in methods:
        if m not in df4c["method"].unique():
            continue
        sub = df4c[df4c["method"] == m].groupby(["alpha", "dataset"])[["avg_size", "ccv", "marg_cov"]].mean().groupby("alpha")[["avg_size", "ccv", "marg_cov"]].mean().sort_index()
        axes[0].plot(sub["avg_size"], sub["ccv"], "-"+markers[m], color=PALETTE[m], linewidth=1.9, markersize=6.2, label=DISPLAY_NAMES[m])
        axes[1].plot(sub["marg_cov"], sub["ccv"], "-"+markers[m], color=PALETTE[m], linewidth=1.9, markersize=6.2, label=DISPLAY_NAMES[m])

    axes[0].set_xlabel("Average Prediction Set Size ↓")
    axes[0].set_ylabel("CCV ↓")
    axes[0].set_title(r"(a) Coverage–Efficiency Pareto Frontier ($\alpha \in [0.02, 0.25]$)")
    axes[0].legend(frameon=True, fontsize=8)

    axes[1].set_xlabel("Marginal Coverage")
    axes[1].set_ylabel("CCV ↓")
    axes[1].set_title(r"(b) Marginal Coverage vs. Worst-Class Violation")
    axes[1].legend(frameon=True, fontsize=8)

    fig.suptitle(r"Pareto Frontier Across Miscoverage Levels $\alpha$ (14 Datasets, 10 Seeds)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig7_pareto_frontier")


def main() -> None:
    setup_mpl()
    df1 = pd.read_csv(RESULTS_DIR / "exp1_iid_raw.csv")
    df2 = pd.read_csv(RESULTS_DIR / "exp2_label_shift_raw.csv")
    df3a = pd.read_csv(RESULTS_DIR / "exp3a_classifiers_raw.csv")
    df3b = pd.read_csv(RESULTS_DIR / "exp3b_scores_raw.csv")
    df3c = pd.read_csv(RESULTS_DIR / "exp3c_selective_raw.csv")
    df4a = pd.read_csv(RESULTS_DIR / "exp4a_kappa_sweep_raw.csv")
    df4b = pd.read_csv(RESULTS_DIR / "exp4b_budget_sweep_raw.csv")
    df4c = pd.read_csv(RESULTS_DIR / "exp4c_pareto_raw.csv")

    print("Generating v3 statistical tests & summary CSVs...")
    save_summaries(df1, df2, df3a, df3b, df3c, df4a, df4b, df4c)
    run_statistical_tests(df1, df2)

    print("Generating v3 publication-quality figures (fig1–fig7)...")
    plot_fig1_rq1_tradeoff(df1)
    plot_fig2_per_dataset_worst_cov(df1)
    plot_fig3_label_shift(df2)
    plot_fig4_kappa_budget(df4a, df4b)
    plot_fig5_rq3(df3a, df3b, df3c)
    plot_fig6_runtime_and_tv(df1)
    plot_fig7_pareto(df4c)
    print("DONE.")


if __name__ == "__main__":
    main()
