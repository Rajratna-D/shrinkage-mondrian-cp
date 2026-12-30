"""Generate v4 fixed-cohort Exp 4b CSVs and updated publication figures (fig3, fig4, fig8).

Reads exclusively from raw/summary CSVs under experiments/results/.
Produces:
  - results/exp4b_budget_fixed_cohort.csv (all 6 datasets at 75, 150, 300, full)
  - results/exp4b_budget_large3_cohort.csv (3 large datasets supporting n_cal=600)
  - ../figures/fig3_rq2_label_shift.{png,pdf} (adds unweighted SS-MCP-CDF to all panels)
  - ../figures/fig4_ablations_kappa_budget.{png,pdf} (fixed-cohort Exp 4b, non-overlapping legend)
  - ../figures/fig8_matched_size_interp_q.{png,pdf} (Phase 2 Pareto & decoupled small-cal curves)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT.parent / "figures"

PALETTE = {
    "SCP": "#7f7f7f",
    "MCP": "#d55e00",
    "MCP_exact": "#d55e00",
    "MCP_cap": "#e69f00",
    "MCP_smax": "#d4a017",
    "RarePoolCP": "#56b4e9",
    "ClusteredCP": "#8c564b",
    "FuzzyCCP": "#cc79a7",
    "InterpQ_0.50": "#2ca02c",
    "LS_WCP_BCTS_MLLS": "#bcbd22",
    "SS_MCP_auto": "#0072b2",
    "SS_MCP_CDF": "#1f4e79",
    "SS_MCP_CDF_LS_BCTS_MLLS": "#0b2545",
    "SS_MCP_CDF_LS_Oracle": "#000000",
}

DISPLAY_NAMES = {
    "SCP": "SCP",
    "MCP": "MCP (exact)",
    "MCP_exact": "MCP (exact)",
    "MCP_cap": "MCP-cap",
    "MCP_smax": "MCP-smax",
    "RarePoolCP": "RarePoolCP",
    "ClusteredCP": "ClusteredCP",
    "FuzzyCCP": "FuzzyCCP",
    "InterpQ_0.50": "Interp-Q (0.50)",
    "LS_WCP_BCTS_MLLS": "LS-WCP (BCTS-MLLS)",
    "SS_MCP_auto": "SS-MCP (auto)",
    "SS_MCP_CDF": "SS-MCP-CDF",
    "SS_MCP_CDF_LS_BCTS_MLLS": "SS-MCP-CDF-LS (BCTS-MLLS)",
    "SS_MCP_CDF_LS_Oracle": "SS-MCP-CDF-LS (Oracle)",
}


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"  saved {stem}.png / .pdf")


def _norm_kappa(val) -> str:
    s = str(val).strip()
    if s.lower() == "inf":
        return "inf"
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else str(f)
    except ValueError:
        return s


def build_fixed_cohort_exp4b() -> pd.DataFrame:
    df4b = pd.read_csv(RESULTS_DIR / "exp4b_budget_sweep_raw.csv")
    cols = ["ccv", "worst_cov", "macro_cov", "avg_size", "trivial_rate", "min_nc"]

    # Fixed cohort across ALL 6 datasets: budgets {75, 150, 300, full}
    fixed_budgets = ["75", "150", "300", "full"]
    df_fixed = df4b[df4b["budget"].astype(str).isin(fixed_budgets)].copy()
    sum_fixed = (
        df_fixed.groupby(["budget", "dataset", "method"])[cols]
        .mean()
        .groupby(["budget", "method"])[cols]
        .mean()
        .reset_index()
    )
    out_fixed = RESULTS_DIR / "exp4b_budget_fixed_cohort.csv"
    sum_fixed.to_csv(out_fixed, index=False)
    print(f"  saved {out_fixed.name} ({len(sum_fixed)} rows; 6 datasets at 75/150/300/full)")

    # Companion summary for the 3 larger datasets supporting n_cal=600
    large3 = ["satimage", "synthetic_gmm", "wine_quality_white"]
    df_l3 = df4b[df4b["dataset"].isin(large3)].copy()
    sum_l3 = (
        df_l3.groupby(["budget", "dataset", "method"])[cols]
        .mean()
        .groupby(["budget", "method"])[cols]
        .mean()
        .reset_index()
    )
    out_l3 = RESULTS_DIR / "exp4b_budget_large3_cohort.csv"
    sum_l3.to_csv(out_l3, index=False)
    print(f"  saved {out_l3.name} ({len(sum_l3)} rows; 3 datasets at 75/150/300/600/full)")
    return sum_fixed


def plot_fig3_v4() -> None:
    df2 = pd.read_csv(RESULTS_DIR / "exp2_summary.csv")
    shifts = ["minor_drop_0.2x", "iid", "minor_surge_2.5x", "minor_surge_5x", "uniform"]
    shift_labels = ["Minor\n0.2x", "i.i.d.\n(1x)", "Minor\n2.5x", "Minor\n5x", "Uniform\n(1/K)"]
    methods = [
        "SCP",
        "MCP_cap",
        "MCP_smax",
        "LS_WCP_BCTS_MLLS",
        "SS_MCP_auto",
        "SS_MCP_CDF",
        "SS_MCP_CDF_LS_BCTS_MLLS",
        "SS_MCP_CDF_LS_Oracle",
    ]
    markers = {
        "SCP": "s",
        "MCP_cap": "^",
        "MCP_smax": "v",
        "LS_WCP_BCTS_MLLS": "P",
        "SS_MCP_auto": "o",
        "SS_MCP_CDF": "X",
        "SS_MCP_CDF_LS_BCTS_MLLS": "*",
        "SS_MCP_CDF_LS_Oracle": "D",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.5))
    specs = [("marg_cov", "Marginal Coverage"), ("ccv", "CCV"), ("avg_size", "Average Set Size")]
    x = np.arange(len(shifts))

    for ax, (col, ylabel) in zip(axes, specs):
        for m in methods:
            sub = df2[df2["method"] == m].set_index("shift").reindex(shifts)
            vals = sub[col].to_numpy(dtype=np.float64)
            ls = ":" if "Oracle" in m else ("--" if m == "SS_MCP_CDF" else "-")
            lw = 2.0 if m in ("SS_MCP_CDF", "SS_MCP_CDF_LS_BCTS_MLLS") else 1.6
            ms = 6.8 if m == "SS_MCP_CDF_LS_BCTS_MLLS" else 5.8
            ax.plot(
                x, vals, linestyle=ls, marker=markers[m], color=PALETTE[m],
                linewidth=lw, markersize=ms, label=DISPLAY_NAMES[m],
            )
        if col == "marg_cov":
            ax.axhline(0.90, color="black", linestyle="--", linewidth=1.0, alpha=0.65)
        ax.set_xticks(x)
        ax.set_xticklabels(shift_labels)
        ax.set_title(ylabel)
        ax.set_ylabel(ylabel)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.01), frameon=True, fontsize=8.8)
    fig.suptitle(r"RQ2: Robustness Under Controlled Test-Time Label Shift (10 Datasets, $\alpha = 0.10$)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig3_rq2_label_shift")


def plot_fig4_v4(sum_fixed: pd.DataFrame) -> None:
    df4a = pd.read_csv(RESULTS_DIR / "exp4a_kappa_sweep_raw.csv")
    df4a["kappa_str"] = df4a["kappa"].apply(_norm_kappa)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))
    k_order = ["0", "2", "5", "10", "20", "50", "100", "inf"]
    xk = np.arange(len(k_order))
    ax1 = axes[0]
    specs = (
        ("SS_MCP_global", "#0072b2", "-", "o", r"SS-MCP (global ref, $s_{\max}$ cap)"),
        ("SS_MCP_macro", "#009e73", "--", "s", r"SS-MCP (macro ref, $s_{\max}$ cap)"),
        ("SS_MCP_CDF_global", "#e69f00", "-.", "^", "SS-MCP-CDF (global ref)"),
        ("SS_MCP_CDF_macro", "#1f4e79", "-", "*", "SS-MCP-CDF (macro ref)"),
    )
    for var, color, ls, mk, lbl in specs:
        sub = df4a[df4a["variant"] == var]
        gk = sub.groupby(["kappa_str", "dataset"])["ccv"].mean().groupby("kappa_str").mean().reindex(k_order)
        ax1.plot(xk, gk.to_numpy(dtype=np.float64), linestyle=ls, marker=mk, color=color, linewidth=2.0, markersize=6.2, label=lbl)
    ax1.set_xticks(xk)
    ax1.set_xticklabels(["0\n(MCP-$s_{\\max}$)", "2", "5", "10\n($1/\\alpha$)", "20", "50", "100", "∞"], fontsize=8.8)
    ax1.set_xlabel(r"Shrinkage Strength $\kappa$")
    ax1.set_ylabel("CCV ↓")
    ax1.set_title(r"(a) $2 \times 2$ Factorial Ablation (Identical $s_{\max}$ Cap)")
    ax1.legend(frameon=True, fontsize=8.3, loc="upper left")

    # Fixed-cohort Exp 4b (all 6 datasets at 75, 150, 300, full -> zero survivor bias)
    b_order = ["75", "150", "300", "full"]
    xb = np.arange(len(b_order))
    ax2 = axes[1]
    b_methods = ("SCP", "ClusteredCP", "RarePoolCP", "MCP_cap", "MCP_smax", "FuzzyCCP", "SS_MCP_CDF")
    markers = {"SCP": "s", "ClusteredCP": "D", "RarePoolCP": "P", "MCP_cap": "^", "MCP_smax": "v", "FuzzyCCP": "o", "SS_MCP_CDF": "*"}
    for m in b_methods:
        sub = sum_fixed[sum_fixed["method"] == m].set_index("budget").reindex(b_order)
        lw = 2.2 if m == "SS_MCP_CDF" else 1.7
        ms = 7.2 if m == "SS_MCP_CDF" else 5.5
        ax2.plot(xb, sub["ccv"].to_numpy(dtype=np.float64), linestyle="-", marker=markers[m], color=PALETTE[m], linewidth=lw, markersize=ms, label=DISPLAY_NAMES[m])
    ax2.set_xticks(xb)
    ax2.set_xticklabels(["75", "150", "300", "Full"])
    ax2.set_xlabel(r"Stratified Calibration Budget ($n_{\mathrm{cal}}$, Fixed 6-Dataset Cohort)")
    ax2.set_ylabel("CCV ↓")
    ax2.set_title(r"(b) Small-Sample Breakdown vs. $n_{\mathrm{cal}}$")
    ax2.legend(frameon=True, fontsize=8.1, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))

    fig.suptitle(r"Ablations & Sensitivity Analyses ($\alpha = 0.10$, 6 Imbalanced Datasets)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig4_ablations_kappa_budget")


def plot_fig8_phase2() -> None:
    df_p = pd.read_csv(RESULTS_DIR / "p2_core_diag_expected.csv")
    df_d = pd.read_csv(RESULTS_DIR / "p2_decoupled_raw.csv")

    methods = ["SS_MCP_CDF", "MCP_exact", "MCP_smax", "MCP_cap", "FuzzyCCP", "InterpQ_0.50"]
    markers = {
        "SS_MCP_CDF": "*",
        "MCP_exact": "s",
        "MCP_smax": "v",
        "MCP_cap": "^",
        "FuzzyCCP": "o",
        "InterpQ_0.50": "D",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))

    # Panel (a): Matched-set-size Pareto curve across alpha in [0.02, 0.25] (13 real datasets x 20 seeds)
    ax1 = axes[0]
    for m in methods:
        sub = (
            df_p[df_p["method"] == m]
            .groupby("alpha")[["avg_size", "ccv_exp"]]
            .mean()
            .sort_index()
        )
        lw = 2.2 if m == "SS_MCP_CDF" else 1.7
        ms = 7.4 if m == "SS_MCP_CDF" else 5.8
        ls = "--" if m == "InterpQ_0.50" else "-"
        ax1.plot(
            sub["avg_size"], sub["ccv_exp"],
            linestyle=ls, marker=markers[m], color=PALETTE[m],
            linewidth=lw, markersize=ms, label=DISPLAY_NAMES[m],
        )
    ax1.set_xlabel("Average Prediction Set Size ↓")
    ax1.set_ylabel(r"Expected Worst-Class Violation ($\mathrm{CCV}_{\mathrm{exp}}$) ↓")
    ax1.set_title(r"(a) Matched-Set-Size Pareto ($\alpha \in [0.02, 0.25]$, 13 Real Datasets)")

    # Panel (b): Decoupled small-cal / large-test curve across n_cal_scarce in {3, 5, 10, 15, 25}
    ax2 = axes[1]
    n_order = sorted(df_d["n_cal_scarce"].unique().tolist())
    xn = np.arange(len(n_order))
    for m in methods:
        sub = (
            df_d[df_d["method"] == m]
            .groupby(["n_cal_scarce", "dataset"])["ccv"]
            .mean()
            .groupby("n_cal_scarce")
            .mean()
            .reindex(n_order)
        )
        lw = 2.2 if m == "SS_MCP_CDF" else 1.7
        ms = 7.4 if m == "SS_MCP_CDF" else 5.8
        ls = "--" if m == "InterpQ_0.50" else "-"
        ax2.plot(
            xn, sub.to_numpy(dtype=np.float64),
            linestyle=ls, marker=markers[m], color=PALETTE[m],
            linewidth=lw, markersize=ms, label=DISPLAY_NAMES[m],
        )
    ax2.set_xticks(xn)
    ax2.set_xticklabels([str(v) for v in n_order])
    ax2.set_xlabel(r"Scarce-Class Calibration Count ($n_{\mathrm{cal,scarce}}$)")
    ax2.set_ylabel("Worst-Class Violation (CCV) ↓")
    ax2.set_title(r"(b) Decoupled Small-Cal / Large-Test ($\geq 30$ test/class, 5 Datasets)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.01), frameon=True, fontsize=9.0)
    fig.suptitle(r"Matched-Size Comparison vs. Interp-Q & Decoupled Scarce-Class Evaluation ($\alpha = 0.10$)", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig8_matched_size_interp_q")


def main() -> None:
    setup_mpl()
    print("Building fixed-cohort Exp 4b summaries...")
    sum_fixed = build_fixed_cohort_exp4b()
    print("Regenerating fig3, fig4, and new fig8...")
    plot_fig3_v4()
    plot_fig4_v4(sum_fixed)
    plot_fig8_phase2()
    print("DONE.")


if __name__ == "__main__":
    main()
