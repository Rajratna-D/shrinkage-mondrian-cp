"""Phase 2 Make-or-Break Diagnostic Experiments (Reviewer_convo.md).

Tests strictly zero-leakage:
1. Majority-class t_c inflation diagnostic across all 14 datasets (alpha=0.10, 20 seeds).
2. Matched-set-size Pareto + Expected cross-seed CCV (CCV_exp) comparing:
   SS-MCP-CDF (kappa=1/alpha), Interp-Q (Ding et al. ICLR 2026), MCP (exact),
   MCP-smax, MCP-cap, FuzzyCCP (norm.), and SS-MCP-CDF-capped-ref (testing ref capping).
3. Decoupled small-cal / large-test-set experiment (rare-class test count >= 30,
   minority n_cal_c in {3, 5, 10, 15, 25}).
4. Algorithm 1 Line 4 label-shift double-weighting fix vs unweighted SS-MCP-CDF.
5. Numerical evaluation of Proposition 1 RHS bound per dataset.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from conformal import (
    _macro_ref_weights,
    apply_bcts_scaling,
    calibrate_fuzzy_ccp,
    calibrate_mondrian_ccp,
    calibrate_ss_mcp_cdf,
    compute_score_matrix,
    empirical_tv_distance,
    estimate_priors_mlls,
    evaluate_prediction_sets,
    finite_sample_quantile,
    fit_bcts_scaling,
    make_prediction_sets,
    prior_importance_ratios,
    weighted_finite_sample_quantile,
)
from run_experiments import _build_shift_scenarios, _resample_label_shift, load_all_datasets


def _eval_with_per_class(S_te, y_te, q_vec, K, alpha, minority=None):
    ps = make_prediction_sets(S_te, q_vec)
    ev = evaluate_prediction_sets(ps, y_te, K, alpha, minority)
    covered = ps[np.arange(len(y_te)), y_te].astype(np.float64)
    ev["per_class_cov"] = {c: float(covered[y_te == c].mean()) for c in range(K) if (y_te == c).any()}
    return ev

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def calibrate_interp_q(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    K: int,
    alpha: float,
    lam: float = 0.5,
) -> np.ndarray:
    """Interp-Q (Ding et al., 2025/ICLR 2026): linear interpolation between
    classwise quantile and marginal quantile: (1 - lam) * q_c + lam * q_marg.
    Undefined classwise quantiles (+inf) are capped at s_max (documented).
    """
    q_marg = finite_sample_quantile(s_cal, alpha)
    s_max = float(np.max(s_cal)) if len(s_cal) else float("inf")
    q_vec = np.empty(K, dtype=np.float64)
    for c in range(K):
        sc = s_cal[y_cal == c]
        if len(sc) == 0:
            q_vec[c] = q_marg
            continue
        qc = finite_sample_quantile(sc, alpha)
        if np.isinf(qc):
            qc = s_max
        q_vec[c] = (1.0 - lam) * qc + lam * q_marg
    return q_vec


def calibrate_ss_mcp_cdf_target_prior(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    K: int,
    alpha: float,
    kappa: float,
    pi_hat_test: np.ndarray,
    ls_ratios: np.ndarray,
) -> np.ndarray:
    """Fixed Algorithm 1 Line 4: class j gets total reference mass pi_hat_test(j),
    so w_{ref,i} proportional to pi_hat_test(Y_i) / n_{Y_i} (no 1/n_j^2 double counting!).
    """
    n_cal = len(s_cal)
    counts = np.bincount(y_cal, minlength=K).astype(np.float64)
    w_ref = np.zeros(n_cal, dtype=np.float64)
    for j in range(K):
        if counts[j] > 0:
            w_ref[y_cal == j] = float(pi_hat_test[j]) / counts[j]
    sw = float(w_ref.sum())
    w_ref = w_ref / sw if sw > 1e-12 else _macro_ref_weights(y_cal, K)
    s_max = float(np.max(s_cal))
    q_vec = np.empty(K, dtype=np.float64)
    for c in range(K):
        nc = counts[c]
        if nc == 0:
            tw = float(np.max(w_ref))
            qc = weighted_finite_sample_quantile(s_cal, w_ref, alpha, test_weight=tw)
            q_vec[c] = s_max if np.isinf(qc) else qc
            continue
        keff = float(kappa) / max(1.0, float(ls_ratios[c]))
        wc = float(nc) / (float(nc) + keff)
        a_c = (wc / nc) * (y_cal == c).astype(np.float64) + (1.0 - wc) * w_ref
        t_c = float(np.max(a_c))
        qc = weighted_finite_sample_quantile(s_cal, a_c, alpha, test_weight=t_c)
        q_vec[c] = s_max if np.isinf(qc) else qc
    return q_vec


def make_hgb(seed: int) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(
            max_iter=100, max_depth=6, learning_rate=0.08, random_state=seed
        )),
    ])


def split_50_25_25(X, y, seed: int):
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    tr_idx, rem_idx = next(sss1.split(X, y))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    c_rel, t_rel = next(sss2.split(X[rem_idx], y[rem_idx]))
    return tr_idx, rem_idx[c_rel], rem_idx[t_rel]


def main():
    datasets = load_all_datasets()
    seeds = list(range(100, 120))  # 20 seeds matching v3

    # ------------------------------------------------------------------
    # 1. t_c majority-class inflation & Proposition 1 numerical bound
    # ------------------------------------------------------------------
    print("=== 1. t_c Inflation & Proposition 1 Numerical Bound (alpha=0.10, 20 seeds) ===")
    infl_rows = []
    prop1_rows = []
    for dname, d in datasets.items():
        X, y, K = d["X"], d["y"], d["K"]
        alpha = 0.10
        kappa = 1.0 / alpha
        for seed in seeds:
            tr, ca, te = split_50_25_25(X, y, seed)
            clf = make_hgb(seed)
            clf.fit(X[tr], y[tr])
            p_cal = clf.predict_proba(X[ca])
            p_te = clf.predict_proba(X[te])
            y_cal, y_te = y[ca], y[te]
            S_cal = compute_score_matrix(p_cal, "lac")
            S_te = compute_score_matrix(p_te, "lac")
            s_cal = S_cal[np.arange(len(y_cal)), y_cal]
            counts = np.bincount(y_cal, minlength=K).astype(np.float64)
            w_ref = _macro_ref_weights(y_cal, K)
            present_k = int((counts > 0).sum())
            q_cdf = calibrate_ss_mcp_cdf(s_cal, y_cal, K, alpha, kappa=kappa, ref_mode="macro")
            ev = _eval_with_per_class(S_te, y_te, q_cdf, K, alpha, list(range(K)))
            # Measure t_c inflation on populated classes (n_c >= 20)
            for c in range(K):
                nc = counts[c]
                if nc >= 20:
                    wc = nc / (nc + kappa)
                    a_c = (wc / nc) * (y_cal == c).astype(np.float64) + (1.0 - wc) * w_ref
                    idx_max = int(np.argmax(a_c))
                    t_c = float(a_c[idx_max])
                    eff_lvl = (1.0 - alpha) * (1.0 + t_c)
                    infl_rows.append({
                        "dataset": dname, "seed": seed, "class": c, "n_c": nc,
                        "min_other_nc": float(counts[counts > 0].min()),
                        "dominated_by_other": int(y_cal[idx_max] != c),
                        "t_c": t_c, "eff_quantile_level": eff_lvl,
                    })
                if nc >= 1:
                    wc = nc / (nc + kappa)
                    a_c = (wc / nc) * (y_cal == c).astype(np.float64) + (1.0 - wc) * w_ref
                    t_c = float(np.max(a_c))
                    # Empirical pairwise TV plug-in
                    tv_sum = 0.0
                    for j in range(K):
                        if j != c and counts[j] > 0:
                            tv_sum += (1.0 / present_k) * empirical_tv_distance(s_cal[y_cal == c], s_cal[y_cal == j])
                    rhs = 1.0 - alpha - (2.0 * (1.0 - wc) / (1.0 + t_c)) * tv_sum
                    prop1_rows.append({
                        "dataset": dname, "seed": seed, "class": c, "n_c": nc,
                        "prop1_rhs": rhs, "vacuous": int(rhs <= 0.0),
                        "emp_cov": float(ev["per_class_cov"][c]) if c in ev["per_class_cov"] else np.nan,
                    })
    df_infl = pd.DataFrame(infl_rows)
    df_p1 = pd.DataFrame(prop1_rows)
    df_infl.to_csv(RESULTS_DIR / "p2_tc_inflation.csv", index=False)
    df_p1.to_csv(RESULTS_DIR / "p2_prop1_bounds.csv", index=False)
    print(f"Populated classes (n_c>=20) dominated by another tiny class: "
          f"{df_infl['dominated_by_other'].mean()*100:.1f}% ({df_infl['dominated_by_other'].sum()}/{len(df_infl)})")
    print(f"Mean eff_quantile_level (target 0.900): {df_infl['eff_quantile_level'].mean():.4f} "
          f"(max {df_infl['eff_quantile_level'].max():.4f})")
    print("Per-dataset Proposition 1 summary (mean RHS, frac vacuous, min RHS):")
    print(df_p1.groupby("dataset")[["prop1_rhs", "vacuous"]].agg({"prop1_rhs": ["mean", "min"], "vacuous": "mean"}).round(3))

    # ------------------------------------------------------------------
    # 2. Core Diagnostic: Interp-Q + Matched-Set-Size + Expected CCV
    # ------------------------------------------------------------------
    print("\n=== 2. Core Diagnostic: All 14 datasets, 20 seeds, alpha sweep (with Interp-Q & CCV_exp) ===")
    alphas = [0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25]
    diag_rows = []
    for dname, d in datasets.items():
        X, y, K = d["X"], d["y"], d["K"]
        for seed in seeds:
            tr, ca, te = split_50_25_25(X, y, seed)
            clf = make_hgb(seed)
            clf.fit(X[tr], y[tr])
            p_cal = clf.predict_proba(X[ca])
            p_te = clf.predict_proba(X[te])
            y_cal, y_te = y[ca], y[te]
            S_cal = compute_score_matrix(p_cal, "lac")
            S_te = compute_score_matrix(p_te, "lac")
            s_cal = S_cal[np.arange(len(y_cal)), y_cal]
            min_te_c = int(np.bincount(y_te, minlength=K).min())
            for a in alphas:
                kappa = 1.0 / a
                methods = {
                    "MCP_exact": calibrate_mondrian_ccp(s_cal, y_cal, K, a, cap_mode="inf"),
                    "MCP_smax": calibrate_mondrian_ccp(s_cal, y_cal, K, a, cap_mode="global_max"),
                    "MCP_cap": calibrate_mondrian_ccp(s_cal, y_cal, K, a, cap_mode="class_max"),
                    "SS_MCP_CDF": calibrate_ss_mcp_cdf(s_cal, y_cal, K, a, kappa=kappa, ref_mode="macro"),
                    "FuzzyCCP": calibrate_fuzzy_ccp(s_cal, y_cal, K, a),
                    "InterpQ_0.25": calibrate_interp_q(s_cal, y_cal, K, a, lam=0.25),
                    "InterpQ_0.50": calibrate_interp_q(s_cal, y_cal, K, a, lam=0.50),
                    "InterpQ_0.75": calibrate_interp_q(s_cal, y_cal, K, a, lam=0.75),
                }
                for mname, qv in methods.items():
                    ev = _eval_with_per_class(S_te, y_te, qv, K, a, list(range(K)))
                    row = {
                        "dataset": dname, "seed": seed, "alpha": a, "method": mname,
                        "min_te_c": min_te_c,
                        "marg_cov": ev["marg_cov"], "macro_cov": ev["macro_cov"],
                        "worst_cov": ev["worst_cov"], "ccv": ev["ccv"],
                        "avg_size": ev["avg_size"], "trivial_rate": ev["trivial_rate"],
                    }
                    for c in range(K):
                        row[f"cov_c{c}"] = ev["per_class_cov"].get(c, np.nan)
                    diag_rows.append(row)
    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(RESULTS_DIR / "p2_core_diag_raw.csv", index=False)

    # Compute expected cross-seed CCV: CCV_exp = max(0, 1 - alpha - min_c mean_seed(cov_c))
    exp_rows = []
    for (dname, a, mname), g in df_diag.groupby(["dataset", "alpha", "method"]):
        cov_cols = [c for c in g.columns if c.startswith("cov_c")]
        means = [g[c].mean() for c in cov_cols if g[c].notna().any()]
        worst_exp = min(means)
        ccv_exp = max(0.0, (1.0 - a) - worst_exp)
        exp_rows.append({
            "dataset": dname, "alpha": a, "method": mname,
            "min_te_c_mean": g["min_te_c"].mean(),
            "ccv_seed": g["ccv"].mean(),
            "ccv_exp": ccv_exp,
            "mean_class_gap": float(np.mean([max(0.0, (1.0 - a) - m) for m in means])),
            "marg_cov": g["marg_cov"].mean(),
            "avg_size": g["avg_size"].mean(),
            "trivial_rate": g["trivial_rate"].mean(),
        })
    df_exp = pd.DataFrame(exp_rows)
    df_exp.to_csv(RESULTS_DIR / "p2_core_diag_expected.csv", index=False)

    print("\n--- Alpha = 0.10 Summary (ALL 14 datasets) ---")
    print(df_exp[df_exp["alpha"] == 0.10].groupby("method")[["marg_cov", "ccv_seed", "ccv_exp", "mean_class_gap", "avg_size", "trivial_rate"]].mean().round(4))

    print("\n--- Alpha = 0.10 Post-hoc Split by min_te_c >= 10 vs < 10 ---")
    for label, cond in [(">=10", df_exp["min_te_c_mean"] >= 10), ("<10", df_exp["min_te_c_mean"] < 10)]:
        sub = df_exp[(df_exp["alpha"] == 0.10) & cond]
        print(f"\nmin_te_c {label} ({sub['dataset'].nunique()} datasets: {sorted(sub['dataset'].unique())}):")
        print(sub.groupby("method")[["marg_cov", "ccv_seed", "ccv_exp", "avg_size"]].mean().round(4))

    # Matched-set-size interpolation across alpha sweep (ALL 14)
    print("\n--- Matched Average Set Size CCV_exp (linearly interpolated across alpha, ALL 14) ---")
    m_all = df_exp.groupby(["method", "alpha"])[["avg_size", "ccv_exp", "ccv_seed", "marg_cov"]].mean().reset_index()
    for target_size in [1.5, 1.8, 2.0, 2.2, 2.5]:
        vals = {}
        for mname, g in m_all.groupby("method"):
            gs = g.sort_values("avg_size")
            if gs["avg_size"].min() <= target_size <= gs["avg_size"].max():
                vals[mname] = float(np.interp(target_size, gs["avg_size"], gs["ccv_exp"]))
        print(f"  Size={target_size:.1f}: " + ", ".join(f"{k}={v:.4f}" for k, v in sorted(vals.items(), key=lambda x: x[1])))

    # ------------------------------------------------------------------
    # 3. Decoupled Small-Cal / Large-Test-Set Experiment (>=30 test/class)
    # ------------------------------------------------------------------
    print("\n=== 3. Decoupled Small-Cal / Large-Test Experiment (every class >= 30 test pts) ===")
    dec_datasets = ["synthetic_gmm", "satimage", "segment", "digits", "cmc", "breast_cancer"]
    n_cal_minor_grid = [3, 5, 10, 15, 25]
    dec_rows = []
    alpha = 0.10
    kappa = 1.0 / alpha
    for dname in dec_datasets:
        d = datasets[dname]
        X, y, K = d["X"], d["y"], d["K"]
        for seed in seeds:
            # 40% train, 30% cal pool, 30% test (>=30 per class guaranteed for these 6 except check)
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.60, random_state=seed)
            tr, rem = next(sss1.split(X, y))
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
            ca_rel, te_rel = next(sss2.split(X[rem], y[rem]))
            ca_pool, te = rem[ca_rel], rem[te_rel]
            clf = make_hgb(seed)
            clf.fit(X[tr], y[tr])
            p_cal_p = clf.predict_proba(X[ca_pool])
            p_te = clf.predict_proba(X[te])
            y_cal_p, y_te = y[ca_pool], y[te]
            S_cal_p = compute_score_matrix(p_cal_p, "lac")
            S_te = compute_score_matrix(p_te, "lac")
            s_cal_p = S_cal_p[np.arange(len(y_cal_p)), y_cal_p]
            # Designate rarest class (or class 0 if balanced) as scarce class in cal
            c_counts = np.bincount(y_cal_p, minlength=K)
            scarce_c = int(np.argmin(c_counts))
            other_idx = np.where(y_cal_p != scarce_c)[0]
            scarce_idx = np.where(y_cal_p == scarce_c)[0]
            rng = np.random.default_rng(seed * 31 + 7)
            for nc_sub in n_cal_minor_grid:
                if len(scarce_idx) < nc_sub:
                    continue
                chosen_s = rng.choice(scarce_idx, size=nc_sub, replace=False)
                sub_idx = np.concatenate([other_idx, chosen_s])
                sc_sub, yc_sub = s_cal_p[sub_idx], y_cal_p[sub_idx]
                methods = {
                    "MCP_exact": calibrate_mondrian_ccp(sc_sub, yc_sub, K, alpha, cap_mode="inf"),
                    "MCP_smax": calibrate_mondrian_ccp(sc_sub, yc_sub, K, alpha, cap_mode="global_max"),
                    "MCP_cap": calibrate_mondrian_ccp(sc_sub, yc_sub, K, alpha, cap_mode="class_max"),
                    "SS_MCP_CDF": calibrate_ss_mcp_cdf(sc_sub, yc_sub, K, alpha, kappa=kappa, ref_mode="macro"),
                    "FuzzyCCP": calibrate_fuzzy_ccp(sc_sub, yc_sub, K, alpha),
                    "InterpQ_0.50": calibrate_interp_q(sc_sub, yc_sub, K, alpha, lam=0.50),
                }
                for mname, qv in methods.items():
                    ev = _eval_with_per_class(S_te, y_te, qv, K, alpha, [scarce_c])
                    dec_rows.append({
                        "dataset": dname, "seed": seed, "n_cal_scarce": nc_sub,
                        "method": mname, "scarce_cov": ev["per_class_cov"].get(scarce_c, np.nan),
                        "ccv": ev["ccv"], "avg_size": ev["avg_size"], "marg_cov": ev["marg_cov"],
                    })
    df_dec = pd.DataFrame(dec_rows)
    df_dec.to_csv(RESULTS_DIR / "p2_decoupled_raw.csv", index=False)
    print(df_dec.groupby(["n_cal_scarce", "method"])[["scarce_cov", "ccv", "avg_size"]].mean().round(4))

    # ------------------------------------------------------------------
    # 4. Algorithm 1 Line 4 Label-Shift Fix Check (uniform & minor_surge_5x)
    # ------------------------------------------------------------------
    print("\n=== 4. Algorithm 1 Line 4 Fix (10 Exp 2 datasets, 10 seeds, alpha=0.10) ===")
    ls_datasets = ["synthetic_gmm", "yeast", "wine_quality_red", "wine_quality_white", "car", "cmc", "satimage", "segment", "digits", "ecoli"]
    ls_rows = []
    for dname in ls_datasets:
        d = datasets[dname]
        X, y, K = d["X"], d["y"], d["K"]
        for seed in seeds[:10]:
            tr, ca, te = split_50_25_25(X, y, seed)
            clf = make_hgb(seed)
            clf.fit(X[tr], y[tr])
            p_cal = clf.predict_proba(X[ca])
            p_te_pool = clf.predict_proba(X[te])
            y_cal, y_te_pool = y[ca], y[te]
            S_cal = compute_score_matrix(p_cal, "lac")
            S_te_pool = compute_score_matrix(p_te_pool, "lac")
            s_cal = S_cal[np.arange(len(y_cal)), y_cal]
            pi_cal = np.bincount(y_cal, minlength=K).astype(np.float64) / len(y_cal)
            b_t, b_bias = fit_bcts_scaling(p_cal, y_cal)
            scenarios = _build_shift_scenarios(pi_cal, K)
            for s_idx, (sname, pi_tgt) in enumerate(scenarios.items()):
                if sname not in ("uniform", "minor_surge_5x"):
                    continue
                rng_rs = np.random.default_rng(seed * 97 + s_idx * 13)
                idx_s = _resample_label_shift(y_te_pool, pi_tgt, max(len(y_te_pool), 400), rng_rs)
                S_te, y_te, p_te = S_te_pool[idx_s], y_te_pool[idx_s], p_te_pool[idx_s]
                p_te_bcts = apply_bcts_scaling(p_te, b_t, b_bias)
                pi_hat = estimate_priors_mlls(p_te_bcts, pi_cal)
                ratios = prior_importance_ratios(pi_hat, pi_cal)
                methods = {
                    "SS_MCP_CDF_unweighted": calibrate_ss_mcp_cdf(s_cal, y_cal, K, alpha, kappa=10.0, ref_mode="macro"),
                    "SS_MCP_CDF_LS_orig_buggy": calibrate_ss_mcp_cdf(s_cal, y_cal, K, alpha, kappa=10.0, ref_mode="macro", ls_ratios=ratios),
                    "SS_MCP_CDF_LS_fixed_target": calibrate_ss_mcp_cdf_target_prior(s_cal, y_cal, K, alpha, kappa=10.0, pi_hat_test=pi_hat, ls_ratios=ratios),
                }
                for mname, qv in methods.items():
                    ev = _eval_with_per_class(S_te, y_te, qv, K, alpha, list(range(K)))
                    ls_rows.append({"dataset": dname, "seed": seed, "shift": sname, "method": mname,
                                    "ccv": ev["ccv"], "marg_cov": ev["marg_cov"], "avg_size": ev["avg_size"]})
    df_ls = pd.DataFrame(ls_rows)
    df_ls.to_csv(RESULTS_DIR / "p2_ls_line4_fix.csv", index=False)
    print(df_ls.groupby(["shift", "method"])[["marg_cov", "ccv", "avg_size"]].mean().round(4))


if __name__ == "__main__":
    main()
