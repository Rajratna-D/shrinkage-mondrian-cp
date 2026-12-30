"""Parts 3 & 4 of Phase 2 Diagnostic (Decoupled Small-Cal/Large-Test + Algorithm 1 Line 4 fix)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline

from conformal import (
    _macro_ref_weights,
    apply_bcts_scaling,
    calibrate_fuzzy_ccp,
    calibrate_mondrian_ccp,
    calibrate_ss_mcp_cdf,
    compute_score_matrix,
    estimate_priors_mlls,
    evaluate_prediction_sets,
    finite_sample_quantile,
    fit_bcts_scaling,
    make_prediction_sets,
    prior_importance_ratios,
    weighted_finite_sample_quantile,
)
from run_experiments import _build_shift_scenarios, _resample_label_shift, load_all_datasets

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def calibrate_interp_q(s_cal, y_cal, K, alpha, lam=0.5):
    q_marg = finite_sample_quantile(s_cal, alpha)
    s_max = float(np.max(s_cal)) if len(s_cal) else float("inf")
    q_vec = np.empty(K, dtype=np.float64)
    for c in range(K):
        sc = s_cal[y_cal == c]
        if len(sc) == 0:
            q_vec[c] = q_marg
            continue
        qc = finite_sample_quantile(sc, alpha)
        q_vec[c] = (1.0 - lam) * (s_max if np.isinf(qc) else qc) + lam * q_marg
    return q_vec


def calibrate_ss_mcp_cdf_target_prior(s_cal, y_cal, K, alpha, kappa, pi_hat_test, ls_ratios):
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
            qc = weighted_finite_sample_quantile(s_cal, w_ref, alpha, test_weight=float(np.max(w_ref)))
            q_vec[c] = s_max if np.isinf(qc) else qc
            continue
        keff = float(kappa) / max(1.0, float(ls_ratios[c]))
        wc = float(nc) / (float(nc) + keff)
        a_c = (wc / nc) * (y_cal == c).astype(np.float64) + (1.0 - wc) * w_ref
        qc = weighted_finite_sample_quantile(s_cal, a_c, alpha, test_weight=float(np.max(a_c)))
        q_vec[c] = s_max if np.isinf(qc) else qc
    return q_vec


def make_hgb(seed):
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(max_iter=100, max_depth=6, learning_rate=0.08, random_state=seed)),
    ])


def _eval(S_te, y_te, qv, K, alpha, minority):
    ps = make_prediction_sets(S_te, qv)
    ev = evaluate_prediction_sets(ps, y_te, K, alpha, minority)
    cov = ps[np.arange(len(y_te)), y_te].astype(np.float64)
    ev["per_class_cov"] = {c: float(cov[y_te == c].mean()) for c in range(K) if (y_te == c).any()}
    return ev


def main():
    datasets = load_all_datasets()
    seeds = list(range(100, 120))
    alpha, kappa = 0.10, 10.0

    # Part 3: Decoupled small-cal / large-test (>=30 test points in EVERY class)
    print("=== 3. Decoupled Small-Cal / Large-Test (5 real datasets, >=30 test pts/class, 20 seeds) ===")
    dec_names = ["satimage", "segment", "digits", "cmc", "breast_cancer"]
    dec_rows = []
    for dname in dec_names:
        d = datasets[dname]
        X, y, K = d["X"], d["y"], d["K"]
        for seed in seeds:
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.60, random_state=seed)
            tr, rem = next(sss1.split(X, y))
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
            ca_rel, te_rel = next(sss2.split(X[rem], y[rem]))
            ca_p, te = rem[ca_rel], rem[te_rel]
            clf = make_hgb(seed)
            clf.fit(X[tr], y[tr])
            S_cp = compute_score_matrix(clf.predict_proba(X[ca_p]), "lac")
            S_te = compute_score_matrix(clf.predict_proba(X[te]), "lac")
            y_cp, y_te = y[ca_p], y[te]
            s_cp = S_cp[np.arange(len(y_cp)), y_cp]
            scarce_c = int(np.argmin(np.bincount(y_cp, minlength=K)))
            s_idx = np.where(y_cp == scarce_c)[0]
            o_idx = np.where(y_cp != scarce_c)[0]
            rng = np.random.default_rng(seed * 31 + 7)
            for nc_sub in [3, 5, 10, 15, 25]:
                chosen = rng.choice(s_idx, size=nc_sub, replace=False)
                idx = np.concatenate([o_idx, chosen])
                sc, yc = s_cp[idx], y_cp[idx]
                for mname, qv in {
                    "MCP_exact": calibrate_mondrian_ccp(sc, yc, K, alpha, cap_mode="inf"),
                    "MCP_smax": calibrate_mondrian_ccp(sc, yc, K, alpha, cap_mode="global_max"),
                    "MCP_cap": calibrate_mondrian_ccp(sc, yc, K, alpha, cap_mode="class_max"),
                    "SS_MCP_CDF": calibrate_ss_mcp_cdf(sc, yc, K, alpha, kappa=kappa, ref_mode="macro"),
                    "FuzzyCCP": calibrate_fuzzy_ccp(sc, yc, K, alpha),
                    "InterpQ_0.50": calibrate_interp_q(sc, yc, K, alpha, lam=0.50),
                }.items():
                    ev = _eval(S_te, y_te, qv, K, alpha, [scarce_c])
                    dec_rows.append({
                        "dataset": dname, "seed": seed, "n_cal_scarce": nc_sub, "method": mname,
                        "scarce_cov": ev["per_class_cov"][scarce_c], "ccv": ev["ccv"],
                        "avg_size": ev["avg_size"], "marg_cov": ev["marg_cov"],
                    })
    df_dec = pd.DataFrame(dec_rows)
    df_dec.to_csv(RESULTS_DIR / "p2_decoupled_raw.csv", index=False)
    print(df_dec.groupby(["n_cal_scarce", "method"])[["scarce_cov", "ccv", "avg_size"]].mean().round(4))

    # Part 4: Algorithm 1 Line 4 fix on real Exp 2 datasets (9 real)
    print("\n=== 4. Algorithm 1 Line 4 Fix (9 real Exp 2 datasets, 10 seeds, alpha=0.10) ===")
    ls_names = ["yeast", "wine_quality_red", "wine_quality_white", "car", "cmc", "satimage", "segment", "digits", "ecoli"]
    ls_rows = []
    for dname in ls_names:
        d = datasets[dname]
        X, y, K = d["X"], d["y"], d["K"]
        for seed in seeds[:10]:
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
            tr, rem = next(sss1.split(X, y))
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
            ca_rel, te_rel = next(sss2.split(X[rem], y[rem]))
            ca, te = rem[ca_rel], rem[te_rel]
            clf = make_hgb(seed)
            clf.fit(X[tr], y[tr])
            p_cal, p_tep = clf.predict_proba(X[ca]), clf.predict_proba(X[te])
            y_cal, y_tep = y[ca], y[te]
            S_cal = compute_score_matrix(p_cal, "lac")
            S_tep = compute_score_matrix(p_tep, "lac")
            s_cal = S_cal[np.arange(len(y_cal)), y_cal]
            pi_cal = np.bincount(y_cal, minlength=K).astype(np.float64) / len(y_cal)
            b_t, b_bias = fit_bcts_scaling(p_cal, y_cal)
            scenarios = _build_shift_scenarios(pi_cal, K)
            for s_idx, (sname, pi_tgt) in enumerate(scenarios.items()):
                if sname not in ("uniform", "minor_surge_5x"):
                    continue
                rng_rs = np.random.default_rng(seed * 97 + s_idx * 13)
                idx_s = _resample_label_shift(y_tep, pi_tgt, max(len(y_tep), 400), rng_rs)
                S_te, y_te, p_te = S_tep[idx_s], y_tep[idx_s], p_tep[idx_s]
                pi_hat = estimate_priors_mlls(apply_bcts_scaling(p_te, b_t, b_bias), pi_cal)
                ratios = prior_importance_ratios(pi_hat, pi_cal)
                for mname, qv in {
                    "SS_MCP_CDF_unweighted": calibrate_ss_mcp_cdf(s_cal, y_cal, K, alpha, kappa=kappa, ref_mode="macro"),
                    "SS_MCP_CDF_LS_orig_buggy": calibrate_ss_mcp_cdf(s_cal, y_cal, K, alpha, kappa=kappa, ref_mode="macro", ls_ratios=ratios),
                    "SS_MCP_CDF_LS_fixed_target": calibrate_ss_mcp_cdf_target_prior(s_cal, y_cal, K, alpha, kappa=kappa, pi_hat_test=pi_hat, ls_ratios=ratios),
                }.items():
                    ev = _eval(S_te, y_te, qv, K, alpha, list(range(K)))
                    ls_rows.append({"dataset": dname, "seed": seed, "shift": sname, "method": mname,
                                    "ccv": ev["ccv"], "marg_cov": ev["marg_cov"], "avg_size": ev["avg_size"]})
    df_ls = pd.DataFrame(ls_rows)
    df_ls.to_csv(RESULTS_DIR / "p2_ls_line4_fix.csv", index=False)
    print(df_ls.groupby(["shift", "method"])[["marg_cov", "ccv", "avg_size"]].mean().round(4))


if __name__ == "__main__":
    main()
