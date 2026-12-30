"""Main reproducible experiment suite (v3) for SS-MCP / SS-MCP-CDF / SS-MCP-LS.

Upgrades from 7-judge peer review:
  - Adds MCP_smax baseline (global s_max fallback matching SS-MCP-CDF).
  - Adds BCTS-MLLS (Bias-Corrected Temperature Scaling, Alexandari et al. 2020) in Exp 2.
  - Fixes Exp 2 ref_mode='macro' consistency across SS_MCP_CDF and SS_MCP_CDF_LS.
  - Exp 4a: complete 2x2 factorial ablation (SS_MCP/SS_MCP_CDF x global/macro) with identical s_max cap.
  - Exp 4c: Pareto frontier sweep across alpha in {0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25}.
  - Protects run_manifest.json on partial --exp runs.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from conformal import (
    apply_bcts_scaling,
    apply_temperature_scaling,
    calibrate_clustered_cp,
    calibrate_fuzzy_ccp,
    calibrate_ls_wcp,
    calibrate_marginal_scp,
    calibrate_mondrian_ccp,
    calibrate_rare_pool_cp,
    calibrate_ss_mcp,
    calibrate_ss_mcp_cdf,
    compute_mean_tv_diagnostics,
    compute_score_matrix,
    estimate_priors_bbse,
    estimate_priors_mlls,
    evaluate_prediction_sets,
    fit_bcts_scaling,
    fit_temperature_scaling,
    make_prediction_sets,
    prior_importance_ratios,
    select_kappa_inner_cv,
    selective_abstention_metrics,
    selective_aurc,
    true_class_scores,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

CORE_METHODS = (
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
)


def load_all_datasets() -> Dict[str, dict]:
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    datasets = {}
    for entry in manifest:
        name = entry["name"]
        npz = np.load(DATA_DIR / entry["file"], allow_pickle=True)
        X = npz["X"].astype(np.float64)
        y = npz["y"].astype(np.int64)
        K = int(entry["n_classes"])
        counts = np.bincount(y, minlength=K)
        prev = counts / float(len(y))
        minor = np.where(prev < 0.10)[0].tolist()
        if not minor:
            minor = [int(np.argmin(counts))]
        datasets[name] = {
            "name": name,
            "X": X,
            "y": y,
            "K": K,
            "counts": counts,
            "imbalance_ratio": float(entry["imbalance_ratio"]),
            "minority_classes": minor,
            "source": entry["source"],
        }
    return datasets


def make_synthetic_dataset(
    seed: int = 2026,
    n_samples: int = 4000,
    n_features: int = 12,
    counts_ratio: Sequence[int] = (100, 60, 25, 10, 5, 2),
) -> dict:
    rng = np.random.default_rng(seed)
    K = len(counts_ratio)
    ratios = np.asarray(counts_ratio, dtype=np.float64)
    ratios /= ratios.sum()
    counts = np.maximum((ratios * n_samples).round().astype(int), 20)
    Xs, ys = [], []
    centers = rng.normal(0.0, 1.35, size=(K, n_features))
    for c, nc in enumerate(counts):
        cov_scale = 1.0 + 0.15 * (c % 3)
        Xc = rng.normal(loc=centers[c], scale=cov_scale, size=(int(nc), n_features))
        Xs.append(Xc)
        ys.append(np.full(int(nc), c, dtype=np.int64))
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    prev = counts / float(counts.sum())
    minor = np.where(prev < 0.10)[0].tolist()
    return {
        "name": "synthetic_gmm",
        "X": X,
        "y": y,
        "K": K,
        "counts": counts,
        "imbalance_ratio": round(float(counts.max() / counts.min()), 2),
        "minority_classes": minor,
        "source": "synthetic:gmm_6class",
    }


def stratified_3way_split(
    y: np.ndarray,
    K: int,
    seed: int,
    train_frac: float = 0.50,
    cal_frac: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tr_idx, cal_idx, te_idx = [], [], []
    for c in range(K):
        idx = np.where(y == c)[0].copy()
        rng.shuffle(idx)
        n = len(idx)
        if n >= 3:
            n_tr = max(1, int(round(train_frac * n)))
            n_cal = max(1, int(round(cal_frac * n)))
            if n_tr + n_cal >= n:
                n_tr = max(1, n - 2)
                n_cal = 1
        elif n == 2:
            n_tr, n_cal = 1, 1
        else:
            n_tr, n_cal = 1, 0
        tr_idx.append(idx[:n_tr])
        cal_idx.append(idx[n_tr:n_tr + n_cal])
        te_idx.append(idx[n_tr + n_cal:])
    return np.concatenate(tr_idx), np.concatenate(cal_idx), np.concatenate(te_idx)


def stratified_subsample_indices(y: np.ndarray, K: int, n_target: int, seed: int) -> np.ndarray:
    n_total = len(y)
    if n_target <= 0 or n_target >= n_total:
        return np.arange(n_total)
    rng = np.random.default_rng(seed)
    counts = np.bincount(y, minlength=K)
    present = np.where(counts > 0)[0]
    alloc = np.zeros(K, dtype=np.int64)
    if n_target >= len(present):
        alloc[present] = 1
        rem = n_target - len(present)
        if rem > 0:
            cap = np.maximum(counts - alloc, 0).astype(np.float64)
            if cap.sum() > 0:
                raw = cap / cap.sum() * rem
                add = np.minimum(np.floor(raw).astype(np.int64), counts - alloc)
                alloc += add
                leftover = int(n_target - alloc.sum())
                if leftover > 0:
                    fracs = raw - add
                    fracs[alloc >= counts] = -1.0
                    for c in np.argsort(-fracs)[:leftover]:
                        if alloc[c] < counts[c]:
                            alloc[c] += 1
    else:
        return rng.choice(n_total, size=n_target, replace=False)

    chosen = []
    for c in present:
        idx_c = np.where(y == c)[0].copy()
        rng.shuffle(idx_c)
        chosen.append(idx_c[: alloc[c]])
    return np.concatenate(chosen)


def make_classifier(name: str, seed: int):
    if name == "HGB":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(max_iter=100, max_depth=6, learning_rate=0.08, random_state=seed),
        )
    if name == "RF":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
        )
    if name == "LogReg":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000, C=1.0, random_state=seed),
        )
    if name == "MLP":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=seed),
        )
    raise ValueError(f"Unknown classifier: {name}")


def predict_proba_full(clf, X: np.ndarray, K: int) -> np.ndarray:
    raw = clf.predict_proba(X)
    if raw.shape[1] == K:
        return raw
    out = np.full((len(X), K), 1e-6, dtype=np.float64)
    for col_i, cls_label in enumerate(clf.classes_):
        out[:, int(cls_label)] = raw[:, col_i]
    out /= out.sum(axis=1, keepdims=True)
    return out


def _calibrate_core_suite(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    S_cal: np.ndarray,
    K: int,
    alpha: float,
    seed: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float], float]:
    kappa_auto = 1.0 / alpha
    timings: Dict[str, float] = {}
    q_map: Dict[str, np.ndarray] = {}

    def _run(name: str, fn):
        t0 = time.perf_counter()
        q_map[name] = fn()
        timings[name] = (time.perf_counter() - t0) * 1000.0

    _run("SCP", lambda: calibrate_marginal_scp(s_cal, K, alpha))
    _run("MCP", lambda: calibrate_mondrian_ccp(s_cal, y_cal, K, alpha, cap_mode="inf"))
    _run("MCP_cap", lambda: calibrate_mondrian_ccp(s_cal, y_cal, K, alpha, cap_mode="class_max"))
    _run("MCP_smax", lambda: calibrate_mondrian_ccp(s_cal, y_cal, K, alpha, cap_mode="global_max"))
    _run("RarePoolCP", lambda: calibrate_rare_pool_cp(s_cal, y_cal, K, alpha))
    _run("ClusteredCP", lambda: calibrate_clustered_cp(s_cal, y_cal, K, alpha, seed=seed))
    _run("FuzzyCCP", lambda: calibrate_fuzzy_ccp(s_cal, y_cal, K, alpha))
    _run("SS_MCP_auto", lambda: calibrate_ss_mcp(
        s_cal, y_cal, K, alpha, kappa=kappa_auto, ref_mode="global", cap_mode="class_max"
    ))

    t0_cv = time.perf_counter()
    kappa_cv = select_kappa_inner_cv(
        s_cal, y_cal, S_cal, K, alpha,
        kappa_grid=(0.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0),
        n_folds=3, seed=seed + 500, size_penalty=0.02, ref_mode="global",
    )
    q_map["SS_MCP_cv"] = calibrate_ss_mcp(
        s_cal, y_cal, K, alpha, kappa=kappa_cv, ref_mode="global", cap_mode="class_max"
    )
    timings["SS_MCP_cv"] = (time.perf_counter() - t0_cv) * 1000.0

    _run("SS_MCP_CDF", lambda: calibrate_ss_mcp_cdf(
        s_cal, y_cal, K, alpha, kappa=kappa_auto, ref_mode="macro"
    ))
    return q_map, timings, kappa_cv


# ---------------------------------------------------------------------------
# Exp 1: RQ1 Unified Multi-dataset i.i.d. Benchmark
# ---------------------------------------------------------------------------

def run_exp1_iid(datasets: Dict[str, dict], seeds: Sequence[int], alphas: Sequence[float]) -> pd.DataFrame:
    print(f"\n=== EXP 1 (v3): {len(datasets)} datasets x {len(seeds)} seeds x {len(alphas)} alphas ===", flush=True)
    rows: List[dict] = []
    t0 = time.time()

    for dname, ds in datasets.items():
        X, y, K, minor = ds["X"], ds["y"], ds["K"], ds["minority_classes"]
        dt = time.time()
        for seed in seeds:
            tr, cal, te = stratified_3way_split(y, K, seed=seed)
            clf = make_classifier("HGB", seed)
            clf.fit(X[tr], y[tr])
            p_cal = predict_proba_full(clf, X[cal], K)
            p_te = predict_proba_full(clf, X[te], K)
            y_cal, y_te = y[cal], y[te]

            rng_s = np.random.default_rng(seed + 10000)
            S_cal = compute_score_matrix(p_cal, "lac", rng=rng_s)
            S_te = compute_score_matrix(p_te, "lac", rng=rng_s)
            s_cal = true_class_scores(S_cal, y_cal)

            min_nc = int(np.bincount(y_cal, minlength=K).min())
            tv_diag = compute_mean_tv_diagnostics(s_cal, y_cal, K, minor)

            for alpha in alphas:
                kappa_auto = 1.0 / alpha
                q_methods, timings, kappa_cv = _calibrate_core_suite(s_cal, y_cal, S_cal, K, alpha, seed)
                for mname, q_vec in q_methods.items():
                    pred_sets = make_prediction_sets(S_te, q_vec)
                    metrics = evaluate_prediction_sets(pred_sets, y_te, K, alpha, minority_classes=minor)
                    metrics.update({
                        "dataset": dname,
                        "n_samples": len(y),
                        "n_cal": len(y_cal),
                        "n_test": len(y_te),
                        "n_classes": K,
                        "imbalance_ratio": ds["imbalance_ratio"],
                        "min_nc": min_nc,
                        "seed": seed,
                        "alpha": alpha,
                        "method": mname,
                        "cal_time_ms": round(timings[mname], 4),
                        "kappa_used": kappa_cv if mname == "SS_MCP_cv" else (kappa_auto if mname in ("SS_MCP_auto", "SS_MCP_CDF") else np.nan),
                        "tv_score_all": tv_diag["tv_score_all"],
                        "tv_score_minor": tv_diag["tv_score_minor"],
                    })
                    rows.append(metrics)
        print(f"  done {dname:20s} in {time.time()-dt:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "exp1_iid_raw.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows -> {out} (total {time.time()-t0:.1f}s)", flush=True)
    return df


# ---------------------------------------------------------------------------
# Exp 2: RQ2 Controlled Label-Shift Robustness (with BCTS-MLLS & consistent ref_mode='macro')
# ---------------------------------------------------------------------------

def _resample_label_shift(y_pool: np.ndarray, K: int, target_probs: np.ndarray, n_out: int, rng: np.random.Generator) -> np.ndarray:
    tp = np.maximum(np.asarray(target_probs, dtype=np.float64), 0.0)
    present = np.array([(y_pool == c).any() for c in range(K)])
    tp = tp * present
    tp /= tp.sum()
    counts_out = rng.multinomial(n_out, tp)
    idx_all = [rng.choice(np.where(y_pool == c)[0], size=int(counts_out[c]), replace=True) for c in range(K) if counts_out[c] > 0]
    idx = np.concatenate(idx_all)
    rng.shuffle(idx)
    return idx


def _build_shift_scenarios(pi_cal: np.ndarray, minor_classes: Sequence[int]) -> List[Tuple[str, np.ndarray]]:
    K = len(pi_cal)
    minor_mask = np.zeros(K, dtype=bool)
    minor_mask[list(minor_classes)] = True

    def _renorm(v):
        v = np.maximum(v, 1e-6)
        return v / v.sum()

    surge_2 = pi_cal.copy(); surge_2[minor_mask] *= 2.5
    surge_5 = pi_cal.copy(); surge_5[minor_mask] *= 5.0
    drop = pi_cal.copy(); drop[minor_mask] *= 0.2
    uniform = np.full(K, 1.0 / K, dtype=np.float64)
    return [
        ("minor_drop_0.2x", _renorm(drop)),
        ("iid", _renorm(pi_cal.copy())),
        ("minor_surge_2.5x", _renorm(surge_2)),
        ("minor_surge_5x", _renorm(surge_5)),
        ("uniform", uniform),
    ]


def run_exp2_label_shift(datasets: Dict[str, dict], target_names: Sequence[str], seeds: Sequence[int], alpha: float = 0.10) -> pd.DataFrame:
    print(f"\n=== EXP 2 (v3): {len(target_names)} datasets x {len(seeds)} seeds x 5 shifts (with BCTS-MLLS) ===", flush=True)
    rows: List[dict] = []
    t0 = time.time()

    for dname in target_names:
        ds = datasets[dname]
        X, y, K, minor = ds["X"], ds["y"], ds["K"], ds["minority_classes"]
        dt = time.time()

        for seed in seeds:
            tr, cal, te = stratified_3way_split(y, K, seed=seed)
            clf = make_classifier("HGB", seed)
            clf.fit(X[tr], y[tr])
            p_cal = predict_proba_full(clf, X[cal], K)
            p_te_pool = predict_proba_full(clf, X[te], K)
            y_cal, y_te_pool = y[cal], y[te]

            # Calibration-only post-hoc probability calibrators (TS & BCTS)
            temp_cal = fit_temperature_scaling(p_cal, y_cal)
            p_te_pool_ts = apply_temperature_scaling(p_te_pool, temp_cal)
            bcts_t, bcts_b = fit_bcts_scaling(p_cal, y_cal, K)
            p_te_pool_bcts = apply_bcts_scaling(p_te_pool, bcts_t, bcts_b)

            rng_s = np.random.default_rng(seed + 20000)
            S_cal = compute_score_matrix(p_cal, "lac", rng=rng_s)
            S_te_pool = compute_score_matrix(p_te_pool, "lac", rng=rng_s)
            s_cal = true_class_scores(S_cal, y_cal)

            pi_cal = np.bincount(y_cal, minlength=K).astype(np.float64)
            pi_cal = np.maximum(pi_cal, 1e-8)
            pi_cal /= pi_cal.sum()

            scenarios = _build_shift_scenarios(pi_cal, minor)
            n_shift_test = max(len(y_te_pool), 400)
            kappa_auto = 1.0 / alpha

            for s_idx, (sname, pi_true) in enumerate(scenarios):
                rng_rs = np.random.default_rng(seed * 97 + s_idx * 1009 + 7)
                idx = _resample_label_shift(y_te_pool, K, pi_true, n_shift_test, rng_rs)
                p_te = p_te_pool[idx]
                p_te_ts = p_te_pool_ts[idx]
                p_te_bcts = p_te_pool_bcts[idx]
                S_te = S_te_pool[idx]
                y_te = y_te_pool[idx]

                pi_oracle = np.bincount(y_te, minlength=K).astype(np.float64) / float(len(y_te))

                pi_mlls = estimate_priors_mlls(p_te, pi_cal)
                pi_ts_mlls = estimate_priors_mlls(p_te_ts, pi_cal)
                pi_bcts_mlls = estimate_priors_mlls(p_te_bcts, pi_cal)
                pi_bbse = estimate_priors_bbse(p_cal, y_cal, p_te, K)

                err_mlls = float(0.5 * np.abs(pi_mlls - pi_oracle).sum())
                err_ts_mlls = float(0.5 * np.abs(pi_ts_mlls - pi_oracle).sum())
                err_bcts_mlls = float(0.5 * np.abs(pi_bcts_mlls - pi_oracle).sum())
                err_bbse = float(0.5 * np.abs(pi_bbse - pi_oracle).sum())

                r_mlls = prior_importance_ratios(pi_mlls, pi_cal)
                r_ts_mlls = prior_importance_ratios(pi_ts_mlls, pi_cal)
                r_bcts_mlls = prior_importance_ratios(pi_bcts_mlls, pi_cal)
                r_bbse = prior_importance_ratios(pi_bbse, pi_cal)
                r_oracle = prior_importance_ratios(pi_oracle, pi_cal)

                # Consistent ref_mode='macro' for BOTH unweighted SS_MCP_CDF and SS_MCP_CDF_LS!
                q_methods = {
                    "SCP": calibrate_marginal_scp(s_cal, K, alpha),
                    "MCP_cap": calibrate_mondrian_ccp(s_cal, y_cal, K, alpha, cap_mode="class_max"),
                    "MCP_smax": calibrate_mondrian_ccp(s_cal, y_cal, K, alpha, cap_mode="global_max"),
                    "RarePoolCP": calibrate_rare_pool_cp(s_cal, y_cal, K, alpha),
                    "ClusteredCP": calibrate_clustered_cp(s_cal, y_cal, K, alpha, seed=seed),
                    "FuzzyCCP": calibrate_fuzzy_ccp(s_cal, y_cal, K, alpha),
                    "LS_WCP_MLLS": calibrate_ls_wcp(s_cal, y_cal, K, alpha, r_mlls),
                    "LS_WCP_TS_MLLS": calibrate_ls_wcp(s_cal, y_cal, K, alpha, r_ts_mlls),
                    "LS_WCP_BCTS_MLLS": calibrate_ls_wcp(s_cal, y_cal, K, alpha, r_bcts_mlls),
                    "LS_WCP_BBSE": calibrate_ls_wcp(s_cal, y_cal, K, alpha, r_bbse),
                    "LS_WCP_Oracle": calibrate_ls_wcp(s_cal, y_cal, K, alpha, r_oracle),
                    "SS_MCP_auto": calibrate_ss_mcp(s_cal, y_cal, K, alpha, kappa=kappa_auto, ref_mode="global", cap_mode="class_max"),
                    "SS_MCP_CDF": calibrate_ss_mcp_cdf(s_cal, y_cal, K, alpha, kappa=kappa_auto, ref_mode="macro"),
                    "SS_MCP_LS_TS_MLLS": calibrate_ss_mcp(s_cal, y_cal, K, alpha, kappa=kappa_auto, ref_mode="global", cap_mode="class_max", ls_ratios=r_ts_mlls),
                    "SS_MCP_LS_BCTS_MLLS": calibrate_ss_mcp(s_cal, y_cal, K, alpha, kappa=kappa_auto, ref_mode="global", cap_mode="class_max", ls_ratios=r_bcts_mlls),
                    "SS_MCP_LS_Oracle": calibrate_ss_mcp(s_cal, y_cal, K, alpha, kappa=kappa_auto, ref_mode="global", cap_mode="class_max", ls_ratios=r_oracle),
                    "SS_MCP_CDF_LS_MLLS": calibrate_ss_mcp_cdf(s_cal, y_cal, K, alpha, kappa=kappa_auto, ref_mode="macro", ls_ratios=r_mlls),
                    "SS_MCP_CDF_LS_TS_MLLS": calibrate_ss_mcp_cdf(s_cal, y_cal, K, alpha, kappa=kappa_auto, ref_mode="macro", ls_ratios=r_ts_mlls),
                    "SS_MCP_CDF_LS_BCTS_MLLS": calibrate_ss_mcp_cdf(s_cal, y_cal, K, alpha, kappa=kappa_auto, ref_mode="macro", ls_ratios=r_bcts_mlls),
                    "SS_MCP_CDF_LS_BBSE": calibrate_ss_mcp_cdf(s_cal, y_cal, K, alpha, kappa=kappa_auto, ref_mode="macro", ls_ratios=r_bbse),
                    "SS_MCP_CDF_LS_Oracle": calibrate_ss_mcp_cdf(s_cal, y_cal, K, alpha, kappa=kappa_auto, ref_mode="macro", ls_ratios=r_oracle),
                }

                for mname, q_vec in q_methods.items():
                    pred_sets = make_prediction_sets(S_te, q_vec)
                    metrics = evaluate_prediction_sets(pred_sets, y_te, K, alpha, minority_classes=minor)
                    metrics.update({
                        "dataset": dname,
                        "shift": sname,
                        "seed": seed,
                        "alpha": alpha,
                        "method": mname,
                        "temp_cal": temp_cal,
                        "bcts_temp": bcts_t,
                        "tv_err_mlls": err_mlls,
                        "tv_err_ts_mlls": err_ts_mlls,
                        "tv_err_bcts_mlls": err_bcts_mlls,
                        "tv_err_bbse": err_bbse,
                    })
                    rows.append(metrics)

        print(f"  done {dname:20s} in {time.time()-dt:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "exp2_label_shift_raw.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows -> {out} (total {time.time()-t0:.1f}s)", flush=True)
    return df


# ---------------------------------------------------------------------------
# Exp 3: RQ3 Classifiers, Scores & Selective Abstention + AURC
# ---------------------------------------------------------------------------

def run_exp3_rq3(datasets: Dict[str, dict], target_names: Sequence[str], seeds: Sequence[int], alpha: float = 0.10) -> None:
    print(f"\n=== EXP 3 (v3): {len(target_names)} datasets x {len(seeds)} seeds ===", flush=True)
    clf_rows, score_rows, sel_rows = [], [], []
    classifiers = ("LogReg", "RF", "HGB", "MLP")
    scores = ("lac", "aps", "raps")
    kappa_auto = 1.0 / alpha
    t0 = time.time()

    for dname in target_names:
        ds = datasets[dname]
        X, y, K, minor = ds["X"], ds["y"], ds["K"], ds["minority_classes"]
        dt = time.time()
        for seed in seeds:
            tr, cal, te = stratified_3way_split(y, K, seed=seed)
            y_cal, y_te = y[cal], y[te]
            for cname in classifiers:
                clf = make_classifier(cname, seed)
                clf.fit(X[tr], y[tr])
                p_cal = predict_proba_full(clf, X[cal], K)
                p_te = predict_proba_full(clf, X[te], K)
                for stype in (scores if cname == "HGB" else ("lac",)):
                    rng_s = np.random.default_rng(seed + 30000)
                    S_cal = compute_score_matrix(p_cal, stype, rng=rng_s, raps_lam=0.05, raps_k_reg=1)
                    S_te = compute_score_matrix(p_te, stype, rng=rng_s, raps_lam=0.05, raps_k_reg=1)
                    s_cal = true_class_scores(S_cal, y_cal)

                    q_methods = {
                        "SCP": calibrate_marginal_scp(s_cal, K, alpha),
                        "MCP_cap": calibrate_mondrian_ccp(s_cal, y_cal, K, alpha, cap_mode="class_max"),
                        "MCP_smax": calibrate_mondrian_ccp(s_cal, y_cal, K, alpha, cap_mode="global_max"),
                        "RarePoolCP": calibrate_rare_pool_cp(s_cal, y_cal, K, alpha),
                        "ClusteredCP": calibrate_clustered_cp(s_cal, y_cal, K, alpha, seed=seed),
                        "FuzzyCCP": calibrate_fuzzy_ccp(s_cal, y_cal, K, alpha),
                        "SS_MCP_auto": calibrate_ss_mcp(s_cal, y_cal, K, alpha, kappa=kappa_auto, ref_mode="global", cap_mode="class_max"),
                        "SS_MCP_CDF": calibrate_ss_mcp_cdf(s_cal, y_cal, K, alpha, kappa=kappa_auto, ref_mode="macro"),
                    }
                    for mname, q_vec in q_methods.items():
                        pred_sets = make_prediction_sets(S_te, q_vec)
                        metrics = evaluate_prediction_sets(pred_sets, y_te, K, alpha, minority_classes=minor)
                        base = {"dataset": dname, "classifier": cname, "score_type": stype, "seed": seed, "alpha": alpha, "method": mname}
                        if stype == "lac":
                            clf_rows.append({**base, **metrics})
                        if cname == "HGB":
                            score_rows.append({**base, **metrics})
                        if cname == "HGB" and stype == "lac":
                            aurc = selective_aurc(S_te, q_vec, y_te)
                            for m_sz in (1, 2, 3):
                                sm = selective_abstention_metrics(pred_sets, y_te, max_set_size=m_sz, minority_classes=minor)
                                sel_rows.append({**base, "max_set_size": m_sz, "aurc": aurc, **sm})
        print(f"  done {dname:20s} in {time.time()-dt:.1f}s", flush=True)

    pd.DataFrame(clf_rows).to_csv(RESULTS_DIR / "exp3a_classifiers_raw.csv", index=False)
    pd.DataFrame(score_rows).to_csv(RESULTS_DIR / "exp3b_scores_raw.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(RESULTS_DIR / "exp3c_selective_raw.csv", index=False)
    print(f"Saved Exp 3 CSVs (total {time.time()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Exp 4: 2x2 Factorial Ablation (4a), Stratified Budget Sweep (4b), Pareto Frontier (4c)
# ---------------------------------------------------------------------------

def run_exp4_ablations(
    datasets: Dict[str, dict],
    kappa_names: Sequence[str],
    budget_names: Sequence[str],
    seeds: Sequence[int],
    alpha: float = 0.10,
) -> None:
    print("\n=== EXP 4 (v3): 2x2 Factorial kappa sweep (4a), Stratified budget (4b), Pareto frontier (4c) ===", flush=True)
    k_grid = (0.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, float("inf"))
    b_grid = (75, 150, 300, 600, -1)
    k_rows, b_rows, p_rows = [], [], []
    t0 = time.time()

    # 4a. Complete 2x2 factorial ablation with IDENTICAL global_max (s_max) cap
    for dname in kappa_names:
        ds = datasets[dname]
        X, y, K, minor = ds["X"], ds["y"], ds["K"], ds["minority_classes"]
        for seed in seeds:
            tr, cal, te = stratified_3way_split(y, K, seed=seed)
            clf = make_classifier("HGB", seed)
            clf.fit(X[tr], y[tr])
            p_cal = predict_proba_full(clf, X[cal], K)
            p_te = predict_proba_full(clf, X[te], K)
            y_cal, y_te = y[cal], y[te]
            rng_s = np.random.default_rng(seed + 40000)
            S_cal = compute_score_matrix(p_cal, "lac", rng=rng_s)
            S_te = compute_score_matrix(p_te, "lac", rng=rng_s)
            s_cal = true_class_scores(S_cal, y_cal)

            for kappa in k_grid:
                klabel = "inf" if np.isinf(kappa) else str(int(kappa))
                variants = (
                    ("SS_MCP_global", calibrate_ss_mcp(s_cal, y_cal, K, alpha, kappa=kappa, ref_mode="global", cap_mode="global_max")),
                    ("SS_MCP_macro", calibrate_ss_mcp(s_cal, y_cal, K, alpha, kappa=kappa, ref_mode="macro", cap_mode="global_max")),
                    ("SS_MCP_CDF_global", calibrate_ss_mcp_cdf(s_cal, y_cal, K, alpha, kappa=kappa, ref_mode="global")),
                    ("SS_MCP_CDF_macro", calibrate_ss_mcp_cdf(s_cal, y_cal, K, alpha, kappa=kappa, ref_mode="macro")),
                )
                for variant, q_vec in variants:
                    pred_sets = make_prediction_sets(S_te, q_vec)
                    metrics = evaluate_prediction_sets(pred_sets, y_te, K, alpha, minority_classes=minor)
                    k_rows.append({"dataset": dname, "seed": seed, "alpha": alpha, "variant": variant, "kappa": klabel, **metrics})

    # 4b. Stratified calibration budget sweep
    for dname in budget_names:
        ds = datasets[dname]
        X, y, K, minor = ds["X"], ds["y"], ds["K"], ds["minority_classes"]
        for seed in seeds:
            tr, cal, te = stratified_3way_split(y, K, seed=seed)
            clf = make_classifier("HGB", seed)
            clf.fit(X[tr], y[tr])
            p_cal_full = predict_proba_full(clf, X[cal], K)
            p_te = predict_proba_full(clf, X[te], K)
            y_cal_full, y_te = y[cal], y[te]
            rng_s = np.random.default_rng(seed + 41000)
            S_cal_full = compute_score_matrix(p_cal_full, "lac", rng=rng_s)
            S_te = compute_score_matrix(p_te, "lac", rng=rng_s)
            s_cal_full = true_class_scores(S_cal_full, y_cal_full)

            for bud in b_grid:
                if bud < 0 or bud >= len(y_cal_full):
                    sub = np.arange(len(y_cal_full))
                    blabel = "full"
                else:
                    sub = stratified_subsample_indices(y_cal_full, K, bud, seed=seed * 31 + bud)
                    blabel = str(bud)
                s_c, y_c = s_cal_full[sub], y_cal_full[sub]
                min_nc = int(np.bincount(y_c, minlength=K).min())
                q_methods = {
                    "SCP": calibrate_marginal_scp(s_c, K, alpha),
                    "MCP_cap": calibrate_mondrian_ccp(s_c, y_c, K, alpha, cap_mode="class_max"),
                    "MCP_smax": calibrate_mondrian_ccp(s_c, y_c, K, alpha, cap_mode="global_max"),
                    "RarePoolCP": calibrate_rare_pool_cp(s_c, y_c, K, alpha),
                    "ClusteredCP": calibrate_clustered_cp(s_c, y_c, K, alpha, seed=seed),
                    "FuzzyCCP": calibrate_fuzzy_ccp(s_c, y_c, K, alpha),
                    "SS_MCP_auto": calibrate_ss_mcp(s_c, y_c, K, alpha, kappa=1.0 / alpha, ref_mode="global", cap_mode="class_max"),
                    "SS_MCP_CDF": calibrate_ss_mcp_cdf(s_c, y_c, K, alpha, kappa=1.0 / alpha, ref_mode="macro"),
                }
                for mname, q_vec in q_methods.items():
                    pred_sets = make_prediction_sets(S_te, q_vec)
                    metrics = evaluate_prediction_sets(pred_sets, y_te, K, alpha, minority_classes=minor)
                    b_rows.append({"dataset": dname, "seed": seed, "alpha": alpha, "budget": blabel, "n_cal_actual": len(sub), "min_nc": min_nc, "method": mname, **metrics})

    # 4c. Pareto frontier sweep across alpha on all 14 datasets (first 10 seeds)
    pareto_alphas = (0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25)
    p_seeds = list(seeds)[:10]
    for dname, ds in datasets.items():
        X, y, K, minor = ds["X"], ds["y"], ds["K"], ds["minority_classes"]
        for seed in p_seeds:
            tr, cal, te = stratified_3way_split(y, K, seed=seed)
            clf = make_classifier("HGB", seed)
            clf.fit(X[tr], y[tr])
            p_cal = predict_proba_full(clf, X[cal], K)
            p_te = predict_proba_full(clf, X[te], K)
            y_cal, y_te = y[cal], y[te]
            rng_s = np.random.default_rng(seed + 42000)
            S_cal = compute_score_matrix(p_cal, "lac", rng=rng_s)
            S_te = compute_score_matrix(p_te, "lac", rng=rng_s)
            s_cal = true_class_scores(S_cal, y_cal)

            for a in pareto_alphas:
                q_methods = {
                    "SCP": calibrate_marginal_scp(s_cal, K, a),
                    "MCP_cap": calibrate_mondrian_ccp(s_cal, y_cal, K, a, cap_mode="class_max"),
                    "MCP_smax": calibrate_mondrian_ccp(s_cal, y_cal, K, a, cap_mode="global_max"),
                    "RarePoolCP": calibrate_rare_pool_cp(s_cal, y_cal, K, a),
                    "SS_MCP_CDF": calibrate_ss_mcp_cdf(s_cal, y_cal, K, a, kappa=1.0 / a, ref_mode="macro"),
                }
                for mname, q_vec in q_methods.items():
                    pred_sets = make_prediction_sets(S_te, q_vec)
                    metrics = evaluate_prediction_sets(pred_sets, y_te, K, a, minority_classes=minor)
                    p_rows.append({"dataset": dname, "seed": seed, "alpha": a, "method": mname, **metrics})

    pd.DataFrame(k_rows).to_csv(RESULTS_DIR / "exp4a_kappa_sweep_raw.csv", index=False)
    pd.DataFrame(b_rows).to_csv(RESULTS_DIR / "exp4b_budget_sweep_raw.csv", index=False)
    pd.DataFrame(p_rows).to_csv(RESULTS_DIR / "exp4c_pareto_raw.csv", index=False)
    print(f"Saved Exp 4 CSVs incl. Pareto ({len(p_rows)} rows, total {time.time()-t0:.1f}s)", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run SS-MCP v3 experiments.")
    ap.add_argument("--exp", default="all", choices=["all", "1", "2", "3", "4"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    datasets = load_all_datasets()
    syn = make_synthetic_dataset(seed=2026)
    datasets[syn["name"]] = syn

    n_seeds = 3 if args.quick else args.seeds
    seeds_main = list(range(100, 100 + n_seeds))
    seeds_exp3 = list(range(100, 100 + (3 if args.quick else min(n_seeds, 15))))

    ls_targets = [d for d in ("synthetic_gmm", "yeast", "wine_quality_red", "wine_quality_white", "car", "cmc", "satimage", "segment", "digits", "ecoli") if d in datasets]
    rq3_targets = [d for d in ("yeast", "ecoli", "glass", "wine_quality_red", "car", "satimage") if d in datasets]
    budget_targets = [d for d in ("synthetic_gmm", "yeast", "wine_quality_red", "wine_quality_white", "car", "satimage") if d in datasets]

    print(f"Loaded {len(datasets)} datasets (v3)", flush=True)
    if args.exp in ("all", "1"):
        run_exp1_iid(datasets, seeds=seeds_main, alphas=(0.05, 0.10, 0.20))
    if args.exp in ("all", "2"):
        run_exp2_label_shift(datasets, target_names=ls_targets, seeds=seeds_main, alpha=0.10)
    if args.exp in ("all", "3"):
        run_exp3_rq3(datasets, target_names=rq3_targets, seeds=seeds_exp3, alpha=0.10)
    if args.exp in ("all", "4"):
        run_exp4_ablations(datasets, kappa_names=rq3_targets, budget_names=budget_targets, seeds=seeds_main, alpha=0.10)

    # Protect run_manifest.json from being overwritten on partial --exp runs (J5-08)
    if args.exp == "all" and not args.quick:
        meta = {
            "version": "v3",
            "python": sys.version,
            "platform": platform.platform(),
            "cpu_logical": os.cpu_count(),
            "thread_env": {
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT"),
            },
            "libraries": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "sklearn": sklearn.__version__,
                "matplotlib": matplotlib.__version__,
            },
            "n_datasets": len(datasets),
            "exp_datasets": {
                "exp1": list(datasets.keys()),
                "exp2": ls_targets,
                "exp3": rq3_targets,
                "exp4a_kappa": rq3_targets,
                "exp4b_budget": budget_targets,
                "exp4c_pareto": list(datasets.keys()),
            },
            "imbalanced_subset_ir_ge_5": [k for k, v in datasets.items() if v["imbalance_ratio"] >= 5.0],
            "seeds_exp1_exp2_exp4": seeds_main,
            "seeds_exp3": seeds_exp3,
            "datasets": {
                k: {
                    "n_samples": int(len(v["y"])),
                    "n_features": int(v["X"].shape[1]),
                    "n_classes": int(v["K"]),
                    "imbalance_ratio": float(v["imbalance_ratio"]),
                    "minority_classes": v["minority_classes"],
                    "source": v["source"],
                }
                for k, v in datasets.items()
            },
        }
        (RESULTS_DIR / "run_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\nALL v3 EXPERIMENTS COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
