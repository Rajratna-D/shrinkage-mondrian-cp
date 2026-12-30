"""Core conformal prediction, calibration, label-shift estimation, and evaluation library.

Implements:
  - Nonconformity scores: LAC, APS, and RAPS (shared per-sample uniform draw).
  - Unweighted and weighted finite-sample conformal quantiles.
  - Post-hoc probability calibration: temperature scaling (TS) and BCTS.
  - Unsupervised label-shift prior estimators: MLLS (EM) and regularized BBSE.
  - Conformal predictors: SCP, MCP, MCP-cap, MCP-smax, RarePoolCP, ClusteredCP,
    FuzzyCCP, Interp-Q, LS-WCP, SS-MCP, SS-MCP-CDF, and label-shift variants.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize, minimize_scalar, nnls
from sklearn.cluster import KMeans


# ---------------------------------------------------------------------------
# Nonconformity score functions
# ---------------------------------------------------------------------------

def _clip_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    return p


def compute_score_matrix(
    probs: np.ndarray,
    score_type: str = "lac",
    rng: Optional[np.random.Generator] = None,
    raps_lam: float = 0.05,
    raps_k_reg: int = 1,
    randomized: bool = True,
) -> np.ndarray:
    """Compute nonconformity score matrix S of shape (n, K) for all candidate classes.

    For APS/RAPS, a single uniform draw u_i ~ Uniform(0, 1) is shared across all candidate
    labels y for sample i (Romano et al., 2020; Angelopoulos et al., 2021).
    """
    p = _clip_probs(probs)
    n, K = p.shape
    st = score_type.lower()

    if st == "lac":
        return 1.0 - p

    if st not in ("aps", "raps"):
        raise ValueError(f"Unknown score_type: {score_type}")

    order = np.argsort(-p, axis=1)
    p_sorted = np.take_along_axis(p, order, axis=1)
    cumsum = np.cumsum(p_sorted, axis=1)
    cumsum_before = cumsum - p_sorted

    if randomized:
        if rng is None:
            rng = np.random.default_rng(0)
        u = rng.uniform(0.0, 1.0, size=(n, 1))
    else:
        u = np.ones((n, 1), dtype=np.float64)

    s_sorted = cumsum_before + u * p_sorted

    if st == "raps":
        ranks_1idx = np.arange(1, K + 1, dtype=np.float64)[None, :]
        penalty = raps_lam * np.maximum(ranks_1idx - float(raps_k_reg), 0.0)
        s_sorted = s_sorted + penalty

    S = np.empty_like(s_sorted)
    row_idx = np.arange(n)[:, None]
    S[row_idx, order] = s_sorted
    return S


def true_class_scores(score_matrix: np.ndarray, y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.int64)
    return score_matrix[np.arange(len(y)), y]


# ---------------------------------------------------------------------------
# Finite-sample quantiles (unweighted & weighted)
# ---------------------------------------------------------------------------

def finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Standard split conformal quantile at level ceil((n+1)*(1-alpha))/n."""
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    if n == 0:
        return float("inf")
    k = int(np.ceil((n + 1) * (1.0 - alpha) - 1e-12))
    if k > n:
        return float("inf")
    k = max(k, 1)
    return float(np.sort(s)[k - 1])


def weighted_finite_sample_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    alpha: float,
    test_weight: float = 1.0,
    tol: float = 1e-12,
) -> float:
    """Weighted split conformal quantile (Tibshirani et al., 2019; Barber et al., 2023)."""
    s = np.asarray(scores, dtype=np.float64)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    if len(s) == 0:
        return float("inf")
    total = float(w.sum()) + float(max(test_weight, 0.0))
    if total <= 0.0:
        return finite_sample_quantile(s, alpha)

    order = np.argsort(s)
    s_sorted = s[order]
    w_sorted = w[order] / total
    cdf = np.cumsum(w_sorted)
    idx = int(np.searchsorted(cdf, 1.0 - alpha - tol, side="left"))
    if idx >= len(s_sorted):
        return float("inf")
    return float(s_sorted[idx])


# ---------------------------------------------------------------------------
# Post-hoc probability calibration (TS & BCTS, fit strictly on cal)
# ---------------------------------------------------------------------------

def fit_temperature_scaling(probs_cal: np.ndarray, y_cal: np.ndarray, eps: float = 1e-12) -> float:
    """Fit scalar temperature T > 0 on calibration log-probabilities minimizing NLL."""
    log_p = np.log(_clip_probs(probs_cal, eps=eps))
    y = np.asarray(y_cal, dtype=np.int64)
    row_idx = np.arange(len(y))

    def nll(temp: float) -> float:
        scaled = log_p / temp
        scaled -= scaled.max(axis=1, keepdims=True)
        log_z = np.log(np.exp(scaled).sum(axis=1))
        return float(-(scaled[row_idx, y] - log_z).mean())

    res = minimize_scalar(nll, bounds=(0.1, 8.0), method="bounded")
    return float(res.x) if res.success else 1.0


def apply_temperature_scaling(probs: np.ndarray, temp: float, eps: float = 1e-12) -> np.ndarray:
    log_p = np.log(_clip_probs(probs, eps=eps)) / max(float(temp), 1e-6)
    log_p -= log_p.max(axis=1, keepdims=True)
    ex = np.exp(log_p)
    return ex / ex.sum(axis=1, keepdims=True)


def fit_bcts_scaling(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    K: int,
    reg: float = 1e-3,
    eps: float = 1e-12,
) -> Tuple[float, np.ndarray]:
    """Fit Bias-Corrected Temperature Scaling (Alexandari et al., 2020) strictly on cal.

    Minimizes NLL over scalar temperature T > 0 and classwise bias vector b in R^K
    (with tiny L2 regularization on b for stability on ultra-small minority classes).
    """
    log_p = np.log(_clip_probs(probs_cal, eps=eps))
    y = np.asarray(y_cal, dtype=np.int64)
    row_idx = np.arange(len(y))

    def nll(params: np.ndarray) -> float:
        log_t = float(np.clip(params[0], -2.3, 2.1))
        temp = float(np.exp(log_t))
        b = params[1:]
        logits = log_p / temp + b[None, :]
        logits -= logits.max(axis=1, keepdims=True)
        log_z = np.log(np.exp(logits).sum(axis=1))
        loss = float(-(logits[row_idx, y] - log_z).mean())
        return loss + reg * float(np.dot(b, b))

    init = np.zeros(1 + K, dtype=np.float64)
    res = minimize(nll, init, method="L-BFGS-B")
    if not res.success:
        return fit_temperature_scaling(probs_cal, y_cal, eps=eps), np.zeros(K, dtype=np.float64)
    temp = float(np.exp(np.clip(res.x[0], -2.3, 2.1)))
    b = res.x[1:].astype(np.float64)
    b -= b.mean()
    return temp, b


def apply_bcts_scaling(
    probs: np.ndarray,
    temp: float,
    bias: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    logits = np.log(_clip_probs(probs, eps=eps)) / max(float(temp), 1e-6) + np.asarray(bias, dtype=np.float64)[None, :]
    logits -= logits.max(axis=1, keepdims=True)
    ex = np.exp(logits)
    return ex / ex.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Label-shift prior estimators (never touch test labels!)
# ---------------------------------------------------------------------------

def estimate_priors_mlls(
    probs_test: np.ndarray,
    pi_cal: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-7,
    eps: float = 1e-8,
) -> np.ndarray:
    """Saerens et al. (2002) EM / Maximum Likelihood Label Shift estimator."""
    p = _clip_probs(probs_test, eps=eps)
    pi0 = np.maximum(np.asarray(pi_cal, dtype=np.float64), eps)
    pi0 /= pi0.sum()
    pi = pi0.copy()

    for _ in range(max_iter):
        ratio = np.maximum(pi, eps) / pi0
        num = p * ratio[None, :]
        denom = np.maximum(num.sum(axis=1, keepdims=True), eps)
        post = num / denom
        pi_new = post.mean(axis=0)
        pi_new = np.maximum(pi_new, eps)
        pi_new /= pi_new.sum()
        if np.max(np.abs(pi_new - pi)) < tol:
            pi = pi_new
            break
        pi = pi_new
    return pi


def estimate_priors_bbse(
    probs_cal: np.ndarray,
    y_cal: np.ndarray,
    probs_test: np.ndarray,
    K: int,
    reg: float = 1e-4,
    eps: float = 1e-8,
) -> np.ndarray:
    """Black-Box Shift Estimation (Lipton et al., 2018) with soft confusion matrix + NNLS."""
    n_cal = len(y_cal)
    pi_cal = np.bincount(y_cal, minlength=K).astype(np.float64)
    pi_cal = np.maximum(pi_cal, eps)
    pi_cal /= pi_cal.sum()

    p_cal = _clip_probs(probs_cal, eps=eps)
    p_test = _clip_probs(probs_test, eps=eps)

    C = np.zeros((K, K), dtype=np.float64)
    for j in range(K):
        mask = y_cal == j
        if mask.any():
            C[:, j] = p_cal[mask].sum(axis=0) / float(n_cal)

    mu_test = p_test.mean(axis=0)
    A = np.vstack([C, np.sqrt(reg) * np.eye(K)])
    b = np.concatenate([mu_test, np.sqrt(reg) * np.ones(K)])
    w, _ = nnls(A, b)
    pi_hat = np.maximum(w * pi_cal, eps)
    pi_hat /= pi_hat.sum()
    return pi_hat


def prior_importance_ratios(
    pi_target: np.ndarray,
    pi_cal: np.ndarray,
    clip_max: float = 20.0,
    eps: float = 1e-8,
) -> np.ndarray:
    pt = np.maximum(np.asarray(pi_target, dtype=np.float64), eps)
    pt /= pt.sum()
    pc = np.maximum(np.asarray(pi_cal, dtype=np.float64), eps)
    pc /= pc.sum()
    return np.clip(pt / pc, 0.0, clip_max)


# ---------------------------------------------------------------------------
# Class score-distribution embeddings & empirical TV distance diagnostic
# ---------------------------------------------------------------------------

def _class_score_embeddings(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    K: int,
    q_levels: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9),
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute quantile-only score embeddings for each class (Ding et al., 2023)."""
    counts = np.bincount(y_cal, minlength=K)
    embs = np.zeros((K, len(q_levels)), dtype=np.float64)
    for c in range(K):
        sc = s_cal[y_cal == c]
        if len(sc) > 0:
            embs[c] = np.quantile(sc, q_levels)
    return embs, counts


def empirical_tv_distance(
    s_c: np.ndarray,
    s_ref: np.ndarray,
    n_bins: int = 10,
) -> float:
    if len(s_c) == 0 or len(s_ref) == 0:
        return float("nan")
    lo = float(min(np.min(s_c), np.min(s_ref)))
    hi = float(max(np.max(s_c), np.max(s_ref)))
    if hi <= lo:
        return 0.0
    edges = np.linspace(lo, hi, n_bins + 1)
    h1, _ = np.histogram(s_c, bins=edges)
    h2, _ = np.histogram(s_ref, bins=edges)
    p1 = h1.astype(np.float64) / max(float(h1.sum()), 1.0)
    p2 = h2.astype(np.float64) / max(float(h2.sum()), 1.0)
    return float(0.5 * np.abs(p1 - p2).sum())


def compute_mean_tv_diagnostics(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    K: int,
    minority_classes: Sequence[int],
) -> Dict[str, float]:
    tv_all = [empirical_tv_distance(s_cal[y_cal == c], s_cal) for c in range(K) if (y_cal == c).any()]
    tv_min = [empirical_tv_distance(s_cal[y_cal == c], s_cal) for c in minority_classes if (y_cal == c).any()]
    return {
        "tv_score_all": float(np.mean(tv_all)) if tv_all else float("nan"),
        "tv_score_minor": float(np.mean(tv_min)) if tv_min else float("nan"),
    }


def _macro_ref_weights(y_cal: np.ndarray, K: int) -> np.ndarray:
    n_cal = len(y_cal)
    counts = np.bincount(y_cal, minlength=K).astype(np.float64)
    present_k = max(int((counts > 0).sum()), 1)
    w_ref = np.zeros(n_cal, dtype=np.float64)
    for j in range(K):
        if counts[j] > 0:
            w_ref[y_cal == j] = 1.0 / (float(present_k) * counts[j])
    return w_ref


# ---------------------------------------------------------------------------
# Conformal calibrators returning per-class threshold vector q_vec (K,)
# ---------------------------------------------------------------------------

def calibrate_marginal_scp(s_cal: np.ndarray, K: int, alpha: float) -> np.ndarray:
    q = finite_sample_quantile(s_cal, alpha)
    return np.full(K, q, dtype=np.float64)


def calibrate_mondrian_ccp(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    K: int,
    alpha: float,
    cap_mode: str = "inf",
) -> np.ndarray:
    """Mondrian classwise CP.

    cap_mode:
        'inf'        -> exact unregularized (+inf when undefined)
        'class_max'  -> cap undefined class quantile at max score observed in that class (MCP-cap)
        'global_max' -> cap undefined class quantile at max score in calibration set (MCP-smax)
    """
    if cap_mode not in ("inf", "class_max", "global_max"):
        raise ValueError(f"Unknown cap_mode: {cap_mode!r}")

    q_glob = finite_sample_quantile(s_cal, alpha)
    s_max_glob = float(np.max(s_cal)) if len(s_cal) else float("inf")
    q_vec = np.empty(K, dtype=np.float64)

    for c in range(K):
        sc = s_cal[y_cal == c]
        if len(sc) == 0:
            q_vec[c] = q_glob if cap_mode != "inf" else float("inf")
            continue
        qc = finite_sample_quantile(sc, alpha)
        if np.isinf(qc):
            if cap_mode == "class_max":
                qc = float(np.max(sc))
            elif cap_mode == "global_max":
                qc = s_max_glob
        q_vec[c] = qc
    return q_vec


def calibrate_rare_pool_cp(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    K: int,
    alpha: float,
    min_count: Optional[int] = None,
) -> np.ndarray:
    """Flat rare-count bucket pooling baseline (RarePoolCP)."""
    if min_count is None:
        min_count = int(np.ceil(1.0 / alpha))

    q_glob = finite_sample_quantile(s_cal, alpha)
    counts = np.bincount(y_cal, minlength=K)
    rare_mask = np.isin(y_cal, np.where(counts < min_count)[0])

    if rare_mask.any():
        q_rare = finite_sample_quantile(s_cal[rare_mask], alpha)
        if np.isinf(q_rare):
            q_rare = q_glob
    else:
        q_rare = q_glob

    q_vec = np.empty(K, dtype=np.float64)
    for c in range(K):
        if counts[c] >= min_count:
            qc = finite_sample_quantile(s_cal[y_cal == c], alpha)
            q_vec[c] = q_rare if np.isinf(qc) else qc
        else:
            q_vec[c] = q_rare
    return q_vec


def calibrate_clustered_cp(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    K: int,
    alpha: float,
    min_count: Optional[int] = None,
    n_clusters: Optional[int] = None,
    seed: int = 0,
) -> np.ndarray:
    """Clustered CP (Ding et al., 2023 style quantile-only embedding k-means).

    Note: In-cal clustering is used when minority counts are small (<4) where splitting
    cal into disjoint clustering/calibration halves leaves empty classes.
    """
    if min_count is None:
        min_count = max(5, int(np.ceil(1.0 / (2.0 * alpha))))

    q_glob = finite_sample_quantile(s_cal, alpha)
    embs, counts = _class_score_embeddings(s_cal, y_cal, K)
    eligible = np.where(counts >= min_count)[0]

    if len(eligible) <= 1:
        return np.full(K, q_glob, dtype=np.float64)

    if n_clusters is None:
        n_clusters = max(1, min(len(eligible) // 2, int(np.sqrt(len(eligible))) + 1))
    n_clusters = max(1, min(n_clusters, len(eligible)))

    X_emb = embs[eligible]
    std = X_emb.std(axis=0)
    std[std < 1e-12] = 1.0
    X_emb_norm = (X_emb - X_emb.mean(axis=0)) / std

    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    labels = km.fit_predict(X_emb_norm)

    cluster_q: Dict[int, float] = {}
    for cid in range(n_clusters):
        cls_in_cluster = eligible[labels == cid]
        mask = np.isin(y_cal, cls_in_cluster)
        qc = finite_sample_quantile(s_cal[mask], alpha)
        cluster_q[cid] = q_glob if np.isinf(qc) else qc

    q_vec = np.full(K, q_glob, dtype=np.float64)
    for pos, c in enumerate(eligible):
        q_vec[c] = cluster_q[int(labels[pos])]
    return q_vec


def calibrate_fuzzy_ccp(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    K: int,
    alpha: float,
    self_weight_boost: float = 1.0,
) -> np.ndarray:
    """Fuzzy Classwise CP using standardized quantile embeddings and class-count normalized weights."""
    q_glob = finite_sample_quantile(s_cal, alpha)
    embs, counts = _class_score_embeddings(s_cal, y_cal, K)
    present = counts > 0
    if present.sum() <= 1:
        return np.full(K, q_glob, dtype=np.float64)

    # Standardize embedding dimensions across present classes before RBF distance
    embs_norm = embs.copy()
    p_embs = embs[present]
    mu = p_embs.mean(axis=0)
    std = p_embs.std(axis=0)
    std[std < 1e-12] = 1.0
    embs_norm[present] = (p_embs - mu) / std

    diff = embs_norm[:, None, :] - embs_norm[None, :, :]
    dist_sq = (diff ** 2).sum(axis=-1)
    present_idx = np.where(present)[0]
    p_dist = dist_sq[np.ix_(present_idx, present_idx)]
    tri = p_dist[np.triu_indices(len(present_idx), k=1)]
    pos_tri = tri[tri > 1e-12]
    bw_sq = float(np.median(pos_tri)) if len(pos_tri) > 0 else 1.0

    sim = np.exp(-dist_sq / (2.0 * bw_sq))
    np.fill_diagonal(sim, self_weight_boost)
    # Zero out absent classes
    sim[:, ~present] = 0.0

    s_max = float(np.max(s_cal)) if len(s_cal) else float("inf")
    inv_counts = np.zeros(K, dtype=np.float64)
    inv_counts[present] = 1.0 / counts[present].astype(np.float64)

    q_vec = np.empty(K, dtype=np.float64)
    for c in range(K):
        if counts[c] == 0:
            q_vec[c] = q_glob
            continue
        # Class-count normalized similarity weights
        w_samples = sim[c, y_cal] * inv_counts[y_cal]
        test_w = float(np.max(w_samples)) if len(w_samples) else 0.0
        qc = weighted_finite_sample_quantile(s_cal, w_samples, alpha, test_weight=test_w)
        q_vec[c] = s_max if np.isinf(qc) else qc
    return q_vec


def calibrate_ls_wcp(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    K: int,
    alpha: float,
    ratios: np.ndarray,
) -> np.ndarray:
    """Exact per-candidate-label Label-Shift Weighted CP (Tibshirani et al., 2019)."""
    w_cal = ratios[y_cal]
    s_max = float(np.max(s_cal)) if len(s_cal) else float("inf")
    q_vec = np.empty(K, dtype=np.float64)
    for c in range(K):
        qc = weighted_finite_sample_quantile(s_cal, w_cal, alpha, test_weight=float(ratios[c]))
        q_vec[c] = s_max if np.isinf(qc) else qc
    return q_vec


def calibrate_ss_mcp(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    K: int,
    alpha: float,
    kappa: float = 10.0,
    ref_mode: str = "global",
    cap_mode: str = "class_max",
    ls_ratios: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Sample-Size Shrinkage Mondrian CP (SS-MCP / SS-MCP-LS) in quantile space.

    Supports ref_mode in {'global', 'macro', 'rare_pool', 'cluster'} for clean 2x2 ablation.
    """
    if cap_mode not in ("inf", "class_max", "global_max", "ref"):
        raise ValueError(f"Unknown cap_mode: {cap_mode!r}")

    s_max_glob = float(np.max(s_cal)) if len(s_cal) else float("inf")

    if np.isinf(kappa):
        if ls_ratios is not None:
            return calibrate_ls_wcp(s_cal, y_cal, K, alpha, ls_ratios)
        if ref_mode == "macro":
            w_ref = _macro_ref_weights(y_cal, K)
            qm = weighted_finite_sample_quantile(s_cal, w_ref, alpha, test_weight=float(np.max(w_ref)) if len(w_ref) else 0.0)
            return np.full(K, s_max_glob if np.isinf(qm) else qm, dtype=np.float64)
        return calibrate_marginal_scp(s_cal, K, alpha)

    if kappa <= 0.0:
        eff_cap = "class_max" if cap_mode == "ref" else cap_mode
        return calibrate_mondrian_ccp(s_cal, y_cal, K, alpha, cap_mode=eff_cap)

    if ls_ratios is not None:
        q_ref_vec = calibrate_ls_wcp(s_cal, y_cal, K, alpha, ls_ratios)
    elif ref_mode == "macro":
        w_ref = _macro_ref_weights(y_cal, K)
        qm = weighted_finite_sample_quantile(s_cal, w_ref, alpha, test_weight=float(np.max(w_ref)) if len(w_ref) else 0.0)
        q_ref_vec = np.full(K, s_max_glob if np.isinf(qm) else qm, dtype=np.float64)
    elif ref_mode == "rare_pool":
        q_ref_vec = calibrate_rare_pool_cp(s_cal, y_cal, K, alpha)
    elif ref_mode == "cluster":
        q_ref_vec = calibrate_clustered_cp(s_cal, y_cal, K, alpha)
    else:
        q_glob = finite_sample_quantile(s_cal, alpha)
        q_ref_vec = np.full(K, q_glob, dtype=np.float64)

    q_vec = np.empty(K, dtype=np.float64)
    for c in range(K):
        sc = s_cal[y_cal == c]
        nc = len(sc)
        q_ref_c = q_ref_vec[c]
        if nc == 0:
            q_vec[c] = q_ref_c
            continue

        qc = finite_sample_quantile(sc, alpha)
        if np.isinf(qc):
            if cap_mode == "class_max":
                qc = float(np.max(sc))
            elif cap_mode == "global_max":
                qc = s_max_glob
            elif cap_mode == "ref":
                qc = q_ref_c
            else:
                qc = float("inf")

        if np.isinf(qc):
            q_vec[c] = float("inf")
            continue

        kappa_eff = float(kappa) / max(1.0, float(ls_ratios[c])) if ls_ratios is not None else float(kappa)
        wc = float(nc) / (float(nc) + kappa_eff)
        q_vec[c] = wc * qc + (1.0 - wc) * q_ref_c

    return q_vec


def calibrate_interp_q(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    K: int,
    alpha: float,
    lam: float = 0.5,
) -> np.ndarray:
    """Linear quantile interpolation baseline (Interp-Q; Ding et al., 2025/2026).

    Computes q_tilde_c = (1 - lam) * q_c + lam * q_marg, capping undefined per-class
    quantiles (+inf) at the global calibration maximum score s_max.
    """
    q_marg = finite_sample_quantile(s_cal, alpha)
    q_class = calibrate_mondrian_ccp(s_cal, y_cal, K, alpha, cap_mode="global_max")
    lam_f = float(np.clip(lam, 0.0, 1.0))
    return (1.0 - lam_f) * q_class + lam_f * q_marg


def calibrate_ss_mcp_cdf(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    K: int,
    alpha: float,
    kappa: float = 10.0,
    ref_mode: str = "macro",
    ls_ratios: Optional[np.ndarray] = None,
    pi_hat_test: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Distribution-space Sample-Size Shrinkage Mondrian CP (SS-MCP-CDF).

    Sets test weight t_c = max_i(w_mix_i) so weight dominance (a_{c,i} <= t_c) holds
    strictly for all kappa >= 0, enabling the TV perturbation bound and recovering
    exact Mondrian CP (t_c = 1/n_c) at kappa = 0. When pi_hat_test is provided with
    ref_mode="macro", class j receives total reference mass pi_hat_test[j]
    (i.e. weight pi_hat_test[j] / n_j per sample in class j).
    """
    n_cal = len(s_cal)
    if n_cal == 0:
        return np.full(K, float("inf"), dtype=np.float64)

    counts = np.bincount(y_cal, minlength=K).astype(np.float64)

    if ref_mode == "macro":
        if pi_hat_test is not None:
            pi_t = np.maximum(np.asarray(pi_hat_test, dtype=np.float64), 0.0)
            present = counts > 0
            pi_t = pi_t * present
            total_pi = float(pi_t.sum())
            if total_pi > 1e-12:
                pi_t /= total_pi
                w_ref = np.zeros(n_cal, dtype=np.float64)
                for j in range(K):
                    if counts[j] > 0:
                        w_ref[y_cal == j] = pi_t[j] / counts[j]
            else:
                w_ref = _macro_ref_weights(y_cal, K)
        elif ls_ratios is not None:
            # Derive target prior weights pi_hat(j) proportional to r_j * (n_j / n_cal)
            pi_t = np.maximum(np.asarray(ls_ratios, dtype=np.float64), 0.0) * counts
            total_pi = float(pi_t.sum())
            if total_pi > 1e-12:
                pi_t /= total_pi
                w_ref = np.zeros(n_cal, dtype=np.float64)
                for j in range(K):
                    if counts[j] > 0:
                        w_ref[y_cal == j] = pi_t[j] / counts[j]
            else:
                w_ref = _macro_ref_weights(y_cal, K)
        else:
            w_ref = _macro_ref_weights(y_cal, K)
    elif ref_mode == "global":
        if ls_ratios is not None:
            r_raw = ls_ratios[y_cal]
            w_ref = r_raw / max(float(r_raw.sum()), 1e-12)
        else:
            w_ref = np.full(n_cal, 1.0 / float(n_cal), dtype=np.float64)
    else:
        raise ValueError(f"Unknown ref_mode for SS-MCP-CDF: {ref_mode!r}")

    s_max = float(np.max(s_cal))
    q_vec = np.empty(K, dtype=np.float64)

    for c in range(K):
        nc = counts[c]
        if nc == 0:
            test_w = float(np.max(w_ref))
            qc = weighted_finite_sample_quantile(s_cal, w_ref, alpha, test_weight=test_w)
            q_vec[c] = s_max if np.isinf(qc) else qc
            continue

        if np.isinf(kappa):
            wc = 0.0
        elif kappa <= 0.0:
            wc = 1.0
        else:
            kappa_eff = float(kappa) / max(1.0, float(ls_ratios[c])) if ls_ratios is not None else float(kappa)
            wc = float(nc) / (float(nc) + kappa_eff)

        w_class = np.zeros(n_cal, dtype=np.float64)
        w_class[y_cal == c] = 1.0 / float(nc)
        w_mix = wc * w_class + (1.0 - wc) * w_ref
        test_w = float(np.max(w_mix))
        qc = weighted_finite_sample_quantile(s_cal, w_mix, alpha, test_weight=test_w)
        q_vec[c] = s_max if np.isinf(qc) else qc

    return q_vec


def select_kappa_inner_cv(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    S_cal: np.ndarray,
    K: int,
    alpha: float,
    kappa_grid: Sequence[float] = (0.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0),
    n_folds: int = 3,
    seed: int = 42,
    size_penalty: float = 0.02,
    ref_mode: str = "global",
) -> float:
    rng = np.random.default_rng(seed)
    n = len(y_cal)
    fold_ids = np.zeros(n, dtype=np.int64)
    for c in range(K):
        idx = np.where(y_cal == c)[0]
        rng.shuffle(idx)
        for pos, i in enumerate(idx):
            fold_ids[i] = pos % n_folds

    best_kappa = float(1.0 / alpha)
    best_obj = float("inf")

    for kappa in kappa_grid:
        ccvs, macro_gaps, avg_sizes = [], [], []
        for f in range(n_folds):
            val_m = fold_ids == f
            tr_m = ~val_m
            if not val_m.any() or not tr_m.any():
                continue
            q_vec = calibrate_ss_mcp(
                s_cal[tr_m], y_cal[tr_m], K, alpha,
                kappa=kappa, ref_mode=ref_mode, cap_mode="class_max"
            )
            pred_sets = make_prediction_sets(S_cal[val_m], q_vec)
            yv = y_cal[val_m]
            covered = pred_sets[np.arange(len(yv)), yv]
            present = np.unique(yv)
            covs = [float(covered[yv == c].mean()) for c in present]
            target = 1.0 - alpha
            ccvs.append(max(0.0, target - min(covs)))
            macro_gaps.append(abs(float(np.mean(covs)) - target))
            avg_sizes.append(float(pred_sets.sum(axis=1).mean()) / float(K))

        if not ccvs:
            continue
        obj = 0.6 * float(np.mean(ccvs)) + 0.4 * float(np.mean(macro_gaps)) + size_penalty * float(np.mean(avg_sizes))
        if obj < best_obj:
            best_obj = obj
            best_kappa = float(kappa)

    return best_kappa


# ---------------------------------------------------------------------------
# Prediction sets & evaluation metrics
# ---------------------------------------------------------------------------

def make_prediction_sets(score_matrix: np.ndarray, q_vec: np.ndarray) -> np.ndarray:
    return score_matrix <= q_vec[None, :]


def evaluate_prediction_sets(
    pred_sets: np.ndarray,
    y_true: np.ndarray,
    K: int,
    alpha: float,
    minority_classes: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    n = len(y_true)
    target = 1.0 - alpha

    covered = pred_sets[np.arange(n), y_true].astype(np.float64)
    sizes = pred_sets.sum(axis=1).astype(np.float64)

    marg_cov = float(covered.mean())
    marg_gap = abs(marg_cov - target)

    class_covs: List[float] = []
    class_cov_dict: Dict[int, float] = {}
    for c in range(K):
        mask = y_true == c
        if mask.any():
            val = float(covered[mask].mean())
            class_covs.append(val)
            class_cov_dict[c] = val

    macro_cov = float(np.mean(class_covs)) if class_covs else float("nan")
    worst_cov = float(np.min(class_covs)) if class_covs else float("nan")
    ccv = max(0.0, target - worst_cov) if class_covs else float("nan")
    mean_ccv = float(np.mean([max(0.0, target - v) for v in class_covs])) if class_covs else float("nan")

    if minority_classes is not None and len(minority_classes) > 0:
        min_vals = [class_cov_dict[c] for c in minority_classes if c in class_cov_dict]
        min_cov = float(np.mean(min_vals)) if min_vals else float("nan")
        min_ccv = float(np.mean([max(0.0, target - v) for v in min_vals])) if min_vals else float("nan")
    else:
        min_cov = worst_cov
        min_ccv = ccv

    avg_size = float(sizes.mean())
    norm_size = avg_size / float(K)
    empty_rate = float((sizes == 0).mean())
    singleton_rate = float((sizes == 1).mean())
    trivial_rate = float((sizes == K).mean())
    sing_mask = sizes == 1
    singleton_cov = float(covered[sing_mask].mean()) if sing_mask.any() else float("nan")

    return {
        "marg_cov": marg_cov,
        "marg_gap": marg_gap,
        "macro_cov": macro_cov,
        "worst_cov": worst_cov,
        "ccv": ccv,
        "mean_ccv": mean_ccv,
        "minority_cov": min_cov,
        "minority_ccv": min_ccv,
        "avg_size": avg_size,
        "norm_size": norm_size,
        "empty_rate": empty_rate,
        "singleton_rate": singleton_rate,
        "trivial_rate": trivial_rate,
        "singleton_cov": singleton_cov,
    }


def selective_abstention_metrics(
    pred_sets: np.ndarray,
    y_true: np.ndarray,
    max_set_size: int = 1,
    minority_classes: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    sizes = pred_sets.sum(axis=1)
    accepted = (sizes >= 1) & (sizes <= max_set_size)
    accept_rate = float(accepted.mean())
    abstain_rate = 1.0 - accept_rate
    if accepted.any():
        acc_cov = float(pred_sets[accepted, y_true[accepted]].mean())
        acc_size = float(sizes[accepted].mean())
    else:
        acc_cov = float("nan")
        acc_size = float("nan")

    if minority_classes is not None and len(minority_classes) > 0:
        min_mask = np.isin(y_true, list(minority_classes))
        if min_mask.any():
            min_acc = accepted & min_mask
            min_accept_rate = float(min_acc.sum() / min_mask.sum())
            min_acc_cov = float(pred_sets[min_acc, y_true[min_acc]].mean()) if min_acc.any() else float("nan")
        else:
            min_accept_rate = float("nan")
            min_acc_cov = float("nan")
    else:
        min_accept_rate = accept_rate
        min_acc_cov = acc_cov

    return {
        "accept_rate": accept_rate,
        "abstain_rate": abstain_rate,
        "accepted_cov": acc_cov,
        "accepted_avg_size": acc_size,
        "minority_accept_rate": min_accept_rate,
        "accepted_minority_cov": min_acc_cov,
    }


def selective_aurc(
    score_matrix: np.ndarray,
    q_vec: np.ndarray,
    y_true: np.ndarray,
) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    n = len(y_true)
    if n == 0:
        return float("nan")
    pred_sets = make_prediction_sets(score_matrix, q_vec)
    sizes = pred_sets.sum(axis=1).astype(np.float64)
    min_score = (score_matrix - q_vec[None, :]).min(axis=1)
    order = np.lexsort((min_score, sizes))
    covered = pred_sets[order, y_true[order]].astype(np.float64)
    risks = 1.0 - np.cumsum(covered) / np.arange(1, n + 1, dtype=np.float64)
    return float(np.mean(risks))
