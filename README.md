# Sample-Size Shrinkage Mondrian Conformal Prediction (SS-MCP)

Reproducible code, cached datasets, statistical tests, and publication-quality figures for:
*Sample-Size-Adaptive Shrinkage Mondrian Conformal Prediction for Imbalanced Tabular Classification under Label Shift* (`SS-MCP`, `SS-MCP-CDF`, `SS-MCP-LS`).

## Repository Layout

```text
d:\Research\
├── env_check.md                  # Hardware & Python environment audit
├── requirements.txt              # Pinned Python dependencies
├── README.md                     # This reproducibility runbook
├── 01_topic_candidates.md        # Candidate topic evaluation
├── 02_selected_topic.md          # Selected topic blueprint (RQ1–RQ3)
├── 03_literature_review.md       # Systematic literature review
├── references.bib                # Verified BibTeX database
├── 04_experimental_results.md    # Full v2 empirical results report
├── 05_verification_report.md     # Independent verification audit
├── experiments/
│   ├── download_datasets.py      # Fetch & cache 13 real UCI/sklearn datasets (.npz)
│   ├── conformal.py              # Core CP scores, TS, label shift, methods & metrics
│   ├── run_experiments.py        # Exp 1–4 runner (--exp, --seeds, --quick)
│   ├── analyze_and_plot.py       # Summaries, Holm-Bonferroni tests & fig1–fig6
│   ├── data/                     # Cached .npz datasets + manifest.json
│   └── results/                  # Raw CSVs, summary CSVs, statistical_tests.json, run_manifest.json
└── figures/                      # Publication-ready PNG + PDF figures (fig1–fig6)
```

## Quick Reproduction

```powershell
# 1. Install pinned dependencies (CPU-only; zero GPU required)
pip install -r requirements.txt

# 2. (Optional) Re-download and cache real UCI + scikit-learn datasets
# Note: experiments/data/ is already cached for 100% offline reproduction.
python d:\Research\experiments\download_datasets.py

# 3. Run fast smoke test (3 seeds)
python -u d:\Research\experiments\run_experiments.py --quick

# 4. Run full v2 experiment suite (20 seeds Exp 1/2/4, 15 seeds Exp 3)
python -u d:\Research\experiments\run_experiments.py

#    Or run an individual experiment:
python -u d:\Research\experiments\run_experiments.py --exp 1 --seeds 20

# 5. Regenerate all summary CSVs, statistical_tests.json, and fig1–fig6
python -u d:\Research\experiments\analyze_and_plot.py
```

## Determinism & Zero-Leakage Guarantees

- `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `LOKY_MAX_CPU_COUNT=4` are set before importing numeric libraries.
- `SimpleImputer(strategy="median")` and `StandardScaler` reside strictly inside `sklearn.pipeline.Pipeline` (fit on `train` only).
- Conformal quantiles, `ClusteredCP` quantile embeddings, `FuzzyCCP` similarities, temperature scaling (`TS-MLLS`), and inner-CV $\kappa$ selection fit strictly on `cal`.
- Unsupervised label-shift estimators (`MLLS`, `TS-MLLS`, `BBSE`) never access held-out test labels (`y_test`).
- All random draws use explicit `np.random.default_rng(...)` seeds (no Python `hash()` randomization).
