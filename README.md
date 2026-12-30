# Sample-Size Shrinkage Mondrian Conformal Prediction (SS-MCP)

Reproducible code, cached datasets, statistical tests, and publication-ready figures for:
*Sample-Size-Adaptive Shrinkage Mondrian Conformal Prediction for Imbalanced Tabular Classification under Label Shift* (`SS-MCP`, `SS-MCP-CDF`, `SS-MCP-LS`).

## Repository Layout

```text
.
├── env_check.md                  # Hardware and Python environment audit
├── requirements.txt              # Pinned Python dependencies
├── README.md                     # Reproducibility runbook
├── 03_literature_review.md       # Systematic literature review
├── references.bib                # Verified BibTeX database (39 entries)
├── 04_experimental_results.md    # Quantitative experimental report
├── paper/
│   ├── main.tex                  # Springer Nature sn-jnl manuscript (Applied Intelligence)
│   └── paper_draft.md            # Markdown mirror of the manuscript
├── experiments/
│   ├── download_datasets.py      # Download and cache 13 real UCI/scikit-learn datasets
│   ├── conformal.py              # Core CP scores, TS/BCTS, label-shift estimators, methods & metrics
│   ├── run_experiments.py        # Exp 1–4 runner (--exp, --seeds, --quick)
│   ├── analyze_and_plot.py       # Summaries, statistical_tests.json, and fig1–fig7
│   ├── generate_v4_polish.py     # Fixed-cohort Exp 4b CSVs and updated fig3, fig4, fig8
│   ├── data/                     # Cached .npz datasets and manifest.json
│   └── results/                  # Raw CSVs, summary CSVs, statistical_tests.json, run_manifest.json
└── figures/                      # Publication-ready PNG and PDF figures (fig1–fig8)
```

## Environment

Verified on Windows 11 CPU (12 logical processors) with Python `3.13.15` and pinned dependencies:
`numpy==2.2.6`, `pandas==2.3.1`, `scipy==1.16.1`, `scikit-learn==1.7.1`, `matplotlib==3.10.5`, `requests==2.32.5`, `tabulate==0.10.0`.

## Quick Reproduction

```powershell
# 1. Install pinned dependencies (CPU-only; no GPU required)
pip install -r requirements.txt

# 2. (Optional) Re-download and cache real UCI and scikit-learn datasets
# Note: experiments/data/ is already cached for offline reproduction.
python experiments/download_datasets.py

# 3. Run a fast 3-seed smoke test
python -u experiments/run_experiments.py --quick

# 4. Run the full experiment suite (20 seeds Exp 1/2/4, 15 seeds Exp 3)
python -u experiments/run_experiments.py

#    Or run an individual experiment:
python -u experiments/run_experiments.py --exp 1 --seeds 20

# 5. Regenerate summaries, Holm-Bonferroni/Nemenyi tests, and fig1–fig7
python -u experiments/analyze_and_plot.py

# 6. Regenerate fixed-cohort Exp 4b CSVs and polished fig3, fig4, fig8
python -u experiments/generate_v4_polish.py
```

## Determinism and Zero-Leakage Protocol

- `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `LOKY_MAX_CPU_COUNT=4` are set before importing numerical libraries.
- `SimpleImputer(strategy="median")` and `StandardScaler` reside strictly inside `sklearn.pipeline.Pipeline` (fit on `train` only). All 13 cached real datasets contain zero missing values.
- Conformal quantiles, `ClusteredCP` quantile embeddings, `FuzzyCCP` similarities, temperature scaling (`TS` / `BCTS`), and inner-CV $\kappa$ selection fit strictly on `cal`.
- Unsupervised label-shift estimators (`MLLS`, `TS-MLLS`, `BCTS-MLLS`, `BBSE`) never access held-out test labels (`y_test`).
- All random draws use explicit `np.random.default_rng(...)` seeds without Python `hash()`.
