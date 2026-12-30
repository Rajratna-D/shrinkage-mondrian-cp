# Distribution-Space Macro-Equalized Shrinkage for Small-Sample Mondrian Conformal Prediction on Imbalanced Tabular Data (v4)

**Author:** Rajratna Dhiwar (`dhiwarrajratna89@gmail.com`, Independent Researcher, Pune, Maharashtra, India, ORCID: `0009-0006-3128-9873`)  
**Target Venue:** *Applied Intelligence* (Springer Nature `sn-jnl`, single-blind)  
**Companion LaTeX:** [`main.tex`](file:///d:/Research/paper/main.tex) · **BibTeX:** [`references.bib`](file:///d:/Research/references.bib) (**39 verified entries**) · **Figures:** [`figures/`](file:///d:/Research/figures/) (`fig1`–`fig8`) · **Code:** https://github.com/Rajratna-D/shrinkage-mondrian-cp

---

## Abstract

Mondrian (classwise) conformal prediction provides finite-sample class-conditional coverage under exchangeability, but when per-class calibration counts $n_c$ are small relative to $1/\alpha$, its quantiles become undefined ($+\infty$) and produce trivial full-label sets. Marginal split conformal prediction (`SCP`) preserves average coverage at $1-\alpha$ while under-covering minority classes. Existing pooling and interpolation methods were largely designed for high-cardinality vision benchmarks rather than low-to-moderate cardinality imbalanced tabular problems ($K = 2$–$10$). We introduce `SS-MCP-CDF`, a closed-form distribution-space shrinkage method that mixes each class's empirical nonconformity CDF with a macro-equalized reference using weight $w_c = n_c/(n_c+\kappa)$ and default $\kappa = 1/\alpha$. Using the weight-dominance test weight $t_c = \max_i a_{c,i}$, `SS-MCP-CDF` recovers exact Mondrian CP at $\kappa = 0$ and satisfies a finite-sample class-conditional total-variation (TV) coverage lower bound via Barber et al. (`barber2023conformal`) for all $\kappa \ge 0$; empirically, the bound is non-vacuous on 11 of 13 real datasets. Across 14 tabular datasets ($\alpha = 0.10$), `SS-MCP-CDF` achieves `CCV = 0.0859 ± 0.0785` in `0.1865 ms` (`16.5×` faster than `ClusteredCP`), lower than all eight regularized and pooled baselines (exact `MCP`: `0.0605` with larger sets). In matched-set-size evaluation across 13 real datasets, `SS-MCP-CDF` achieves the lowest expected violation `CCV_exp` at sizes `1.5`–`2.0`, outperforming `Interp-Q`, `FuzzyCCP`, `MCP-cap`, `MCP-smax`, and exact `MCP`. In decoupled small-calibration, large-test evaluation ($\ge 30$ test samples per class), `SS-MCP-CDF` achieves the lowest `CCV` at $n_c = 3$ and $10$ with 28–33% smaller sets than exact `MCP` at $n_c = 3, 5$. A $2\times 2$ factorial ablation isolates independent gains from CDF pooling and macro-equalization. Under pure label shift, unweighted `SS-MCP-CDF` resists distribution shift naturally and outperforms corrected target-prior label-shift variants.

---

## Core v4 Results Summary (Synced with `main.tex`)

- **Default $\kappa$ rule:** Fixed $\kappa = 1/\alpha$ (`10` at $\alpha = 0.10$), scaling as $1/\alpha$ in Exp 4c; flat sensitivity plateau over $\kappa \in [5, 20]$.
- **Weight-dominance diagnostic (`t_c = max_i a_{c,i}`):** `0.0%` (`0/947`) of populated classes ($n_c \ge 20$) dominated by a smaller class $j \neq c$; mean effective quantile level `(1-α)(1+t_c) = 0.9114` (max `0.9375` vs. target `0.900`).
- **Proposition 1 tightness:** `0.0%` vacuous on 11/13 real datasets (mean RHS `0.834–0.890` on well-populated datasets, `0.484–0.739` on small ones; only `glass` `13.3%` and `yeast` `6.0%` vacuous).
- **Exp 1 (14 datasets, $\alpha = 0.10$, 20 seeds):** Friedman $\chi^2 = 73.692, p = 2.86\times 10^{-12}, \mathrm{CD}_{0.05} = 3.621$. `SS-MCP-CDF` (`CCV = 0.0859 ± 0.0785`, `0.1865 ms`) beats all 8 regularized/pooled baselines ($p_{\mathrm{Holm}} \le 0.01208$). Exact `MCP` gets `0.0605` with larger sets (`2.3875` vs. `2.1856`; $p_{\mathrm{Holm}} = 0.58789$, not proof of equivalence).
- **Matched-Set-Size `CCV_exp` (13 real datasets, 20 seeds):** Lowest at size `1.5` (`0.0154`), `1.8` (`0.0113`), `2.0` (`0.0109`), beating `Interp-Q (0.25/0.50/0.75)` by 17–20×, `FuzzyCCP`, `MCP-cap`, `MCP-smax`, and exact `MCP`.
- **Decoupled small-cal / large-test ($\ge 30$ test/class, 5 real datasets, 20 seeds):** `SS-MCP-CDF` lowest `CCV` at `n_cal_scarce = 3` (`0.0328`, size `1.3890` vs. exact `MCP` `1.9282`) and `10` (`0.0484`, scarce cov `0.9236`).
- **Label-shift resilience (Exp 2 & fixed Algorithm 1 Line 4):** Unweighted `SS-MCP-CDF` outperforms corrected target-prior LS variant on both `minor_surge_5x` (`0.0709` vs. `0.0866`) and `uniform` (`0.0751` vs. `0.0826`). `BCTS-MLLS` beats `TS-MLLS` on all 5 shifts; uncalibrated `MLLS` beats `BCTS-MLLS` on 3 milder shifts.
- **Exp 4a (2×2 factorial, `car, ecoli, glass, satimage, wine_quality_red, yeast`):** At $\kappa = 20$, `SS-MCP-CDF (macro)` (`0.1218`) beats `SS-MCP (macro)` (`0.1462`), `SS-MCP-CDF (global)` (`0.2749`), and `SS-MCP (global)` (`0.4283`).
- **Exp 4b (fixed-cohort `{75, 150, 300, full}`, `car, satimage, synthetic_gmm, wine_quality_red, wine_quality_white, yeast`):** `SS-MCP-CDF` lowest at every budget (`0.2491 → 0.2233 → 0.1548 → 0.1275`).
- **Figures (`fig1`–`fig8`):** All 8 PDFs linked and visually verified.
