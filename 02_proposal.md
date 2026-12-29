# Deliverable 2: Project Proposal

**Course Project:** XAI Course Project — Reproduce and Benchmark an XAI Method (Prof. Anuradha Kar)  
**Paper Selected:** *Leverage SHAP* — C. Musco and R. T. Witter, ICLR 2025 ([arXiv:2410.01917](https://arxiv.org/html/2410.01917))  
**Official Repository:** [https://github.com/rtealwitter/leverageshap](https://github.com/rtealwitter/leverageshap) (MIT license)  
**Draft Reference Date:** 28 December 2026 (R1)  
**Final Presentation Date:** 8 January 2027  
**Team Members:** Erwan, Janvier, and Christ

---

## 1. Target Claims to Reproduce

The following three quantitative claims from *Leverage SHAP* (Musco & Witter, ICLR 2025) are targeted for reproduction (reformulated from the paper):

1. **Claim 1:** At a budget of `m = 10n` model evaluations, Leverage SHAP achieves lower error (mean relative squared $\ell_2$ error) than the optimized Kernel SHAP implementation in the `shap` library.
2. **Claim 2:** This advantage holds across evaluation budgets ranging from `5n` to `160n`.
3. **Claim 3:** This advantage holds when small Gaussian noise ($\sigma \le 0.1$) is added to model evaluations.

**Reference Baseline Values from the Paper (Table 1 of *Leverage SHAP*, `m = 10n`, mean relative squared $\ell_2$ error):**

| Dataset | Leverage SHAP (paper) | Optimized Kernel SHAP (paper) |
| :--- | :---: | :---: |
| California | 0.000249 | 0.00301 |
| Diabetes | 0.00227 | 0.00791 |
| Adult | 0.00416 | 0.0104 |
| NHANES | 0.00505 | 0.00713 |
| Communities | 0.0139 | 0.0231 |

*(Note: Claims 2 and 3 are presented as error curves in the paper rather than tables. In addition, the authors opened [shapiq PR #603](https://github.com/mmschlk/shapiq/pull/603) in 2026 addressing Leverage SHAP instability at very small budgets ($\le 3n$); we record our exact environment versions.)*

---

## 2. Chosen Domain, Dataset, and Stakeholder Question

- **Domain:** Business (telecom customer churn).
- **Stakeholder Question:** *Which levers would reduce customer churn for a telecom operator?*
- **Primary Dataset:** **Iranian Churn** ([UCI Machine Learning Repository, ID 563](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset)) — 3,150 customers and approximately 13 features. With so few features ($2^{13} = 8{,}192$ coalitions), exact Shapley values can be computed for any model type, including a neural network.
- **Backup Dataset:** **Taiwanese Bankruptcy** ([UCI Machine Learning Repository, ID 572](https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction), finance) — 6,819 companies, 95 features, approximately 3% bankruptcies. It is substantially harder due to strong class imbalance and the infeasibility of exact Shapley value computation for a neural network.

---

## 3. Experimental Design

| Component | Planned Choice |
| :--- | :--- |
| **Models** | XGBoost (100 trees, max depth 4) and a 2-layer neural network |
| **Baselines** | TreeSHAP (trees only), KernelSHAP, LIME, permutation importance (global), PDP, and ICE |
| **Comparison rule** | Like-for-like: aggregate local explanations (mean absolute value per feature) before comparing against global permutation importance |
| **Metrics** | Relative $\ell_2$ error (vs. exact Shapley values), deletion/insertion (faithfulness), planted feature with known effect (ground-truth recovery), stability (under small perturbations and across seeds), rank correlation (Spearman), top-$k$ overlap (agreement), sparsity/number of features needed to explain most of the prediction (complexity), runtime and memory (cost), and business/domain plausibility |
| **Repetitions** | 5 seeds for models; 100 draws for reproduction estimators (50 test customers per seed in benchmark) |
| **Compute Estimate** | CPU only; no GPU required (all experiments run on a standard local workstation in under 1 CPU-hour) |

---

## 4. Benchmark Hypothesis (Stated Before Results)

> On Iranian Churn, we expect Leverage SHAP to be more accurate and more stable than Kernel SHAP at equal evaluation budget. The gap should be small at large budgets, because 13 features yield only 8,192 coalitions. TreeSHAP should remain better and faster on tree models, and LIME should agree less with exact Shapley values.

---

## 5. Team Task Split

| Member | Code Ownership | Report Writing Ownership |
| :--- | :--- | :--- |
| **Erwan** | Reproduction (`reproduce.py`, `claims23.py`) & repository packaging | Sections 4 and 6.1 |
| **Janvier** | Data preprocessing, model training (`train.py`), and baseline explainers | Sections 5.1, 5.2, and 5.3 |
| **Christ** | Evaluation metrics, statistical analysis, and figures (`benchmark.py`) | Sections 2, 5.4, and 6.2 |

---

## 6. Planned Schedule

| Date | Milestone |
| :--- | :--- |
| 29 Dec 2026 | Validate paper choice, run repository example |
| 30 Dec 2026 | Submit proposal |
| 2 Jan 2027 | Finish reproduction |
| 5 Jan 2027 | Finish benchmark comparison |
| 6 Jan 2027 | Finish report and code release |
| 7 Jan 2027 | Finalize slides and rehearse |
| 8 Jan 2027 | Final presentation (course exam) |
