# Deliverable 1: Paper Choice

**Course Project:** XAI Course Project — Reproduce and Benchmark an XAI Method (Prof. Anuradha Kar)  
**Final Evaluation:** 8 January 2027  
**Selected First Choice:** *Leverage SHAP* (Musco & Witter, ICLR 2025)

## Ranked Top Three Candidate Papers

| Rank | Paper | Venue | Paper Link | Repository Link | Feasibility (1 sentence) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1 (Proposed Choice)** | **Leverage SHAP** (Musco & Witter) | ICLR 2025 | [arXiv:2410.01917](https://arxiv.org/html/2410.01917) | [github.com/rtealwitter/leverageshap](https://github.com/rtealwitter/leverageshap) | Simplest to reproduce: it modifies Kernel SHAP for tabular data, runs on CPU with XGBoost, and has a public MIT-licensed repository. |
| **2** | **PolySHAP** | ICLR 2026 | [arXiv:2601.18608v3](https://arxiv.org/html/2601.18608v3) | [github.com/FFmgll/PolySHAP](https://github.com/FFmgll/PolySHAP) | Medium feasibility: it targets random forests on tabular data and includes multiple variants to manage. |
| **3** | **Regression-adjusted Monte Carlo** (`regressionMSR`) | NeurIPS 2025 | [arXiv:2506.11849](https://arxiv.org/abs/2506.11849) | [github.com/rtealwitter/regressionMSR](https://github.com/rtealwitter/regressionMSR) | Medium feasibility: a reproducibility study already exists ([NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/157012)). |

## Selection Rationale & Repository Checks

- **License & Reproducibility:** `leverageshap` is MIT-licensed and provides a clean interface for tabular datasets on CPU. For our backup candidates, `PolySHAP` and `regressionMSR` would require additional setup and license/issue verification before committing.
- **Upstream Note (2026):** The authors of Leverage SHAP proposed a fix in the `shapiq` library ([PR #603](https://github.com/mmschlk/shapiq/pull/603)) for instability at very small evaluation budgets ($\le 3n$). We record our exact commit and library versions and note this regime in our report.
