# Code Release — Reproducing Leverage SHAP and Benchmarking It on Telecom Customer Churn

This folder contains the reproduction and benchmark scripts (`reproduce.py`, `claims23.py`, `train.py`, `benchmark.py`), pinned environment dependencies (`requirements.txt`), and full experimental configuration (`config.yaml`).

## 1. Upstream Repository and Environment

- **Upstream repository:** https://github.com/rtealwitter/leverageshap (MIT license)
- **Pinned upstream commit:** `9702c2cc6386e13fca20b9caeb8747dedf253cef`
- **Team repository:** https://github.com/meliodafu/xai-leverageshap-benchmark
- **Tested OS / Runtime:** Windows (PowerShell), Python `3.14.3` (64-bit), CPU only (no GPU required).
- **Dependency file:** [`requirements.txt`](./requirements.txt)
- **Configuration summary:** [`config.yaml`](./config.yaml)

### Setup

1. Clone the upstream repository at the exact commit we tested:
   ```bash
   git clone https://github.com/rtealwitter/leverageshap.git
   cd leverageshap
   git checkout 9702c2cc6386e13fca20b9caeb8747dedf253cef
   ```
2. Remove pre-computed files in `output/` if you want to regenerate upstream results cleanly.
3. Install dependencies:
   ```bash
   pip install -r ../04_code_release/requirements.txt
   ```
4. Copy `reproduce.py`, `claims23.py`, `train.py`, and `benchmark.py` into the `leverageshap/` directory (or pass the path to `leverageshap` as the positional argument).

## 2. Included Scripts and Exact Commands

### Included files

| File | Purpose | Outputs Produced |
| :--- | :--- | :--- |
| [`reproduce.py`](./reproduce.py) | **Claim 1:** mean/std/median relative squared $\ell_2$ error at $m = 10n$ across California, Diabetes, Adult, NHANES, and Communities | `claim1_seed{0,1,2}.csv` |
| [`claims23.py`](./claims23.py) | **Claims 2 & 3:** budget sweep (`5n`–`160n`, $\sigma = 0$) and noise sweep ($\sigma \in \{5\times 10^{-4}\dots 1\}$ at $m = 10n$) using `ls.NoisyModel`, plus Figures F1–F2 | `claims23_raw.csv`, `claim2_resume.csv`, `claim3_resume.csv`, `figure_claim2.png`, `figure_claim3.png` |
| [`train.py`](./train.py) | **Benchmark training:** loads Iranian Churn (UCI ID 563 or `--csv`), removes duplicates (`--dedup`), trains XGBoost and MLP over 5 seeds (`0..4`) | `modeles_seed{0..4}.joblib`, `tableau2_brut.csv`, `tableau2_resume.csv` |
| [`benchmark.py`](./benchmark.py) | **Benchmark evaluation & plots:** runs exact Shapley, Leverage SHAP, KernelSHAP, TreeSHAP (XGB only), LIME, permutation importance, PDP/ICE, planted feature test, and generates Figures F3–F6 | `tableau3_brut.csv`, `erreur_mediane.csv`, `tableau3_resume.csv`, `importances_globales.csv`, `variable_plantee.csv`, `figure_F3.png`, `figure_F4_{0,1}.png`, `figure_F5_{0,1}.png`, `figure_F6_{0,1}.png` |

### Commands executed

```bash
# 1. Reproduction — Claim 1 (3 seed offsets of 100 runs each)
python reproduce.py . --seed 0
python reproduce.py . --seed 1
python reproduce.py . --seed 2

# 2. Reproduction — Claims 2 & 3 (budgets 5n-160n and noise sweep at 10n, seeds 0 1 2)
python claims23.py .

# 3. Train churn models on deduplicated Iranian Churn (5 seeds: 0..4)
python train.py --dedup
# (Optional baseline without deduplication: python train.py)

# 4. Run benchmark, planted-feature test, and generate Figures F3-F6
python benchmark.py .
```

## 3. Code Details & Caveats

1. **Seeding asymmetry between reproduction scripts and `benchmark.py`:**
   - In `reproduce.py` (line 28) and `claims23.py` (line 41), `random_state` is **not** passed to `ls.estimators['Leverage SHAP']`, nor is `random_state` passed to `xgb.XGBRegressor(n_estimators=100, max_depth=4)` (lines 22 and 31, respectively). `claims23.py` calls `np.random.seed(s + 1)` before each estimator call (line 39).
   - In `benchmark.py` (line 61), `random_state=s` **is** passed explicitly to Leverage SHAP, while `np.random.seed(s)` seeds KernelSHAP (line 59).
2. **Error metric definition in `benchmark.py` (line 149):**
   - `benchmark.py` computes **relative squared $\ell_2$ error**: `((phi - exact)**2).sum() / ((exact**2).sum() + 1e-12)`.
   - Stability (lines 152–153) uses **unsquared** relative $\ell_2$ norm change.
3. **Memory measurement (`benchmark.py`, lines 131–134):**
   - Measured with `tracemalloc.get_traced_memory()[1] / 1e6` (peak MB on one warmup call `explain(clients[0], 1)` per seed and method).
4. **Upstream repository caveats:**
   - Pre-computed files shipped in `output/` cause upstream benchmark scripts to skip completed runs unless removed.
   - Upstream dependencies are mostly unpinned.
   - Authors opened [shapiq PR #603](https://github.com/mmschlk/shapiq/pull/603) in 2026 for instability at very small budgets ($\le 3n$); not tested here.

## 4. Team

- **Erwan:** Reproduction (`reproduce.py`, `claims23.py`), repository packaging (`README.md`, `config.yaml`, `requirements.txt`).
- **Janvier:** Data preprocessing, model training (`train.py`), and baseline explainers setup (`benchmark.py`).
- **Christ:** Evaluation metrics, statistical analysis, and figures (`benchmark.py`).
