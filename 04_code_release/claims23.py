"""Claim 2 (budgets 5n a 160n) et Claim 3 (bruit, a 10n).
A placer dans le dossier leverageshap. Usage : python claims23.py . """
import argparse, sys
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('repo')
p.add_argument('--runs', type=int, default=100)
p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
p.add_argument('--datasets', nargs='+',
               default=['California', 'Diabetes', 'Adult', 'NHANES', 'Communities'])
args = p.parse_args()
sys.path.insert(0, args.repo)
import leverageshap as ls

METHODS = ['Leverage SHAP', 'Optimized Kernel SHAP']
BUDGETS = [5, 10, 20, 40, 80, 160]
NOISES = [5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 0.5, 1]
# (claim, multiplicateur de budget, sigma)
CONFIGS = [(2, m, 0.0) for m in BUDGETS] + [(3, 10, s) for s in NOISES]

rows = []
for name in args.datasets:
    X, y = ls.load_dataset(name)
    n = X.shape[1]
    model = xgb.XGBRegressor(n_estimators=100, max_depth=4).fit(X, y)
    for seed in args.seeds:
        for run in range(args.runs):
            s = seed * 100000 + run * 100
            baseline, explicand = ls.load_input(X, seed=s)
            truth = ls.estimators['Tree SHAP'](baseline, explicand, model, 10 * n).flatten()
            for claim, mult, sigma in CONFIGS:
                for method in METHODS:
                    np.random.seed(s + 1)  # resultats rejouables
                    noisy = ls.NoisyModel(model, sigma)
                    phi = ls.estimators[method](baseline, explicand, noisy, mult * n).flatten()
                    err = float(((phi - truth) ** 2).sum() / (truth ** 2).sum())
                    rows.append((claim, name, seed, run, method, mult, sigma, err))
        pd.DataFrame(rows, columns=['claim', 'dataset', 'seed', 'run', 'method', 'budget_xn',
                                    'sigma', 'rel_sq_error']).to_csv('claims23_raw.csv', index=False)
        print(name, 'graine', seed, 'terminee', flush=True)

d = pd.DataFrame(rows, columns=['claim', 'dataset', 'seed', 'run', 'method',
                                'budget_xn', 'sigma', 'rel_sq_error'])
d.to_csv('claims23_raw.csv', index=False)

for claim, x, label in [(2, 'budget_xn', 'budget (x n)'), (3, 'sigma', 'bruit sigma')]:
    # moyenne par graine, puis moyenne et ecart-type entre graines
    per_seed = d[d.claim == claim].groupby(['dataset', x, 'method', 'seed']).rel_sq_error.mean()
    summary = per_seed.groupby(['dataset', x, 'method']).agg(['mean', 'std'])
    summary.to_csv(f'claim{claim}_resume.csv')
    means = summary['mean'].unstack('method')
    ratio = (means[METHODS[0]] / means[METHODS[1]]).unstack(x)
    print(f'\nClaim {claim} : erreur Leverage / erreur Kernel (< 1 = Leverage meilleur)')
    print(ratio.round(2).to_string())

    fig, axes = plt.subplots(1, len(args.datasets), figsize=(3.2 * len(args.datasets), 3),
                             squeeze=False)
    for ax, name in zip(axes[0], args.datasets):
        for method in METHODS:
            t = summary.loc[name].xs(method, level='method')
            ax.errorbar(t.index, t['mean'], yerr=t['std'], marker='o', label=method)
        ax.set(title=name, xlabel=label, xscale='log', yscale='log')
    axes[0][0].set_ylabel('erreur l2 relative au carre')
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f'figure_claim{claim}.png', dpi=200)
