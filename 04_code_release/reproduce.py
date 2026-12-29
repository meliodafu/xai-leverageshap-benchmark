"""Claim 1 : erreur l2 relative au carre, m = 10n, Leverage SHAP vs Kernel SHAP optimise.
Usage : python reproduce.py CHEMIN_DU_DEPOT [--runs 100]"""
import argparse, csv, sys
import numpy as np
import xgboost as xgb

p = argparse.ArgumentParser()
p.add_argument('repo')
p.add_argument('--runs', type=int, default=100)
p.add_argument('--seed', type=int, default=0, help='decalage des graines')
p.add_argument('--datasets', nargs='+',
               default=['California', 'Diabetes', 'Adult', 'NHANES', 'Communities'])
args = p.parse_args()
sys.path.insert(0, args.repo)
import leverageshap as ls

METHODS = ['Leverage SHAP', 'Optimized Kernel SHAP']
rows = []
for name in args.datasets:
    X, y = ls.load_dataset(name)
    n = X.shape[1]
    model = xgb.XGBRegressor(n_estimators=100, max_depth=4).fit(X, y)
    for run in range(args.runs):
        seed = args.seed * 100000 + run * 100  # seed=0 : memes graines que le depot
        baseline, explicand = ls.load_input(X, seed=seed)
        truth = ls.estimators['Tree SHAP'](baseline, explicand, model, 10 * n).flatten()
        for method in METHODS:
            phi = ls.estimators[method](baseline, explicand, model, 10 * n).flatten()
            err = float(((phi - truth) ** 2).sum() / (truth ** 2).sum())
            rows.append((name, n, method, run, seed, err))
    for method in METHODS:
        e = np.array([r[5] for r in rows if r[0] == name and r[2] == method])
        print(f'{name:12s} n={n:3d} {method:22s} moyenne={e.mean():.3g} '
              f'ecart-type={e.std():.3g} mediane={np.median(e):.3g}', flush=True)

with open(f'claim1_seed{args.seed}.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['dataset', 'n', 'method', 'run', 'seed', 'rel_sq_error'])
    w.writerows(rows)
