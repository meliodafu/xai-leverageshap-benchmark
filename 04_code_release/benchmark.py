"""Partie 2 : comparaison des explications sur Iranian Churn.
A placer dans le dossier leverageshap, apres `python train.py --dedup`.
Usage : python benchmark.py .            (essai : --seeds 1 --n 5)"""
import argparse, itertools, math, sys, time, tracemalloc
import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

p = argparse.ArgumentParser()
p.add_argument('repo')
p.add_argument('--seeds', type=int, default=5)
p.add_argument('--n', type=int, default=50, help='clients de test expliques par graine')
args = p.parse_args()
sys.path.insert(0, args.repo)
import leverageshap as ls


class Proba:
    """Probabilite de churn, avec l'interface .predict attendue par le depot."""
    def __init__(self, model, columns):
        self.model, self.columns = model, list(columns)

    def predict(self, X):
        X = pd.DataFrame(np.asarray(X, dtype='float64'), columns=self.columns)
        return self.model.predict_proba(X)[:, 1].astype('float64')


def exact_shapley(f, x, base):
    n = len(x)
    Z = np.array(list(itertools.product([0, 1], repeat=n)), dtype=bool)
    v = f.predict(np.where(Z, x, base))
    index = Z @ (1 << np.arange(n)[::-1])  # ligne k = coalition k
    size = Z.sum(1)
    w = np.array([math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n)
                  for s in range(n)])
    phi = np.zeros(n)
    for i in range(n):
        without = index[~Z[:, i]]
        phi[i] = np.sum(w[size[without]] * (v[without + (1 << (n - 1 - i))] - v[without]))
    return phi


def explainers(f, model, name, X_train, base, seed):
    n = X_train.shape[1]
    b, scale = base[None, :], X_train.values.std(0) + 1e-12
    mean = X_train.values.mean(0)

    def sampler(key):
        def run(x, s):
            np.random.seed(s)  # KernelSHAP utilise le generateur global de numpy
            # Leverage SHAP a son propre generateur : il faut lui passer la graine
            extra = {'random_state': s} if key == 'Leverage SHAP' else {}
            return ls.estimators[key](b.copy(), x[None, :].copy(), f, 10 * n, **extra).flatten()
        return run

    lime = LimeTabularExplainer(X_train.values, mode='regression',
                                feature_names=list(X_train.columns),
                                discretize_continuous=False, random_state=seed)

    def lime_run(x, s):
        lime.random_state.seed(s)
        e = lime.explain_instance(x, f.predict, num_features=n)
        coef = dict(e.local_exp[1])
        # contribution = coefficient x ecart standardise a la moyenne
        return np.array([coef[i] for i in range(n)]) * (x - mean) / scale

    out = {'Leverage SHAP': sampler('Leverage SHAP'),
           'KernelSHAP': sampler('Optimized Kernel SHAP'),
           'LIME': lime_run}
    if name == 'XGBoost':
        tree = shap.TreeExplainer(model, pd.DataFrame(b, columns=X_train.columns),
                                  model_output='probability',
                                  feature_perturbation='interventional')
        out['TreeSHAP'] = lambda x, s: np.asarray(tree.shap_values(
            pd.DataFrame(x[None, :], columns=X_train.columns))).flatten()
    return out


def curves(f, x, base, phi):
    """Ecart a f(x) apres suppression / insertion des k variables les plus fortes."""
    n = len(x)
    order = np.argsort(-np.abs(phi), kind='stable')
    deletion, insertion = np.tile(x, (n, 1)), np.tile(base, (n, 1))
    for k in range(n):
        deletion[k, order[:k + 1]] = base[order[:k + 1]]
        insertion[k, order[:k + 1]] = x[order[:k + 1]]
    fx = f.predict(x[None, :])[0]
    return np.abs(fx - f.predict(deletion)), np.abs(fx - f.predict(insertion))


def permutation_importance(f, X, y, seed, repeats=10):
    rng = np.random.default_rng(seed)
    A = X.values.copy()
    ref = roc_auc_score(y, f.predict(A))
    imp = np.zeros(A.shape[1])
    for i in range(A.shape[1]):
        for _ in range(repeats):
            B = A.copy()
            B[:, i] = rng.permutation(B[:, i])
            imp[i] += (ref - roc_auc_score(y, f.predict(B))) / repeats
    return imp


rows, global_rows, curve_rows = [], [], []
for seed in range(args.seeds):
    d = joblib.load(f'modeles_seed{seed}.joblib')
    X_train, X_test, y_test = d['X_train'], d['X_test'], d['y_test']
    cols, n = list(X_train.columns), X_train.shape[1]
    base = X_train.values.mean(0)
    continuous = X_train.nunique().values > 10
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(X_test), size=min(args.n, len(X_test)), replace=False)
    for name, model in d['models'].items():
        f = Proba(model, cols)
        methods = explainers(f, model, name, X_train, base, seed)
        clients = X_test.values[picked]
        exact = np.array([exact_shapley(f, x, base) for x in clients])
        noise = rng.normal(0, 0.01, clients.shape) * X_train.values.std(0) * continuous
        importances = {'Exact': np.abs(exact).mean(0),
                       'Permutation': permutation_importance(f, X_test, y_test, seed)}
        for method, explain in methods.items():
            tracemalloc.start()
            explain(clients[0], 1)
            memory = tracemalloc.get_traced_memory()[1] / 1e6
            tracemalloc.stop()
            phis = []
            for j, x in enumerate(clients):
                t = time.perf_counter()
                phi = explain(x, 1000 + j)
                seconds = time.perf_counter() - t
                phis.append(phi)
                norm = np.linalg.norm(phi) + 1e-12
                other_seed = explain(x, 9000 + j)
                perturbed = explain(x + noise[j], 1000 + j)
                deletion, insertion = curves(f, x, base, phi)
                share = np.cumsum(np.sort(np.abs(phi))[::-1]) / (np.abs(phi).sum() + 1e-12)
                top = lambda a: set(np.argsort(-np.abs(a))[:3])
                rows.append({
                    'modele': name, 'methode': method, 'seed': seed, 'client': int(picked[j]),
                    'erreur_vs_exact': ((phi - exact[j]) ** 2).sum() / ((exact[j] ** 2).sum() + 1e-12),
                    'suppression(haut=mieux)': deletion.mean(),
                    'insertion(bas=mieux)': insertion.mean(),
                    'instabilite_graines': np.linalg.norm(phi - other_seed) / norm,
                    'instabilite_perturbation': np.linalg.norm(phi - perturbed) / norm,
                    'spearman_vs_exact': spearmanr(np.abs(phi), np.abs(exact[j])).statistic,
                    'top3_vs_exact': len(top(phi) & top(exact[j])) / 3,
                    'nb_variables_90pct': int(np.searchsorted(share, 0.9) + 1),
                    'secondes': seconds, 'memoire_Mo': memory})
                curve_rows += [(name, method, seed, k + 1, deletion[k], insertion[k])
                               for k in range(n)]
            importances[method] = np.abs(np.array(phis)).mean(0)
            print(f'graine {seed} | {name} | {method} termine', flush=True)
        for method, imp in importances.items():
            global_rows += [(name, method, seed, c, v) for c, v in zip(cols, imp)]
    pd.DataFrame(rows).to_csv('tableau3_brut.csv', index=False)

res = pd.DataFrame(rows)
mediane = res.groupby(['modele', 'methode']).erreur_vs_exact.median()
mediane.to_csv('erreur_mediane.csv')
print('\nErreur vs exact (mediane)')
print(mediane.to_string(float_format=lambda v: f'{v:.4g}'))
per_seed = res.drop(columns='client').groupby(['modele', 'methode', 'seed']).mean()
summary = per_seed.groupby(['modele', 'methode']).agg(['mean', 'std'])
summary.to_csv('tableau3_resume.csv')
print('\nTableau 3 (moyennes)')
print(per_seed.groupby(['modele', 'methode']).mean().T.to_string(float_format=lambda v: f'{v:.4g}'))

glob = pd.DataFrame(global_rows, columns=['modele', 'methode', 'seed', 'variable', 'importance'])
glob.to_csv('importances_globales.csv', index=False)
curve = pd.DataFrame(curve_rows, columns=['modele', 'methode', 'seed', 'k', 'suppression', 'insertion'])
names = list(res.modele.unique())

# F3 : courbes de suppression et d'insertion
fig, axes = plt.subplots(2, len(names), figsize=(10, 7), squeeze=False)
for c, name in enumerate(names):
    for r, kind in enumerate(['suppression', 'insertion']):
        t = curve[curve.modele == name].groupby(['k', 'methode'])[kind].mean().unstack()
        t.plot(ax=axes[r][c], title=f'{name} : {kind}')
fig.tight_layout()
fig.savefig('figure_F3.png', dpi=200)

# F4 : PDP (trait epais) et ICE des 4 variables les plus importantes (graine 0)
d = joblib.load('modeles_seed0.joblib')
cols = list(d['X_train'].columns)
sample = d['X_test'].sample(min(100, len(d['X_test'])), random_state=0).values
for k, name in enumerate(names):
    f = Proba(d['models'][name], cols)
    t = glob[(glob.modele == name) & (glob.methode == 'Exact')]
    top4 = t.groupby('variable').importance.mean().nlargest(4).index
    fig, axes = plt.subplots(1, 4, figsize=(14, 3), sharey=True)
    for ax, var in zip(axes, top4):
        i = cols.index(var)
        grid = np.unique(np.quantile(d['X_train'][var], np.linspace(0, 1, 30)))
        ice = []
        for g in grid:
            A = sample.copy()
            A[:, i] = g
            ice.append(f.predict(A))
        ice = np.array(ice)
        ax.plot(grid, ice, color='gray', alpha=0.15)
        ax.plot(grid, ice.mean(1), color='black', lw=2)
        ax.set_title(var)
    axes[0].set_ylabel('P(churn)')
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(f'figure_F4_{k}.png', dpi=200)

# F5 : accord entre classements globaux
for k, name in enumerate(names):
    t = glob[glob.modele == name].groupby(['variable', 'methode']).importance.mean().unstack()
    corr = t.corr(method='spearman')
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap='RdBu_r')
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha='right')
    ax.set_yticks(range(len(corr)), corr.index)
    for (i, j), v in np.ndenumerate(corr.values):
        ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8)
    ax.set_title(f'{name} : Spearman entre importances globales')
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(f'figure_F5_{k}.png', dpi=200)

# F6 : 5 clients tires au hasard (graine 0)
base = d['X_train'].values.mean(0)
idx = np.random.default_rng(123).choice(len(d['X_test']), 5, replace=False)
for k, name in enumerate(names):
    model = d['models'][name]
    methods = explainers(Proba(model, cols), model, name, d['X_train'], base, 0)
    fig, axes = plt.subplots(1, 5, figsize=(16, 5), sharey=True)
    for ax, i in zip(axes, idx):
        x = d['X_test'].values[i]
        pd.DataFrame({m: e(x, 1) for m, e in methods.items()}, index=cols).plot.barh(
            ax=ax, title=f'client {i}', legend=False)
    axes[0].legend(fontsize=7)
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(f'figure_F6_{k}.png', dpi=200)

# Variable plantee : un signal connu doit etre retrouve (graine 0)
planted_rows = []
rng = np.random.default_rng(0)
X_train, X_test = d['X_train'].copy(), d['X_test'].copy()
y_train, y_test = d['y_train'].copy(), d['y_test'].copy()
for X, y in [(X_train, y_train), (X_test, y_test)]:
    X['plantee'] = rng.normal(size=len(X))
    y[X['plantee'] > 1.0] = 1
cols = list(X_train.columns)
base = X_train.values.mean(0)
target = cols.index('plantee')
positives = np.where(X_test['plantee'].values > 1.0)[0][:30]
for name, model in d['models'].items():
    model = clone(model).fit(X_train, y_train)
    f = Proba(model, cols)
    rank = lambda a: int(np.where(np.argsort(-np.abs(a)) == target)[0][0]) + 1
    for method, explain in explainers(f, model, name, X_train, base, 0).items():
        r = [rank(explain(X_test.values[i], 1)) for i in positives]
        planted_rows.append((name, method, np.mean(r), np.mean(np.array(r) == 1)))
    r = rank(permutation_importance(f, X_test, y_test, 0))
    planted_rows.append((name, 'Permutation (global)', r, float(r == 1)))
planted = pd.DataFrame(planted_rows, columns=['modele', 'methode', 'rang_moyen', 'part_rang_1'])
planted.to_csv('variable_plantee.csv', index=False)
print('\nVariable plantee (rang 1 = retrouvee)')
print(planted.to_string(index=False))
