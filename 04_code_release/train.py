"""Partie 2 : XGBoost et reseau de neurones sur Iranian Churn (UCI, id 563).
Usage : python train.py                       (telecharge les donnees)
        python train.py --csv "Customer Churn.csv"   (fichier deja telecharge)"""
import argparse
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

p = argparse.ArgumentParser()
p.add_argument('--csv')
p.add_argument('--seeds', type=int, default=5)
p.add_argument('--dedup', action='store_true', help='supprime les lignes en double')
args = p.parse_args()

if args.csv:
    df = pd.read_csv(args.csv)
else:
    from ucimlrepo import fetch_ucirepo
    d = fetch_ucirepo(id=563)
    df = pd.concat([d.data.features, d.data.targets], axis=1)
df.columns = [' '.join(c.split()) for c in df.columns]
target = next(c for c in df.columns if c.lower() == 'churn')
print(f'{len(df)} lignes, {df.shape[1] - 1} variables, '
      f'churn = {df[target].mean():.1%}, doublons = {df.duplicated().sum()}, '
      f'valeurs manquantes = {int(df.isna().sum().sum())}')
if args.dedup:
    df = df.drop_duplicates()
    print('apres suppression des doublons :', len(df))
X, y = df.drop(columns=target).astype('float64'), df[target].astype(int)
print('variables :', list(X.columns))

rows = []
for seed in range(args.seeds):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed)
    models = {
        'XGBoost': xgb.XGBClassifier(n_estimators=100, max_depth=4, random_state=seed),
        'Reseau de neurones': make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=seed)),
    }
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        rows.append((name, seed, roc_auc_score(y_te, proba), f1_score(y_te, pred),
                     balanced_accuracy_score(y_te, pred)))
    joblib.dump({'models': models, 'X_train': X_tr, 'X_test': X_te,
                 'y_train': y_tr, 'y_test': y_te}, f'modeles_seed{seed}.joblib')

res = pd.DataFrame(rows, columns=['modele', 'seed', 'AUC', 'F1', 'exactitude_equilibree'])
res.to_csv('tableau2_brut.csv', index=False)
summary = res.drop(columns='seed').groupby('modele').agg(['mean', 'std'])
summary.to_csv('tableau2_resume.csv')
print('\nTableau 2 (moyenne et ecart-type sur', args.seeds, 'graines)')
print(summary.round(3).T.to_string())
