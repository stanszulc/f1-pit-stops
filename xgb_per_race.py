# ============================================================
# xgb_per_race.py
# Osobne modele XGBoost per tor (Race)
# Hipoteza: każdy tor ma inną charakterystykę degradacji opon
# XGB baseline OOF: 0.932, LB: 0.94635
# ============================================================
import pandas as pd
import xgboost as xgb
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import os

train = pd.read_csv('data/train.csv')
test  = pd.read_csv('data/test.csv')
print(f"Train: {train.shape}, Test: {test.shape}")

cat_features = ['Driver', 'Compound']
num_features = ['LapNumber', 'Stint', 'TyreLife', 'Position',
                'LapTime (s)', 'LapTime_Delta', 'Cumulative_Degradation',
                'RaceProgress', 'Position_Change', 'PitStop', 'Year']
features = cat_features + num_features

# Enkodowanie na pełnych danych
for col in cat_features:
    le = LabelEncoder()
    combined = pd.concat([train[col], test[col]], axis=0).astype(str)
    le.fit(combined)
    train[col] = le.transform(train[col].astype(str))
    test[col]  = le.transform(test[col].astype(str))

params = {
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'learning_rate': 0.05,
    'max_depth': 6,
    'min_child_weight': 20,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'tree_method': 'hist',
    'verbosity': 0,
}

races = train['Race'].unique() if 'Race' in train.columns else pd.read_csv('data/train.csv')['Race'].unique()
train_orig = pd.read_csv('data/train.csv')
test_orig  = pd.read_csv('data/test.csv')

oof_preds  = np.zeros(len(train))
test_preds = np.zeros(len(test))

for race in sorted(races):
    train_mask = train_orig['Race'] == race
    test_mask  = test_orig['Race'] == race

    train_r = train[train_mask].copy()
    test_r  = test[test_mask].copy()

    print(f"\n{'='*50}")
    print(f"TOR: {race}")
    print(f"Train: {len(train_r)}, Test: {len(test_r)}, PitRate: {train_orig[train_mask]['PitNextLap'].mean():.3f}")

    if len(train_r) < 500:
        print(f"  Za mało danych ({len(train_r)} wierszy) — używam globalnego modelu")
        continue

    X = train_r[features]
    y = train_orig[train_mask]['PitNextLap']
    groups = train_orig[train_mask]['Year'].astype(str)

    n_splits = min(5, train_orig[train_mask]['Year'].nunique())
    if n_splits < 2:
        print(f"  Za mało grup — pomijam")
        continue

    gkf = GroupKFold(n_splits=n_splits)
    race_oof  = np.zeros(len(train_r))
    race_test = np.zeros(len(test_r))

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        dtrain = xgb.DMatrix(X_tr, label=y_tr)
        dval   = xgb.DMatrix(X_val, label=y_val)
        dtest  = xgb.DMatrix(test_r[features])

        model = xgb.train(
            params, dtrain, num_boost_round=1000,
            evals=[(dval, 'val')],
            early_stopping_rounds=50,
            verbose_eval=False,
        )

        race_oof[val_idx]  = model.predict(dval)
        race_test         += model.predict(dtest) / n_splits

        fold_auc = roc_auc_score(y_val, race_oof[val_idx])
        print(f"  Fold {fold+1} AUC: {fold_auc:.5f}")

    race_auc = roc_auc_score(y, race_oof)
    print(f"  OOF {race}: {race_auc:.5f}")

    oof_preds[train_mask]  = race_oof
    test_preds[test_mask] += race_test

# Wiersze które pominęliśmy (za mało danych) — zostają 0
# Sprawdź ile wierszy nie ma predykcji
missing = (oof_preds == 0).sum()
print(f"\nWiersze bez predykcji: {missing} ({missing/len(train)*100:.1f}%)")

valid_mask = oof_preds != 0
oof_auc = roc_auc_score(train_orig['PitNextLap'][valid_mask], oof_preds[valid_mask])
print(f"OOF AUC (bez pominiętych): {oof_auc:.5f}")

os.makedirs('submissions', exist_ok=True)
sub = pd.read_csv('data/sample_submission.csv')
sub['PitNextLap'] = test_preds
sub.to_csv('submissions/xgb_per_race.csv', index=False)
print("Zapisano submissions/xgb_per_race.csv")
