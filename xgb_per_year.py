# ============================================================
# xgb_per_year.py
# Osobne modele XGBoost per rok (2022, 2023, 2024, 2025)
# Hipoteza: każdy rok ma inne zachowanie pitów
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

cat_features = ['Driver', 'Compound', 'Race']
num_features = ['LapNumber', 'Stint', 'TyreLife', 'Position',
                'LapTime (s)', 'LapTime_Delta', 'Cumulative_Degradation',
                'RaceProgress', 'Position_Change', 'PitStop']
features = cat_features + num_features

# Enkodowanie na pełnych danych (train+test razem)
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

years = [2022, 2023, 2024, 2025]
oof_preds  = np.zeros(len(train))
test_preds = np.zeros(len(test))

for year in years:
    print(f"\n{'='*50}")
    print(f"ROK {year}")
    print(f"{'='*50}")

    train_y = train[train['Year'] == year].copy()
    test_y  = test[test['Year'] == year].copy()

    print(f"Train: {len(train_y)}, Test: {len(test_y)}")
    print(f"PitNextLap mean: {train_y['PitNextLap'].mean():.4f}")

    X = train_y[features]
    y = train_y['PitNextLap']
    groups = train_y['Race'].astype(str)

    # Min 3 grupy żeby GroupKFold działał
    n_splits = min(5, train_y['Race'].nunique())
    if n_splits < 2:
        print(f"Za mało grup dla roku {year}, pomijam")
        continue

    gkf = GroupKFold(n_splits=n_splits)
    year_oof   = np.zeros(len(train_y))
    year_test  = np.zeros(len(test_y))

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        dtrain = xgb.DMatrix(X_tr, label=y_tr)
        dval   = xgb.DMatrix(X_val, label=y_val)
        dtest  = xgb.DMatrix(test_y[features])

        model = xgb.train(
            params, dtrain, num_boost_round=1000,
            evals=[(dval, 'val')],
            early_stopping_rounds=50,
            verbose_eval=False,
        )

        year_oof[val_idx]  = model.predict(dval)
        year_test         += model.predict(dtest) / n_splits

        fold_auc = roc_auc_score(y_val, year_oof[val_idx])
        print(f"  Fold {fold+1} AUC: {fold_auc:.5f}")

    year_auc = roc_auc_score(y, year_oof)
    print(f"  OOF {year}: {year_auc:.5f}")

    # Wstaw wyniki z powrotem do głównych tablic
    oof_preds[train['Year'] == year]  = year_oof
    test_preds[test['Year'] == year] += year_test

oof_auc = roc_auc_score(train['PitNextLap'], oof_preds)
print(f"\nOOF AUC całkowity: {oof_auc:.5f}")

os.makedirs('submissions', exist_ok=True)
sub = pd.read_csv('data/sample_submission.csv')
sub['PitNextLap'] = test_preds
sub.to_csv('submissions/xgb_per_year.csv', index=False)
print("Zapisano submissions/xgb_per_year.csv")
