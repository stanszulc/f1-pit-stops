# ============================================================
# xgb_fe_final.py
# XGBoost + LapsRemaining + MaxTyreLife
# Najlepsze features z eksperymentów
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

# ── Feature Engineering ──────────────────────────────────────
max_tyre   = train.groupby(['Race','Compound'])['TyreLife'].max().reset_index()
max_tyre.columns = ['Race','Compound','MaxTyreLife']
global_max = train.groupby('Compound')['TyreLife'].max().reset_index()
global_max.columns = ['Compound','MaxTyreLife_global']

def add_features(df):
    df = df.copy()
    df['TotalLaps_est'] = (df['LapNumber'] / df['RaceProgress']).clip(upper=100)
    df['LapsRemaining'] = (df['TotalLaps_est'] - df['LapNumber']).clip(lower=0)
    df = df.merge(max_tyre, on=['Race','Compound'], how='left')
    df = df.merge(global_max, on='Compound', how='left')
    df['MaxTyreLife'] = df['MaxTyreLife'].fillna(df['MaxTyreLife_global'])
    df.drop(columns=['MaxTyreLife_global'], inplace=True)
    df['TyreLife_vs_max'] = df['TyreLife'] / df['MaxTyreLife'].clip(lower=1)
    df['LapsToMax']       = df['MaxTyreLife'] - df['TyreLife']
    return df

train = add_features(train)
test  = add_features(test)

# ── Encoding ─────────────────────────────────────────────────
cat_features = ['Driver', 'Compound', 'Race']
num_features = ['LapNumber', 'Stint', 'TyreLife', 'Position',
                'LapTime (s)', 'LapTime_Delta', 'Cumulative_Degradation',
                'RaceProgress', 'Position_Change', 'PitStop', 'Year',
                'TotalLaps_est', 'LapsRemaining',
                'MaxTyreLife', 'TyreLife_vs_max', 'LapsToMax']
features = cat_features + num_features

for col in cat_features:
    le = LabelEncoder()
    combined = pd.concat([train[col], test[col]], axis=0).astype(str)
    le.fit(combined)
    train[col] = le.transform(train[col].astype(str))
    test[col]  = le.transform(test[col].astype(str))

X      = train[features]
y      = train['PitNextLap']
groups = pd.read_csv('data/train.csv')['Race'].astype(str) + '_' + train['Year'].astype(str)

# ── Model ─────────────────────────────────────────────────────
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

gkf = GroupKFold(n_splits=5)
oof_preds  = np.zeros(len(train))
test_preds = np.zeros(len(test))

for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

    dtrain = xgb.DMatrix(X_tr, label=y_tr)
    dval   = xgb.DMatrix(X_val, label=y_val)
    dtest  = xgb.DMatrix(test[features])

    model = xgb.train(
        params, dtrain, num_boost_round=1000,
        evals=[(dval, 'val')],
        early_stopping_rounds=50,
        verbose_eval=100,
    )

    oof_preds[val_idx] = model.predict(dval)
    test_preds        += model.predict(dtest) / 5

    fold_auc = roc_auc_score(y_val, oof_preds[val_idx])
    print(f"Fold {fold+1} AUC: {fold_auc:.5f}")

oof_auc = roc_auc_score(y, oof_preds)
print(f"\nOOF AUC: {oof_auc:.5f}")

# ── Submission ────────────────────────────────────────────────
os.makedirs('submissions', exist_ok=True)
sub = pd.read_csv('data/sample_submission.csv')
sub['PitNextLap'] = test_preds
sub.to_csv('submissions/xgb_fe_final.csv', index=False)
print("Zapisano submissions/xgb_fe_final.csv")
