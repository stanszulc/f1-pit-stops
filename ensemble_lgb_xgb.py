# ============================================================
# ensemble_lgb_xgb.py
# Ensemble: średnia predykcji LightGBM + XGBoost (50/50)
# Feature engineering:
#   - TotalLaps_est, LapsRemaining (ostatnie okrazenia = brak pitow)
#   - MaxTyreLife per Race+Compound, TyreLife_vs_max, LapsToMax
# LGB baseline OOF: 0.924, XGB baseline OOF: 0.932
# Cel: LB > 0.94635
# ============================================================
import pandas as pd
import lightgbm as lgb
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
max_tyre = train.groupby(['Race','Compound'])['TyreLife'].max().reset_index()
max_tyre.columns = ['Race','Compound','MaxTyreLife']
global_max = train.groupby('Compound')['TyreLife'].max().reset_index()
global_max.columns = ['Compound','MaxTyreLife_global']

def add_features(df):
    df = df.copy()
    # LapsRemaining
    df['TotalLaps_est'] = (df['LapNumber'] / df['RaceProgress']).clip(upper=100)
    df['LapsRemaining'] = (df['TotalLaps_est'] - df['LapNumber']).clip(lower=0)
    # MaxTyreLife
    df = df.merge(max_tyre, on=['Race','Compound'], how='left')
    df = df.merge(global_max, on='Compound', how='left')
    df['MaxTyreLife'] = df['MaxTyreLife'].fillna(df['MaxTyreLife_global'])
    df.drop(columns=['MaxTyreLife_global'], inplace=True)
    df['TyreLife_vs_max'] = df['TyreLife'] / df['MaxTyreLife'].clip(lower=1)
    df['LapsToMax'] = df['MaxTyreLife'] - df['TyreLife']
    return df

train = add_features(train)
test  = add_features(test)

# ── Features ─────────────────────────────────────────────────
cat_features = ['Driver', 'Compound', 'Race']
num_features = ['LapNumber', 'Stint', 'TyreLife', 'Position',
                'LapTime (s)', 'LapTime_Delta', 'Cumulative_Degradation',
                'RaceProgress', 'Position_Change', 'PitStop', 'Year',
                'TotalLaps_est', 'LapsRemaining',
                'MaxTyreLife', 'TyreLife_vs_max', 'LapsToMax']
features = cat_features + num_features

# Kopie dla LGB i XGB
train_lgb = train.copy()
test_lgb  = test.copy()
train_xgb = train.copy()
test_xgb  = test.copy()

for col in cat_features:
    train_lgb[col] = train_lgb[col].astype('category')
    test_lgb[col]  = test_lgb[col].astype('category')

for col in cat_features:
    le = LabelEncoder()
    combined = pd.concat([train[col], test[col]], axis=0).astype(str)
    le.fit(combined)
    train_xgb[col] = le.transform(train_xgb[col].astype(str))
    test_xgb[col]  = le.transform(test_xgb[col].astype(str))

y      = train['PitNextLap']
groups = pd.read_csv('data/train.csv')['Race'].astype(str) + '_' + train['Year'].astype(str)

# ── Params ───────────────────────────────────────────────────
lgb_params = {
    'objective': 'binary',
    'metric': 'auc',
    'learning_rate': 0.05,
    'num_leaves': 64,
    'min_child_samples': 20,
    'verbose': -1,
}

xgb_params = {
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

# ── CV ───────────────────────────────────────────────────────
gkf = GroupKFold(n_splits=5)
oof_lgb        = np.zeros(len(train))
oof_xgb        = np.zeros(len(train))
test_lgb_preds = np.zeros(len(test))
test_xgb_preds = np.zeros(len(test))

for fold, (train_idx, val_idx) in enumerate(gkf.split(train, y, groups)):
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

    # LightGBM
    X_tr  = train_lgb[features].iloc[train_idx]
    X_val = train_lgb[features].iloc[val_idx]

    model_lgb = lgb.LGBMClassifier(**lgb_params, n_estimators=1000)
    model_lgb.fit(X_tr, y_tr,
                  eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(50), lgb.log_evaluation(-1)],
                  categorical_feature=cat_features)
    oof_lgb[val_idx]  = model_lgb.predict_proba(X_val)[:, 1]
    test_lgb_preds   += model_lgb.predict_proba(test_lgb[features])[:, 1] / 5

    # XGBoost
    X_tr2  = train_xgb[features].iloc[train_idx]
    X_val2 = train_xgb[features].iloc[val_idx]

    dtrain = xgb.DMatrix(X_tr2, label=y_tr)
    dval   = xgb.DMatrix(X_val2, label=y_val)
    dtest  = xgb.DMatrix(test_xgb[features])

    model_xgb = xgb.train(
        xgb_params, dtrain, num_boost_round=1000,
        evals=[(dval, 'val')],
        early_stopping_rounds=50,
        verbose_eval=False,
    )
    oof_xgb[val_idx]  = model_xgb.predict(dval)
    test_xgb_preds   += model_xgb.predict(dtest) / 5

    lgb_auc = roc_auc_score(y_val, oof_lgb[val_idx])
    xgb_auc = roc_auc_score(y_val, oof_xgb[val_idx])
    ens_auc = roc_auc_score(y_val, (oof_lgb[val_idx] + oof_xgb[val_idx]) / 2)
    print(f"Fold {fold+1} — LGB: {lgb_auc:.5f}  XGB: {xgb_auc:.5f}  Ensemble: {ens_auc:.5f}")

oof_ensemble = (oof_lgb + oof_xgb) / 2
print(f"\nOOF LGB:      {roc_auc_score(y, oof_lgb):.5f}")
print(f"OOF XGB:      {roc_auc_score(y, oof_xgb):.5f}")
print(f"OOF Ensemble: {roc_auc_score(y, oof_ensemble):.5f}")

# ── Submission ────────────────────────────────────────────────
os.makedirs('submissions', exist_ok=True)
sub = pd.read_csv('data/sample_submission.csv')
sub['PitNextLap'] = (test_lgb_preds + test_xgb_preds) / 2
sub.to_csv('submissions/ensemble_lgb_xgb.csv', index=False)
print("Zapisano submissions/ensemble_lgb_xgb.csv")
