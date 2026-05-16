import pandas as pd
import xgboost as xgb
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import os

train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

cat_features = ['Driver', 'Compound', 'Race']
num_features = ['LapNumber', 'Stint', 'TyreLife', 'Position',
                'LapTime (s)', 'LapTime_Delta', 'Cumulative_Degradation',
                'RaceProgress', 'Position_Change', 'PitStop', 'Year']
features = cat_features + num_features

encoders = {}
for col in cat_features:
    le = LabelEncoder()
    combined = pd.concat([train[col], test[col]], axis=0).astype(str)
    le.fit(combined)
    train[col] = le.transform(train[col].astype(str))
    test[col] = le.transform(test[col].astype(str))

X = train[features]
y = train['PitNextLap']
groups = pd.read_csv('data/train.csv')['Race'].astype(str) + '_' + train['Year'].astype(str)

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
os.makedirs('submissions', exist_ok=True)

for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

    dtrain = xgb.DMatrix(X_tr, label=y_tr)
    dval = xgb.DMatrix(X_val, label=y_val)
    dtest = xgb.DMatrix(test[features])

    model = xgb.train(
        params, dtrain, num_boost_round=1000,
        evals=[(dval, 'val')],
        early_stopping_rounds=50,
        verbose_eval=100,
    )

    fold_preds = model.predict(dtest)
    fold_auc = roc_auc_score(y_val, model.predict(dval))
    print(f"Fold {fold+1} AUC: {fold_auc:.5f}")

    sub = pd.read_csv('data/sample_submission.csv')
    sub['PitNextLap'] = fold_preds
    sub.to_csv(f'submissions/xgb_fold{fold+1}.csv', index=False)
    print(f"Zapisano submissions/xgb_fold{fold+1}.csv")

