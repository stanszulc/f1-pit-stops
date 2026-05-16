import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import numpy as np
import os

# Wczytaj dane
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

print(f"Train: {train.shape}, Test: {test.shape}")
print(train.dtypes)

# Features
cat_features = ['Driver', 'Compound', 'Race']
num_features = ['LapNumber', 'Stint', 'TyreLife', 'Position', 
                'LapTime (s)', 'LapTime_Delta', 'Cumulative_Degradation',
                'RaceProgress', 'Position_Change', 'PitStop', 'Year']

features = cat_features + num_features
target = 'PitNextLap'

# Encode kategoryczne
for col in cat_features:
    train[col] = train[col].astype('category')
    test[col] = test[col].astype('category')

X = train[features]
y = train[target]
groups = train['Race'].astype(str) + '_' + train['Year'].astype(str)

# Cross-validation
gkf = GroupKFold(n_splits=5)
oof_preds = np.zeros(len(train))
test_preds = np.zeros(len(test))

params = {
    'objective': 'binary',
    'metric': 'auc',
    'learning_rate': 0.05,
    'num_leaves': 64,
    'min_child_samples': 20,
    'verbose': -1,
}

for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
    
    model = lgb.LGBMClassifier(**params, n_estimators=1000)
    model.fit(X_tr, y_tr,
              eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)],
              categorical_feature=cat_features)
    
    oof_preds[val_idx] = model.predict_proba(X_val)[:, 1]
    test_preds += model.predict_proba(test[features])[:, 1] / 5
    
    fold_auc = roc_auc_score(y_val, oof_preds[val_idx])
    print(f"Fold {fold+1} AUC: {fold_auc:.5f}")

oof_auc = roc_auc_score(y, oof_preds)
print(f"\nOOF AUC: {oof_auc:.5f}")

# Submission
os.makedirs('submissions', exist_ok=True)
sub = pd.read_csv('data/sample_submission.csv')
sub['PitNextLap'] = test_preds
sub.to_csv('submissions/baseline_lgb.csv', index=False)
print("Zapisano submissions/baseline_lgb.csv")
