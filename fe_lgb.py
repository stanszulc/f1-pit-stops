import pandas as pd
import lightgbm as lgb
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import os

# Wczytaj dane
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
print(f"Train: {train.shape}, Test: {test.shape}")

# ── Feature Engineering ──────────────────────────────────────────────

def add_features(df, stint_medians, global_medians):
    df = df.copy()
    
    # TotalLaps estimate
    df['TotalLaps_est'] = (df['LapNumber'] / df['RaceProgress']).clip(upper=100)
    df['LapsRemaining'] = df['TotalLaps_est'] - df['LapNumber']
    
    # Pit history
    df['PitCount'] = df['Stint'] - 1
    
    # Preseason flag
    df['IsPreseason'] = (df['Race'] == 'Pre-Season Testing').astype(int)
    
    # Typical stint length per Race+Compound
    df = df.merge(stint_medians, on=['Race', 'Compound'], how='left')
    # Fallback na globalną medianę per Compound
    df = df.merge(global_medians, on='Compound', how='left', suffixes=('', '_global'))
    df['TypicalStintLength'] = df['TypicalStintLength'].fillna(df['TypicalStintLength_global'])
    df.drop(columns=['TypicalStintLength_global'], inplace=True)
    
    # Tyre age relative to typical
    df['TyreLife_pct'] = df['TyreLife'] / df['TypicalStintLength'].clip(lower=1)
    df['LapsUntilTypicalPit'] = df['TypicalStintLength'] - df['TyreLife']
    
    # Compound encoding (ordinal: SOFT=0, MEDIUM=1, HARD=2, reszta=3)
    compound_order = {'SOFT': 0, 'MEDIUM': 1, 'HARD': 2, 'INTERMEDIATE': 3, 'WET': 4}
    df['Compound_ord'] = df['Compound'].map(compound_order).fillna(3)
    
    # Interaction
    df['Compound_TyreLife'] = df['Compound_ord'] * df['TyreLife']
    
    return df

# Policz mediany stintów z train
stint_lengths = train.groupby(['Race', 'Year', 'Driver', 'Stint'])['TyreLife'].max().reset_index()
stint_lengths.columns = ['Race', 'Year', 'Driver', 'Stint', 'StintLength']
train_with_sl = train.merge(stint_lengths, on=['Race', 'Year', 'Driver', 'Stint'])

stint_medians = train_with_sl.groupby(['Race', 'Compound'])['StintLength'].median().reset_index()
stint_medians.columns = ['Race', 'Compound', 'TypicalStintLength']

global_medians = train_with_sl.groupby('Compound')['StintLength'].median().reset_index()
global_medians.columns = ['Compound', 'TypicalStintLength']

# Dodaj features
train = add_features(train, stint_medians, global_medians)
test = add_features(test, stint_medians, global_medians)

print("Nowe kolumny:", [c for c in train.columns if c not in pd.read_csv('data/train.csv').columns])

# ── Model ────────────────────────────────────────────────────────────

cat_features = ['Driver', 'Compound', 'Race']
num_features = ['LapNumber', 'Stint', 'TyreLife', 'Position',
                'LapTime (s)', 'LapTime_Delta', 'Cumulative_Degradation',
                'RaceProgress', 'Position_Change', 'PitStop', 'Year',
                'TotalLaps_est', 'LapsRemaining', 'PitCount', 'IsPreseason',
                'TypicalStintLength', 'TyreLife_pct', 'LapsUntilTypicalPit',
                'Compound_ord', 'Compound_TyreLife']

features = cat_features + num_features
target = 'PitNextLap'

for col in cat_features:
    train[col] = train[col].astype('category')
    test[col] = test[col].astype('category')

X = train[features]
y = train[target]
groups = train['Race'].astype(str) + '_' + train['Year'].astype(str)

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
sub.to_csv('submissions/fe_lgb.csv', index=False)
print("Zapisano submissions/fe_lgb.csv")
