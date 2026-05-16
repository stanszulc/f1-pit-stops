import pandas as pd
import xgboost as xgb
import numpy as np
from sklearn.preprocessing import LabelEncoder

train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

cat_features = ['Driver', 'Compound', 'Race']
num_features = ['LapNumber', 'Stint', 'TyreLife', 'Position',
                'LapTime (s)', 'LapTime_Delta', 'Cumulative_Degradation',
                'RaceProgress', 'Position_Change', 'PitStop', 'Year']
features = cat_features + num_features

for col in cat_features:
    le = LabelEncoder()
    combined = pd.concat([train[col], test[col]], axis=0).astype(str)
    le.fit(combined)
    train[col] = le.transform(train[col].astype(str))
    test[col] = le.transform(test[col].astype(str))

dtrain = xgb.DMatrix(train[features], label=train['PitNextLap'], feature_names=features)
model = xgb.train(
    {'objective': 'binary:logistic', 'eval_metric': 'auc', 'max_depth': 6,
     'learning_rate': 0.05, 'tree_method': 'hist', 'verbosity': 0},
    dtrain, num_boost_round=300
)

imp = pd.DataFrame({
    'feature': features,
    'importance': [model.get_score(importance_type='gain').get(f, 0) for f in features]
}).sort_values('importance', ascending=False)

print("\n=== Feature Importance (gain) ===")
print(imp.to_string(index=False))
