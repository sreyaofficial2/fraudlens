# models/classifier.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import pickle
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('data/processed/features_with_anomaly.csv')

FEATURE_COLS = [
    'mrp_inflation_ratio', 'price_vs_30d_avg', 'price_vs_90d_avg',
    'discount_permanence_score', 'pre_sale_spike', 'price_volatility',
    'discount_gap', 'discount_round_flag', 'seller_trust_score',
    'listing_age_days', 'zid_vote_score'
]

X = df[FEATURE_COLS].fillna(0)
le = LabelEncoder()
y = le.fit_transform(df['label'])  # genuine=0, fake=1, suspicious=2

# Handle class imbalance with SMOTE
sm = SMOTE(k_neighbors=1, random_state=42)
X_res, y_res = sm.fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42
)

# XGBoost
xgb = XGBClassifier(n_estimators=100, max_depth=4,
                     learning_rate=0.1, random_state=42, eval_metric='mlogloss')
xgb.fit(X_train, y_train)
y_pred = xgb.predict(X_test)

print("=== XGBoost Results ===")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Random Forest (comparison)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print("=== Random Forest Results ===")
print(classification_report(y_test, rf_pred, target_names=le.classes_))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('XGBoost Confusion Matrix')
plt.savefig('data/processed/confusion_matrix.png')
#plt.show()

# Save models
with open('models/saved/xgb_model.pkl', 'wb') as f:
    pickle.dump(xgb, f)
with open('models/saved/rf_model.pkl', 'wb') as f:
    pickle.dump(rf, f)
with open('models/saved/label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)
with open('models/saved/feature_cols.pkl', 'wb') as f:
    pickle.dump(FEATURE_COLS, f)

print("Models saved.")