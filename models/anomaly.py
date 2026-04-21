# models/anomaly.py
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from scipy import stats

df = pd.read_csv('data/processed/features_labeled.csv')

FEATURE_COLS = [
    'mrp_inflation_ratio', 'price_vs_30d_avg', 'price_vs_90d_avg',
    'discount_permanence_score', 'pre_sale_spike', 'price_volatility',
    'discount_gap', 'discount_round_flag', 'seller_trust_score'
]

X = df[FEATURE_COLS].fillna(0)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Z-Score method
z_scores = np.abs(stats.zscore(X_scaled))
z_flag = (z_scores > 2.5).any(axis=1).astype(int)

# Isolation Forest
iso = IsolationForest(contamination=0.3, random_state=42)
iso_flag = (iso.fit_predict(X_scaled) == -1).astype(int)

# DBSCAN
db = DBSCAN(eps=1.5, min_samples=2)
db_labels = db.fit_predict(X_scaled)
db_flag = (db_labels == -1).astype(int)

# ZID Voting — flag if 2 out of 3 agree
vote_sum = z_flag + iso_flag + db_flag
df['zid_anomaly_flag'] = (vote_sum >= 2).astype(int)
df['zid_vote_score'] = vote_sum

print("ZID Anomaly Detection Results:")
print(df[['product_name', 'label', 'zid_anomaly_flag', 'zid_vote_score']])

df.to_csv('data/processed/features_with_anomaly.csv', index=False)