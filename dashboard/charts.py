# dashboard/charts.py
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def load_model():
    with open('models/saved/xgb_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/saved/label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    with open('models/saved/feature_cols.pkl', 'rb') as f:
        cols = pickle.load(f)
    return model, le, cols

def get_shap_explanation(model, X_input, feature_cols):
    # Simple feature importance using model
    import numpy as np
    importance = model.feature_importances_
    feature_importance = dict(zip(feature_cols, importance))
    top_3 = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:3]
    return top_3

def explain_in_plain_language(top_features, row):
    explanations = {
        'discount_permanence_score':
            f"Product was discounted {row['discount_permanence_score']:.0f}% of the last 90 days — MRP appears permanently fake",
        'mrp_inflation_ratio':
            f"Listed MRP is {row['mrp_inflation_ratio']:.1f}× higher than estimated real market price",
        'price_vs_30d_avg':
            f"Current selling price is {row['price_vs_30d_avg']*100:.0f}% of the 30-day average — no real saving",
        'pre_sale_spike':
            f"MRP spiked {row['pre_sale_spike']*100:.0f}% just before the sale event was applied",
        'discount_round_flag':
            "Discount is a suspiciously round number (50%, 60%, 70%) — common fake discount pattern",
        'seller_trust_score':
            f"Seller trust score is low at {row['seller_trust_score']*5:.1f}/5",
        'zid_vote_score':
            f"Flagged as anomalous by {int(row['zid_vote_score'])} out of 3 anomaly detectors",
        'discount_gap':
            f"Displayed discount is {row['discount_gap']:.1f}% higher than the actual price reduction",
        'listing_age_days':
            f"Product listed only {int(row['listing_age_days'])} days ago with no real price history",
        'price_volatility':
            f"Price volatility score of {row['price_volatility']:.2f} indicates unstable pricing behaviour"
    }
    reasons = []
    for feat, _ in top_features:
        if feat in explanations:
            reasons.append(explanations[feat])
    return reasons