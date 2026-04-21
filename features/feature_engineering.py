# features/feature_engineering.py
import sqlite3
import pandas as pd
import numpy as np

def load_data():
    conn = sqlite3.connect('database/fraudlens.db')
    df = pd.read_sql_query("SELECT * FROM price_history", conn)
    conn.close()
    df['scrape_date'] = pd.to_datetime(df['scrape_date'])
    df = df.sort_values(['product_id', 'scrape_date'])
    return df

def compute_features(df):
    features = []

    for pid, group in df.groupby('product_id'):
        group = group.sort_values('scrape_date').reset_index(drop=True)

        # Latest snapshot
        latest = group.iloc[-1]

        # Historical windows
        last_7  = group.tail(7)
        last_30 = group.tail(30)
        last_90 = group.tail(90)

        # 1. Core price features
        avg_price_30d = last_30['selling_price'].mean()
        avg_price_90d = last_90['selling_price'].mean()
        min_price_90d = last_90['selling_price'].min()
        price_volatility = last_90['selling_price'].std() / last_90['selling_price'].mean()

        # 2. MRP inflation ratio
        cross_platform_proxy = avg_price_90d * 1.05
        mrp_inflation_ratio = latest['mrp'] / cross_platform_proxy

        # 3. Price vs historical average
        price_vs_30d_avg = latest['selling_price'] / avg_price_30d
        price_vs_90d_avg = latest['selling_price'] / avg_price_90d

        # 4. Pre-sale price spike
        if len(group) >= 14:
            price_7d_before = group.iloc[-14:-7]['mrp'].mean()
            pre_sale_spike = (latest['mrp'] - price_7d_before) / price_7d_before
        else:
            pre_sale_spike = 0

        # 5. Discount Permanence Score (DPS) ← YOUR UNIQUE FEATURE
        dps = last_90['has_discount_label'].sum() / len(last_90) * 100

        # 6. Actual vs displayed discount
        actual_discount = ((latest['mrp'] - latest['selling_price']) / latest['mrp']) * 100
        discount_gap = latest['displayed_discount_pct'] - actual_discount

        # 7. Discount round flag (exactly 50, 60, 70, 80%)
        round_discounts = [50, 60, 70, 80, 40, 30]
        discount_round_flag = 1 if int(latest['displayed_discount_pct']) in round_discounts else 0

        # 8. Seller trust score
        seller_trust = latest['seller_rating'] / 5.0 if latest['seller_rating'] else 0.5

        # 9. Listing age (days since first appearance)
        listing_age = (latest['scrape_date'] - group['scrape_date'].min()).days

        features.append({
            'product_id': pid,
            'product_name': latest['product_name'],
            'category': latest['category'],
            'mrp': latest['mrp'],
            'selling_price': latest['selling_price'],
            'displayed_discount_pct': latest['displayed_discount_pct'],
            'actual_discount_pct': round(actual_discount, 2),
            'avg_price_30d': round(avg_price_30d, 2),
            'avg_price_90d': round(avg_price_90d, 2),
            'min_price_90d': round(min_price_90d, 2),
            'price_volatility': round(price_volatility, 4),
            'mrp_inflation_ratio': round(mrp_inflation_ratio, 4),
            'price_vs_30d_avg': round(price_vs_30d_avg, 4),
            'price_vs_90d_avg': round(price_vs_90d_avg, 4),
            'pre_sale_spike': round(pre_sale_spike, 4),
            'discount_permanence_score': round(dps, 2),
            'discount_gap': round(discount_gap, 2),
            'discount_round_flag': discount_round_flag,
            'seller_trust_score': round(seller_trust, 4),
            'listing_age_days': listing_age,
        })

    return pd.DataFrame(features)