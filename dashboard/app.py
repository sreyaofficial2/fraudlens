# dashboard/app.py
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import sqlite3
import sys
sys.path.append('.')
from dashboard.charts import load_model, get_shap_explanation, explain_in_plain_language

st.set_page_config(page_title="FraudLens", page_icon="🔍", layout="wide")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(to right, #1e3c72, #2a5298);
    color: white;
}

[data-testid="stHeader"] {
    background: rgba(0,0,0,0);
}

[data-testid="stSidebar"] {
    background: #0f172a;
    color: white;
}

h1, h2, h3, h4 {
    color: #ffffff;
    text-align: center;
}

.stMetric {
    background: rgba(255,255,255,0.1);
    padding: 15px;
    border-radius: 15px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<h1>🔍 FraudLens</h1>
<p style='text-align:center; font-size:18px;'>
Detect Fake Discounts using AI & Price History Analysis
</p>
""", unsafe_allow_html=True)
st.caption("Exposing Artificial MRP Inflation Using ML and Price History Analysis")

model, le, feature_cols = load_model()
df_features = pd.read_csv('data/processed/features_with_anomaly.csv')

# Sidebar — product selector
st.sidebar.markdown("## 🛒 Select Product")
product = st.sidebar.selectbox("Product", df_features['product_name'].tolist())

row = df_features[df_features['product_name'] == product].iloc[0]
X_input = pd.DataFrame([row[feature_cols]])

# Prediction
pred_encoded = model.predict(X_input)[0]
pred_proba = model.predict_proba(X_input)[0]
verdict = le.inverse_transform([pred_encoded])[0]
confidence = round(max(pred_proba) * 100, 1)

# Verdict display
st.markdown("### 💰 Price Overview")

col1, col2, col3 = st.columns(3)

col1.metric("MRP", f"₹{row['mrp']:,.0f}")
col2.metric("Selling Price", f"₹{row['selling_price']:,.0f}")
col3.metric("Discount", f"{row['displayed_discount_pct']:.0f}%")

st.markdown("---")

if verdict == "fake":
    st.markdown("<h2 style='color:red; text-align:center;'>🔴 FAKE DISCOUNT</h2>", unsafe_allow_html=True)
elif verdict == "suspicious":
    st.markdown("<h2 style='color:orange; text-align:center;'>⚠️ SUSPICIOUS</h2>", unsafe_allow_html=True)
else:
    st.markdown("<h2 style='color:lightgreen; text-align:center;'>✅ GENUINE</h2>", unsafe_allow_html=True)

st.markdown(f"<h4 style='text-align:center;'>Confidence: {confidence}%</h4>", unsafe_allow_html=True)

st.markdown("---")
# SHAP Explanation
st.subheader("Why was this flagged?")
top_features = get_shap_explanation(model, X_input, feature_cols)
reasons = explain_in_plain_language(top_features, row)
for i, reason in enumerate(reasons, 1):
    st.markdown(f"**{i}.** {reason}")

st.markdown("---")

# Price History Chart
st.markdown("---")
st.subheader("90-Day Price History")
conn = sqlite3.connect('database/fraudlens.db')
history = pd.read_sql_query(
    f"SELECT scrape_date, mrp, selling_price FROM price_history WHERE product_name='{product}' ORDER BY scrape_date",
    conn
)
conn.close()

fig = go.Figure()
fig.add_trace(go.Scatter(x=history['scrape_date'], y=history['mrp'],
                          name='MRP', line=dict(color='red', dash='dash')))
fig.add_trace(go.Scatter(x=history['scrape_date'], y=history['selling_price'],
                          name='Selling Price', line=dict(color='blue')))
fig.update_layout(
    title=f"📈 Price Trend — {product}",
    template="plotly_dark",
    title_x=0.3,
    xaxis_title="Date",
    yaxis_title="Price (₹)"
)
st.plotly_chart(fig, use_container_width=True)

# Feature scores
st.subheader("Fraud Signal Scores")
col1, col2, col3 = st.columns(3)
col1.metric("Discount Permanence Score", f"{row['discount_permanence_score']:.1f}%",
            help="% of last 90 days product was on discount")
col2.metric("MRP Inflation Ratio", f"{row['mrp_inflation_ratio']:.2f}x",
            help="Listed MRP vs estimated real market price")
col3.metric("Pre-Sale Price Spike", f"{row['pre_sale_spike']*100:.1f}%",
            help="MRP increase in 7 days before discount was applied")