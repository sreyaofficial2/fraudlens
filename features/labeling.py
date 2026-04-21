# features/labeling.py
def assign_labels(df):
    labels = []
    for _, row in df.iterrows():
        if (row['price_vs_30d_avg'] >= 0.95 and
            row['discount_permanence_score'] >= 75 and
            row['mrp_inflation_ratio'] >= 1.8):
            label = 'fake'

        elif (row['mrp_inflation_ratio'] >= 1.4 or
              row['discount_permanence_score'] >= 45 or
              row['pre_sale_spike'] >= 0.15):
            label = 'suspicious'

        elif (row['price_vs_30d_avg'] < 0.90 and
              row['mrp_inflation_ratio'] < 1.2 and
              row['discount_permanence_score'] < 40):
            label = 'genuine'

        else:
            label = 'suspicious'

        labels.append(label)

    df['label'] = labels
    return df

def run_pipeline():
    from feature_engineering import load_data, compute_features
    df_raw = load_data()
    df_features = compute_features(df_raw)
    df_labeled = assign_labels(df_features)
    df_labeled.to_csv('data/processed/features_labeled.csv', index=False)
    print(df_labeled[['product_name', 'discount_permanence_score',
                        'mrp_inflation_ratio', 'price_vs_30d_avg', 'label']])
    print("\nLabel distribution:")
    print(df_labeled['label'].value_counts())

run_pipeline()