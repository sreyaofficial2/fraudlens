# scraper/generate_history.py
import pandas as pd
import numpy as np
import sqlite3
import datetime

np.random.seed(42)

PRODUCTS = [
    {'id': 'P001', 'name': 'Samsung 43" LED TV', 'category': 'Electronics', 'true_base': 28000},
    {'id': 'P002', 'name': 'Nike Running Shoes', 'category': 'Fashion', 'true_base': 3500},
    {'id': 'P003', 'name': 'Prestige Cooker 5L', 'category': 'Kitchen', 'true_base': 1800},
    {'id': 'P004', 'name': 'boAt Airdopes 141', 'category': 'Electronics', 'true_base': 1200},
    {'id': 'P005', 'name': 'Levi\'s Men Jeans', 'category': 'Fashion', 'true_base': 2200},
    {'id': 'P006', 'name': 'Philips Air Fryer', 'category': 'Kitchen', 'true_base': 6500},
    {'id': 'P007', 'name': 'Realme Narzo 60', 'category': 'Electronics', 'true_base': 15000},
    {'id': 'P008', 'name': 'Woodland Casual Shoes', 'category': 'Fashion', 'true_base': 2800},
]

FRAUD_TYPES = {
    'P001': 'fake',       # MRP always inflated
    'P002': 'genuine',    # real seasonal discount
    'P003': 'suspicious', # sometimes inflated
    'P004': 'fake',
    'P005': 'genuine',
    'P006': 'suspicious',
    'P007': 'fake',
    'P008': 'genuine',
}

def generate_history():
    conn = sqlite3.connect('database/fraudlens.db')
    cursor = conn.cursor()
    base_date = datetime.date.today() - datetime.timedelta(days=90)

    for product in PRODUCTS:
        pid = product['id']
        base = product['true_base']
        fraud = FRAUD_TYPES[pid]

        for day in range(90):
            date = base_date + datetime.timedelta(days=day)

            if fraud == 'genuine':
                mrp = base * np.random.uniform(1.05, 1.15)
                if 60 <= day <= 75:
                    selling_price = base * np.random.uniform(0.82, 0.92)
                    has_discount = 1
                else:
                    selling_price = mrp * np.random.uniform(0.95, 1.0)
                    has_discount = 0

            elif fraud == 'fake':
                mrp = base * np.random.uniform(2.2, 2.8)
                selling_price = base * np.random.uniform(0.98, 1.05)
                has_discount = 1

            elif fraud == 'suspicious':
                if day < 30:
                    mrp = base * np.random.uniform(1.1, 1.3)
                    selling_price = mrp * np.random.uniform(0.92, 0.98)
                    has_discount = 0
                else:
                    mrp = base * np.random.uniform(1.6, 2.0)
                    selling_price = base * np.random.uniform(0.95, 1.1)
                    has_discount = 1

            discount_pct = round(((mrp - selling_price) / mrp) * 100, 2)

            cursor.execute('''
                INSERT INTO price_history
                (product_id, product_name, category, platform, mrp, selling_price,
                 displayed_discount_pct, seller_name, seller_rating, num_reviews,
                 has_discount_label, scrape_date)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            ''', (
                pid, product['name'], product['category'], 'Flipkart',
                round(mrp, 2), round(selling_price, 2), discount_pct,
                'Seller_' + pid, round(np.random.uniform(3.0, 4.8), 1),
                int(np.random.randint(50, 5000)), has_discount, str(date)
            ))

    conn.commit()
    conn.close()
    print("90-day synthetic history generated.")

generate_history()