# database/setup_db.py
import sqlite3

conn = sqlite3.connect('database/fraudlens.db')
cursor = conn.cursor()

cursor.execute('''
CREATE TABLE IF NOT EXISTS price_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id TEXT,
    product_name TEXT,
    category TEXT,
    platform TEXT,
    mrp REAL,
    selling_price REAL,
    displayed_discount_pct REAL,
    seller_name TEXT,
    seller_rating REAL,
    num_reviews INTEGER,
    has_discount_label INTEGER,
    scrape_date TEXT
)
''')

conn.commit()
conn.close()
print("Database ready.")