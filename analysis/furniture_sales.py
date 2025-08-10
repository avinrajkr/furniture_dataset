import re
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
from math import sqrt

import os
file_path = os.path.join("..", "data", "ecommerce_furniture_dataset_2024.csv")

df = pd.read_csv(file_path)

# 2️⃣ Cleaning functions
def clean_price(x):
    if pd.isna(x): return np.nan
    s = str(x).replace(',', '').strip()
    s = re.sub(r'[^\d\.]', '', s)
    return float(s) if s else np.nan

def parse_sold(x):
    if pd.isna(x): return 0
    s = str(x).strip().lower()
    if s.endswith('k'):
        return int(float(s[:-1]) * 1000)
    if s.endswith('m'):
        return int(float(s[:-1]) * 1_000_000)
    s = re.sub(r'[^\d]', '', s)
    return int(s) if s else 0

# 3️⃣ Apply cleaning
df['originalPrice'] = df['originalPrice'].apply(clean_price)
df['price'] = df['price'].apply(clean_price)
df['sold'] = df['sold'].apply(parse_sold)

# Drop missing
df.dropna(subset=['price', 'originalPrice', 'sold'], inplace=True)

# 4️⃣ Feature Engineering
df['discount_pct'] = (df['originalPrice'] - df['price']) / df['originalPrice']
df['discount_pct'] = df['discount_pct'].replace([np.inf, -np.inf], np.nan)
df['title_len'] = df['productTitle'].astype(str).apply(len)

# Optional: Free shipping flag
df['free_shipping'] = df['tagText'].astype(str).str.contains('free', case=False, na=False).astype(int)

# 5️⃣ EDA (save plots instead of showing)
sns.histplot(df['sold'], bins=50)
plt.title("Distribution of Sold Units")
plt.savefig("sold_distribution.png")
plt.close()

sns.scatterplot(x='price', y='sold', data=df)
plt.title("Price vs Units Sold")
plt.savefig("price_vs_sold.png")
plt.close()

sns.heatmap(df[['price', 'originalPrice', 'discount_pct', 'title_len', 'sold']].corr(), annot=True)
plt.savefig("correlation_heatmap.png")
plt.close()

# 6️⃣ Prepare features & target
numeric_features = ['originalPrice', 'price', 'discount_pct', 'title_len', 'free_shipping']
X = df[numeric_features + ['productTitle', 'tagText']]
y = np.log1p(df['sold'])  # log transform to handle skew

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 7️⃣ Preprocessing & Model Pipeline
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('title', TfidfVectorizer(max_features=1000, ngram_range=(1,2), stop_words='english'), 'productTitle'),
    ('tags', CountVectorizer(max_features=200), 'tagText'),
], remainder='drop')
