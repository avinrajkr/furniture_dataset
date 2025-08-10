# Furniture Sales Prediction Project

## Overview
This project analyzes an AliExpress furniture dataset to predict the number of units sold based on product features such as price, original price, discount percentage, product title, and tags.

The dataset contains 2,000 entries describing furniture products with sales and pricing data.

## Dataset
- File: `ecommerce_furniture_dataset_2024.csv`
- Columns include:
  - `productTitle`: Name of the furniture item
  - `originalPrice`: Original price before discounts
  - `price`: Current selling price
  - `sold`: Number of units sold
  - `tagText`: Additional tags like "Free shipping"

## Features
- Cleaned pricing and sales data
- Engineered discount percentage and title length features
- Extracted free shipping indicator from tags

## Tools & Libraries
- Python 3.x
- Pandas, NumPy
- Scikit-learn (for model training and evaluation)
- Seaborn, Matplotlib (for data visualization)
- Joblib (for saving the model)

## How to Run
1. Place the dataset file inside the `data` directory: `data/ecommerce_furniture_dataset_2024.csv`
2. Run the script:  
   ```bash
   python analysis/furniture_sales.py
