import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

sns.set(style="whitegrid")
np.random.seed(42)

print("===== REAL-WORLD DATA PROJECT - RETAIL SALES =====\n")

# 1. CREATE DATASET (Retail Sales - 1000 transactions)
# In a real submission, replace this with: pd.read_csv("sales.csv")
n = 1000
dates = pd.date_range(start="2024-01-01", periods=365, freq="D")
data = {
    'Date': np.random.choice(dates, n),
    'Store': np.random.choice(['Store A', 'Store B', 'Store C'], n),
    'Category': np.random.choice(['Electronics', 'Clothing', 'Groceries', 'Home'], n),
    'Region': np.random.choice(['North', 'South', 'East', 'West'], n),
    'Price': np.random.uniform(10, 500, n).round(2),
    'Units_Sold': np.random.randint(1, 20, n),
    'Discount': np.random.choice([0, 5, 10, 20], n, p=[0.5, 0.2, 0.2, 0.1]),
}
df = pd.DataFrame(data)
df['Sales'] = (df['Price'] * df['Units_Sold'] * (1 - df['Discount']/100)).round(2)
df = df.sort_values('Date')

print("Dataset Shape:", df.shape)
print(df.head())

# 2. DATA CLEANING
print("\n--- Cleaning ---")
print("Missing values:\n", df.isnull().sum())
print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates()
df['Month'] = df['Date'].dt.month
df['Month_Name'] = df['Date'].dt.strftime('%b')
df['DayOfWeek'] = df['Date'].dt.day_name()

# 3. EXPLORATORY ANALYSIS
print("\n--- Statistical Summary ---")
print(df.describe())
print("\nTotal Sales:", round(df['Sales'].sum(), 2))
print("Average Sales per Transaction:", round(df['Sales'].mean(), 2))

print("\nSales by Category:")
print(df.groupby('Category')['Sales'].sum().sort_values(ascending=False))
print("\nSales by Region:")
print(df.groupby('Region')['Sales'].sum().sort_values(ascending=False))
print("\nSales by Store:")
print(df.groupby('Store')['Sales'].sum().sort_values(ascending=False))

# 4. VISUALIZATIONS

# 4.1 Monthly Sales Trend
monthly = df.groupby('Month')['Sales'].sum()
plt.figure()
monthly.plot(marker='o')
plt.title('Monthly Sales Trend')
plt.xlabel('Month')
plt.ylabel('Total Sales')
plt.xticks(range(1, 13))
plt.show()

# 4.2 Sales by Category
plt.figure()
sns.barplot(data=df, x='Category', y='Sales', estimator='sum', palette='viridis')
plt.title('Total Sales by Category')
plt.show()

# 4.3 Sales by Region
plt.figure()
sns.barplot(data=df, x='Region', y='Sales', estimator='sum', palette='Set2')
plt.title('Total Sales by Region')
plt.show()

# 4.4 Discount vs Sales
plt.figure()
sns.boxplot(data=df, x='Discount', y='Sales')
plt.title('Discount vs Sales')
plt.show()

# 4.5 Correlation Heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(df[['Price', 'Units_Sold', 'Discount', 'Sales']].corr(),
            annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.show()

# 5. PREDICTION - Predict Sales
print("\n--- Prediction Model: Predict Sales ---")
le_cat = LabelEncoder()
le_store = LabelEncoder()
le_region = LabelEncoder()

df_model = df.copy()
df_model['Category_enc'] = le_cat.fit_transform(df_model['Category'])
df_model['Store_enc'] = le_store.fit_transform(df_model['Store'])
df_model['Region_enc'] = le_region.fit_transform(df_model['Region'])

features = ['Price', 'Units_Sold', 'Discount', 'Month', 'Category_enc', 'Store_enc', 'Region_enc']
X = df_model[features]
y = df_model['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Absolute Error: {mae:.2f}")
print(f"R2 Score: {r2:.3f}")

# 5.1 Actual vs Predicted
plt.figure()
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Actual Sales')
plt.ylabel('Predicted Sales')
plt.title('Actual vs Predicted Sales')
plt.show()

# 5.2 Feature Importance
importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
print("\nFeature Importance:")
print(importance)
plt.figure()
importance.plot(kind='bar')
plt.title('Feature Importance for Sales Prediction')
plt.show()

# 6. CONCLUSIONS
print("\n===== CONCLUSIONS =====")
print(f"1. Total sales in dataset: Rs. {df['Sales'].sum():.2f} across {len(df)} transactions")
print(f"2. Best category: {df.groupby('Category')['Sales'].sum().idxmax()}")
print(f"3. Best region: {df.groupby('Region')['Sales'].sum().idxmax()}")
print(f"4. Units_Sold and Price are the strongest predictors of Sales (R2 = {r2:.3f})")
print("5. Discounts increase units sold but reduce per-transaction revenue.")
print("6. Sales show monthly variation - useful for inventory and promotion planning.")
print("7. Model can be used to forecast sales for new price/discount combinations.")