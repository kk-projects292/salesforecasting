import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import seaborn as sns
import matplotlib.pyplot as plt

print("Coffee sales forecasting")

# LOAD & CLEAN DATA
df = pd.read_csv("coffee_sales.csv")

print("Columns:", df.columns.tolist())
print("\nPreview:")
print(df.head())

# HANDLE NaN VALUES IN YEAR -
print(f"NaN values in Year: {df['Year'].isna().sum()}")
df = df.dropna(subset=['Year', 'Month'])  # Drop rows with missing Year/Month

# Convert Year: float - int - str
df['Year_clean'] = pd.to_numeric(df['Year'], errors='coerce').fillna(0).astype(int).astype(str)
df['Month_clean'] = df['Month'].astype(str).str.strip()

print(f"Records after cleaning: {len(df):,}")

# CREATE DATE COLUMN
date_str = df['Month_clean'] + " " + df['Year_clean']
df['date'] = pd.to_datetime(date_str, format='%b %Y', errors='coerce')

# cleanup
df = df.dropna(subset=['date'])
print(f"Valid dated records: {len(df):,}")

# MONTHLY AGGREGATION (Total Sales per Month)
monthly_sales = df.groupby(df['date'].dt.to_period('M'))['price'].sum().reset_index()
monthly_sales['date'] = monthly_sales['date'].dt.to_timestamp()
monthly_sales = monthly_sales.sort_values('date').reset_index(drop=True)

print("\nMonthly Sales:")
print(monthly_sales.head(12).round(0))
sns.set_style("whitegrid")
plt.figure(figsize=(10, 6))
sns.lineplot(data=monthly_sales, x='date', y='price', label='Actual', color='blue')
plt.title("Monthly Coffee Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()



# PREPARE FEATURES FOR LINEAR REGRESSION
monthly_sales['month_num'] = np.arange(len(monthly_sales))
X = monthly_sales[['month_num']].values
y = monthly_sales['price'].values

# TRAIN/TEST SPLIT (80/20 chronological)
n = len(X)
split = int(0.8 * n)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# TRAIN MODEL
model = LinearRegression()
model.fit(X_train, y_train)

# PREDICT & EVALUATE
y_pred_test = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
r2 = r2_score(y_test, y_pred_test)

print("\nMODEL RESULTS:")
print(f"Test Set Performance:")
print(f"   MAE:  ${mae:.0f}")
print(f"   RMSE: ${rmse:.0f}")
print(f"   R²:   {r2:.3f}")
print(f"Monthly Growth: ${model.coef_[0]:.0f}")

# FORECAST NEXT 12 MONTHS
future_n = 12
last_month = monthly_sales['month_num'].max()
future_x = np.arange(last_month + 1, last_month + 1 + future_n).reshape(-1, 1)
future_pred = model.predict(future_x)

# Future dates
last_date = monthly_sales['date'].iloc[-1]
future_dates = pd.date_range(start=last_date + pd.offsets.MonthBegin(1), periods=future_n, freq='MS')

forecast_df = pd.DataFrame({
    'Forecast_Date': future_dates.strftime('%Y-%m'),
    'Predicted_Sales': np.round(future_pred, 0)
})

print("\n 12-MONTH FORECAST:")
print(forecast_df.to_string(index=False))
sns.set_style("whitegrid")
plt.figure(figsize=(10, 6))
sns.lineplot(data=forecast_df, x='Forecast_Date', y='Predicted_Sales', label='Actual', color='blue')
plt.title("Monthly Coffee Sales Forecast")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()

