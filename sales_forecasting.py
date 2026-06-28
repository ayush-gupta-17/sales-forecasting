import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("sales.csv")

# Convert Date column
df["Date"] = pd.to_datetime(df["Date"])

# Create numerical feature
df["Day"] = np.arange(len(df))

# Features and Target
X = df[["Day"]]
y = df["Sales"]

# -----------------------------
# Train-Test Split
# -----------------------------
split = int(len(df) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# -----------------------------
# Model Training
# -----------------------------
model = LinearRegression()

model.fit(X_train, y_train)

# -----------------------------
# Prediction
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
print("\nModel Performance")
print("-" * 30)

print(f"MAE : {mean_absolute_error(y_test, y_pred):.2f}")
print(f"MSE : {mean_squared_error(y_test, y_pred):.2f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
print(f"R2 Score: {r2_score(y_test, y_pred):.4f}")

# -----------------------------
# Forecast Next 10 Days
# -----------------------------
future_days = np.arange(len(df), len(df) + 10).reshape(-1, 1)

future_predictions = model.predict(future_days)

future_dates = pd.date_range(
    start=df["Date"].iloc[-1] + pd.Timedelta(days=1),
    periods=10,
)

forecast = pd.DataFrame({
    "Date": future_dates,
    "Predicted Sales": future_predictions.round(2)
})

print("\nForecast for Next 10 Days")
print("-" * 30)
print(forecast)

# -----------------------------
# Visualization
# -----------------------------
plt.figure(figsize=(12,6))

plt.plot(df["Date"], df["Sales"],
         marker='o',
         label="Historical Sales")

plt.plot(
    future_dates,
    future_predictions,
    marker='o',
    linestyle='--',
    color='red',
    label="Forecast"
)

plt.title("Sales Forecasting using Linear Regression")
plt.xlabel("Date")
plt.ylabel("Sales")

plt.grid(True)
plt.legend()

plt.tight_layout()

plt.show()