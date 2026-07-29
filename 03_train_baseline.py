import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error


df = pd.read_csv('bearing1_features.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])


max_time = df['timestamp'].max()
df['RUL_hours'] = (max_time - df['timestamp']).dt.total_seconds() / 3600.0


features = ['mean', 'std', 'rms', 'kurtosis', 'peak']
X = df[features]
y = df['RUL_hours']


split_idx = int(len(df) * 0.8)

X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
test_timestamps = df['timestamp'].iloc[split_idx:]

print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")


model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"\n--- Model Performance on Unseen Future Data ---")
print(f"MAE  (Mean Absolute Error): {mae:.2f} hours")
print(f"RMSE (Root Mean Square Error): {rmse:.2f} hours")


plt.figure(figsize=(10, 5))
plt.plot(test_timestamps, y_test.values, label='Actual RUL (Hours)', color='green', linewidth=2)
plt.plot(test_timestamps, y_pred, label='Predicted RUL (Hours)', color='orange', linestyle='--', linewidth=2)
plt.title('Baseline Model (Random Forest) - Actual vs Predicted RUL', fontsize=12, fontweight='bold')
plt.xlabel('Timestamp')
plt.ylabel('Remaining Useful Life (Hours)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig('rul_prediction_baseline.png')
print("\nPrediction plot saved as 'rul_prediction_baseline.png'!")
plt.show()