import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


df = pd.read_csv('bearing1_features.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])


window_size = 10
for col in ['rms', 'kurtosis', 'peak', 'std']:
    df[f'{col}_roll_mean'] = df[col].rolling(window=window_size).mean()
    df[f'{col}_roll_std'] = df[col].rolling(window=window_size).std()

df = df.dropna().reset_index(drop=True)


rms_min = df['rms_roll_mean'].min()
rms_max = df['rms_roll_mean'].max()


df['Health_Index'] = 1.0 - ((df['rms_roll_mean'] - rms_min) / (rms_max - rms_min))
df['Health_Index'] = df['Health_Index'].clip(0.0, 1.0)


total_test_hours = (df['timestamp'].max() - df['timestamp'].min()).total_seconds() / 3600.0
df['RUL_hours'] = df['Health_Index'] * 35.0  


feature_cols = [c for c in df.columns if 'roll' in c]
X = df[feature_cols]
y = df['Health_Index']


split_idx = int(len(df) * 0.8)

X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
test_timestamps = df['timestamp'].iloc[split_idx:]


model = XGBRegressor(n_estimators=100, learning_rate=0.03, max_depth=3, random_state=42)
model.fit(X_train, y_train)


hi_pred = model.predict(X_test)
rul_pred = hi_pred * 35.0
rul_actual = y_test.values * 35.0

mae = mean_absolute_error(rul_actual, rul_pred)
print(f"\n--- Health Index Based XGBoost Model ---")
print(f"MAE (Mean Absolute Error): {mae:.2f} hours")


plt.figure(figsize=(12, 5))


plt.subplot(1, 2, 1)
plt.plot(test_timestamps, y_test.values, label='Actual HI', color='green', linewidth=2)
plt.plot(test_timestamps, hi_pred, label='Predicted HI', color='red', linestyle='--', linewidth=2)
plt.title('Health Index Prediction (1.0 to 0.0)', fontweight='bold')
plt.ylabel('Health Index')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)


plt.subplot(1, 2, 2)
plt.plot(test_timestamps, rul_actual, label='Actual RUL (Hours)', color='green', linewidth=2)
plt.plot(test_timestamps, rul_pred, label='XGBoost RUL (Hours)', color='orange', linestyle='--', linewidth=2)
plt.title('Predicted Remaining Useful Life (RUL)', fontweight='bold')
plt.ylabel('Hours')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig('rul_health_index_result.png')
print("\nPlot saved as 'rul_health_index_result.png'!")
plt.show() 

import joblib

joblib.dump(model, 'bearing_xgboost_model.pkl')
joblib.dump(feature_cols, 'model_features.pkl')
print("\n Model successfully saved as 'bearing_xgboost_model.pkl'!")