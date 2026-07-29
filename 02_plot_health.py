import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv('bearing1_features.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])


plt.figure(figsize=(12, 8))


plt.subplot(2, 1, 1)
plt.plot(df['timestamp'], df['rms'], color='blue', linewidth=1.5)
plt.title('Bearing 1 - RMS (Vibration Energy)', fontsize=12, fontweight='bold')
plt.ylabel('RMS Value')
plt.grid(True, linestyle='--', alpha=0.6)


plt.subplot(2, 1, 2)
plt.plot(df['timestamp'], df['kurtosis'], color='red', linewidth=1.5)
plt.title('Bearing 1 - Kurtosis (Spikes / Micro-cracks Indicator)', fontsize=12, fontweight='bold')
plt.xlabel('Timestamp', fontsize=10)
plt.ylabel('Kurtosis Value')
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()


plt.savefig('bearing_degradation_trend.png')
print("Graph saved as 'bearing_degradation_trend.png'!")
plt.show()