import numpy as np
import pandas as pd
import os

np.random.seed(42)
n = 5000

time = pd.date_range(start="2023-01-01", periods=n, freq="10min")
temperature = 70 + 10 * np.sin(np.linspace(0, 20 * np.pi, n)) + np.random.normal(0, 2, n)
vibration = 0.5 + 0.1 * np.random.randn(n)
pressure = 30 + 5 * np.cos(np.linspace(0, 10 * np.pi, n)) + np.random.normal(0, 1, n)
rpm = 1500 + 50 * np.random.randn(n)

# Inject anomalies
anomaly_idx = np.random.choice(n, size=200, replace=False)
temperature[anomaly_idx] += np.random.uniform(15, 30, size=200)
vibration[anomaly_idx] += np.random.uniform(0.5, 1.5, size=200)
label = np.zeros(n, dtype=int)
label[anomaly_idx] = 1

df = pd.DataFrame({
    "timestamp": time,
    "temperature_C": temperature.round(2),
    "vibration_mm_s": vibration.round(4),
    "pressure_bar": pressure.round(2),
    "rpm": rpm.round(0).astype(int),
    "anomaly": label
})

os.makedirs("data/sample", exist_ok=True)
df.to_csv("data/sample/sensor_data.csv", index=False)
print(f"Generated {n} rows | Anomalies: {label.sum()} ({label.mean()*100:.1f}%)")
