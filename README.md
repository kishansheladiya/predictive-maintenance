# Predictive Maintenance – Anomaly Detection in Industrial Sensor Data

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

Detect machine failures from multivariate sensor time series using a combination of classical ML classifiers and a PyTorch Autoencoder trained exclusively on normal operating data.

---

## Project Overview

Industrial machines generate continuous streams of sensor data — temperature, vibration, pressure, RPM. Anomalies in these signals can indicate impending failures. This project builds and compares two complementary approaches:

| Approach | Method | Use Case |
|---|---|---|
| Supervised | Random Forest + XGBoost | When labelled anomaly data is available |
| Unsupervised | Autoencoder (PyTorch) | When only normal data is available for training |

---

## Results

| Model | ROC-AUC | F1 Score |
|---|---|---|
| Random Forest | 1.00 | 1.00 |
| Autoencoder | 1.00 | 0.58 |

> The autoencoder's lower F1 reflects the difficulty of threshold selection on imbalanced data, while its near-perfect ROC-AUC confirms strong separability of the learned representations.

---

## Repository Structure

```
predictive-maintenance/
│
├── data/
│   ├── sample/
│   │   └── sensor_data.csv          # 5,000 rows of synthetic sensor readings
│   └── generate_sample_data.py      # Reproducible data generator
│
├── notebooks/
│   └── EDA_and_Modelling.ipynb      # Full walkthrough: EDA → features → models
│
├── src/
│   ├── preprocess.py                # Feature engineering & train/test splits
│   ├── train_classical.py           # Random Forest (+ XGBoost if installed)
│   └── train_autoencoder.py         # PyTorch Autoencoder
│
├── results/
│   ├── plots/                       # All generated visualisations
│   │   ├── sensor_timeseries.png
│   │   ├── feature_distributions.png
│   │   ├── correlation_heatmap.png
│   │   ├── feature_importance_random_forest.png
│   │   ├── autoencoder_loss.png
│   │   └── autoencoder_error_dist.png
│   └── metrics/                     # JSON classification reports
│
├── requirements.txt
└── README.md
```

---

## Visualisations

### Sensor Time Series with Anomaly Labels
![Time Series](results/plots/sensor_timeseries.png)

### Feature Distributions: Normal vs Anomaly
![Distributions](results/plots/feature_distributions.png)

### Feature Importance – Random Forest
![Feature Importance](results/plots/feature_importance_random_forest.png)

### Autoencoder Reconstruction Error Distribution
![Error Distribution](results/plots/autoencoder_error_dist.png)

---

## Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/kishansheladiya/predictive-maintenance.git
cd predictive-maintenance

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate sample data
python data/generate_sample_data.py

# 4. Run classical models
cd src
python train_classical.py

# 5. Run autoencoder
python train_autoencoder.py

# 6. Or explore everything interactively
jupyter notebook notebooks/EDA_and_Modelling.ipynb
```

---

## Dataset

The sample dataset is synthetically generated to mimic real industrial sensor streams:

| Feature | Description | Unit |
|---|---|---|
| `temperature_C` | Machine surface temperature | °C |
| `vibration_mm_s` | Vibration amplitude | mm/s |
| `pressure_bar` | Internal pressure | bar |
| `rpm` | Rotational speed | RPM |
| `anomaly` | Label: 0 = normal, 1 = anomaly | — |

- **5,000 timesteps** at 10-minute intervals
- **4% anomaly rate** (200 injected anomalies)
- Anomalies simulated as abrupt spikes in temperature and vibration

---

## Feature Engineering

Rolling window features (window size = 10) are computed for each sensor signal:

- **Rolling mean** — captures trend
- **Rolling std** — captures volatility  
- **Diff** — captures rate of change

This expands the raw 4 features to **16 input features** for the ML models.

---

## Tech Stack

- **Python 3.10+**
- **Pandas / NumPy** — data processing
- **Scikit-learn** — Random Forest, preprocessing, metrics
- **PyTorch** — Autoencoder architecture and training
- **Matplotlib / Seaborn** — visualisation
- **XGBoost** (optional) — gradient boosting classifier

---

## Author

**Kishan Sheladiya**  
M.Sc. Mathematical Modelling, Simulation & Optimization — Universität Koblenz  
[kishansheladiya.de](https://kishansheladiya.de) · [LinkedIn](https://linkedin.com/in/kishan-sheladiya) · [GitHub](https://github.com/kishansheladiya)
