"""
train_classical.py
------------------
Train Random Forest and XGBoost classifiers for anomaly detection.
Saves classification reports and feature-importance plot to results/.
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, f1_score
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost not installed – skipping XGB model.")

from preprocess import get_splits

FEATURE_NAMES = (
    ["temperature_C", "vibration_mm_s", "pressure_bar", "rpm"]
    + [f"{c}_roll_mean" for c in ["temperature_C", "vibration_mm_s", "pressure_bar", "rpm"]]
    + [f"{c}_roll_std"  for c in ["temperature_C", "vibration_mm_s", "pressure_bar", "rpm"]]
    + [f"{c}_diff"      for c in ["temperature_C", "vibration_mm_s", "pressure_bar", "rpm"]]
)

os.makedirs("results/metrics", exist_ok=True)
os.makedirs("results/plots",   exist_ok=True)


def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, output_dict=True)
    auc    = roc_auc_score(y_test, y_prob)
    f1     = f1_score(y_test, y_pred)

    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    print(classification_report(y_test, y_pred))
    print(f"  ROC-AUC : {auc:.4f}")
    print(f"  F1      : {f1:.4f}")

    results = {**report, "roc_auc": auc, "f1": f1}
    with open(f"results/metrics/{name.lower().replace(' ', '_')}.json", "w") as f:
        json.dump(results, f, indent=2)

    return model


def plot_feature_importance(model, name):
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:12]

    plt.figure(figsize=(10, 5))
    plt.bar(range(len(idx)), importances[idx], color="#2563EB")
    plt.xticks(range(len(idx)), [FEATURE_NAMES[i] for i in idx], rotation=45, ha="right")
    plt.title(f"Top Feature Importances – {name}")
    plt.tight_layout()
    plt.savefig(f"results/plots/feature_importance_{name.lower().replace(' ', '_')}.png", dpi=150)
    plt.close()
    print(f"Saved feature importance plot for {name}")


def main():
    X_train, X_test, y_train, y_test, _ = get_splits()

    # --- Random Forest ---
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    evaluate("Random Forest", rf, X_test, y_test)
    plot_feature_importance(rf, "Random Forest")

    # --- XGBoost ---
    if HAS_XGB:
        scale = (y_train == 0).sum() / (y_train == 1).sum()
        xgb = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            scale_pos_weight=scale, use_label_encoder=False,
            eval_metric="logloss", random_state=42
        )
        xgb.fit(X_train, y_train)
        evaluate("XGBoost", xgb, X_test, y_test)
        plot_feature_importance(xgb, "XGBoost")


if __name__ == "__main__":
    main()
