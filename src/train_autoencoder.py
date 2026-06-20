"""
train_autoencoder.py
--------------------
PyTorch Autoencoder trained on normal data only.
Anomalies are flagged by reconstruction error exceeding a threshold.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, roc_auc_score, f1_score

from preprocess import get_splits

os.makedirs("results/metrics", exist_ok=True)
os.makedirs("results/plots",   exist_ok=True)

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS     = 50
BATCH_SIZE = 256
LR         = 1e-3
THRESHOLD_PERCENTILE = 95   # flag top-5% reconstruction errors as anomalies


class Autoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(),
            nn.Linear(32, 16),        nn.ReLU(),
            nn.Linear(16, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16), nn.ReLU(),
            nn.Linear(16, 32),         nn.ReLU(),
            nn.Linear(32, input_dim)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def reconstruction_error(model, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        t = torch.tensor(X, dtype=torch.float32).to(DEVICE)
        recon = model(t).cpu().numpy()
    return np.mean((X - recon) ** 2, axis=1)


def train(model, loader, optimizer, criterion):
    model.train()
    total = 0.0
    for (xb,) in loader:
        xb = xb.to(DEVICE)
        loss = criterion(model(xb), xb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def main():
    X_train, X_test, y_train, y_test, _ = get_splits()

    # Train only on normal samples
    X_normal = X_train[y_train == 0]
    ds     = TensorDataset(torch.tensor(X_normal, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    model     = Autoencoder(input_dim=X_train.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    losses = []
    for epoch in range(1, EPOCHS + 1):
        loss = train(model, loader, optimizer, criterion)
        losses.append(loss)
        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d}/{EPOCHS}  loss={loss:.6f}")

    # Training loss plot
    plt.figure(figsize=(8, 4))
    plt.plot(losses, color="#2563EB")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Autoencoder Training Loss")
    plt.tight_layout()
    plt.savefig("results/plots/autoencoder_loss.png", dpi=150)
    plt.close()

    # Threshold from training normal errors
    train_errors = reconstruction_error(model, X_normal)
    threshold    = np.percentile(train_errors, THRESHOLD_PERCENTILE)
    print(f"\nAnomaly threshold (p{THRESHOLD_PERCENTILE}): {threshold:.6f}")

    # Evaluate on test set
    test_errors = reconstruction_error(model, X_test)
    y_pred      = (test_errors > threshold).astype(int)

    print(f"\n{'='*40}")
    print("  Autoencoder")
    print(f"{'='*40}")
    print(classification_report(y_test, y_pred))
    auc = roc_auc_score(y_test, test_errors)
    f1  = f1_score(y_test, y_pred)
    print(f"  ROC-AUC : {auc:.4f}  |  F1: {f1:.4f}")

    # Reconstruction error distribution plot
    plt.figure(figsize=(9, 4))
    plt.hist(test_errors[y_test == 0], bins=60, alpha=0.6, label="Normal",  color="#22c55e")
    plt.hist(test_errors[y_test == 1], bins=60, alpha=0.6, label="Anomaly", color="#ef4444")
    plt.axvline(threshold, color="black", linestyle="--", label=f"Threshold={threshold:.4f}")
    plt.xlabel("Reconstruction Error (MSE)")
    plt.ylabel("Count")
    plt.title("Reconstruction Error Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/plots/autoencoder_error_dist.png", dpi=150)
    plt.close()
    print("Saved reconstruction error distribution plot.")

    results = {
        "roc_auc": auc, "f1": f1,
        "threshold": float(threshold),
        "classification_report": classification_report(y_test, y_pred, output_dict=True)
    }
    with open("results/metrics/autoencoder.json", "w") as f:
        json.dump(results, f, indent=2)

    torch.save(model.state_dict(), "results/autoencoder_weights.pt")
    print("Model weights saved to results/autoencoder_weights.pt")


if __name__ == "__main__":
    main()
