"""Small CPU model, temporal evaluation and a reloadable batch scoring artifact."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
import torch
from torch import nn
from campaigns import FEATURES


def network():
    return nn.Sequential(nn.Linear(len(FEATURES), 12), nn.ReLU(), nn.Linear(12, 1))


def inputs(frame):
    x = frame[FEATURES].to_numpy(dtype=np.float32)
    if not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
        raise ValueError("Feature values must be finite and in [0,1].")
    if not np.isin(x[:, -3:], [0, 1]).all() or not np.all(x[:, -3:].sum(axis=1) == 1):
        raise ValueError("Exactly one channel must be selected.")
    return torch.from_numpy(x)


def fit(train, seed=17, epochs=100):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = network()
    x = inputs(train)
    y = torch.tensor(train.responded_7d.to_numpy(), dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.035)
    loss_fn = nn.BCEWithLogitsLoss()
    curve = []
    for step in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(x).flatten(), y)
        loss.backward()
        optimizer.step()
        curve.append(float(loss.detach()))
    return model.eval(), curve


def save(model, path):
    torch.save({"features": FEATURES, "weights": model.state_dict(), "schema": 1}, path)


def load(path):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle["schema"] != 1 or bundle["features"] != FEATURES:
        raise ValueError("Incompatible feature contract")
    model = network()
    model.load_state_dict(bundle["weights"])
    return model.eval()


@torch.no_grad()
def predict(model, frame):
    return torch.sigmoid(model(inputs(frame)).flatten()).numpy()


def evaluate(train, test, probabilities):
    truth = test.responded_7d.to_numpy()
    base = np.full(len(truth), train.responded_7d.mean())
    k = max(1, len(truth) // 5)
    top = np.argsort(-probabilities, kind='stable')[:k]
    return {
        "roc_auc": float(roc_auc_score(truth, probabilities)),
        "log_loss": float(log_loss(truth, probabilities)),
        "baseline_log_loss": float(log_loss(truth, base)),
        "brier_score": float(brier_score_loss(truth, probabilities)),
        "top_quintile_lift": float(truth[top].mean() / truth.mean()),
        "actual_rate": float(truth.mean()),
        "predicted_rate": float(probabilities.mean()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score a CSV of features with a local model.")
    parser.add_argument('model', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    records = pd.read_csv(args.data)
    records["probability"] = predict(load(args.model), records)
    records[["event_id", "probability"]].to_csv(args.output, index=False)
