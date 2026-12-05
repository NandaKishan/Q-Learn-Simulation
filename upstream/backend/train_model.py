from pathlib import Path
import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

SEED = 42
WINDOW = 64
STRIDE = 8
BATCH_SIZE = 128
DEFAULT_EPOCHS = 3000
LR = 3e-4
LATENT = 48
MASK_RATIO = 0.35

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {DEVICE}")


def load_traces():
    path = RESULTS / "experimental_traces.json"
    if not path.exists():
        raise FileNotFoundError("Run python backend/prepare_dataset.py first.")
    return json.loads(path.read_text())


def split_experiments(traces):
    ids = list({t["experiment_id"] for t in traces})
    random.Random(SEED).shuffle(ids)
    n = len(ids)
    a = int(0.70 * n)
    b = int(0.85 * n)
    return set(ids[:a]), set(ids[a:b]), set(ids[b:])


def make_windows(traces, allowed_ids):
    samples = []
    for t in traces:
        if t["experiment_id"] not in allowed_ids:
            continue
        y = np.asarray(t["y"], dtype=np.float32)
        x = np.asarray(t["x"], dtype=np.float32)
        if len(y) < 2:
            continue
        # Work on measured contiguous regions. No interpolation across
        # different experiments; only local resampling within each window
        # is used to put variable sampling densities into a common tensor.
        if len(y) >= WINDOW:
            starts = range(0, len(y) - WINDOW + 1, STRIDE)
        else:
            starts = [0]

        for s in starts:
            yy = y[s:s + WINDOW]
            xx = x[s:s + WINDOW]
            if len(yy) < 2:
                continue
            # Preserve the local trajectory shape while giving the network
            # the local coordinate channel. The absolute experimental
            # condition remains in metadata for downstream physics analysis.
            old = np.linspace(0.0, 1.0, len(yy), dtype=np.float32)
            new = np.linspace(0.0, 1.0, WINDOW, dtype=np.float32)
            yy = np.interp(new, old, yy).astype(np.float32)
            # Local coordinate in the original physical axis, normalized
            # only within this window.
            xmin, xmax = float(np.min(xx)), float(np.max(xx))
            if xmax > xmin:
                xn = ((xx - xmin) / (xmax - xmin)).astype(np.float32)
            else:
                xn = np.linspace(0, 1, len(xx), dtype=np.float32)
            xn = np.interp(new, old, xn).astype(np.float32)
            type_id = 1.0 if t["type"] == "ramsey" else 0.0
            typ = np.full(WINDOW, type_id, dtype=np.float32)
            samples.append({
                "y": yy,
                "x": xn,
                "type": typ,
                "experiment_id": t["experiment_id"],
                "kind": t["type"],
                "state": t["state"],
            })
    return samples


class TraceDataset(Dataset):
    def __init__(self, samples, training):
        self.samples = samples
        self.training = training

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        y = torch.tensor(s["y"], dtype=torch.float32)
        x = torch.tensor(s["x"], dtype=torch.float32)
        typ = torch.tensor(s["type"], dtype=torch.float32)

        full = torch.stack([y, x, typ], dim=0)

        if self.training:
            mask = torch.rand(WINDOW) < MASK_RATIO
            # Avoid masking all values in a tiny accidental case.
            if mask.all():
                mask[0] = False
        else:
            # Deterministic central mask for validation/test.
            mask = torch.zeros(WINDOW, dtype=torch.bool)
            lo, hi = WINDOW // 3, 2 * WINDOW // 3
            mask[lo:hi] = True

        inp = full.clone()
        inp[0, mask] = 0.5
        return inp, y, mask, i


class MaskedDynamicsNet(nn.Module):
    def __init__(self, latent=LATENT):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(3, 48, 7, padding=3),
            nn.GELU(),
            nn.Conv1d(48, 96, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(96, 128, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(128, 160, 5, stride=2, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.to_latent = nn.Linear(160, latent)
        self.from_latent = nn.Linear(latent, 160 * 8)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(160, 128, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(128, 96, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(96, 48, 4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(48, 1, 5, padding=2),
            nn.Sigmoid(),
        )

    def forward(self, x):
        h = self.encoder(x).squeeze(-1)
        z = self.to_latent(h)
        h = self.from_latent(z).view(-1, 160, 8)
        y = self.decoder(h).squeeze(1)
        return y[:, :WINDOW], z


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def masked_loss(pred, target, mask):
    # Primary objective: recover the values hidden from the network.
    per = (pred - target) ** 2
    m = mask.float()
    return (per * m).sum() / m.sum().clamp_min(1.0)


def evaluate(model, loader):
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for inp, target, mask, _ in loader:
            inp = inp.to(DEVICE)
            target = target.to(DEVICE)
            mask = mask.to(DEVICE)
            pred, _ = model(inp)
            total += ((pred - target) ** 2 * mask).sum().item()
            count += mask.sum().item()
    return total / max(count, 1)


def train(epochs):
    traces = load_traces()
    train_ids, val_ids, test_ids = split_experiments(traces)

    train_samples = make_windows(traces, train_ids)
    val_samples = make_windows(traces, val_ids)
    test_samples = make_windows(traces, test_ids)

    print(f"Experiments: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    print(f"Windows: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")

    train_ds = TraceDataset(train_samples, True)
    val_ds = TraceDataset(val_samples, False)
    test_ds = TraceDataset(test_samples, False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = MaskedDynamicsNet().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    metrics = {
        "status": "training",
        "device": str(DEVICE),
        "epochs": epochs,
        "current_epoch": 0,
        "train_loss": [],
        "val_loss": [],
        "lr": [],
        "dataset": {
            "total_measurements": int(sum(t["n_points"] for t in traces)),
            "experiments": len(traces),
            "train_experiments": len(train_ids),
            "val_experiments": len(val_ids),
            "test_experiments": len(test_ids),
            "train_windows": len(train_ds),
            "val_windows": len(val_ds),
            "test_windows": len(test_ds),
            "window": WINDOW,
            "stride": STRIDE,
            "mask_ratio": MASK_RATIO,
        },
        "started_at": time.time(),
    }
    save_json(RESULTS / "training_metrics.json", metrics)

    best_val = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        count = 0

        for inp, target, mask, _ in train_loader:
            inp = inp.to(DEVICE)
            target = target.to(DEVICE)
            mask = mask.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            pred, _ = model(inp)
            loss = masked_loss(pred, target, mask)
            loss.backward()
            optimizer.step()

            total += loss.item() * mask.sum().item()
            count += mask.sum().item()

        scheduler.step()
        train_loss = total / max(count, 1)
        val_loss = evaluate(model, val_loader)

        metrics["current_epoch"] = epoch
        metrics["train_loss"].append(float(train_loss))
        metrics["val_loss"].append(float(val_loss))
        metrics["lr"].append(float(scheduler.get_last_lr()[0]))

        # Deterministic test preview for the UI.
        model.eval()
        with torch.no_grad():
            inp, target, mask, _ = test_ds[0]
            pred, z = model(inp.unsqueeze(0).to(DEVICE))
        metrics["preview"] = {
            "input": inp[0].numpy().tolist(),
            "target": target.numpy().tolist(),
            "mask": mask.numpy().astype(int).tolist(),
            "prediction": pred.squeeze(0).cpu().numpy().tolist(),
            "latent_norm": float(torch.linalg.vector_norm(z).item()),
        }

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), MODELS / "best_masked_dynamics.pt")
            metrics["best_epoch"] = epoch

        # The dashboard sees every epoch. No fake sleep/delay is used.
        save_json(RESULTS / "training_metrics.json", metrics)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:04d}/{epochs} | "
                f"train={train_loss:.6f} | "
                f"val={val_loss:.6f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e}"
            )

    test_loss = evaluate(model, test_loader)
    metrics["status"] = "complete"
    metrics["test_masked_mse"] = float(test_loss)
    metrics["test_masked_rmse"] = float(np.sqrt(test_loss))
    metrics["finished_at"] = time.time()
    save_json(RESULTS / "training_metrics.json", metrics)

    print("\nTRAINING COMPLETE")
    print(f"Best validation loss: {best_val:.6f}")
    print(f"Held-out masked test RMSE: {np.sqrt(test_loss):.6f}")
    print(f"Best model: {MODELS / 'best_masked_dynamics.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    args = parser.parse_args()
    train(args.epochs)
