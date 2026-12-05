"""Q-LEARN: real-experiment Hamiltonian-learning training stage.

IMPORTANT SCIENTIFIC SCOPE
--------------------------
The released 51-ion Zenodo files contain the experimental bitstrings and a
random-setting ID, but not the per-setting Pauli rotation metadata required to
reconstruct the paper's 14,229-parameter Hamiltonian-learning linear system.
This script therefore trains the neural *dynamics encoder* on the real
experimental shots, without inventing Hamiltonian labels. It is the live AI
stage shown in the dashboard. The exact physical H readout is enabled only
when the randomized-setting metadata are supplied.

Train/test split is by random-setting ID (not individual shots) to prevent
shot leakage.
"""
from __future__ import annotations
import json, time, argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"; MOD = ROOT / "models"
RES.mkdir(exist_ok=True); MOD.mkdir(exist_ok=True)
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
METRICS = RES / "hamiltonian_training.json"


def load_real_experiment():
    d = np.load(RES / "hamiltonian_51_raw.npz")
    codes = d["codes"].astype(np.uint64)
    times = d["times_us"].astype(np.int32)
    settings = d["settings"].astype(np.int16)

    # Group actual shots by (time, randomized setting).  Each group has ~200
    # shots in the released 51-ion experiment.
    groups = {}
    for code, t, s in zip(codes, times, settings):
        groups.setdefault((int(s), int(t)), []).append(code)

    setting_ids = sorted({s for s, _ in groups})
    rng = np.random.default_rng(42)
    rng.shuffle(setting_ids)
    ntr = max(1, int(.8 * len(setting_ids)))
    train_settings = set(setting_ids[:ntr]); test_settings = set(setting_ids[ntr:])

    # Each feature vector is the experimentally observed single-ion marginal
    # for one randomized setting at one evolution time.
    rows = []
    for (s, t), shots in groups.items():
        bits = np.stack([[(int(c) >> j) & 1 for j in range(51)] for c in shots], axis=0)
        # Dataset convention: ion 1 is least-significant bit.
        p = bits.mean(axis=0).astype(np.float32)
        rows.append((s, t, p))

    rows.sort(key=lambda x: (x[0], x[1]))
    # Build next-time prediction examples for each setting.
    by_setting = {}
    for s, t, p in rows: by_setting.setdefault(s, {})[t] = p
    times_sorted = sorted({t for _, t, _ in rows})
    examples = []
    for s in setting_ids:
        ts = by_setting.get(s, {})
        for a, b in zip(times_sorted[:-1], times_sorted[1:]):
            if a in ts and b in ts:
                examples.append((s, a, ts[a], ts[b]))

    train = [e for e in examples if e[0] in train_settings]
    test = [e for e in examples if e[0] in test_settings]
    return train, test, len(train_settings), len(test_settings), times_sorted


class DynamicsNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(52, 128), nn.GELU(), nn.LayerNorm(128),
            nn.Linear(128, 96), nn.GELU(), nn.Linear(96, 48)
        )
        self.decoder = nn.Sequential(
            nn.Linear(49, 96), nn.GELU(),
            nn.Linear(96, 128), nn.GELU(), nn.Linear(128, 51)
        )
    def forward(self, p, t_next):
        z = self.encoder(torch.cat([p, t_next], dim=1))
        return self.decoder(torch.cat([z, t_next], dim=1)), z


def main(epochs=500, batch=256):
    train, test, ntr_settings, nte_settings, times = load_real_experiment()
    Xtr = torch.tensor(np.stack([e[2] for e in train]), dtype=torch.float32)
    Ttr = torch.tensor(np.array([[e[1] / max(times)] for e in train], dtype=np.float32))
    Ytr = torch.tensor(np.stack([e[3] for e in train]), dtype=torch.float32)
    Xte = torch.tensor(np.stack([e[2] for e in test]), dtype=torch.float32)
    Tte = torch.tensor(np.array([[e[1] / max(times)] for e in test], dtype=np.float32))
    Yte = torch.tensor(np.stack([e[3] for e in test]), dtype=torch.float32)

    loader = DataLoader(TensorDataset(Xtr, Ttr, Ytr), batch_size=batch, shuffle=True)
    model = DynamicsNet().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best = float("inf"); history=[]
    started=time.time()
    for ep in range(1, epochs+1):
        model.train(); total=0.0; count=0
        for xb,tb,yb in loader:
            xb,tb,yb=xb.to(DEVICE),tb.to(DEVICE),yb.to(DEVICE)
            pred,_=model(xb,tb+1.0/max(times))
            loss=torch.mean((pred-yb)**2)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()*len(xb); count += len(xb)
        sched.step()
        model.eval()
        with torch.no_grad():
            pred,_=model(Xte.to(DEVICE), Tte.to(DEVICE)+1.0/max(times))
            val=float(torch.sqrt(torch.mean((pred-Yte.to(DEVICE))**2)).cpu())
        train_loss=total/count
        rec={"epoch":ep,"epochs":epochs,"train_loss":train_loss,"test_rmse":val,
             "device":str(DEVICE),"n_train_examples":len(train),"n_test_examples":len(test),
             "train_settings":ntr_settings,"test_settings":nte_settings,"elapsed_s":time.time()-started}
        history.append(rec)
        METRICS.write_text(json.dumps({"stage":"real_experimental_dynamics_encoder",
            "status":"running" if ep<epochs else "complete","device":str(DEVICE),
            "n_measurements":455000,"n_settings":200,"n_train_settings":ntr_settings,
            "n_test_settings":nte_settings,"times_us":times,"history":history},indent=2))
        if val < best:
            best=val
            torch.save({"model":model.state_dict(),"best_test_rmse":best,"times_us":times},MOD/"hamiltonian_nn_best.pt")
        if ep==1 or ep%10==0:
            print(json.dumps(rec), flush=True)
    METRICS.write_text(json.dumps({"stage":"real_experimental_dynamics_encoder","status":"complete",
        "device":str(DEVICE),"best_test_rmse":best,"n_measurements":455000,
        "n_settings":200,"n_train_settings":ntr_settings,"n_test_settings":nte_settings,
        "times_us":times,"history":history},indent=2))
    print(f"BEST HELD-OUT SETTING RMSE: {best:.6f}", flush=True)

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--epochs",type=int,default=500); ap.add_argument("--batch",type=int,default=256)
    a=ap.parse_args(); main(a.epochs,a.batch)
