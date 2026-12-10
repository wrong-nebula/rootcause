#!/usr/bin/env python3
"""
Train Rootcause's Grassi 512-MAC Neural Volumetric Cloud MLP (13 -> 16 -> 16 -> 3, SqReLU)
against the Step-3 physical raymarcher ground-truth dataset (`cloud_dataset.bin`).

Designed to run directly on a Google Colab GPU VM via `colab` CLI or inside
`experiments/neural_clouds/train_grassi_mlp.ipynb`.
"""

import json
import math
import os
import struct
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GrassiCloudMLP(nn.Module):
    """Exact 13 -> 16 -> 16 -> 3 SqReLU MLP (512 MACs), bit-compatible with CompactMlp::eval."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(13, 16)
        self.fc2 = nn.Linear(16, 16)
        self.fc3 = nn.Linear(16, 3)
        for m in (self.fc1, self.fc2, self.fc3):
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = F.relu(self.fc1(x)).pow(2)
        h2 = F.relu(self.fc2(h1)).pow(2)
        return self.fc3(h2)


def physical_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    diff = pred - target
    # Balance high-dynamic-range forward silver-lining (y0 up to ~3.0), shadowed base detail,
    # and sky ambient / ground bounce transfer channels.
    w0 = 1.0 / (0.18 + target[:, 0].abs())
    loss_sun = (
        (w0 * F.smooth_l1_loss(pred[:, 0], target[:, 0], beta=0.04, reduction="none")).mean()
        + 0.45 * diff[:, 0].pow(2).mean()
    )
    loss_sky = 2.5 * diff[:, 1].pow(2).mean()
    loss_gnd = 2.0 * diff[:, 2].pow(2).mean()
    neg_pen = F.relu(-pred).pow(2).mean() * 0.5
    return loss_sun + loss_sky + loss_gnd + neg_pen


def main() -> None:
    cli_args = [a for a in sys.argv[1:] if not a.startswith("-") and not a.endswith(".json") or a.endswith("weights.json")]
    dataset_path = os.environ.get("CLOUD_DATASET", cli_args[0] if len(cli_args) >= 1 and cli_args[0].endswith(".bin") else "cloud_dataset.bin")
    out_json = os.environ.get("OUT_WEIGHTS", cli_args[1] if len(cli_args) >= 2 and cli_args[1].endswith(".json") else "grassi_512mac_weights.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch: {torch.__version__} | Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    with open(dataset_path, "rb") as f:
        magic, version, n_samples, stride = struct.unpack("<4sIII", f.read(16))
        if magic != b"RCCD" or version != 1 or stride != 16:
            raise ValueError(f"Unexpected dataset header: {(magic, version, stride)}")
        raw = np.frombuffer(f.read(), dtype=np.float32).reshape(n_samples, 16)

    rng = np.random.default_rng(42)
    raw = raw[rng.permutation(n_samples)]

    X = torch.from_numpy(raw[:, :13].copy()).to(device)
    Y = torch.from_numpy(raw[:, 13:16].copy()).to(device)

    n_val = max(4096, int(0.10 * n_samples))
    X_tr, Y_tr = X[:-n_val], Y[:-n_val]
    X_va, Y_va = X[-n_val:], Y[-n_val:]
    print(f"Loaded {n_samples:,} samples -> train={len(X_tr):,}, val={len(X_va):,}")

    # Multi-start seed search (3 seeds) + AdamW + L-BFGS polish to find global optimum
    best_overall_val = float("inf")
    best_overall_state = None

    for seed in (42, 137, 777):
        torch.manual_seed(seed)
        model = GrassiCloudMLP().to(device)
        epochs = 320
        batch = 16384
        opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

        best_val = float("inf")
        best_state = None
        n_tr = len(X_tr)

        for epoch in range(1, epochs + 1):
            model.train()
            idx = torch.randperm(n_tr, device=device)
            for start in range(0, n_tr, batch):
                b = idx[start : start + batch]
                opt.zero_grad(set_to_none=True)
                loss = physical_loss(model(X_tr[b]), Y_tr[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if epoch % 80 == 0 or epoch == epochs:
                model.eval()
                with torch.no_grad():
                    val_loss = physical_loss(model(X_va), Y_va).item()
                if val_loss < best_val:
                    best_val = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"  [seed {seed}] epoch {epoch:3d}/{epochs} | val={val_loss:.6f}", flush=True)

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=0.8,
            max_iter=120,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            l = physical_loss(model(X_tr), Y_tr)
            l.backward()
            return l

        lbfgs.step(closure)

        model.eval()
        with torch.no_grad():
            val_after = physical_loss(model(X_va), Y_va).item()
        print(f"Seed {seed:3d} | AdamW={best_val:.6f} -> L-BFGS={val_after:.6f}", flush=True)
        if val_after < best_val:
            best_val = val_after
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if best_val < best_overall_val:
            best_overall_val = best_val
            best_overall_state = best_state

    model = GrassiCloudMLP().to(device)
    model.load_state_dict({k: v.to(device) for k, v in best_overall_state.items()})
    model.eval()

    with torch.no_grad():
        pred_va = model(X_va)

    metrics = {}
    for c, name in enumerate(["sun_multi_scatter", "sky_ambient", "ground_bounce"]):
        y_t = Y_va[:, c]
        y_p = pred_va[:, c]
        rmse = torch.sqrt(F.mse_loss(y_p, y_t)).item()
        mae = F.l1_loss(y_p, y_t).item()
        ss_res = (y_t - y_p).pow(2).sum().item()
        ss_tot = (y_t - y_t.mean()).pow(2).sum().item()
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        metrics[name] = {"r2": round(r2, 5), "rmse": round(rmse, 5), "mae": round(mae, 5)}
        print(f"  {name:18s} | R2={r2:.5f} | RMSE={rmse:.5f} | MAE={mae:.5f}")

    # Verify Rootcause physical invariants
    with torch.no_grad():
        x_sun = torch.tensor(
            [[0.2, 0.2, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05, 0.02, 0.02, 0.01, 0.01, 0.9]],
            device=device,
        )
        x_shd = torch.tensor(
            [[0.8, 0.8, 0.7, 0.7, 0.6, 0.6, 0.9, 0.9, 0.85, 0.85, 0.8, 0.8, -0.5]],
            device=device,
        )
        out_sun = model(x_sun)[0].cpu().tolist()
        out_shd = model(x_shd)[0].cpu().tolist()
    print(f"Invariant check -> out_sun={[round(v, 4) for v in out_sun]} | out_shadow={[round(v, 4) for v in out_shd]}")
    assert out_sun[0] > out_shd[0] * 3.0, "sunlit forward scatter must strongly exceed shadowed cloud"
    assert out_sun[1] > out_shd[1], "thin open top must receive more sky ambient than deep interior"

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    payload = {
        "name": "grassi_neural_clouds_512mac",
        "in_dim": 13,
        "h1_dim": 16,
        "h2_dim": 16,
        "out_dim": 3,
        "mac_count": 512,
        "activation": "sq_relu",
        "softplus_output": False,
        "trained_on": f"Google Colab ({gpu_name})",
        "trained_samples": int(n_samples),
        "val_loss": round(float(best_overall_val), 6),
        "val_metrics": metrics,
        "w1": [round(float(v), 6) for v in model.fc1.weight.detach().cpu().reshape(-1).tolist()],
        "b1": [round(float(v), 6) for v in model.fc1.bias.detach().cpu().tolist()],
        "w2": [round(float(v), 6) for v in model.fc2.weight.detach().cpu().reshape(-1).tolist()],
        "b2": [round(float(v), 6) for v in model.fc2.bias.detach().cpu().tolist()],
        "w3": [round(float(v), 6) for v in model.fc3.weight.detach().cpu().reshape(-1).tolist()],
        "b3": [round(float(v), 6) for v in model.fc3.bias.detach().cpu().tolist()],
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {out_json} ({os.path.getsize(out_json):,} bytes)")


if __name__ == "__main__":
    main()
