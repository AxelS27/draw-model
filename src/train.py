"""Multi-seed factorial trainer supporting CE, Label Smoothing, Focal Loss, Outlier Exposure, and (K+1) Reject."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.factory import build_model

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
CKPT_DIR = ROOT / "checkpoints"
RUNS_DIR = ROOT / "results" / "runs"


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        return -(((1.0 - pt) ** self.gamma) * log_pt).mean()


def augment_sketch_batch(bx: torch.Tensor) -> torch.Tensor:
    """Fast GPU-side sketch augmentation: random h-flip, affine (±10 deg, ±6% shift, 0.9-1.1 scale), and ink intensity jitter."""
    b = bx.shape[0]
    device = bx.device
    # Random horizontal flip per image (50%)
    flip_mask = torch.rand(b, 1, 1, 1, device=device) < 0.5
    bx = torch.where(flip_mask, torch.flip(bx, dims=[3]), bx)

    # Vectorized random affine per image on GPU
    angles = (torch.rand(b, device=device) * 20.0 - 10.0) * (np.pi / 180.0)
    scales = torch.rand(b, device=device) * 0.20 + 0.90  # [0.90, 1.10]
    tx = torch.rand(b, device=device) * 0.12 - 0.06     # [-0.06, +0.06]
    ty = torch.rand(b, device=device) * 0.12 - 0.06

    cos_a = torch.cos(angles) / scales
    sin_a = torch.sin(angles) / scales
    theta = torch.zeros(b, 2, 3, device=device, dtype=bx.dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, bx.size(), align_corners=False)
    bx = F.grid_sample(bx, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    # Mild ink intensity jitter (simulates thinner/thicker anti-aliased strokes across devices)
    gain = torch.rand(b, 1, 1, 1, device=device, dtype=bx.dtype) * 0.30 + 0.85
    return (bx * gain).clamp_(0.0, 1.0)


def eval_val_hpo(
    model: nn.Module,
    vh_x: np.ndarray,
    vh_y: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
    num_id_classes: int = 250,
) -> tuple[float, float]:
    model.eval()
    total_loss, correct = 0.0, 0
    n = len(vh_x)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            bx = torch.from_numpy(np.array(vh_x[i : i + batch_size])).unsqueeze(1).to(device, non_blocking=True).float() / 255.0
            by = torch.from_numpy(np.array(vh_y[i : i + batch_size])).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(bx)[:, :num_id_classes]
                total_loss += F.cross_entropy(logits, by, reduction="sum").item()
            correct += (logits.argmax(dim=1) == by).sum().item()
    return total_loss / n, correct / n


def train_one(
    model_name: str,
    loss_name: str,
    seed: int,
    epochs: int = 12,
    lr: float | None = None,
    weight_decay: float | None = None,
    batch_size: int | None = None,
    oe_weight: float = 0.2,
) -> Path:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    run_id = f"{model_name}_{loss_name}_seed{seed}"
    ckpt_path = CKPT_DIR / f"{run_id}.pt"
    log_path = RUNS_DIR / f"train_{run_id}.json"

    # Load HPO params if available
    hpo_path = RUNS_DIR / "hpo_best.json"
    hpo_params = {}
    if hpo_path.exists():
        hpo_all = json.loads(hpo_path.read_text(encoding="utf-8"))
        hpo_params = hpo_all.get(model_name, {}).get("best_params", {})

    lr = lr if lr is not None else float(hpo_params.get("lr", 1e-3))
    weight_decay = weight_decay if weight_decay is not None else float(hpo_params.get("weight_decay", 1e-2))
    batch_size = batch_size if batch_size is not None else int(hpo_params.get("batch_size", 256))

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_classes = 251 if loss_name == "reject" else 250
    model = build_model(model_name, num_classes=num_classes, in_channels=1, pretrained=False).to(device)

    tr_x = np.load(PROC_DIR / "train_x.npy")
    tr_y = np.load(PROC_DIR / "train_y.npy")
    vh_x = np.load(PROC_DIR / "val_hpo_x.npy")
    vh_y = np.load(PROC_DIR / "val_hpo_y.npy")
    ood_tr_x = np.load(PROC_DIR / "train_ood_scribbles.npy") if loss_name in {"oe", "reject"} else None

    if loss_name == "reject" and ood_tr_x is not None:
        tr_x = np.concatenate([tr_x, ood_tr_x], axis=0)
        tr_y = np.concatenate([tr_y, np.full(len(ood_tr_x), 250, dtype=np.int64)], axis=0)

    if loss_name == "ce" or loss_name == "oe" or loss_name == "reject":
        criterion = nn.CrossEntropyLoss()
    elif loss_name == "label_smoothing":
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    elif loss_name == "focal":
        criterion = FocalLoss(gamma=2.0)
    else:
        raise ValueError(f"Unknown loss_name: {loss_name}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    n_train = len(tr_x)
    rng = np.random.default_rng(seed)
    history = []
    best_val_nll = float("inf")
    t_start = time.perf_counter()

    print(
        f"[TRAIN] {run_id} | epochs={epochs} | bs={batch_size} | lr={lr:.2e} | wd={weight_decay:.2e} | n={n_train}",
        flush=True,
    )

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        perm = rng.permutation(n_train)
        running_loss = 0.0
        steps = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx = torch.from_numpy(tr_x[idx]).unsqueeze(1).to(device, non_blocking=True).float() / 255.0
            by = torch.from_numpy(tr_y[idx]).to(device, non_blocking=True)

            # Fast GPU-side sketch-safe augmentation (h-flip + mild affine + ink intensity)
            bx = augment_sketch_batch(bx)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                if loss_name == "oe" and ood_tr_x is not None:
                    n_id_b = len(bx)
                    ood_idx = rng.integers(0, len(ood_tr_x), size=min(32, n_id_b))
                    bx_ood = torch.from_numpy(ood_tr_x[ood_idx]).unsqueeze(1).to(device, non_blocking=True).float() / 255.0
                    # Single forward pass so BatchNorm running stats are not overwritten by an OOD-only batch
                    logits_all = model(torch.cat([bx, bx_ood], dim=0))
                    logits = logits_all[:n_id_b]
                    logits_ood = logits_all[n_id_b:]
                    loss = criterion(logits, by)
                    # Exact KL(Uniform || softmax(logits_ood)) >= 0
                    log_p_ood = F.log_softmax(logits_ood, dim=1)
                    loss_oe = -log_p_ood.mean() - float(np.log(num_classes))
                    loss = loss + oe_weight * loss_oe
                else:
                    logits = model(bx)
                    loss = criterion(logits, by)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            steps += 1

        scheduler.step()
        val_nll, val_acc = eval_val_hpo(model, vh_x, vh_y, device)
        ep_sec = time.perf_counter() - ep_t0

        rec = {
            "epoch": ep,
            "train_loss": round(running_loss / max(steps, 1), 4),
            "val_hpo_nll": round(val_nll, 4),
            "val_hpo_acc": round(val_acc, 4),
            "epoch_sec": round(ep_sec, 1),
        }
        history.append(rec)
        print(
            f"  ep {ep:02d}/{epochs:02d} | tr_loss={rec['train_loss']:.4f} | val_nll={val_nll:.4f} | val_acc={val_acc*100:.2f}% | {ep_sec:.1f}s",
            flush=True,
        )

        if val_nll < best_val_nll:
            best_val_nll = val_nll
            torch.save(
                {
                    "model_name": model_name,
                    "loss_name": loss_name,
                    "seed": seed,
                    "num_classes": num_classes,
                    "state_dict": model.state_dict(),
                    "best_val_hpo_nll": best_val_nll,
                    "best_val_hpo_acc": val_acc,
                    "hparams": {"lr": lr, "weight_decay": weight_decay, "batch_size": batch_size},
                },
                ckpt_path,
            )

    total_sec = time.perf_counter() - t_start
    log_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "model_name": model_name,
                "loss_name": loss_name,
                "seed": seed,
                "epochs": epochs,
                "hparams": {"lr": lr, "weight_decay": weight_decay, "batch_size": batch_size},
                "best_val_hpo_nll": best_val_nll,
                "total_sec": round(total_sec, 1),
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[DONE] {run_id} saved to {ckpt_path.name} (best val_nll={best_val_nll:.4f}, {total_sec/60:.1f} min)", flush=True)
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["yolov8n_cls", "mobilenetv3_large", "efficientnet_b0", "resnet18"])
    parser.add_argument("--loss", default="ce", choices=["ce", "label_smoothing", "focal", "oe", "reject"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()
    train_one(args.model, args.loss, args.seed, args.epochs, args.lr, args.weight_decay, args.batch_size)


if __name__ == "__main__":
    main()
