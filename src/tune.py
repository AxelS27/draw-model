"""Optuna hyperparameter tuning strictly on train subset (50x1000) -> val_hpo (no val_calib leakage)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import optuna
import torch
import torch.nn as nn

from src.models.factory import build_model

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
OUT_PATH = ROOT / "results" / "runs" / "hpo_best.json"


def load_hpo_subset(n_classes: int = 50, train_per_cls: int = 1000):
    """Load deterministic subset of train (first n_classes, train_per_cls each) and matching val_hpo."""
    tr_x = np.load(PROC_DIR / "train_x.npy", mmap_mode="r")
    tr_y = np.load(PROC_DIR / "train_y.npy", mmap_mode="r")
    vh_x = np.load(PROC_DIR / "val_hpo_x.npy", mmap_mode="r")
    vh_y = np.load(PROC_DIR / "val_hpo_y.npy", mmap_mode="r")

    sub_tr_x = np.empty((n_classes * train_per_cls, 64, 64), dtype=np.uint8)
    sub_tr_y = np.empty(n_classes * train_per_cls, dtype=np.int64)
    for c in range(n_classes):
        src_start = c * 4000
        dst_start = c * train_per_cls
        sub_tr_x[dst_start : dst_start + train_per_cls] = tr_x[src_start : src_start + train_per_cls]
        sub_tr_y[dst_start : dst_start + train_per_cls] = c

    val_end = n_classes * 250
    sub_vh_x = np.array(vh_x[:val_end], copy=True)
    sub_vh_y = np.array(vh_y[:val_end], copy=True)
    return (
        torch.from_numpy(sub_tr_x).unsqueeze(1),
        torch.from_numpy(sub_tr_y),
        torch.from_numpy(sub_vh_x).unsqueeze(1),
        torch.from_numpy(sub_vh_y),
    )


def eval_nll_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor, device: torch.device, batch_size: int = 512) -> tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            bx = x[i : i + batch_size].to(device, non_blocking=True).float() / 255.0
            by = y[i : i + batch_size].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(bx)
                total_loss += criterion(logits, by).item()
            correct += (logits.argmax(dim=1) == by).sum().item()
    return total_loss / len(x), correct / len(x)


def tune_model(
    model_name: str,
    tr_x: torch.Tensor,
    tr_y: torch.Tensor,
    vh_x: torch.Tensor,
    vh_y: torch.Tensor,
    n_classes: int = 50,
    n_trials: int = 8,
    epochs: int = 6,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def objective(trial: optuna.Trial) -> float:
        torch.manual_seed(42 + trial.number)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        lr = trial.suggest_float("lr", 3e-4, 5e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-4, 3e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [128, 256])

        model = build_model(model_name, num_classes=n_classes, in_channels=1, pretrained=False).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        criterion = nn.CrossEntropyLoss()

        best_nll = float("inf")
        n_train = len(tr_x)
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_train)
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                bx = tr_x[idx].to(device, non_blocking=True).float() / 255.0
                by = tr_y[idx].to(device, non_blocking=True)
                # Lightweight sketch-safe augmentation: random horizontal flip (50%)
                if torch.rand(1).item() < 0.5:
                    bx = torch.flip(bx, dims=[3])
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    loss = criterion(model(bx), by)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()

            val_nll, val_acc = eval_nll_acc(model, vh_x, vh_y, device)
            best_nll = min(best_nll, val_nll)
            trial.report(val_nll, ep)
            if trial.should_prune():
                print(f"  [{model_name}] trial {trial.number + 1}/{n_trials} PRUNED at ep {ep + 1} (NLL={val_nll:.4f})", flush=True)
                raise optuna.TrialPruned()

        trial.set_user_attr("val_acc", val_acc)
        print(
            f"  [{model_name}] trial {trial.number + 1}/{n_trials} | NLL={best_nll:.4f} | Acc={val_acc*100:.2f}% | lr={lr:.2e} wd={weight_decay:.2e} bs={batch_size}",
            flush=True,
        )
        return best_nll

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=2),
    )
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials)
    elapsed = time.perf_counter() - t0
    best = study.best_trial
    result = {
        "best_params": best.params,
        "best_val_nll": float(best.value),
        "best_val_acc": float(best.user_attrs.get("val_acc", 0.0)),
        "elapsed_sec": round(elapsed, 1),
        "n_trials": n_trials,
    }
    print(
        f"[HPO] {model_name:18s} | NLL={result['best_val_nll']:.4f} | Acc={result['best_val_acc']*100:.2f}% | "
        f"params={result['best_params']} | {elapsed:.1f}s",
        flush=True,
    )
    return result


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tr_x, tr_y, vh_x, vh_y = load_hpo_subset(n_classes=50, train_per_cls=1000)
    print(f"Loaded HPO subset: train={tuple(tr_x.shape)}, val_hpo={tuple(vh_x.shape)}", flush=True)

    results = {}
    if OUT_PATH.exists():
        results = json.loads(OUT_PATH.read_text(encoding="utf-8"))

    for model_name in ["yolov8n_cls", "mobilenetv3_large", "efficientnet_b0", "resnet18"]:
        if model_name in results:
            print(f"[HPO] Skipping {model_name} (already cached in {OUT_PATH.name})", flush=True)
            continue
        results[model_name] = tune_model(model_name, tr_x, tr_y, vh_x, vh_y, n_classes=50, n_trials=6, epochs=6)
        OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Saved HPO results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
