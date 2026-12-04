"""Sequential experiment runner: trains and immediately evaluates each (model, loss, seed) run, skipping completed ones."""
from __future__ import annotations

from pathlib import Path

from src.evaluate import evaluate_checkpoint
from src.train import CKPT_DIR, RUNS_DIR, train_one

# Priority queue: fastest high-signal comparisons first
EXPERIMENTS = [
    # 1. Outlier Exposure & Factorial on fastest model (yolov8n_cls)
    ("yolov8n_cls", "oe", 42, 12),
    ("yolov8n_cls", "label_smoothing", 42, 12),
    ("yolov8n_cls", "focal", 42, 12),
    ("yolov8n_cls", "reject", 42, 12),
    # 2. Cross-architecture comparison (CE, seed 42)
    ("resnet18", "ce", 42, 12),
    ("mobilenetv3_large", "ce", 42, 12),
    ("efficientnet_b0", "ce", 42, 12),
    # 3. Top-2 architecture OE comparison
    ("resnet18", "oe", 42, 12),
]


def main() -> None:
    for model_name, loss_name, seed, epochs in EXPERIMENTS:
        run_id = f"{model_name}_{loss_name}_seed{seed}"
        eval_path = RUNS_DIR / f"eval_{run_id}.json"
        ckpt_path = CKPT_DIR / f"{run_id}.pt"

        if eval_path.exists():
            print(f"[SKIP] {run_id} already evaluated ({eval_path.name})", flush=True)
            continue

        if not ckpt_path.exists():
            train_one(model_name, loss_name, seed, epochs=epochs)
        else:
            print(f"[RESUME] Using existing checkpoint {ckpt_path.name}", flush=True)

        evaluate_checkpoint(ckpt_path)

    print("All queued experiments completed!", flush=True)


if __name__ == "__main__":
    main()
