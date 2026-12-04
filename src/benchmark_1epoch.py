"""1-epoch timing & VRAM benchmark across all 4 stem-adapted 64x64 models on RTX 4060."""
from __future__ import annotations

import time
import torch
import torch.nn as nn

from src.models.factory import build_model


def benchmark_model(name: str, n_samples: int = 64_000, batch_size: int = 256, num_classes: int = 250) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(name, num_classes=num_classes, in_channels=1, pretrained=False).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    x = torch.randint(0, 255, (n_samples, 1, 64, 64), dtype=torch.uint8)
    y = torch.randint(0, num_classes, (n_samples,), dtype=torch.long)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss()

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    perm = torch.randperm(n_samples)
    for start in range(0, n_samples, batch_size):
        idx = perm[start : start + batch_size]
        bx = x[idx].to(device, non_blocking=True).float() / 255.0
        by = y[idx].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(bx)
            loss = criterion(logits, by)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0
    est_1m_sec = elapsed * (1_000_000 / n_samples)
    print(
        f"{name:18s} | params={params_m:5.2f}M | {n_samples} imgs={elapsed:5.2f}s | est 1M epoch={est_1m_sec:5.1f}s | VRAM={peak_mb:6.1f} MB",
        flush=True,
    )


if __name__ == "__main__":
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)
    for m in ["yolov8n_cls", "mobilenetv3_large", "efficientnet_b0", "resnet18"]:
        benchmark_model(m)
