"""Disjoint Train-OOD and Test-OOD scribble generators + timestamp partial-stroke renderer."""
from __future__ import annotations

import cv2
import numpy as np


def render_strokes_to_64x64(
    drawing: list[list[list[int]]],
    image_size: int = 64,
    pad_px: int = 10,
    max_time_frac: float = 1.0,
) -> np.ndarray | None:
    """Render Quick, Draw! simplified/raw strokes onto an 800x500 canvas, then crop/resize to 64x64.

    Matches Draw It Right's server.py convention (white stroke on black background,
    boundingRect + pad=10, cv2.INTER_AREA).
    If `max_time_frac < 1.0`, slices strokes proportionally by timestamp (if present) or cumulative point count.
    """
    canvas = np.zeros((500, 800), dtype=np.uint8)
    # Simplified Quick, Draw! strokes are [x_list, y_list] in [0, 255]; raw strokes have [x, y, t].
    has_time = len(drawing) > 0 and len(drawing[0]) >= 3
    if max_time_frac < 1.0:
        if has_time:
            all_t = [t for s in drawing for t in s[2]]
            if not all_t:
                return None
            t_max = max(all_t) * max_time_frac
            sliced = []
            for s in drawing:
                xs, ys, ts = s[0], s[1], s[2]
                keep = [i for i, t in enumerate(ts) if t <= t_max]
                if keep:
                    sliced.append([[xs[i] for i in keep], [ys[i] for i in keep]])
            drawing = sliced
        else:
            total_pts = sum(len(s[0]) for s in drawing)
            limit = max(2, int(total_pts * max_time_frac))
            sliced, acc = [], 0
            for s in drawing:
                if acc >= limit:
                    break
                take = min(len(s[0]), limit - acc)
                sliced.append([s[0][:take], s[1][:take]])
                acc += take
            drawing = sliced

    if not drawing:
        return None

    # Center 255x255 QuickDraw coords inside 800x500 canvas with scale=1.6 (~408px)
    scale = 1.6
    ox, oy = (800 - int(255 * scale)) // 2, (500 - int(255 * scale)) // 2
    for stroke in drawing:
        xs, ys = stroke[0], stroke[1]
        if len(xs) == 1:
            pt = (int(ox + xs[0] * scale), int(oy + ys[0] * scale))
            cv2.circle(canvas, pt, 3, 255, -1, lineType=cv2.LINE_AA)
        elif len(xs) > 1:
            pts = np.array(
                [[int(ox + x * scale), int(oy + y * scale)] for x, y in zip(xs, ys)],
                dtype=np.int32,
            )
            cv2.polylines(canvas, [pts], False, 255, thickness=5, lineType=cv2.LINE_AA)

    bounds = cv2.findNonZero(canvas)
    if bounds is None:
        return None
    x, y, w, h = cv2.boundingRect(bounds)
    cropped = canvas[max(0, y - pad_px) : min(500, y + h + pad_px), max(0, x - pad_px) : min(800, x + w + pad_px)]
    return cv2.resize(cropped, (image_size, image_size), interpolation=cv2.INTER_AREA)


def generate_train_ood_scribbles(n: int, image_size: int = 64, seed: int = 42) -> np.ndarray:
    """Train-OOD family (used ONLY for Outlier Exposure / Reject Class): random Bezier curves + pixel noise."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, image_size, image_size), dtype=np.uint8)
    for i in range(n):
        img = np.zeros((image_size, image_size), dtype=np.uint8)
        if i % 4 == 0:
            # Sparse random pixel / Gaussian noise
            mask = rng.random((image_size, image_size)) < rng.uniform(0.03, 0.20)
            img[mask] = rng.integers(100, 256, size=int(mask.sum()), dtype=np.uint8)
        else:
            # Random cubic Bezier-like polylines
            n_curves = int(rng.integers(2, 8))
            for _ in range(n_curves):
                p = rng.integers(4, image_size - 4, size=(4, 2)).astype(np.float32)
                ts = np.linspace(0, 1, 24)[:, None]
                pts = (
                    ((1 - ts) ** 3) * p[0]
                    + 3 * ((1 - ts) ** 2) * ts * p[1]
                    + 3 * (1 - ts) * (ts ** 2) * p[2]
                    + (ts ** 3) * p[3]
                ).astype(np.int32)
                cv2.polylines(img, [pts], False, int(rng.integers(160, 256)), thickness=int(rng.integers(1, 3)), lineType=cv2.LINE_AA)
        out[i] = img
    return out


def generate_test_ood_scribbles(n: int, image_size: int = 64, seed: int = 999) -> np.ndarray:
    """Disjoint Test-OOD family: spirals, grids, alphanumeric text, and near-blank dot canvases."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, image_size, image_size), dtype=np.uint8)
    chars = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    for i in range(n):
        img = np.zeros((image_size, image_size), dtype=np.uint8)
        mode = i % 4
        if mode == 0:
            # Dense geometric spiral
            cx, cy = int(rng.integers(20, 44)), int(rng.integers(20, 44))
            thetas = np.linspace(0, rng.uniform(4 * np.pi, 10 * np.pi), 120)
            radii = np.linspace(2, 26, 120)
            pts = np.stack([cx + radii * np.cos(thetas), cy + radii * np.sin(thetas)], axis=1).astype(np.int32)
            cv2.polylines(img, [pts], False, 240, thickness=1, lineType=cv2.LINE_AA)
        elif mode == 1:
            # Repetitive grid / hatch lines
            step = int(rng.integers(6, 14))
            for k in range(4, image_size - 4, step):
                cv2.line(img, (k, 4), (k, image_size - 4), 220, 1, lineType=cv2.LINE_AA)
                cv2.line(img, (4, k), (image_size - 4, k), 220, 1, lineType=cv2.LINE_AA)
        elif mode == 2:
            # Random alphanumeric text
            text = "".join(rng.choice(chars, size=int(rng.integers(2, 5))))
            cv2.putText(img, text, (4, int(rng.integers(28, 52))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.5, 0.9), 255, 1, cv2.LINE_AA)
        else:
            # Near-blank / few dots
            for _ in range(int(rng.integers(1, 5))):
                cv2.circle(img, (int(rng.integers(8, 56)), int(rng.integers(8, 56))), int(rng.integers(1, 3)), 220, -1)
        out[i] = img
    return out
