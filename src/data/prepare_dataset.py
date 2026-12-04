"""Stream, render, and pack Quick, Draw! (250 ID x 5,000 + 95 Near-OOD x 500) + Disjoint Scribbles."""
from __future__ import annotations

import json
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from tqdm import tqdm

from src.data.scribbles import (
    generate_test_ood_scribbles,
    generate_train_ood_scribbles,
    render_strokes_to_64x64,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "processed" / "cache_classes"
PROC_DIR = DATA_DIR / "processed"

CATEGORIES_URL = "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
GCS_BASE = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"

ID_RECOGNIZED = 5000     # 4000 train + 250 val_hpo + 250 val_calib + 500 test_clean
ID_UNRECOGNIZED = 100    # For test_mixed natural proportion
OOD_RECOGNIZED = 500     # For Near-OOD test
PARTIAL_SAVE_PER_CLS = 20  # 20 * 250 = 5,000 stroke sequences saved for partial-sketch eval


def fetch_all_categories() -> list[str]:
    resp = requests.get(CATEGORIES_URL, timeout=30)
    resp.raise_for_status()
    cats = [line.strip() for line in resp.text.splitlines() if line.strip()]
    assert len(cats) == 345, f"Expected 345 QuickDraw categories, got {len(cats)}"
    return cats


def build_manifests() -> tuple[list[str], list[str], list[str]]:
    """Create deterministic 250 ID (0..99 game + 150 distractors) and 95 Near-OOD manifests."""
    game_100 = json.loads((DATA_DIR / "game_100_classes.json").read_text(encoding="utf-8"))
    all_345 = fetch_all_categories()
    game_set = set(game_100)
    remaining = [c for c in all_345 if c not in game_set]
    assert len(remaining) == 245, f"Expected 245 remaining classes, got {len(remaining)}"

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(remaining))
    distractors_150 = [remaining[i] for i in perm[:150]]
    ood_95 = [remaining[i] for i in perm[150:]]

    id_250 = game_100 + distractors_150
    (DATA_DIR / "classes_250_id.json").write_text(json.dumps(id_250, indent=2), encoding="utf-8")
    (DATA_DIR / "classes_95_ood.json").write_text(json.dumps(ood_95, indent=2), encoding="utf-8")
    return game_100, id_250, ood_95


def download_and_render_class(cls_name: str, is_id: bool) -> dict:
    """Stream .ndjson from GCS and render 64x64 uint8 arrays; cached per class."""
    safe_name = cls_name.replace(" ", "_")
    cache_path = CACHE_DIR / f"{'id' if is_id else 'ood'}_{safe_name}.npz"
    if cache_path.exists():
        return {"cls": cls_name, "path": cache_path, "cached": True}

    url = GCS_BASE + urllib.parse.quote(f"{cls_name}.ndjson")
    need_rec = ID_RECOGNIZED if is_id else OOD_RECOGNIZED
    need_unrec = ID_UNRECOGNIZED if is_id else 0

    rec_imgs: list[np.ndarray] = []
    unrec_imgs: list[np.ndarray] = []
    partial_strokes: list[list] = []

    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            item = json.loads(raw_line)
            recognized = bool(item.get("recognized", False))

            if recognized and len(rec_imgs) < need_rec:
                img = render_strokes_to_64x64(item["drawing"], image_size=64, pad_px=10)
                if img is not None:
                    # Save raw strokes for the first PARTIAL_SAVE_PER_CLS test_clean samples
                    idx_in_rec = len(rec_imgs)
                    if is_id and idx_in_rec >= 4500 and len(partial_strokes) < PARTIAL_SAVE_PER_CLS:
                        partial_strokes.append(item["drawing"])
                    rec_imgs.append(img)
            elif (not recognized) and len(unrec_imgs) < need_unrec:
                img = render_strokes_to_64x64(item["drawing"], image_size=64, pad_px=10)
                if img is not None:
                    unrec_imgs.append(img)

            if len(rec_imgs) >= need_rec and len(unrec_imgs) >= need_unrec:
                break

    rec_arr = np.stack(rec_imgs, axis=0) if rec_imgs else np.zeros((0, 64, 64), dtype=np.uint8)
    unrec_arr = np.stack(unrec_imgs, axis=0) if unrec_imgs else np.zeros((0, 64, 64), dtype=np.uint8)
    tmp_path = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_path,
        rec=rec_arr,
        unrec=unrec_arr,
        partial_strokes=np.array(partial_strokes, dtype=object),
    )
    tmp_path.replace(cache_path)
    return {"cls": cls_name, "path": cache_path, "cached": False}


def compute_objective_similarity_maps(id_250: list[str], ood_95: list[str]) -> None:
    """Compute pre-training visual-prototype similarity (16x16 downsampled average descriptor)
    to stratify Near-OOD Hard vs Easy and build hard_neg_map without circular model leakage.
    """
    id_protos = np.zeros((len(id_250), 256), dtype=np.float32)
    for i, cls_name in enumerate(id_250):
        npz = np.load(CACHE_DIR / f"id_{cls_name.replace(' ', '_')}.npz")
        # Use train slice only (first 1000 samples) -> 16x16 normalized average sketch prototype
        imgs = npz["rec"][:1000].astype(np.float32) / 255.0
        pooled = imgs.reshape(len(imgs), 16, 4, 16, 4).mean(axis=(2, 4)).mean(axis=0).ravel()
        norm = np.linalg.norm(pooled) + 1e-8
        id_protos[i] = pooled / norm

    # Hard negative map: for each of 250 ID classes, find closest different class among 100 game prompts
    game_protos = id_protos[:100]
    sim_id_to_game = id_protos @ game_protos.T
    hard_neg_map: dict[int, int] = {}
    for i in range(len(id_250)):
        row = sim_id_to_game[i].copy()
        if i < 100:
            row[i] = -1.0
        hard_neg_map[i] = int(np.argmax(row))
    (DATA_DIR / "hard_neg_map.json").write_text(json.dumps(hard_neg_map, indent=2), encoding="utf-8")

    # Near-OOD Hard (~30 closest) vs Easy (~65 furthest) based on max cosine similarity to ID prototypes
    ood_sims: list[tuple[str, int, float]] = []
    for j, cls_name in enumerate(ood_95):
        npz = np.load(CACHE_DIR / f"ood_{cls_name.replace(' ', '_')}.npz")
        imgs = npz["rec"].astype(np.float32) / 255.0
        pooled = imgs.reshape(len(imgs), 16, 4, 16, 4).mean(axis=(2, 4)).mean(axis=0).ravel()
        pooled /= np.linalg.norm(pooled) + 1e-8
        max_sim = float((id_protos @ pooled).max())
        ood_sims.append((cls_name, j, max_sim))

    ood_sims.sort(key=lambda x: x[2], reverse=True)
    hard_ood = [x[1] for x in ood_sims[:30]]
    easy_ood = [x[1] for x in ood_sims[30:]]
    (DATA_DIR / "near_ood_stratification.json").write_text(
        json.dumps(
            {
                "hard_indices": hard_ood,
                "easy_indices": easy_ood,
                "hard_classes": [ood_95[i] for i in hard_ood],
                "easy_classes": [ood_95[i] for i in easy_ood],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def pack_splits(id_250: list[str], ood_95: list[str]) -> None:
    """Pack cached per-class .npz files into fast .npy arrays for training and evaluation."""
    n_id = len(id_250)
    train_x = np.empty((n_id * 4000, 64, 64), dtype=np.uint8)
    train_y = np.empty(n_id * 4000, dtype=np.int64)
    val_hpo_x = np.empty((n_id * 250, 64, 64), dtype=np.uint8)
    val_hpo_y = np.empty(n_id * 250, dtype=np.int64)
    val_calib_x = np.empty((n_id * 250, 64, 64), dtype=np.uint8)
    val_calib_y = np.empty(n_id * 250, dtype=np.int64)
    test_clean_x = np.empty((n_id * 500, 64, 64), dtype=np.uint8)
    test_clean_y = np.empty(n_id * 500, dtype=np.int64)

    mixed_x_list, mixed_y_list = [], []
    partial_records = []

    for cls_idx, cls_name in enumerate(tqdm(id_250, desc="Packing ID splits")):
        npz = np.load(CACHE_DIR / f"id_{cls_name.replace(' ', '_')}.npz", allow_pickle=True)
        rec = npz["rec"]
        unrec = npz["unrec"]
        assert len(rec) >= 5000, f"Class {cls_name} only has {len(rec)} recognized samples"

        s_tr = cls_idx * 4000
        train_x[s_tr : s_tr + 4000] = rec[:4000]
        train_y[s_tr : s_tr + 4000] = cls_idx

        s_vh = cls_idx * 250
        val_hpo_x[s_vh : s_vh + 250] = rec[4000:4250]
        val_hpo_y[s_vh : s_vh + 250] = cls_idx

        val_calib_x[s_vh : s_vh + 250] = rec[4250:4500]
        val_calib_y[s_vh : s_vh + 250] = cls_idx

        s_te = cls_idx * 500
        test_clean_x[s_te : s_te + 500] = rec[4500:5000]
        test_clean_y[s_te : s_te + 500] = cls_idx

        # Mixed test: 400 recognized + up to 100 unrecognized per class
        mixed_x_list.append(rec[4500:4900])
        mixed_y_list.append(np.full(400, cls_idx, dtype=np.int64))
        if len(unrec) > 0:
            mixed_x_list.append(unrec[:100])
            mixed_y_list.append(np.full(len(unrec[:100]), cls_idx, dtype=np.int64))

        for st in npz["partial_strokes"]:
            partial_records.append({"label": cls_idx, "drawing": st})

    np.save(PROC_DIR / "train_x.npy", train_x)
    np.save(PROC_DIR / "train_y.npy", train_y)
    np.save(PROC_DIR / "val_hpo_x.npy", val_hpo_x)
    np.save(PROC_DIR / "val_hpo_y.npy", val_hpo_y)
    np.save(PROC_DIR / "val_calib_x.npy", val_calib_x)
    np.save(PROC_DIR / "val_calib_y.npy", val_calib_y)
    np.save(PROC_DIR / "test_clean_x.npy", test_clean_x)
    np.save(PROC_DIR / "test_clean_y.npy", test_clean_y)
    np.save(PROC_DIR / "test_mixed_x.npy", np.concatenate(mixed_x_list, axis=0))
    np.save(PROC_DIR / "test_mixed_y.npy", np.concatenate(mixed_y_list, axis=0))
    (PROC_DIR / "partial_test_strokes.json").write_text(json.dumps(partial_records), encoding="utf-8")

    # Pack Near-OOD
    ood_x = np.empty((len(ood_95) * OOD_RECOGNIZED, 64, 64), dtype=np.uint8)
    ood_y = np.empty(len(ood_95) * OOD_RECOGNIZED, dtype=np.int64)
    for j, cls_name in enumerate(tqdm(ood_95, desc="Packing Near-OOD")):
        npz = np.load(CACHE_DIR / f"ood_{cls_name.replace(' ', '_')}.npz")
        rec = npz["rec"][:OOD_RECOGNIZED]
        ood_x[j * OOD_RECOGNIZED : (j + 1) * OOD_RECOGNIZED] = rec
        ood_y[j * OOD_RECOGNIZED : (j + 1) * OOD_RECOGNIZED] = j
    np.save(PROC_DIR / "near_ood_x.npy", ood_x)
    np.save(PROC_DIR / "near_ood_y.npy", ood_y)

    # Disjoint Train-OOD & Test-OOD scribbles
    np.save(PROC_DIR / "train_ood_scribbles.npy", generate_train_ood_scribbles(20_000, seed=42))
    np.save(PROC_DIR / "test_ood_scribbles.npy", generate_test_ood_scribbles(10_000, seed=999))


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    _, id_250, ood_95 = build_manifests()
    tasks = [(c, True) for c in id_250] + [(c, False) for c in ood_95]

    print(f"Downloading & rendering {len(id_250)} ID classes + {len(ood_95)} Near-OOD classes...")
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(download_and_render_class, c, is_id) for c, is_id in tasks]
        for f in tqdm(as_completed(futures), total=len(futures), desc="Classes"):
            f.result()

    print("Computing objective pre-training similarity & Near-OOD stratification...")
    compute_objective_similarity_maps(id_250, ood_95)

    print("Packing final .npy splits & disjoint scribble sets...")
    pack_splits(id_250, ood_95)
    print("Dataset preparation complete!")


if __name__ == "__main__":
    main()
