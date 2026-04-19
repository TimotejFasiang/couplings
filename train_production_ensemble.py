"""Train 5 production yolo11n models (seeds {42, 123, 7, 99, 31}) with the
B4 recipe on ALL 101 original images. Saves to models/production/seed_XX/best.pt.

No held-out val — we've already validated the recipe via 4-fold CV. Here
every model sees every training image.
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_single_model import YOLO_AUG_OVERRIDES, train_one


META = Path("data/processed_original/metadata.csv")
OUT_ROOT = Path("models/production")
FULL_SPLIT = Path("data/splits_original/all101.yaml")

SEEDS = [42, 123, 7, 99, 31]
BASE_AUG = {**YOLO_AUG_OVERRIDES, "cos_lr": True}


def _make_full_split() -> None:
    """Write an all-101 split yaml (train=val=all images). Val is ignored
    for our purposes but Ultralytics needs something there. Paths are
    stored relative to the project root for portability."""
    import pandas as pd
    df = pd.read_csv(META)
    # Stored paths are already relative; pass through as-is.
    all_paths = df["image_path"].tolist()
    payload = {
        "path": "data/processed_original",
        "train": all_paths,
        "val": all_paths,  # dummy — same as train; we won't use val metrics
        "nc": 1,
        "names": ["coupling"],
    }
    FULL_SPLIT.parent.mkdir(parents=True, exist_ok=True)
    FULL_SPLIT.write_text(yaml.safe_dump(payload, sort_keys=False))
    print(f"wrote {FULL_SPLIT} with {len(all_paths)} train images",
          file=sys.stderr)


def main() -> None:
    if not FULL_SPLIT.exists():
        _make_full_split()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        out = OUT_ROOT / f"seed_{seed}"
        weights = out / "best.pt"
        if weights.exists():
            print(f"[skip] {weights} exists", file=sys.stderr)
            continue
        print(f"\n=== training production seed={seed} ===", file=sys.stderr)
        train_one(
            split_yaml=FULL_SPLIT, output_dir=out,
            model_name="yolo11n.pt", metadata_csv=META,
            oversample_a=6.0, enable_bucket=True, max_bucket_mult=2.0,
            imgsz=832, epochs=200, batch=8, patience=30,
            workers=4, device="0", seed=seed,
            aug_overrides=BASE_AUG,
        )
    print("\n=== done; production weights: ===", file=sys.stderr)
    for seed in SEEDS:
        w = OUT_ROOT / f"seed_{seed}" / "best.pt"
        print(f"  {w}  exists={w.exists()}", file=sys.stderr)


if __name__ == "__main__":
    main()
