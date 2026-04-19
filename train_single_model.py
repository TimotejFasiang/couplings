"""Train a 1-class YOLO detector on coupling bboxes.

We build a staging directory with symlinked train/val images (and matching
label .txt files) so Ultralytics can consume standard
``images/<split> <-> labels/<split>`` layout. Training-side Location-A
oversampling and rare-bucket weighting are applied by creating repeated
symlinks (``<stem>__repN.<ext>``) rather than using a custom sampler.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd
import yaml

from utils import ensure_dir, read_image_gray_to_3ch, set_seed


# Conservative augmentation set; see the guide's "Augmentation strategy"
# section. Mosaic is effectively disabled.
YOLO_AUG_OVERRIDES = dict(
    mosaic=0.0,
    mixup=0.0,
    copy_paste=0.0,
    degrees=3.0,
    translate=0.08,
    scale=0.15,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,
    hsv_h=0.0,
    hsv_s=0.1,
    hsv_v=0.25,
    erasing=0.0,
)


def _compute_weights(meta: pd.DataFrame,
                     oversample_a: float,
                     enable_bucket: bool,
                     max_bucket_mult: float) -> dict[str, int]:
    """Return mapping ``image_path -> integer repetition count``."""
    loc_weight = meta["location"].map(
        lambda loc: oversample_a if loc == "location_a" else 1.0)

    if enable_bucket:
        counts = meta["leaf_bucket"].value_counts().to_dict()
        max_count = max(counts.values())
        bucket_mult = meta["leaf_bucket"].map(
            lambda b: min(max_bucket_mult, math.sqrt(max_count / counts[b])))
    else:
        bucket_mult = pd.Series([1.0] * len(meta), index=meta.index)

    final = (loc_weight * bucket_mult).round().astype(int).clip(lower=1)
    return dict(zip(meta["image_path"], final))


def _symlink(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def _write_clahe_copy(src: Path, dst: Path, clip: float, grid: int) -> None:
    """Apply CLAHE to src and write a 3-channel copy to dst."""
    ensure_dir(dst.parent)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    img = read_image_gray_to_3ch(src, use_clahe=True,
                                 clahe_clip=clip, clahe_grid=grid)
    cv2.imwrite(str(dst), img)


def _stage_split(image_paths: list[str],
                 labels_root: Path,
                 stage_root: Path,
                 split_name: str,
                 weights: dict[str, int] | None,
                 use_clahe: bool = False,
                 clahe_clip: float = 2.0,
                 clahe_grid: int = 8) -> int:
    """Materialize a split into stage_root/{images,labels}/<split_name>.
    Returns total count of staged (possibly repeated) samples.
    """
    img_dst_root = stage_root / "images" / split_name
    lbl_dst_root = stage_root / "labels" / split_name
    if img_dst_root.exists():
        shutil.rmtree(img_dst_root)
    if lbl_dst_root.exists():
        shutil.rmtree(lbl_dst_root)

    total = 0
    for p in image_paths:
        src_img = Path(p)
        rel_name = src_img.name
        stem = src_img.stem
        ext = src_img.suffix
        # Derive label by swapping the '/images/' component for '/labels/'.
        # convert_labelme.py guarantees this layout.
        src_lbl_str = str(src_img).replace("/images/", "/labels/")
        src_lbl = Path(src_lbl_str).with_suffix(".txt")

        reps = weights.get(p, 1) if weights else 1
        for r in range(reps):
            if reps == 1:
                img_name = rel_name
                lbl_name = f"{stem}.txt"
            else:
                img_name = f"{stem}__rep{r}{ext}"
                lbl_name = f"{stem}__rep{r}.txt"
            if use_clahe:
                # Write processed image so YOLO trains/validates on CLAHE
                # data. Force .jpg so decode always works.
                img_out = (img_dst_root / img_name).with_suffix(".jpg")
                _write_clahe_copy(src_img, img_out, clahe_clip, clahe_grid)
                _symlink(src_lbl, lbl_dst_root / lbl_name)
            else:
                _symlink(src_img, img_dst_root / img_name)
                _symlink(src_lbl, lbl_dst_root / lbl_name)
            total += 1
    return total


def _build_data_yaml(stage_root: Path) -> Path:
    yaml_path = stage_root / "data.yaml"
    yaml_path.write_text(yaml.safe_dump({
        "path": str(stage_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": ["coupling"],
    }, sort_keys=False))
    return yaml_path


def _bucket_counts(meta: pd.DataFrame, image_paths: list[str],
                   weights: dict[str, int] | None) -> dict:
    sub = meta[meta["image_path"].isin(image_paths)]
    raw = {
        "by_location": sub["location"].value_counts().to_dict(),
        "by_primary_case": sub["primary_case"].value_counts().to_dict(),
        "by_lighting": sub["lighting"].value_counts().to_dict(),
        "by_leaf_bucket": sub["leaf_bucket"].value_counts().to_dict(),
        "n_images": int(len(sub)),
    }
    if weights is not None:
        weighted = Counter()
        for _, row in sub.iterrows():
            w = weights.get(row["image_path"], 1)
            weighted["location::" + row["location"]] += w
            weighted["bucket::" + row["leaf_bucket"]] += w
        raw["weighted_totals"] = dict(weighted)
        raw["n_after_oversample"] = int(sum(weights.get(p, 1)
                                            for p in image_paths))
    return raw


def train_one(split_yaml: Path, output_dir: Path, model_name: str,
              metadata_csv: Path, oversample_a: float, enable_bucket: bool,
              max_bucket_mult: float, imgsz: int, epochs: int, batch: int,
              patience: int, workers: int, device: str, seed: int,
              use_clahe: bool = False, clahe_clip: float = 2.0,
              clahe_grid: int = 8,
              aug_overrides: dict | None = None) -> dict:
    from ultralytics import YOLO

    set_seed(seed)
    ensure_dir(output_dir)

    # Project root — used to resolve any relative paths found in the split
    # yaml or metadata.csv. Absolute paths are passed through unchanged.
    proj_root = Path(__file__).resolve().parent

    def _absolute(p: str) -> str:
        pp = Path(p)
        return str(pp) if pp.is_absolute() else str((proj_root / pp).resolve())

    split = yaml.safe_load(split_yaml.read_text())
    train_paths = [_absolute(p) for p in split["train"]]
    val_paths = [_absolute(p) for p in split["val"]]

    meta = pd.read_csv(metadata_csv)
    meta["image_path"] = meta["image_path"].map(_absolute)
    if "label_path" in meta.columns:
        meta["label_path"] = meta["label_path"].map(_absolute)
    train_meta = meta[meta["image_path"].isin(train_paths)]
    weights = _compute_weights(train_meta, oversample_a, enable_bucket,
                               max_bucket_mult)

    stage_root = output_dir / "stage"
    ensure_dir(stage_root)
    n_train = _stage_split(train_paths, Path(), stage_root, "train", weights,
                           use_clahe=use_clahe, clahe_clip=clahe_clip,
                           clahe_grid=clahe_grid)
    n_val = _stage_split(val_paths, Path(), stage_root, "val", None,
                         use_clahe=use_clahe, clahe_clip=clahe_clip,
                         clahe_grid=clahe_grid)
    data_yaml = _build_data_yaml(stage_root)

    t0 = time.time()
    model = YOLO(model_name)
    results = model.train(
        data=str(data_yaml),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        patience=patience,
        workers=workers,
        device=device,
        project=str(output_dir),
        name="run",
        exist_ok=True,
        seed=seed,
        deterministic=True,
        **(aug_overrides if aug_overrides is not None else YOLO_AUG_OVERRIDES),
    )
    elapsed = time.time() - t0

    # Ultralytics saves best.pt inside project/name/weights.
    run_dir = Path(results.save_dir) if hasattr(results, "save_dir") \
        else output_dir / "run"
    best = run_dir / "weights" / "best.pt"
    final_best = output_dir / "best.pt"
    if best.exists():
        shutil.copy2(best, final_best)

    summary = {
        "model": model_name,
        "split": str(split_yaml),
        "use_clahe": use_clahe,
        "clahe_clip": clahe_clip if use_clahe else None,
        "clahe_grid": clahe_grid if use_clahe else None,
        "train_samples_raw": len(train_paths),
        "train_samples_staged": n_train,
        "val_samples": n_val,
        "train_counts": _bucket_counts(meta, train_paths, weights),
        "val_counts": _bucket_counts(meta, val_paths, None),
        "elapsed_sec": round(elapsed, 1),
        "best_weights": str(final_best) if final_best.exists() else None,
        "run_dir": str(run_dir),
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, default=str))
    print(f"[done] {model_name} in {elapsed:.1f}s -> {final_best}",
          file=sys.stderr)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--benchmark-models", nargs="*", default=None,
                    help="If set, train each listed model into "
                         "<output>/<model_stem> and ignore --model.")
    ap.add_argument("--metadata", type=Path,
                    default=Path("data/processed_original/metadata.csv"))
    ap.add_argument("--oversample-location-a", type=float, default=6.0)
    ap.add_argument("--enable-bucket-weighting", action="store_true",
                    default=True)
    ap.add_argument("--disable-bucket-weighting", action="store_true")
    ap.add_argument("--max-bucket-multiplier", type=float, default=2.0)
    ap.add_argument("--imgsz", type=int, default=832)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-clahe", action="store_true")
    ap.add_argument("--clahe-clip-limit", type=float, default=2.0)
    ap.add_argument("--clahe-tile-grid-size", type=int, default=8)
    args = ap.parse_args()

    enable_bucket = args.enable_bucket_weighting and \
        not args.disable_bucket_weighting

    models = args.benchmark_models or [args.model]
    for m in models:
        stem = Path(m).stem
        out = args.output if len(models) == 1 else args.output / stem
        train_one(args.split, out, m, args.metadata,
                  args.oversample_location_a, enable_bucket,
                  args.max_bucket_multiplier, args.imgsz, args.epochs,
                  args.batch, args.patience, args.workers, args.device,
                  args.seed, args.use_clahe, args.clahe_clip_limit,
                  args.clahe_tile_grid_size)


if __name__ == "__main__":
    main()
