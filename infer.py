"""Inference: predict one coupling x-coordinate per input image.

Ensemble mode (default) loads every ``seed_*/best.pt`` under ``--weights``,
runs each, and returns the median x-center.

Adaptive edge-mirror (default on): when the ensemble's median bbox is
touching an image edge, re-predict on a mirror-extended copy of the image
to give the detector more visual context past the truncation. Fraction of
mirror added depends on the bbox width (narrower bbox → more mirror, with
a 4% floor). Symmetric on both left and right edges.

Prints one integer per input image, in order, on stdout.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from utils import read_image_gray_to_3ch


class NoDetectionError(RuntimeError):
    """Raised when YOLO returns zero boxes for an image."""


# Edge-mirror triggers and adaptive fraction (winning recipe from sweep):
#   bbox_x2 / W >= EDGE_RATIO        -> right mirror
#   bbox_x1 / W <= 1 - EDGE_RATIO    -> left mirror
EDGE_RATIO = 0.98


def _adaptive_mirror_frac(bbox_w_ratio: float) -> float:
    """Fraction of image width to mirror based on bbox width ratio."""
    if bbox_w_ratio <= 0.25:
        return 0.10
    if bbox_w_ratio <= 0.35:
        return 0.06
    return 0.04          # covers 0.35-0.45 and floor for wider


def _top_box(boxes) -> tuple[float, float, float, float, float]:
    if boxes is None or len(boxes) == 0:
        raise NoDetectionError("model produced no detections")
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    best = int(np.argmax(conf))
    x1, y1, x2, y2 = xyxy[best]
    return float(x1), float(y1), float(x2), float(y2), float(conf[best])


def _predict_on_array(model, img_bgr: np.ndarray,
                      imgsz: int) -> tuple[list[float], float]:
    results = model.predict(img_bgr, imgsz=imgsz, conf=0.0, verbose=False)
    x1, y1, x2, y2, c = _top_box(results[0].boxes)
    return [x1, y1, x2, y2], c


def _ensemble_on_array(models, img_bgr: np.ndarray, imgsz: int) -> dict:
    boxes = []
    confs = []
    for m in models:
        box, c = _predict_on_array(m, img_bgr, imgsz)
        boxes.append(box); confs.append(c)
    cxs = [(b[0] + b[2]) / 2.0 for b in boxes]
    med_cx = float(np.median(cxs))
    med_x1 = float(np.median([b[0] for b in boxes]))
    med_x2 = float(np.median([b[2] for b in boxes]))
    # Rep box = the one whose cx is closest to the median.
    rep_idx = int(np.argmin([abs(c - med_cx) for c in cxs]))
    return {
        "median_cx": int(round(med_cx)),
        "median_x1": med_x1,
        "median_x2": med_x2,
        "rep_box": boxes[rep_idx],
        "rep_conf": confs[rep_idx],
        "all_boxes": boxes,
        "all_cx": cxs,
        "all_conf": confs,
        "mean_conf": float(np.mean(confs)),
    }


def predict_x(model, image_path: Path, imgsz: int,
              use_clahe: bool = False) -> tuple[int, dict]:
    """Single-model: no ensembling, no mirror. Returns (x_center, debug)."""
    img = read_image_gray_to_3ch(image_path, use_clahe=use_clahe)
    h, w = img.shape[:2]
    box, c = _predict_on_array(model, img, imgsz)
    x_center = int(round((box[0] + box[2]) / 2.0))
    return x_center, {"conf": c, "box": box,
                       "image_width": w, "image_height": h}


def predict_x_ensemble(models, image_path: Path, imgsz: int,
                       use_clahe: bool = False,
                       enable_adaptive_mirror: bool = True
                       ) -> tuple[int, dict]:
    """Multi-model + adaptive edge-mirror. Returns (median_x, debug).

    Debug includes ``mirror_applied`` ∈ {None, "left", "right"} and the
    baseline (pre-mirror) x for transparency.
    """
    img = read_image_gray_to_3ch(image_path, use_clahe=use_clahe)
    h, w = img.shape[:2]
    ens = _ensemble_on_array(models, img, imgsz)

    baseline_cx = ens["median_cx"]
    final_cx = baseline_cx
    final_rep_box = ens["rep_box"]
    final_mean_conf = ens["mean_conf"]
    mirror_applied = None
    mirror_frac = 0.0

    if enable_adaptive_mirror:
        right_trig = ens["median_x2"] / w >= EDGE_RATIO
        left_trig = ens["median_x1"] / w <= (1.0 - EDGE_RATIO)
        bbox_w_ratio = (ens["median_x2"] - ens["median_x1"]) / w

        if right_trig and not left_trig:
            frac = _adaptive_mirror_frac(bbox_w_ratio)
            n = max(1, int(round(frac * w)))
            mirror = np.fliplr(img[:, w - n: w])
            img_ext = np.concatenate([img, mirror], axis=1)
            ens_ext = _ensemble_on_array(models, img_ext, imgsz)
            # Coordinates in extended match originals for the [0, W] region.
            # Clip predicted cx back into the original image if it landed
            # inside the mirror tail.
            final_cx = min(ens_ext["median_cx"], w - 1)
            final_rep_box = ens_ext["rep_box"]
            final_mean_conf = ens_ext["mean_conf"]
            mirror_applied = "right"
            mirror_frac = frac

        elif left_trig and not right_trig:
            frac = _adaptive_mirror_frac(bbox_w_ratio)
            n = max(1, int(round(frac * w)))
            mirror = np.fliplr(img[:, 0: n])
            img_ext = np.concatenate([mirror, img], axis=1)
            ens_ext = _ensemble_on_array(models, img_ext, imgsz)
            # Shift back by n to map extended coords to original coords.
            final_cx = max(ens_ext["median_cx"] - n, 0)
            # Map bbox back too (may go slightly negative; clip at 0).
            rb = ens_ext["rep_box"]
            final_rep_box = [max(rb[0] - n, 0), rb[1],
                              max(rb[2] - n, 0), rb[3]]
            final_mean_conf = ens_ext["mean_conf"]
            mirror_applied = "left"
            mirror_frac = frac

        # If both triggers fire (bbox spans almost full image) we skip
        # mirror entirely — the coupling is visible and mirroring either
        # side would be guessing.

    debug = {
        "ensemble_size": len(models),
        "mirror_applied": mirror_applied,
        "mirror_frac": mirror_frac,
        "baseline_x": baseline_cx,
        "final_x": final_cx,
        "conf": final_mean_conf,
        "rep_conf": ens["rep_conf"],
        "box": final_rep_box,
        "per_model_x": ens["all_cx"],
        "per_model_conf": ens["all_conf"],
        "per_model_box": ens["all_boxes"],
        "image_width": w,
        "image_height": h,
    }
    return final_cx, debug


def save_debug_vis(image_path: Path, x_center: int, debug: dict,
                   out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        img = read_image_gray_to_3ch(image_path)
    x1, y1, x2, y2 = [int(v) for v in debug["box"]]
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    h = img.shape[0]
    cv2.line(img, (x_center, 0), (x_center, h), (0, 0, 255), 2)
    parts = [f"x={x_center}"]
    if debug.get("conf") is not None:
        parts.append(f"conf={debug['conf']:.3f}")
    if debug.get("mirror_applied"):
        parts.append(f"mirror-{debug['mirror_applied']}-"
                     f"{int(debug['mirror_frac'] * 100)}%")
    if "ensemble_size" in debug:
        parts.append(f"N={debug['ensemble_size']}")
    label = "  ".join(parts)
    cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 0, 255), 2)
    cv2.imwrite(str(out_dir / f"{Path(image_path).stem}_vis.jpg"), img)


def _load_models(weights_arg: Path):
    from ultralytics import YOLO
    if weights_arg.is_file():
        return [YOLO(str(weights_arg))], [str(weights_arg)]
    pts = sorted(weights_arg.glob("seed_*/best.pt"))
    if not pts:
        pts = sorted(weights_arg.glob("**/best.pt"))
    if not pts:
        raise SystemExit(f"no best.pt files under {weights_arg}")
    return [YOLO(str(p)) for p in pts], [str(p) for p in pts]


IMGSZ = 832  # inference resolution (matches the training recipe)


def main() -> None:
    # Weights dir is resolved relative to this script, so `./find_couplings`
    # works regardless of the caller's CWD.
    weights_dir = Path(__file__).resolve().parent / "models" / "production"
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--debug-save-vis", type=Path, default=None,
                    help="write an overlay image (bbox + x-line) per input "
                         "into this directory")
    args = ap.parse_args()

    if not weights_dir.exists():
        print(f"weights path not found: {weights_dir}", file=sys.stderr)
        sys.exit(2)

    models, source_paths = _load_models(weights_dir)
    print(f"[infer] loaded {len(models)} model(s):", file=sys.stderr)
    for p in source_paths:
        print(f"  - {p}", file=sys.stderr)

    for img_path in args.images:
        if len(models) == 1:
            x, debug = predict_x(models[0], img_path, IMGSZ)
        else:
            x, debug = predict_x_ensemble(models, img_path, IMGSZ)
        print(x)
        if args.debug_save_vis:
            save_debug_vis(img_path, x, debug, args.debug_save_vis)


if __name__ == "__main__":
    main()
