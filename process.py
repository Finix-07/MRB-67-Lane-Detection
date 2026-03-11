"""
preprocess.py — TuSimple Offline GT Generation
=================================================
Run this ONCE before training. Converts raw TuSimple JSON annotations into:
  1. Bezier control point GT   → bezier_gt.json
  2. Segmentation mask GT      → segGT/ directory (PNG files)
  3. Strip proposal GT         → strip_gt.json  (only if use_strip_proposals=True)

TuSimple JSON format (one dict per line):
  {
    "raw_file": "clips/0313-1/0/20.jpg",   ← 20th frame of the clip
    "lanes": [
       [x0, x1, ..., xN],                  ← x-coords per lane (-2 = no lane)
       ...
    ],
    "h_samples": [160, 170, 180, ..., 710]  ← y-coords (shared across all lanes)
  }

Kaggle-specific note:
  Kaggle TuSimple has train_set/ and test_set/ folders.
  test_set clips MUST be manually merged into train_set/clips/ before running this.
  (Do NOT overwrite — they have different clip names.)

Usage:
    python preprocess.py --root /path/to/tusimple --num_ctrl 4 --num_strips 72
    python preprocess.py --root /path/to/tusimple --num_ctrl 4 --split val

Output written to:
    <root>/bezier_labels/train_bezier.json
    <root>/bezier_labels/val_bezier.json
    <root>/segGT/<split>/<img_stem>.png
    <root>/strip_labels/train_strip.json     (if --gen_strip)
"""

import os
import json
import argparse
import numpy as np
import cv2
from pathlib import Path
from math import comb
from tqdm import tqdm
from typing import List, Tuple, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Constants — TuSimple native image dimensions
# ─────────────────────────────────────────────────────────────────────────────
ORIG_H = 720
ORIG_W = 1280
SEG_LINE_THICKNESS = 5   # pixels when rasterizing lane masks

# Official train/val split (no official val JSON — use 0601 as val)
TRAIN_JSONS = ["label_data_0313.json", "label_data_0531.json"]
VAL_JSONS   = ["label_data_0601.json"]


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Parse raw TuSimple JSON → list of lane polylines
# ─────────────────────────────────────────────────────────────────────────────

def parse_tusimple_json(json_path: str) -> List[dict]:
    """
    Parse one TuSimple label JSON file.
    Returns list of dicts:
      {
        "raw_file": str,
        "lanes": list of np.ndarray  shape [N, 2] (x, y) in pixel coords,
                 only valid points (x != -2) are kept,
                 sorted top-to-bottom (ascending y),
        "num_lanes": int
      }
    Lanes with fewer than 4 valid points are dropped (can't fit a cubic).
    """
    records = []
    with open(json_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ann = json.loads(line)

            raw_file = ann['raw_file']
            h_samples = np.array(ann['h_samples'], dtype=np.float32)
            parsed_lanes = []

            for lane_xs in ann['lanes']:
                xs = np.array(lane_xs, dtype=np.float32)
                # Filter out invalid points (x == -2)
                valid = xs != -2
                if valid.sum() < 4:
                    continue  # not enough points to fit any Bezier curve

                pts = np.stack([xs[valid], h_samples[valid]], axis=1)  # [N, 2]
                # Sort top-to-bottom (ascending y — image coordinates)
                pts = pts[np.argsort(pts[:, 1])]
                parsed_lanes.append(pts)

            records.append({
                "raw_file":  raw_file,
                "lanes":     parsed_lanes,
                "num_lanes": len(parsed_lanes),
            })
    return records


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Fit Bezier control points to a polyline (least squares)
# ─────────────────────────────────────────────────────────────────────────────

def fit_bezier_ctrl_pts(points_xy: np.ndarray, num_ctrl: int) -> Optional[np.ndarray]:
    """
    Least-squares fit of a Bezier curve to a polyline.

    Args:
        points_xy: [N, 2] pixel-coordinate lane points (x, y)
        num_ctrl:  number of control points (4=cubic, 5=quartic, 6=quintic)

    Returns:
        ctrl_pts: [num_ctrl, 2] fitted control points in pixel coordinates
                  Returns None if fitting fails numerically.
    """
    N = len(points_xy)
    if N < num_ctrl:
        return None

    degree = num_ctrl - 1

    # Arc-length parameterization (more stable than uniform t for real curves)
    diffs = np.diff(points_xy, axis=0)                      # [N-1, 2]
    dists = np.linalg.norm(diffs, axis=1)                   # [N-1]
    t = np.zeros(N, dtype=np.float64)
    t[1:] = np.cumsum(dists)
    total = t[-1]
    if total < 1e-6:
        return None
    t = t / total   # normalize to [0, 1]

    # Bernstein basis matrix [N, num_ctrl]
    B = np.zeros((N, num_ctrl), dtype=np.float64)
    for i in range(num_ctrl):
        coeff   = float(comb(degree, i))
        B[:, i] = coeff * (t ** i) * ((1.0 - t) ** (degree - i))

    # Least-squares solve: B @ ctrl ≈ points_xy
    # Use numpy lstsq (more numerically stable than normal equations for small N)
    ctrl, residuals, rank, _ = np.linalg.lstsq(B, points_xy, rcond=None)

    if rank < num_ctrl:
        return None   # degenerate fit

    return ctrl.astype(np.float32)   # [num_ctrl, 2]  in pixel coords


def normalize_ctrl_pts(ctrl_pts: np.ndarray, h: int, w: int) -> np.ndarray:
    """Normalize pixel-coordinate control points to [0, 1]."""
    norm = ctrl_pts.copy()
    norm[:, 0] /= w   # x
    norm[:, 1] /= h   # y
    return np.clip(norm, 0.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Rasterize lane mask for auxiliary segmentation GT
# ─────────────────────────────────────────────────────────────────────────────

def rasterize_seg_mask(lanes: List[np.ndarray], h: int = ORIG_H, w: int = ORIG_W,
                       thickness: int = SEG_LINE_THICKNESS) -> np.ndarray:
    """
    Draw lane polylines onto a binary mask.
    Returns uint8 mask [H, W] with values 0 or 255.
    """
    mask = np.zeros((h, w), dtype=np.uint8)
    for pts in lanes:
        # pts: [N, 2] float (x, y) — convert to int for cv2
        poly = pts.astype(np.int32)
        for i in range(len(poly) - 1):
            cv2.line(mask,
                     (poly[i, 0],   poly[i, 1]),
                     (poly[i+1, 0], poly[i+1, 1]),
                     color=255, thickness=thickness)
    return mask


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Generate strip proposal GT  (optional, CULane-style)
# ─────────────────────────────────────────────────────────────────────────────

def generate_strip_gt(lanes: List[np.ndarray], num_strips: int,
                      h: int = ORIG_H, w: int = ORIG_W) -> dict:
    """
    For each horizontal strip, determine which x-positions have a lane.

    Returns:
        conf:   [num_strips, W] binary float
        offset: [num_strips, W] float in [-0.5, 0.5] (sub-strip y offset)
    """
    conf   = np.zeros((num_strips, w), dtype=np.float32)
    offset = np.zeros((num_strips, w), dtype=np.float32)

    # Strip y-boundaries
    strip_h = h / num_strips
    strip_centers = (np.arange(num_strips) + 0.5) * strip_h  # [num_strips]

    for pts in lanes:
        if len(pts) < 2:
            continue
        xs, ys = pts[:, 0], pts[:, 1]

        for s in range(num_strips):
            y_center = strip_centers[s]
            y_lo     = s * strip_h
            y_hi     = (s + 1) * strip_h

            # Find points in this strip
            in_strip = (ys >= y_lo) & (ys < y_hi)
            if in_strip.sum() == 0:
                # Interpolate: find surrounding points
                before = ys < y_center
                after  = ys >= y_center
                if before.sum() == 0 or after.sum() == 0:
                    continue
                # Linear interpolation at strip center
                idx_b = np.where(before)[0][-1]
                idx_a = np.where(after)[0][0]
                y0, y1 = ys[idx_b], ys[idx_a]
                x0, x1 = xs[idx_b], xs[idx_a]
                if abs(y1 - y0) < 1e-3:
                    continue
                t    = (y_center - y0) / (y1 - y0)
                x_interp = x0 + t * (x1 - x0)
                y_interp = y_center
            else:
                x_interp = xs[in_strip].mean()
                y_interp = ys[in_strip].mean()

            x_idx = int(np.clip(round(x_interp), 0, w - 1))
            # Mark confidence
            conf[s, x_idx] = 1.0
            # y-offset: fractional position within strip
            offset[s, x_idx] = (y_interp - y_center) / strip_h

    return {"conf": conf, "offset": offset}


# ─────────────────────────────────────────────────────────────────────────────
# Step 5: Sort lanes left-to-right and pad/truncate to max_lanes
# ─────────────────────────────────────────────────────────────────────────────

def sort_and_assign_lanes(ctrl_pts_list: List[np.ndarray],
                          max_lanes: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sort fitted lanes left-to-right by their bottom x-coordinate.
    Pad with zeros to max_lanes. Return control points and existence mask.

    Returns:
        ctrl_pts: [max_lanes, num_ctrl, 2]  normalized [0,1] coords
        exist:    [max_lanes]               binary float
    """
    if len(ctrl_pts_list) == 0:
        num_ctrl = 4   # fallback, won't matter (exist=0)
        return (np.zeros((max_lanes, num_ctrl, 2), dtype=np.float32),
                np.zeros(max_lanes, dtype=np.float32))

    num_ctrl = ctrl_pts_list[0].shape[0]

    # Sort by x-position at bottom control point (last row = highest y = bottom)
    sort_key = lambda p: p[-1, 0]   # bottom x-coord
    ctrl_pts_list = sorted(ctrl_pts_list, key=sort_key)

    # Truncate to max_lanes if more detected
    ctrl_pts_list = ctrl_pts_list[:max_lanes]
    n = len(ctrl_pts_list)

    ctrl_arr  = np.zeros((max_lanes, num_ctrl, 2), dtype=np.float32)
    exist_arr = np.zeros(max_lanes, dtype=np.float32)

    for i, cp in enumerate(ctrl_pts_list):
        ctrl_arr[i]  = cp
        exist_arr[i] = 1.0

    return ctrl_arr, exist_arr


# ─────────────────────────────────────────────────────────────────────────────
# Master Preprocessing Function
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_split(root: str, json_files: List[str], split: str,
                     num_ctrl: int, max_lanes: int, num_strips: int,
                     gen_strip: bool, target_h: int, target_w: int):
    """
    Process one split (train or val).
    Writes:
      <root>/bezier_labels/<split>_bezier.json
      <root>/segGT/<split>/<img_stem>.png
      <root>/strip_labels/<split>_strip.json  (if gen_strip)
    """
    # Output directories
    bezier_dir = Path(root) / "bezier_labels"
    seg_dir    = Path(root) / "segGT" / split
    strip_dir  = Path(root) / "strip_labels"
    bezier_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)
    if gen_strip:
        strip_dir.mkdir(parents=True, exist_ok=True)

    # Load all records from all JSON files for this split
    all_records = []
    for jf in json_files:
        json_path = str(Path(root) / jf)
        if not os.path.exists(json_path):
            print(f"  [WARN] JSON not found: {json_path}")
            continue
        recs = parse_tusimple_json(json_path)
        all_records.extend(recs)
        print(f"  Loaded {len(recs):4d} records from {jf}")

    print(f"\n  Processing {len(all_records)} total records for split='{split}'...")

    bezier_out = []
    strip_out  = []
    n_skipped  = 0
    n_fit_fail = 0

    for rec in tqdm(all_records, desc=f"  [{split}]"):
        raw_file = rec['raw_file']
        lanes    = rec['lanes']

        # --- Fit Bezier control points for each lane ---
        fitted_ctrl_pts = []
        for pts_px in lanes:
            ctrl_px = fit_bezier_ctrl_pts(pts_px, num_ctrl)
            if ctrl_px is None:
                n_fit_fail += 1
                continue
            ctrl_norm = normalize_ctrl_pts(ctrl_px, ORIG_H, ORIG_W)
            fitted_ctrl_pts.append(ctrl_norm)

        # Assign lanes to slots
        ctrl_arr, exist_arr = sort_and_assign_lanes(fitted_ctrl_pts, max_lanes)

        # --- Rasterize segmentation mask (at original resolution) ---
        seg_mask = rasterize_seg_mask(lanes, ORIG_H, ORIG_W)

        # Resize seg mask to target resolution
        if (ORIG_H, ORIG_W) != (target_h, target_w):
            seg_mask = cv2.resize(seg_mask, (target_w, target_h),
                                  interpolation=cv2.INTER_NEAREST)

        # Save seg mask as PNG
        img_stem = raw_file.replace('/', '_').replace('.jpg', '')
        seg_path = str(seg_dir / f"{img_stem}.png")
        cv2.imwrite(seg_path, seg_mask)

        # --- Bezier GT record ---
        bezier_out.append({
            "raw_file":  raw_file,
            "ctrl_pts":  ctrl_arr.tolist(),   # [max_lanes, num_ctrl, 2]
            "exist":     exist_arr.tolist(),   # [max_lanes]
            "seg_mask":  str(Path("segGT") / split / f"{img_stem}.png"),
        })

        # --- Strip GT record (optional) ---
        if gen_strip:
            strip_data = generate_strip_gt(lanes, num_strips, ORIG_H, ORIG_W)
            strip_out.append({
                "raw_file":  raw_file,
                "conf":      strip_data["conf"].tolist(),    # [num_strips, W]
                "offset":    strip_data["offset"].tolist(),  # [num_strips, W]
            })

    # Write outputs
    bezier_out_path = str(bezier_dir / f"{split}_bezier.json")
    with open(bezier_out_path, 'w') as f:
        json.dump(bezier_out, f)
    print(f"\n  ✓ Wrote {len(bezier_out)} Bezier GT records → {bezier_out_path}")

    if gen_strip:
        strip_out_path = str(strip_dir / f"{split}_strip.json")
        with open(strip_out_path, 'w') as f:
            json.dump(strip_out, f)
        print(f"  ✓ Wrote {len(strip_out)} strip GT records → {strip_out_path}")

    print(f"  ✓ Wrote segmentation masks → {seg_dir}")
    print(f"  [Stats] fit_failures={n_fit_fail}  skipped={n_skipped}")

    return bezier_out_path


# ─────────────────────────────────────────────────────────────────────────────
# Validation: Sanity-check the generated GT
# ─────────────────────────────────────────────────────────────────────────────

def validate_bezier_gt(json_path: str, root: str, num_samples: int = 5):
    """
    Quick sanity check: load GT, visualize overlaid on the image.
    Saves debug images to <root>/debug_viz/
    """
    import random

    debug_dir = Path(root) / "debug_viz"
    debug_dir.mkdir(exist_ok=True)

    with open(json_path, 'r') as f:
        records = json.load(f)

    sample = random.sample(records, min(num_samples, len(records)))

    for rec in sample:
        img_path = str(Path(root) / rec['raw_file'])
        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path)
        H, W = img.shape[:2]

        ctrl_pts = np.array(rec['ctrl_pts'])  # [max_lanes, num_ctrl, 2]
        exist    = np.array(rec['exist'])      # [max_lanes]

        colors = [(0,255,0), (255,0,0), (0,0,255), (255,255,0), (0,255,255)]
        t_vals = np.linspace(0, 1, 50)

        for lane_idx in range(len(exist)):
            if exist[lane_idx] < 0.5:
                continue
            ctrl = ctrl_pts[lane_idx]         # [num_ctrl, 2]
            degree = len(ctrl) - 1
            color  = colors[lane_idx % len(colors)]

            # Evaluate Bezier curve
            pts = np.zeros((50, 2))
            for i, cp in enumerate(ctrl):
                coeff   = float(comb(degree, i))
                basis   = coeff * (t_vals ** i) * ((1 - t_vals) ** (degree - i))
                pts    += np.outer(basis, cp)

            # Denormalize
            pts[:, 0] *= W
            pts[:, 1] *= H
            pts = pts.astype(np.int32)

            for j in range(len(pts) - 1):
                cv2.line(img, tuple(pts[j]), tuple(pts[j+1]), color, 2)

            # Draw control points
            for cp in ctrl:
                px = int(cp[0] * W), int(cp[1] * H)
                cv2.circle(img, px, 5, (255, 255, 255), -1)

        stem    = rec['raw_file'].replace('/', '_').replace('.jpg', '')
        out_p   = str(debug_dir / f"{stem}_viz.jpg")
        cv2.imwrite(out_p, img)

    print(f"  ✓ Debug visualizations saved to {debug_dir}/")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="TuSimple GT Preprocessing Pipeline")
    parser.add_argument("--root",       type=str, required=True,
                        help="Path to TuSimple dataset root (train_set/ folder)")
    parser.add_argument("--num_ctrl",   type=int, default=4,
                        help="Number of Bezier control points (4=cubic)")
    parser.add_argument("--max_lanes",  type=int, default=5,
                        help="Max lane slots (TuSimple=5)")
    parser.add_argument("--num_strips", type=int, default=72,
                        help="Number of horizontal strips for strip GT")
    parser.add_argument("--target_h",  type=int, default=360,
                        help="Target image height after resize")
    parser.add_argument("--target_w",  type=int, default=640,
                        help="Target image width after resize")
    parser.add_argument("--gen_strip", action="store_true",
                        help="Generate strip proposal GT (optional)")
    parser.add_argument("--validate",  action="store_true",
                        help="Run sanity-check visualizations after processing")
    parser.add_argument("--split",     type=str, default="both",
                        choices=["train", "val", "both"],
                        help="Which split to process")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  TuSimple GT Preprocessing")
    print(f"  root       : {args.root}")
    print(f"  num_ctrl   : {args.num_ctrl}  (degree={args.num_ctrl-1} Bezier)")
    print(f"  max_lanes  : {args.max_lanes}")
    print(f"  target_res : {args.target_h}×{args.target_w}")
    print(f"  gen_strip  : {args.gen_strip}")
    print(f"{'='*60}\n")

    if args.split in ("train", "both"):
        print("─── Processing TRAIN split ───")
        train_path = preprocess_split(
            root=args.root, json_files=TRAIN_JSONS, split="train",
            num_ctrl=args.num_ctrl, max_lanes=args.max_lanes,
            num_strips=args.num_strips, gen_strip=args.gen_strip,
            target_h=args.target_h, target_w=args.target_w,
        )
        if args.validate:
            print("\n─── Validating TRAIN GT ───")
            validate_bezier_gt(train_path, args.root, num_samples=5)

    if args.split in ("val", "both"):
        print("\n─── Processing VAL split ───")
        val_path = preprocess_split(
            root=args.root, json_files=VAL_JSONS, split="val",
            num_ctrl=args.num_ctrl, max_lanes=args.max_lanes,
            num_strips=args.num_strips, gen_strip=args.gen_strip,
            target_h=args.target_h, target_w=args.target_w,
        )
        if args.validate:
            print("\n─── Validating VAL GT ───")
            validate_bezier_gt(val_path, args.root, num_samples=5)

    print("\n✓ Preprocessing complete.\n")


if __name__ == "__main__":
    main()