"""
Feature extraction script for handwriting dataset.

Extracts for each image in Dataset/{split}/{language}/{hand}/*.jpg:
  1. Slant histogram (9 bins)
  2. Stroke orientation (12 bins)
  3. Contour direction (16 bins)
  4. Contour-hinge (12x12 = 144 features)
  5. HOG with 9 orientations, 1x1 blocks, cells 32x64 (144 features)
  6. HOG with 9 orientations, 1x1 blocks, cells 64x64 (72 features)

Outputs:
  - features_all.csv (all splits combined, with metadata columns)
  - features_train.csv, features_val.csv, features_test.csv
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel
from skimage.feature import hog
from skimage.filters import threshold_otsu
from skimage.measure import find_contours
from skimage.morphology import skeletonize


HOG_IMG_HEIGHT = 128
HOG_IMG_WIDTH = 256


def _safe_normalize(hist: np.ndarray) -> np.ndarray:
    total = hist.sum()
    if total > 0:
        return hist / total
    return hist


def extract_slant_histogram(gray: np.ndarray, fg: np.ndarray, bins: int = 9) -> np.ndarray:
    """9-bin slant histogram over [0, 180) degrees weighted by gradient magnitude on ink regions."""
    inv = 255.0 - gray.astype(np.float32)
    gx = sobel(inv, axis=1)
    gy = sobel(inv, axis=0)
    mag = np.hypot(gx, gy)

    # Edge/stroke tangent is perpendicular to gradient
    angles = (np.arctan2(-gy, gx) + np.pi / 2.0) % np.pi
    mask = fg & (mag > 1e-6)
    if not np.any(mask):
        return np.zeros(bins, dtype=np.float32)

    hist, _ = np.histogram(
        angles[mask],
        bins=bins,
        range=(0.0, np.pi),
        weights=mag[mask],
    )
    return _safe_normalize(hist.astype(np.float32))


def extract_stroke_orientation(fg: np.ndarray, bins: int = 12) -> np.ndarray:
    """12-bin stroke orientation histogram over [0, 180) degrees along thinned strokes."""
    if not np.any(fg):
        return np.zeros(bins, dtype=np.float32)

    skel = skeletonize(fg)
    if not np.any(skel):
        skel = fg

    smooth_fg = gaussian_filter(fg.astype(np.float32), sigma=1.0)
    gx = sobel(smooth_fg, axis=1)
    gy = sobel(smooth_fg, axis=0)
    mag = np.hypot(gx, gy)

    # Stroke direction is perpendicular to intensity gradient of the smoothed mask
    angles = (np.arctan2(-gy, gx) + np.pi / 2.0) % np.pi
    mask = skel & (mag > 1e-6)
    if not np.any(mask):
        mask = skel

    hist, _ = np.histogram(
        angles[mask],
        bins=bins,
        range=(0.0, np.pi),
    )
    return _safe_normalize(hist.astype(np.float32))


def extract_contour_features(
    fg: np.ndarray,
    dir_bins: int = 16,
    hinge_bins: int = 12,
    hinge_step: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract:
      - contour direction histogram (16 bins over [0, pi))
      - contour-hinge 2D joint histogram (12x12 = 144 over [0, 2*pi) x [0, 2*pi))
    """
    dir_hist = np.zeros(dir_bins, dtype=np.float32)
    hinge_hist = np.zeros((hinge_bins, hinge_bins), dtype=np.float32)

    if not np.any(fg):
        return dir_hist, hinge_hist.ravel()

    contours = find_contours(fg.astype(np.float32), 0.5)
    bin_scale_dir = dir_bins / np.pi
    bin_scale_hinge = hinge_bins / (2.0 * np.pi)

    for contour in contours:
        n_pts = len(contour)
        if n_pts < 2:
            continue

        # Contour direction (undirected segments)
        dy = contour[1:, 0] - contour[:-1, 0]
        dx = contour[1:, 1] - contour[:-1, 1]
        ds = np.hypot(dy, dx)
        valid = ds > 1e-6
        if np.any(valid):
            angles = np.arctan2(-dy[valid], dx[valid]) % np.pi
            idx = np.clip((angles * bin_scale_dir).astype(np.int32), 0, dir_bins - 1)
            np.add.at(dir_hist, idx, ds[valid])

        # Contour-hinge (two legs of length `hinge_step` along contour)
        if n_pts >= 2 * hinge_step + 1:
            p_prev = contour[:-2 * hinge_step]
            p_curr = contour[hinge_step:-hinge_step]
            p_next = contour[2 * hinge_step:]

            dy1 = p_prev[:, 0] - p_curr[:, 0]
            dx1 = p_prev[:, 1] - p_curr[:, 1]
            dy2 = p_next[:, 0] - p_curr[:, 0]
            dx2 = p_next[:, 1] - p_curr[:, 1]

            phi1 = np.arctan2(-dy1, dx1) % (2.0 * np.pi)
            phi2 = np.arctan2(-dy2, dx2) % (2.0 * np.pi)

            b1 = np.clip((phi1 * bin_scale_hinge).astype(np.int32), 0, hinge_bins - 1)
            b2 = np.clip((phi2 * bin_scale_hinge).astype(np.int32), 0, hinge_bins - 1)
            np.add.at(hinge_hist, (b1, b2), 1.0)

    dir_hist = _safe_normalize(dir_hist)
    hinge_hist = _safe_normalize(hinge_hist.ravel())
    return dir_hist, hinge_hist


def extract_hog_features(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Resize image to 128x256 and extract HOG with 9 orientations, 1x1 blocks:
      - cells 32x64 -> 4x4x9 = 144 features
      - cells 64x64 -> 2x4x9 = 72 features
    """
    pil_img = Image.fromarray(gray).resize(
        (HOG_IMG_WIDTH, HOG_IMG_HEIGHT), resample=Image.BILINEAR
    )
    resized = np.asarray(pil_img, dtype=np.float32)

    hog_32x64 = hog(
        resized,
        orientations=9,
        pixels_per_cell=(32, 64),
        cells_per_block=(1, 1),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    hog_64x64 = hog(
        resized,
        orientations=9,
        pixels_per_cell=(64, 64),
        cells_per_block=(1, 1),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    return hog_32x64, hog_64x64


def process_image(args: tuple[str, str]) -> dict:
    img_path_str, dataset_root_str = args
    img_path = Path(img_path_str)
    rel = img_path.relative_to(dataset_root_str)
    # Expected: {split}/{language}/{hand}/{filename}
    parts = rel.parts
    split = parts[0] if len(parts) > 0 else ""
    language = parts[1] if len(parts) > 1 else ""
    hand = parts[2] if len(parts) > 2 else ""
    filename = img_path.name
    writer_id = filename.split("_")[0]

    gray = np.asarray(Image.open(img_path).convert("L"), dtype=np.uint8)
    if gray.min() < gray.max():
        thresh = threshold_otsu(gray)
        fg = gray < thresh
    else:
        fg = np.zeros_like(gray, dtype=bool)

    slant = extract_slant_histogram(gray, fg, bins=9)
    stroke_orient = extract_stroke_orientation(fg, bins=12)
    contour_dir, contour_hinge = extract_contour_features(fg, dir_bins=16, hinge_bins=12)
    hog_32x64, hog_64x64 = extract_hog_features(gray)

    features = np.concatenate(
        [slant, stroke_orient, contour_dir, contour_hinge, hog_32x64, hog_64x64]
    )

    return {
        "split": split,
        "language": language,
        "label": hand,
        "writer_id": writer_id,
        "filename": filename,
        "filepath": str(rel).replace("\\", "/"),
        "features": features,
    }


def build_feature_names() -> list[str]:
    names = []
    names.extend([f"slant_{i}" for i in range(9)])
    names.extend([f"stroke_orient_{i}" for i in range(12)])
    names.extend([f"contour_dir_{i}" for i in range(16)])
    names.extend([f"contour_hinge_{r}_{c}" for r in range(12) for c in range(12)])
    names.extend([f"hog_32x64_{i}" for i in range(144)])
    names.extend([f"hog_64x64_{i}" for i in range(72)])
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract handwriting features from Dataset.")
    parser.add_argument("--dataset", type=str, default="Dataset", help="Path to Dataset root.")
    parser.add_argument("--output-dir", type=str, default="features", help="Directory to save CSVs.")
    parser.add_argument("--workers", type=int, default=8, help="Number of worker processes.")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of images (for testing).")
    args = parser.parse_args()

    dataset_root = Path(args.dataset).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(dataset_root.rglob("*.jpg"))
    if args.limit > 0:
        image_paths = image_paths[: args.limit]

    print(f"Found {len(image_paths)} images in {dataset_root}")
    t0 = time.perf_counter()

    tasks = [(str(p), str(dataset_root)) for p in image_paths]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(process_image, tasks, chunksize=32))
    else:
        results = [process_image(t) for t in tasks]

    elapsed = time.perf_counter() - t0
    print(f"Extracted features for {len(results)} images in {elapsed:.2f}s")

    feature_names = build_feature_names()
    feat_matrix = np.vstack([r["features"] for r in results])
    meta_df = pd.DataFrame(
        [
            {
                "split": r["split"],
                "language": r["language"],
                "label": r["label"],
                "writer_id": r["writer_id"],
                "filename": r["filename"],
                "filepath": r["filepath"],
            }
            for r in results
        ]
    )
    feat_df = pd.DataFrame(feat_matrix, columns=feature_names)
    full_df = pd.concat([meta_df, feat_df], axis=1)

    nan_count = int(full_df[feature_names].isna().sum().sum())
    print(f"Feature matrix shape: {feat_matrix.shape}, NaNs: {nan_count}")

    all_path = output_dir / "features_all.csv"
    full_df.to_csv(all_path, index=False)
    print(f"Saved {all_path}")

    for split_name, split_df in full_df.groupby("split"):
        split_path = output_dir / f"features_{split_name}.csv"
        split_df.to_csv(split_path, index=False)
        print(f"Saved {split_path} ({len(split_df)} rows)")


if __name__ == "__main__":
    main()
