"""Detect the central CBED disk in Kikuchi diffraction pattern images.

Pipeline
--------
1. Convert to float64 grayscale
2. Gaussian blur (sigma=2) to suppress shot noise
3. Threshold at 97% of the 99th percentile intensity to isolate the
   near-saturated disk core, ignoring the grey halo and Kikuchi bands
4. Label connected components, select the largest blob
5. Fill holes and compute the centroid and radius from blob area

Based on the find_disk() approach from find_centers.py, which uses
scipy.ndimage for blob segmentation. This produces tight, accurate
detection of the inner bright disk even in the presence of heavy
Kikuchi band bloom.

Usage
-----
    from detect_disk import detect_disk, process_directory

    # Single image
    result = detect_disk("path/to/image.png")
    print(result)  # {"cx": ..., "cy": ..., "radius": ..., "method": ...}

    # Batch
    results = process_directory("data/processed/known/kikuchi/full")
"""

from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi


def _to_uint8(img: np.ndarray) -> np.ndarray:
    """Normalise any grayscale image to 0-255 uint8."""
    if img.dtype == np.uint8:
        return img
    lo, hi = img.min(), img.max()
    if hi == lo:
        return np.zeros_like(img, dtype=np.uint8)
    return ((img.astype(np.float64) - lo) / (hi - lo) * 255).astype(np.uint8)


def find_disk(img):
    """Centre (x, y) and radius of the bright central disk.

    Applies a light Gaussian blur, thresholds at 97% of the 99th
    percentile intensity to isolate the near-saturated core, finds
    the largest connected component, fills holes, and computes the
    centroid and radius from the blob area.

    Adapted from find_centers.py (Rosa E. Diaz / Roy D. Pena).

    Parameters
    ----------
    img : np.ndarray
        Grayscale image as float64.

    Returns
    -------
    centre : np.ndarray of shape (2,) – [cx, cy] in pixel coordinates.
    radius : float – disk radius in pixels.
    """
    sm = ndi.gaussian_filter(img, 2)
    mask = sm >= np.percentile(sm, 99.0) * 0.97
    lab, n = ndi.label(mask)
    if n == 0:
        return np.array([img.shape[1] / 2, img.shape[0] / 2]), 20.0
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    blob = lab == (np.argmax(sizes) + 1)
    blob = ndi.binary_fill_holes(blob)
    cy, cx = ndi.center_of_mass(blob)
    r = np.sqrt(blob.sum() / np.pi)
    return np.array([cx, cy]), r


def detect_disk(
    image_path,
    *,
    debug=False,
):
    """Detect the central CBED disk and return its centre and radius.

    Uses blob segmentation with a high intensity threshold (97% of the
    99th percentile) to isolate the near-saturated disk core. This is
    robust to Kikuchi band bloom and grey halos because those features
    never reach near-saturation intensity.

    Parameters
    ----------
    image_path : str or Path
        Path to a grayscale image (PNG, TIF, etc.).
    debug : bool
        If True, return the binary blob mask in the dict.

    Returns
    -------
    dict with keys:
        cx, cy    : float  - disk centre in pixel coordinates
        radius    : float  - disk radius in pixels
        method    : str    - "blob"
        filename  : str    - stem of the input file
        (if debug) mask : np.ndarray – the binary blob used for detection
    """
    path = Path(image_path)
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Cannot read image: {path}")

    # Convert to float64 grayscale
    if raw.ndim == 3:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    else:
        gray = raw
    img = gray.astype(np.float64)

    centre, radius = find_disk(img)

    result = {
        "cx": float(centre[0]),
        "cy": float(centre[1]),
        "radius": float(radius),
        "method": "blob",
        "filename": path.stem,
    }

    if debug:
        sm = ndi.gaussian_filter(img, 2)
        mask = sm >= np.percentile(sm, 99.0) * 0.97
        lab, n = ndi.label(mask)
        if n > 0:
            sizes = ndi.sum(mask, lab, range(1, n + 1))
            blob = lab == (np.argmax(sizes) + 1)
            blob = ndi.binary_fill_holes(blob)
            result["mask"] = blob.astype(np.uint8) * 255

    return result


def process_directory(directory, pattern="*.png", **kwargs):
    """Run detect_disk on every image in a directory.

    Parameters
    ----------
    directory : str or Path
        Path to folder of images.
    pattern : str
        Glob pattern for image files.
    **kwargs
        Forwarded to detect_disk.

    Returns
    -------
    list of result dicts, sorted by filename.
    """
    directory = Path(directory)
    results = []
    for img_path in sorted(directory.glob(pattern)):
        try:
            result = detect_disk(img_path, **kwargs)
            results.append(result)
            print(
                f"  OK  {img_path.name}  ->  "
                f"centre=({result['cx']:.1f}, {result['cy']:.1f})  "
                f"r={result['radius']:.1f}  [{result['method']}]"
            )
        except Exception as exc:
            print(f"  FAIL  {img_path.name}: {exc}")
            results.append({"filename": img_path.stem, "error": str(exc)})
    return results


def save_annotated(image_path, output_path, result):
    """Save a copy of the image with the detected circle drawn on it.

    Parameters
    ----------
    image_path : str or Path
        Original image file.
    output_path : str or Path
        Where to write the annotated image.
    result : dict
        Dict returned by detect_disk (must have cx, cy, radius).
    """
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw.ndim == 2:
        gray8 = _to_uint8(raw)
    else:
        gray8 = _to_uint8(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY))
    vis = cv2.cvtColor(gray8, cv2.COLOR_GRAY2BGR)

    cx, cy, r = int(result["cx"]), int(result["cy"]), int(result["radius"])
    cv2.circle(vis, (cx, cy), r, (0, 255, 0), 2)    # green circle
    cv2.circle(vis, (cx, cy), 3, (0, 0, 255), -1)    # red centre dot

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), vis)


if __name__ == "__main__":
    import csv
    import sys

    script_dir = Path(__file__).resolve().parent

    # Default to the processed known kikuchi full images
    target = (
        sys.argv[1]
        if len(sys.argv) > 1
        else str(script_dir.parent / "data" / "processed" / "known" / "kikuchi" / "full")
    )
    target = Path(target)

    if target.is_dir():
        print(f"Processing directory: {target}\n")
        results = process_directory(target)
        succeeded = [r for r in results if "error" not in r]

        # --- Save results.csv ---
        csv_path = script_dir / "results.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["filename", "cx", "cy", "radius", "method"]
            )
            writer.writeheader()
            for r in succeeded:
                writer.writerow({
                    "filename": r["filename"],
                    "cx": f"{r['cx']:.2f}",
                    "cy": f"{r['cy']:.2f}",
                    "radius": f"{r['radius']:.2f}",
                    "method": r["method"],
                })
        print(f"\nResults saved to: {csv_path}")

        # --- Save annotated overlay images ---
        annotated_dir = script_dir / "annotated"
        annotated_dir.mkdir(parents=True, exist_ok=True)
        for r in succeeded:
            # Reconstruct the original image path from the directory
            img_path = target / (r["filename"] + ".png")
            if not img_path.exists():
                # Try other extensions
                for ext in (".tif", ".tiff", ".jpg", ".jpeg"):
                    candidate = target / (r["filename"] + ext)
                    if candidate.exists():
                        img_path = candidate
                        break
            if img_path.exists():
                out_path = annotated_dir / (r["filename"] + "_annotated.png")
                save_annotated(img_path, out_path, r)
        print(f"Annotated images saved to: {annotated_dir}")

        print(
            f"\n{len(succeeded)}/{len(results)} images processed successfully"
        )

    elif target.is_file():
        result = detect_disk(target, debug=True)
        for k, v in result.items():
            if isinstance(v, np.ndarray):
                print(f"  {k}: ndarray {v.shape} {v.dtype}")
            else:
                print(f"  {k}: {v}")

        # Save single annotated image next to the script
        annotated_dir = script_dir / "annotated"
        annotated_dir.mkdir(parents=True, exist_ok=True)
        out_path = annotated_dir / (result["filename"] + "_annotated.png")
        save_annotated(target, out_path, result)
        print(f"\nAnnotated image saved to: {out_path}")

    else:
        print(f"Path not found: {target}")
