"""
Step 1: Preprocess a single Kikuchi FluCam image.

Goal: suppress the heavy per-pixel camera noise and the smooth, non-uniform
background glow (saturated direct-beam spot + vignette-like falloff) so the
faint Kikuchi bands stand out, before we try any band-detection model.

Usage:
    python 01_preprocess.py "<path to one image>"

Outputs (written next to this script, in ../previews/):
    <stem>_00_original.png
    <stem>_01_background.png     estimated smooth background
    <stem>_02_flattened.png      original - background, renormalized
    <stem>_03_denoised.png       flattened + denoised
    <stem>_04_contrast.png       denoised + CLAHE contrast stretch  (final)
"""
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).parent
PREVIEW_DIR = SCRIPT_DIR.parent / "previews"
PREVIEW_DIR.mkdir(exist_ok=True)


def estimate_background(img: np.ndarray, sigma: float = 45.0) -> np.ndarray:
    """Smooth, large-scale illumination estimate (beam spot + vignette)."""
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)


def flatten(img: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Subtract background, then renormalize to 0-255."""
    flat = img.astype(np.float32) - background.astype(np.float32)
    flat -= flat.min()
    if flat.max() > 0:
        flat = flat / flat.max() * 255.0
    return flat.astype(np.uint8)


def denoise(img: np.ndarray) -> np.ndarray:
    """Non-local means denoising: strong on this sensor noise, keeps edges."""
    return cv2.fastNlMeansDenoising(img, h=12, templateWindowSize=7, searchWindowSize=21)


def enhance_contrast(img: np.ndarray) -> np.ndarray:
    """CLAHE: local contrast stretch so faint bands become visible everywhere,
    not just near the bright central spot."""
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(16, 16))
    return clahe.apply(img)


def process(path: Path) -> Path:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)

    background = estimate_background(img)
    flattened = flatten(img, background)
    denoised = denoise(flattened)
    final = enhance_contrast(denoised)

    stem = path.stem
    cv2.imwrite(str(PREVIEW_DIR / f"{stem}_00_original.png"), img)
    cv2.imwrite(str(PREVIEW_DIR / f"{stem}_01_background.png"), background)
    cv2.imwrite(str(PREVIEW_DIR / f"{stem}_02_flattened.png"), flattened)
    cv2.imwrite(str(PREVIEW_DIR / f"{stem}_03_denoised.png"), denoised)
    final_path = PREVIEW_DIR / f"{stem}_04_contrast.png"
    cv2.imwrite(str(final_path), final)

    print(f"Wrote previews for {stem} to {PREVIEW_DIR}")
    return final_path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    process(Path(sys.argv[1]))
