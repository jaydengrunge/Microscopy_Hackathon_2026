"""
Step 3: Extract Kikuchi band edges as geometric vectors (line segments).

First attempt here was the continuous Radon transform -- it failed on these
images. The leftover smooth central beam-spot/halo, even after background
flattening, has a projection that overwhelms the much fainter band signal in
Radon space; worse, the flattened halo's circular edge produces a classic
ring artifact (a point/ring feature traces a sinusoid across all angles in
Radon space), which drowned out genuine band peaks entirely.

What actually works on this data: a band-pass filter tuned to the physical
width of a band, followed by classical Canny edge detection and the
probabilistic Hough transform (cv2.HoughLinesP), which votes for line
segments directly from edge pixels and naturally rejects noise (too short /
too few collinear pixels) and the halo's curved rim (curvature spreads its
votes across many angle bins instead of concentrating in one).

Pipeline per image:
  1. Band-pass filter: difference of two Gaussian blurs (sigma=5 minus
     sigma=25). This cancels the large-scale halo (removed by the wide blur,
     same idea as before) AND the per-pixel sensor grain (removed by the
     narrow blur), leaving only mid-scale structure -- which is where real
     bands live, since they're neither point-noise nor a smooth blob.
  2. Canny edge detection on the band-pass result, picking out the band
     boundaries as thin edge curves.
  3. Probabilistic Hough transform (HoughLinesP) on those edges: votes for
     straight segments, keeping only ones with enough collinear support and
     a minimum length -- no manual labeling, just these two tunable
     parameters inspected by eye on a couple of images.

Each detected segment is a literal vector: (x1, y1, x2, y2), with a derived
angle and length. That's the "band edge as a vector" we'll feed into pole
detection next.

Two no-label fixes added after looking at results across several images:

  A. Disc masking. The saturated central beam spot has a strong, continuous
     rim that Hough happily fits as a string of short segments -- but it
     isn't a band, it's just the edge of the direct beam. We find it with
     Otsu thresholding (it's reliably the brightest, most separable blob in
     every image) + largest-connected-component, dilate the mask a bit to
     cover its halo, and zero out any Canny edges inside it before Hough
     ever sees them.

  B. Per-image adaptive Canny thresholds. A single fixed (low, high) pair
     doesn't work across images with different contrast/noise levels --
     it was too strict for some images' fainter rays. Instead we compute the
     Sobel gradient-magnitude distribution of each image's own band-pass
     result and set the Canny thresholds from *its* percentiles, so the
     threshold adapts to that image's contrast instead of one global guess.
     First pass at this (75th/92nd percentile) overcorrected and picked up
     per-pixel noise speckle everywhere in the frame -- raised to 90th/98th,
     combined with fix C below, to only trust strong, spatially-plausible
     gradients.

  C. Region-of-interest restriction. Physically, Kikuchi bands only appear
     within a limited radius of the beam -- the noisy far corners of the
     frame never contain real band structure. We restrict detection to a
     disc of radius ROI_RADIUS_MULT * (beam disc radius) around the beam
     center, which removes the false-positive segments that adaptive Canny
     alone was picking out of background noise far from the pattern.

Usage:
    python 03_band_extractor.py "<stem of an image already run through 01_preprocess.py>"

Reads:
    ../previews/<stem>_03_denoised.png
Writes:
    ../previews/<stem>_09_mask.png           disc mask (white = excluded)
    ../previews/<stem>_10_bandpass.png       band-pass filtered image
    ../previews/<stem>_11_canny.png          Canny edge map (disc masked out)
    ../previews/<stem>_12_segments_overlay.png  detected line segments over the original
    prints each segment's endpoints, length, and angle to stdout
"""
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).parent
PREVIEW_DIR = SCRIPT_DIR.parent / "previews"

# Tunable parameters -- set by eye on a couple of known images, not learned.
BANDPASS_SIGMA_LOW = 5.0     # kills per-pixel sensor grain
BANDPASS_SIGMA_HIGH = 25.0   # kills the smooth beam-spot/halo
DISC_MASK_DILATE_PX = 37     # grow the disc mask to cover its halo rim
ROI_RADIUS_MULT = 4.0        # band-containing region = this many disc radii
CANNY_LOW_PCT = 90           # percentile of gradient magnitude -> Canny low
CANNY_HIGH_PCT = 98          # percentile of gradient magnitude -> Canny high
HOUGH_RHO_RES = 1
HOUGH_THETA_RES = np.pi / 360
HOUGH_VOTE_THRESH = 10
HOUGH_MIN_LEN = 10
HOUGH_MAX_GAP = 5


def bandpass(denoised_gray: np.ndarray) -> np.ndarray:
    img = denoised_gray.astype(np.float32)
    lo = cv2.GaussianBlur(img, (0, 0), BANDPASS_SIGMA_LOW)
    hi = cv2.GaussianBlur(img, (0, 0), BANDPASS_SIGMA_HIGH)
    dog = lo - hi
    return cv2.normalize(dog, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


DISC_BRIGHTNESS_PCT = 97     # Otsu grabbed the whole halo glow, not just the
                             # saturated core -- a high brightness percentile
                             # isolates just the bright disc itself.


def find_disc(denoised_gray: np.ndarray):
    """Locate the saturated central beam spot (center, equivalent radius)
    via a high brightness-percentile threshold + largest connected
    component (Otsu's global split picked up the whole halo glow, not just
    the bright core, so a fixed high percentile is used instead)."""
    thresh_val = float(np.percentile(denoised_gray, DISC_BRIGHTNESS_PCT))
    _, bw = cv2.threshold(denoised_gray, thresh_val, 255, cv2.THRESH_BINARY)
    bw = bw.astype(np.uint8)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if num <= 1:
        h, w = denoised_gray.shape
        return (w / 2, h / 2), 0.0, np.zeros_like(denoised_gray, dtype=bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_idx = 1 + int(np.argmax(areas))
    area = stats[largest_idx, cv2.CC_STAT_AREA]
    radius = float(np.sqrt(area / np.pi))
    center = tuple(centroids[largest_idx])
    mask_u8 = (labels == largest_idx).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (DISC_MASK_DILATE_PX, DISC_MASK_DILATE_PX))
    mask_u8 = cv2.dilate(mask_u8, kernel)
    return center, radius, (mask_u8 > 0)


def roi_mask(shape, center, radius: float) -> np.ndarray:
    """Boolean mask of the region where bands can physically appear: a disc
    around the beam center, ROI_RADIUS_MULT times the beam disc's own
    radius. Everything farther out is background the sensor noise dominates,
    which is what was producing false-positive segments in the far corners."""
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    roi_radius = max(radius * ROI_RADIUS_MULT, 60.0)
    dist2 = (xx - center[0]) ** 2 + (yy - center[1]) ** 2
    return dist2 <= roi_radius ** 2


def auto_canny_thresholds(img: np.ndarray) -> tuple[float, float]:
    """Set Canny thresholds from this image's own gradient-magnitude
    percentiles, instead of one fixed pair for every image."""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    low = float(np.percentile(mag, CANNY_LOW_PCT))
    high = float(np.percentile(mag, CANNY_HIGH_PCT))
    return low, high


def detect_segments(bandpass_img: np.ndarray, exclude_mask: np.ndarray, include_mask: np.ndarray):
    canny_low, canny_high = auto_canny_thresholds(bandpass_img)
    edges = cv2.Canny(bandpass_img, canny_low, canny_high)
    edges[exclude_mask] = 0        # drop the disc rim -- it isn't a band
    edges[~include_mask] = 0       # drop everything outside the plausible band region
    lines = cv2.HoughLinesP(
        edges,
        HOUGH_RHO_RES,
        HOUGH_THETA_RES,
        threshold=HOUGH_VOTE_THRESH,
        minLineLength=HOUGH_MIN_LEN,
        maxLineGap=HOUGH_MAX_GAP,
    )
    segments = [] if lines is None else lines.reshape(-1, 4).tolist()
    return edges, segments, (canny_low, canny_high)


def segment_properties(x1, y1, x2, y2):
    length = float(np.hypot(x2 - x1, y2 - y1))
    angle_deg = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180)
    midpoint = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    return length, angle_deg, midpoint


def draw_segments(original_gray: np.ndarray, segments) -> np.ndarray:
    out = cv2.cvtColor(original_gray, cv2.COLOR_GRAY2BGR)
    for x1, y1, x2, y2 in segments:
        cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1, cv2.LINE_AA)
    return out


def process(stem: str):
    denoised_path = PREVIEW_DIR / f"{stem}_03_denoised.png"
    original_path = PREVIEW_DIR / f"{stem}_00_original.png"
    if not denoised_path.exists():
        raise FileNotFoundError(f"Run 01_preprocess.py on this image first (missing {denoised_path.name})")

    denoised = cv2.imread(str(denoised_path), cv2.IMREAD_GRAYSCALE)
    original = cv2.imread(str(original_path), cv2.IMREAD_GRAYSCALE)

    center, radius, disc_excl_mask = find_disc(denoised)
    region_mask = roi_mask(denoised.shape, center, radius)
    bp = bandpass(denoised)
    edges, segments, (clo, chi) = detect_segments(bp, disc_excl_mask, region_mask)

    mask_preview = np.zeros_like(denoised)
    mask_preview[disc_excl_mask] = 128
    mask_preview[~region_mask] = 255
    cv2.imwrite(str(PREVIEW_DIR / f"{stem}_09_mask.png"), mask_preview)
    cv2.imwrite(str(PREVIEW_DIR / f"{stem}_10_bandpass.png"), bp)
    cv2.imwrite(str(PREVIEW_DIR / f"{stem}_11_canny.png"), edges)
    overlay = draw_segments(original, segments)
    cv2.imwrite(str(PREVIEW_DIR / f"{stem}_12_segments_overlay.png"), overlay)

    print(f"{stem}: {len(segments)} line segments detected  (canny thresholds={clo:.1f},{chi:.1f})")
    for x1, y1, x2, y2 in segments:
        length, angle_deg, mid = segment_properties(x1, y1, x2, y2)
        print(f"  ({x1:4.0f},{y1:4.0f}) -> ({x2:4.0f},{y2:4.0f})  "
              f"len={length:5.1f}  angle={angle_deg:5.1f} deg  mid={mid}")
    print(f"Wrote band-pass/edge/overlay previews for {stem} to {PREVIEW_DIR}")
    return segments


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    process(sys.argv[1])
