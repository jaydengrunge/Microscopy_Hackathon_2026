"""
Step 5: find the true Kikuchi pole (zone-axis convergence point), not just
the bright-disc centroid.

Why this script exists: 04_polar_bands.py (an earlier attempt, since removed) warped the image to polar
coordinates around the bright-disc centroid and treats that as the pole, but
we confirmed (via 3 hand-annotated images in
data/processed/hand_annotated_haadf_in/) that the real pole -- where the
Kikuchi band lines actually converge -- can sit tens of pixels away from the
disc centroid. Every centering fix we tried by *searching* for a better
center (grid-search maximizing a band-signal score, radiality/variance
optimization) diverged to the wrong place or introduced false positives on
images with no real bands -- summing/maximizing a noisy signal over 2D space
just doesn't have a reliable interior optimum.

We looked at src/find_centers.py (not modified here, and not imported --
this is an independent reimplementation inside katie_code) for ideas, since
it tackles exactly this problem. It uses two different methods depending on
whether the HAADF detector is blocking most of the pattern:

  A) HAADF out (full pattern visible) -- "lines" method: Canny edges on a
     band-pass-filtered image, Hough line transform to get candidate
     band-edge lines, then solve directly for the point closest to all of
     them (iteratively reweighted least squares, Cauchy loss, starting from
     the disc centroid). This is a well-posed convex problem with a unique,
     stable answer -- nothing to grid-search or diverge, unlike our earlier
     attempts. Outlier lines get down-weighted automatically instead of
     dragging the fit.

  B) HAADF in (detector blocks everything past a small ring around the
     disc) -- "symmetry" method: there usually aren't enough long edges left
     for Hough lines to work, so instead it exploits that Kikuchi bands pass
     through the pole in both directions, making the pattern roughly 2-fold
     (180-degree) rotationally symmetric about it. Cross-correlating the
     image with its own 180-degree rotation (via FFT) peaks at 2x the pole
     location -- no line detection needed.

  Which regime applies is detected automatically: average brightness in a
  ring just outside the disc (1.9-2.2x disc radius) -- if it's dark, HAADF is
  in and only a ring that size is actually visible.

IMPORTANT -- what we found when we checked method B against real ground
truth: our 3 hand-annotated images are ALL the HAADF-in case, so method B is
the one that actually matters for them. We reimplemented it and checked its
pole estimate against the true pole (the hand-drawn band lines' actual
intersection point) for all 3:
    22.42.59 FluCam -308 +288:  29.7px error
    23.29.09 FluCam -267 +183:  18.4px error
    23.02.05 FluCam -077 +288:  51.6px error (true offset is ~46px; method
                                 put the pole almost back on the disc centroid
                                 -- i.e. in the wrong direction)
That's a real, measured failure, not a guess -- src/find_centers.py's own
code agrees this case is shaky: it assigns HAADF-in poles a crude fixed
uncertainty (not computed from data) and explicitly EXCLUDES them from its
own tilt calibration fit for being "too unreliable." Our 3 ground-truth
checks confirm that caution was warranted. So: for HAADF-in images, we still
compute and draw the symmetry-method pole estimate (it's the best automated
guess we have), but we flag it as LOW CONFIDENCE rather than presenting it
as trustworthy, and we did not use it to re-center 04_polar_bands.py without
visual confirmation on that specific image. Centering for the HAADF-in case
remains an open problem.
UPDATE: 07_halo_pole.py now handles the HAADF-in case from the halo ring
(5-12 px from the hand-annotated poles on these same 3 images); use that
instead of the symmetry estimate below.

Method A (Hough lines, for HAADF-out images -- most of our other known
images) also had a real bug worth recording: skimage.feature.canny()'s
default edge thresholds assume pixel values roughly in [-1, 1]; our
band-pass-filtered image has real units (std ~13), so the defaults were
~50x too low and nearly every noise fluctuation counted as an "edge" (18%
of all pixels). Fixed by using use_quantiles=True so the thresholds scale
with the image's actual gradient distribution instead of an assumed range.

Known weak spot of method A (UNKNOWN image 23.33.54, HAADF out): the pole
lands at (359, 161); the user, looking at the overlay, put it about 22 px
further right/up, near (377, 149). The cause is two near-vertical lines along
the right-hand edge of the bright region; leaving them out gives (377, 149).
No automatic rule for dropping them has been found: a both-sides-bright test
did not separate them from real band edges, a tighter or looser Cauchy scale
does not move the result, and a max-consensus search fixes this image only
for some tolerances while making the three checked images worse. So on
far-off-axis patterns treat this method as good to roughly 20 px, not 3-9.

Pipeline per image:
  1. Find the bright disc (centroid + radius).
  2. Measure the ring brightness just outside the disc to decide HAADF
     in vs out.
  3a. HAADF out -> band-pass filter, Canny (quantile thresholds), Hough line
      peaks, robust multi-line intersection for the pole.
  3b. HAADF in  -> FFT-based 180-degree symmetry correlation for the pole
      (flagged low-confidence per the measured errors above).
  4. Draw disc, pole, and (for method A) the candidate lines over the
     original image for visual verification.

Usage:
    python 05_pole_finder.py "<stem already run through 01_preprocess.py>"

Reads:
    ../previews/<stem>_00_original.png
Writes:
    ../previews/<stem>_30_edges.png        (method A only) Canny edges used for Hough
    ../previews/<stem>_31_pole_overlay.png disc centre, pole estimate, and candidate lines
    prints disc centre, pole estimate, offset, method used, and confidence
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from skimage.feature import canny
from skimage.transform import hough_line, hough_line_peaks

SCRIPT_DIR = Path(__file__).parent
PREVIEW_DIR = SCRIPT_DIR.parent / "previews"

# Tunable parameters -- set by eye / checked against the 3 hand-annotated
# images, reused for every image, no manual per-image labels.
DISC_PRESMOOTH_SIGMA = 2.0
DISC_PCT = 99.0
DISC_PCT_FRAC = 0.97

HAADF_RING_LO_MULT = 1.9        # ring used to test for HAADF shadow
HAADF_RING_HI_MULT = 2.2
HAADF_BRIGHTNESS_THRESH = 80.0  # ring mean below this => HAADF is in

# Method A: Hough lines (HAADF out)
BANDPASS_SIGMA_LO = 1.5
BANDPASS_SIGMA_HI = 25.0
CANNY_SIGMA = 2.5
CANNY_LOW_QUANTILE = 0.90       # fixed from the default-threshold-scale bug (see docstring)
CANNY_HIGH_QUANTILE = 0.97
INNER_MASK_MULT = 1.35
OUTER_MASK_FRAC = 0.45
DARK_MASK_PCT = 40.0
N_HOUGH_LINES = 40
HOUGH_MIN_DISTANCE = 6
HOUGH_MIN_ANGLE = 4
IRLS_ITERS = 30
IRLS_C = 15.0
INLIER_RESID_MULT = 2.0

# Method B: FFT symmetry correlation (HAADF in) -- flagged low-confidence,
# see docstring for the measured errors against ground truth.
SYMMETRY_SIGMA = 2.0
SYMMETRY_SEARCH = 80


def find_disc(gray: np.ndarray):
    """Centre (x, y) and equivalent radius of the saturated beam disc."""
    img = gray.astype(np.float64)
    sm = ndi.gaussian_filter(img, DISC_PRESMOOTH_SIGMA)
    thresh_val = np.percentile(sm, DISC_PCT) * DISC_PCT_FRAC
    mask = sm >= thresh_val
    lab, n = ndi.label(mask)
    if n == 0:
        h, w = img.shape
        return np.array([w / 2.0, h / 2.0]), 10.0
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    blob = lab == (int(np.argmax(sizes)) + 1)
    blob = ndi.binary_fill_holes(blob)
    cy, cx = ndi.center_of_mass(blob)
    radius = float(np.sqrt(blob.sum() / np.pi))
    return np.array([cx, cy]), radius


def is_haadf_in(gray: np.ndarray, disc_center, disc_radius: float) -> bool:
    """True if the ring just outside the disc is dark -- i.e. the HAADF
    detector is blocking the pattern beyond a small radius."""
    img = gray.astype(np.float64)
    h, w = img.shape
    yy, xx = np.indices((h, w))
    ri = np.hypot(xx - disc_center[0], yy - disc_center[1]).astype(int)
    prof = np.bincount(ri.ravel(), img.ravel()) / np.maximum(np.bincount(ri.ravel()), 1)
    lo, hi = int(HAADF_RING_LO_MULT * disc_radius), int(HAADF_RING_HI_MULT * disc_radius) + 1
    outer = prof[lo:hi].mean() if hi > lo and hi <= len(prof) else prof[-1]
    return outer <= HAADF_BRIGHTNESS_THRESH


def shadow_radius(gray: np.ndarray, disc_center, disc_radius: float) -> int:
    """Radius out to which the pattern is still visible before the HAADF
    shadow cuts it off."""
    img = gray.astype(np.float64)
    h, w = img.shape
    yy, xx = np.indices((h, w))
    ri = np.hypot(xx - disc_center[0], yy - disc_center[1]).astype(int)
    prof = np.bincount(ri.ravel(), img.ravel()) / np.maximum(np.bincount(ri.ravel()), 1)
    lo = int(1.2 * disc_radius)
    for k in range(lo, int(2.5 * disc_radius)):
        if k < len(prof) and prof[k] < 0.5 * prof[lo]:
            return k
    return int(1.8 * disc_radius)


# --------------------------------------------------------------------- method A
def detect_band_lines(gray: np.ndarray, disc_center, disc_radius: float):
    """Canny edges (band-pass filtered, annulus-masked, quantile thresholds)
    -> Hough line peaks. Returns theta, rho (Hesse normal form) and the edge
    mask used (for the debug preview)."""
    img = gray.astype(np.float64)
    lo = ndi.gaussian_filter(img, BANDPASS_SIGMA_LO)
    hi = ndi.gaussian_filter(img, BANDPASS_SIGMA_HI)
    bandpass = lo - hi

    edges = canny(bandpass, sigma=CANNY_SIGMA,
                  low_threshold=CANNY_LOW_QUANTILE, high_threshold=CANNY_HIGH_QUANTILE,
                  use_quantiles=True)

    h, w = img.shape
    yy, xx = np.indices((h, w))
    rr = np.hypot(xx - disc_center[0], yy - disc_center[1])
    edges &= rr > disc_radius * INNER_MASK_MULT
    edges &= rr < max(h, w) * OUTER_MASK_FRAC
    edges &= img > np.percentile(img, DARK_MASK_PCT)

    thetas = np.linspace(-np.pi / 2, np.pi / 2, 360, endpoint=False)
    hspace, theta_arr, rho_arr = hough_line(edges, theta=thetas)
    _, t, r = hough_line_peaks(hspace, theta_arr, rho_arr, num_peaks=N_HOUGH_LINES,
                                min_distance=HOUGH_MIN_DISTANCE, min_angle=HOUGH_MIN_ANGLE)
    return np.asarray(t), np.asarray(r), edges


def robust_intersection(theta: np.ndarray, rho: np.ndarray, init: np.ndarray,
                         iters: int = IRLS_ITERS, c: float = IRLS_C):
    """Point minimizing weighted distance to all lines x cos(t) + y sin(t) = rho,
    via iteratively-reweighted least squares with a Cauchy loss.
    Returns (point, residual_spread, inlier_mask)."""
    if len(theta) < 2:
        return np.asarray(init, dtype=float), np.inf, np.zeros(len(theta), dtype=bool)

    A = np.column_stack([np.cos(theta), np.sin(theta)])
    p = np.asarray(init, dtype=float)
    for _ in range(iters):
        res = A @ p - rho
        w = 1.0 / (1.0 + (res / c) ** 2)
        weighted_A = A * w[:, None]
        p_new = np.linalg.lstsq(weighted_A.T @ A, weighted_A.T @ rho, rcond=None)[0]
        if np.linalg.norm(p_new - p) < 1e-3:
            p = p_new
            break
        p = p_new

    res = A @ p - rho
    w = 1.0 / (1.0 + (res / c) ** 2)
    inliers = np.abs(res) < INLIER_RESID_MULT * c
    denom = max(int(inliers.sum()) - 2, 1)
    spread = float(np.sqrt(np.average(res ** 2, weights=w)) / np.sqrt(denom))
    return p, spread, inliers


# --------------------------------------------------------------------- method B
def symmetry_pole(gray: np.ndarray, disc_center, disc_radius: float, rmax: float,
                   sig: float = SYMMETRY_SIGMA, search: int = SYMMETRY_SEARCH):
    """Pole = centre of 2-fold point symmetry of the visible ring. Flagged
    low-confidence -- see module docstring for measured errors against
    ground truth (18-52px on our 3 hand-annotated images)."""
    img = gray.astype(np.float64)
    h, w = img.shape
    yy, xx = np.indices((h, w))
    rr = np.hypot(xx - disc_center[0], yy - disc_center[1])
    ri = rr.astype(int)
    prof = np.bincount(ri.ravel(), img.ravel()) / np.maximum(np.bincount(ri.ravel()), 1)
    f = img - ndi.uniform_filter1d(prof, 3)[ri]
    f = ndi.gaussian_filter(f, sig) - ndi.gaussian_filter(f, 8 * sig)
    mask = ((rr < rmax - 3) & ~((rr > 0.85 * disc_radius) & (rr < 1.2 * disc_radius))).astype(float)
    fw = f * mask
    num = fftconvolve(fw, fw, mode="full")
    den = np.abs(fftconvolve(mask * f ** 2, mask, mode="full")) + 1e-9
    ov = fftconvolve(mask, mask, mode="full")
    corr = np.where(ov > 0.3 * ov.max(), num / den, -1)
    cy, cx = 2 * disc_center[1], 2 * disc_center[0]
    y0, x0 = int(cy - 2 * search), int(cx - 2 * search)
    sub = corr[y0:y0 + 4 * search, x0:x0 + 4 * search]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    pole = np.array([(x0 + ix) / 2.0, (y0 + iy) / 2.0])
    return pole, float(sub.max())


# --------------------------------------------------------------------- overlay / driver
def draw_pole_overlay(gray: np.ndarray, disc_center, disc_radius: float, pole: np.ndarray,
                       theta: np.ndarray = None, rho: np.ndarray = None, inliers: np.ndarray = None,
                       low_confidence: bool = False) -> np.ndarray:
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w = gray.shape
    if theta is not None and len(theta):
        xs = np.array([0, w])
        for t, r, ok in zip(theta, rho, inliers):
            color = (255, 255, 0) if ok else (90, 90, 90)
            if abs(np.sin(t)) > 1e-3:
                ys = (r - xs * np.cos(t)) / np.sin(t)
                cv2.line(out, (int(xs[0]), int(ys[0])), (int(xs[1]), int(ys[1])), color, 1, cv2.LINE_AA)
            else:
                x = int(r / np.cos(t))
                cv2.line(out, (x, 0), (x, h), color, 1, cv2.LINE_AA)
    cv2.circle(out, (int(disc_center[0]), int(disc_center[1])), int(disc_radius), (0, 255, 0), 1, cv2.LINE_AA)
    cv2.drawMarker(out, (int(disc_center[0]), int(disc_center[1])), (0, 255, 0),
                    cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
    pole_color = (0, 165, 255) if low_confidence else (0, 0, 255)  # orange if low-confidence, else red
    cv2.drawMarker(out, (int(pole[0]), int(pole[1])), pole_color,
                    cv2.MARKER_TILTED_CROSS, 16, 2, cv2.LINE_AA)
    cv2.arrowedLine(out, (int(disc_center[0]), int(disc_center[1])), (int(pole[0]), int(pole[1])),
                     (0, 255, 255), 1, cv2.LINE_AA, tipLength=0.15)
    if low_confidence:
        cv2.putText(out, "pole: LOW CONFIDENCE (HAADF-in)", (6, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1, cv2.LINE_AA)
    return out


def process(stem: str):
    original_path = PREVIEW_DIR / f"{stem}_00_original.png"
    if not original_path.exists():
        raise FileNotFoundError(f"Run 01_preprocess.py on this image first (missing {original_path.name})")

    gray = cv2.imread(str(original_path), cv2.IMREAD_GRAYSCALE)

    disc_center, disc_radius = find_disc(gray)
    haadf_in = is_haadf_in(gray, disc_center, disc_radius)

    if haadf_in:
        rmax = shadow_radius(gray, disc_center, disc_radius)
        pole, score = symmetry_pole(gray, disc_center, disc_radius, rmax)
        method = f"symmetry (HAADF in, ring r<{rmax})"
        low_confidence = True
        overlay = draw_pole_overlay(gray, disc_center, disc_radius, pole, low_confidence=True)
        cv2.imwrite(str(PREVIEW_DIR / f"{stem}_31_pole_overlay.png"), overlay)
        offset = pole - disc_center
        print(f"{stem}: disc=({disc_center[0]:.1f},{disc_center[1]:.1f}) r={disc_radius:.1f}  "
              f"pole=({pole[0]:.1f},{pole[1]:.1f}) [LOW CONFIDENCE -- {method}]  "
              f"offset=({offset[0]:+.1f},{offset[1]:+.1f})  |offset|={np.linalg.norm(offset):.1f}px  "
              f"corr_score={score:.2f}")
        return disc_center, pole, method, low_confidence

    theta, rho, edges = detect_band_lines(gray, disc_center, disc_radius)
    pole, sigma, inliers = robust_intersection(theta, rho, disc_center)
    method = "lines (HAADF out)"
    low_confidence = len(theta) < 2
    offset = pole - disc_center

    cv2.imwrite(str(PREVIEW_DIR / f"{stem}_30_edges.png"), (edges * 255).astype(np.uint8))
    overlay = draw_pole_overlay(gray, disc_center, disc_radius, pole, theta, rho, inliers, low_confidence)
    cv2.imwrite(str(PREVIEW_DIR / f"{stem}_31_pole_overlay.png"), overlay)

    print(f"{stem}: disc=({disc_center[0]:.1f},{disc_center[1]:.1f}) r={disc_radius:.1f}  "
          f"pole=({pole[0]:.1f},{pole[1]:.1f}) [{method}]  "
          f"offset=({offset[0]:+.1f},{offset[1]:+.1f})  |offset|={np.linalg.norm(offset):.1f}px  "
          f"lines={len(theta)} inliers={int(inliers.sum())} sigma={sigma:.2f}")
    return disc_center, pole, method, low_confidence


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    process(sys.argv[1])
