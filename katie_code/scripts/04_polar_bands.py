"""
Step 4 (new approach): find Kikuchi bands via a polar-coordinate angular
profile, instead of edge detection + Hough (that approach is kept in
03_band_extractor.py, but kept producing lines perpendicular to the real
bands -- Canny/Hough needs a sharp, long, consistently-signed edge, and these
bands are diffuse ridges that fade in both along their length and across
their width, so Canny was mostly catching noisy cross-band edges instead of
the band's own direction).

Why polar coordinates: near a zone axis, many Kikuchi bands pass close to a
common point -- the pole -- which for most of these images is near the beam
center. Re-expressing the image as (angle, radius) around that center turns
each band into "this angle is consistently brighter than its neighbors
across a range of radii" -- a smeared vertical stripe in the unwrapped
image, not a thin edge. That's a much more forgiving signal to average and
peak-pick than it is to edge-chain, because it accumulates brightness
evidence across many pixels per angle instead of needing one connected edge
to survive thresholding.

Pipeline per image:
  1. Re-use the preprocessed (denoised) image and the disc-finding logic to
     get a beam-center estimate and its radius (same idea as script 03).
  2. Warp to polar coordinates centered on the beam (cv2.warpPolar):
     output rows = angle (0-360 deg), columns = radius (0-ROI radius).
  3. Split the usable radius range (skipping the saturated core) into
     N_SUBBANDS independent rings. For each ring, collapse to a 1D angular
     profile by averaging brightness over that ring's radius, detrend by
     subtracting a heavily-smoothed version of the profile (removes any slow
     brightness gradient around the ring that isn't band-related), and
     z-score it.
  4. Combine rings by taking the minimum z-score at each angle across all
     rings ("coherence"). This replaced an earlier version that averaged
     over the *entire* radius range into one profile and peak-picked against
     its own mean/std -- that version couldn't tell a real band from a lucky
     noise fluctuation, since a pure-noise image still has a mean and std and
     produces "peaks" above mean+k*std at essentially random angles (we
     measured 12-16 such false peaks on two images with no visible bands). A
     real band is a radiating line, so it should show up as elevated across
     *multiple* independent radius rings; random noise in one ring is very
     unlikely to coincidentally agree with noise in another ring at the same
     angle, so requiring all rings to agree is a much stronger filter.
  5. Peak-pick: keep local maxima of the coherence signal above a fixed
     threshold, with non-max suppression over a minimum angular separation
     (no manual labeling -- numbers set by eye and reused for every image).
  6. Each kept peak angle becomes a band direction -- draw it as a full
     diameter line through the beam center at that angle, which is the
     "vector" for that band (until we refine the pole location later).

  Trade-off: this is more conservative than the original single-profile
  version -- real images now typically yield 1-3 band angles instead of 6-7
  -- but what survives is much more trustworthy, which matters more while we
  haven't yet fixed where the true pole/center actually is (see the
  bright-disc-vs-dark-arc discussion -- centering is still a known source of
  error, set aside for now).

Usage:
    python 04_polar_bands.py "<stem of an image already run through 01_preprocess.py>"

Reads:
    ../previews/<stem>_03_denoised.png
Writes:
    ../previews/<stem>_20_polar.png          polar-unwrapped image (angle x radius)
    ../previews/<stem>_21_profile.png        angular profile plot with peaks marked
    ../previews/<stem>_22_bands_overlay.png  detected band lines over the original
    prints each detected band's angle (degrees) and its profile strength
"""
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).parent
PREVIEW_DIR = SCRIPT_DIR.parent / "previews"

# Tunable parameters -- set by eye, reused for every image, no manual labels.
DISC_BRIGHTNESS_PCT = 97      # percentile that isolates the saturated core
ROI_RADIUS_MULT = 4.0         # how far out bands can plausibly appear
CORE_SKIP_MULT = 1.15         # skip this many disc-radii of core when averaging
ANGLE_BINS = 720              # 0.5 deg resolution
RADIUS_BINS = 300
BASELINE_SMOOTH_DEG = 90.0    # window used to subtract the slow brightness trend
PEAK_SMOOTH_DEG = 2.0         # small smoothing to denoise each sub-band profile
N_SUBBANDS = 4                # independent radius rings checked for agreement
COHERENCE_THRESH = 0.9        # min z-score required in EVERY sub-band to keep a peak
MIN_PEAK_SEP_DEG = 6.0        # non-max suppression window

# NOTE on centering: the bright-disc centroid used below is NOT necessarily
# the true pole (zone axis) the bands converge on -- it's just where the
# direct beam saturates the detector. A coherence-maximizing center search
# was tried here and reverted: summing positive coherence over candidate
# centers has spurious maxima in low-signal/background regions, so it moved
# the center off the disc entirely on some images and *introduced* false
# band detections on a known band-less sanity image. Same failure mode as
# the earlier "radiality" optimizer -- a better band signal didn't fix it,
# the scoring landscape itself isn't safe to argmax over. Centering remains
# an open problem; see module docstring.

# Why sub-bands: averaging over the *entire* radius range into one profile and
# peak-picking against its own mean/std (the original approach) can't tell a
# real band from a lucky noise fluctuation -- a pure-noise image still has a
# mean and std, and local maxima above mean+k*std turn up at essentially
# random angles just from chance (confirmed on two sanity-check images with
# no visible bands, which produced 12-16 "detected" angles). A real band is a
# radiating line, so it should show up as an elevated angle across *multiple*
# independent radius rings; random noise in one ring is very unlikely to
# coincidentally line up with noise in another, independent ring at the same
# angle. Requiring agreement (the minimum z-score across all rings) across
# N_SUBBANDS rings turns that physical expectation into the filter.


def find_disc(denoised_gray: np.ndarray):
    """Locate the saturated central beam spot: center + equivalent radius."""
    thresh_val = float(np.percentile(denoised_gray, DISC_BRIGHTNESS_PCT))
    _, bw = cv2.threshold(denoised_gray, thresh_val, 255, cv2.THRESH_BINARY)
    bw = bw.astype(np.uint8)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if num <= 1:
        h, w = denoised_gray.shape
        return (w / 2, h / 2), 10.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_idx = 1 + int(np.argmax(areas))
    area = stats[largest_idx, cv2.CC_STAT_AREA]
    radius = float(np.sqrt(area / np.pi))
    center = tuple(centroids[largest_idx])
    return center, radius


def to_polar(denoised_gray: np.ndarray, center, roi_radius: float) -> np.ndarray:
    polar = cv2.warpPolar(
        denoised_gray,
        (RADIUS_BINS, ANGLE_BINS),
        center,
        roi_radius,
        cv2.WARP_POLAR_LINEAR,
    )
    return polar  # rows = angle (0..360 deg across ANGLE_BINS), cols = radius


def smooth_circular(profile: np.ndarray, deg_window: float) -> np.ndarray:
    """Gaussian-ish moving average over a circular (wraparound) 1D signal."""
    bins_per_deg = ANGLE_BINS / 360.0
    win = max(1, int(round(deg_window * bins_per_deg)))
    if win % 2 == 0:
        win += 1
    kernel = np.ones(win, dtype=np.float32) / win
    padded = np.concatenate([profile[-win:], profile, profile[:win]])
    smoothed = np.convolve(padded, kernel, mode="same")
    return smoothed[win:-win]


def zscore(x: np.ndarray) -> np.ndarray:
    mu, sigma = float(x.mean()), float(x.std())
    if sigma < 1e-6:
        return np.zeros_like(x)
    return (x - mu) / sigma


def subband_profile(polar: np.ndarray, col_lo: int, col_hi: int) -> np.ndarray:
    """Angular profile (detrended, z-scored) for one radius ring."""
    region = polar[:, col_lo:col_hi].astype(np.float32)
    profile = region.mean(axis=1)
    profile = smooth_circular(profile, PEAK_SMOOTH_DEG)
    baseline = smooth_circular(profile, BASELINE_SMOOTH_DEG)
    return zscore(profile - baseline)


def coherence_profile(polar: np.ndarray, disc_radius: float, roi_radius: float):
    """Split the radius range into N_SUBBANDS independent rings (skipping the
    saturated core), build a detrended+z-scored angular profile for each, and
    combine by taking the minimum across rings at every angle -- a band only
    counts if every ring agrees that angle is elevated, which noise alone
    essentially never satisfies by chance across more than one ring."""
    core_frac = (disc_radius * CORE_SKIP_MULT) / roi_radius
    start_col = int(np.clip(core_frac, 0, 0.9) * RADIUS_BINS)
    cols = np.linspace(start_col, RADIUS_BINS, N_SUBBANDS + 1).astype(int)
    rings = [subband_profile(polar, cols[i], cols[i + 1]) for i in range(N_SUBBANDS)]
    stacked = np.stack(rings)
    return stacked.min(axis=0), stacked.mean(axis=0)


def find_peaks_circular(signal: np.ndarray, thresh: float, min_sep_deg: float):
    """Local maxima above a fixed threshold, with circular non-max suppression."""
    bins_per_deg = ANGLE_BINS / 360.0
    min_sep_bins = max(1, int(round(min_sep_deg * bins_per_deg)))

    candidates = []
    n = len(signal)
    for i in range(n):
        v = signal[i]
        if v < thresh:
            continue
        left = signal[(i - 1) % n]
        right = signal[(i + 1) % n]
        if v >= left and v >= right:
            candidates.append((v, i))
    candidates.sort(reverse=True)

    kept = []
    kept_idx = []
    for v, i in candidates:
        if all(min(abs(i - j), n - abs(i - j)) >= min_sep_bins for j in kept_idx):
            kept.append((i, v))
            kept_idx.append(i)
    kept.sort(key=lambda t: t[0])
    return kept  # list of (bin_index, strength)


def draw_profile_plot(mean_score: np.ndarray, coherence: np.ndarray, peaks, width=720, height=300) -> np.ndarray:
    canvas = np.full((height, width, 3), 255, np.uint8)
    n = len(coherence)

    def plot(signal, color, y0, y1, fixed_range=None):
        if fixed_range is None:
            s = signal - signal.min()
            s = s / s.max() if s.max() > 0 else s
        else:
            lo, hi = fixed_range
            s = np.clip((signal - lo) / (hi - lo), 0, 1)
        xs = (np.arange(n) / n * width).astype(np.int32)
        ys = (y1 - s * (y1 - y0)).astype(np.int32)
        for i in range(1, n):
            cv2.line(canvas, (xs[i - 1], ys[i - 1]), (xs[i], ys[i]), color, 1, cv2.LINE_AA)

    plot(mean_score, (200, 200, 200), 10, height // 2 - 10)
    plot(coherence, (0, 0, 0), height // 2 + 10, height - 10, fixed_range=(-2.0, 3.0))
    for i, v in peaks:
        x = int(i / n * width)
        cv2.line(canvas, (x, height // 2 + 10), (x, height - 10), (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "mean z-score across rings", (5, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)
    cv2.putText(canvas, "coherence (min across rings) + peaks", (5, height // 2 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
    return canvas


def draw_bands_overlay(original_gray: np.ndarray, center, roi_radius: float, peaks) -> np.ndarray:
    out = cv2.cvtColor(original_gray, cv2.COLOR_GRAY2BGR)
    cx, cy = center
    for i, v in peaks:
        angle_deg = i / ANGLE_BINS * 360.0
        theta = np.radians(angle_deg)
        dx, dy = np.cos(theta), np.sin(theta)
        x1, y1 = cx - dx * roi_radius, cy - dy * roi_radius
        x2, y2 = cx + dx * roi_radius, cy + dy * roi_radius
        cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1, cv2.LINE_AA)
    cv2.circle(out, (int(cx), int(cy)), 3, (0, 255, 0), -1)
    return out


def process(stem: str):
    denoised_path = PREVIEW_DIR / f"{stem}_03_denoised.png"
    original_path = PREVIEW_DIR / f"{stem}_00_original.png"
    if not denoised_path.exists():
        raise FileNotFoundError(f"Run 01_preprocess.py on this image first (missing {denoised_path.name})")

    denoised = cv2.imread(str(denoised_path), cv2.IMREAD_GRAYSCALE)
    original = cv2.imread(str(original_path), cv2.IMREAD_GRAYSCALE)

    center, disc_radius = find_disc(denoised)
    roi_radius = max(disc_radius * ROI_RADIUS_MULT, 60.0)

    polar = to_polar(denoised, center, roi_radius)
    coherence, mean_score = coherence_profile(polar, disc_radius, roi_radius)
    peaks = find_peaks_circular(coherence, COHERENCE_THRESH, MIN_PEAK_SEP_DEG)

    cv2.imwrite(str(PREVIEW_DIR / f"{stem}_20_polar.png"), polar)
    cv2.imwrite(str(PREVIEW_DIR / f"{stem}_21_profile.png"), draw_profile_plot(mean_score, coherence, peaks))
    overlay = draw_bands_overlay(original, center, roi_radius, peaks)
    cv2.imwrite(str(PREVIEW_DIR / f"{stem}_22_bands_overlay.png"), overlay)

    print(f"{stem}: {len(peaks)} band angles detected (center={center[0]:.0f},{center[1]:.0f} roi_r={roi_radius:.0f})")
    for i, v in peaks:
        print(f"  angle={i / ANGLE_BINS * 360:6.1f} deg   strength={v:6.2f}")
    print(f"Wrote polar/profile/overlay previews for {stem} to {PREVIEW_DIR}")
    return peaks


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    process(sys.argv[1])
