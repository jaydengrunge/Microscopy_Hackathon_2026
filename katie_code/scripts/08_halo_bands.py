"""
Step 8: read the Kikuchi bands of a HAADF-IN image out of the halo ring.

Idea. Every band is a line through the pole. The halo is far too thin for
line detection, so instead: take the pole from 07_halo_pole.py and measure
the ring's brightness as a function of ANGLE AROUND THE POLE (0-180 deg, so
the two places a band crosses the ring add up). Each band is a bright peak at
its angle; the band is the line through the pole at that angle.

Pipeline per image:
  1. Disc + pole + confidence from 07.
  2. Optional pole touch-up ("sharpening"): try pole positions within 10 px
     and keep the one that makes the angular profile most peaked. Only used
     when 07 rates the pole "ok" AND the best position is inside the search
     window, not on its edge; otherwise 07's pole is kept unchanged.
  3. Angular profile of the normalised ring about the pole -> peaks = bands
     measured in this image's halo.
  4. Cross-check against the band family of this crystal (see below). Each
     halo band is tagged "confirmed" if the family has a band within 5 deg.

The band family. On the HAADF-out images the same reading can be done on the
whole pattern (r = 2 disc radii to 230 px), where the bands are obvious. The
band ANGLES come out nearly the same on every image whatever the tilt (about
10, 38, 46, 65, 84, 98, 111, 132, 158 deg; 10/65/98/132 are the strong
ones): tilting moves the pole, not the band directions. The family used for
an image is the median full-pattern profile of the HAADF-out images, always
leaving out any image with the same tilt. This assumes the image is of the
same crystal in the same in-plane orientation as the known set -- true for
the known images, NOT verified for the UNKNOWN ones. The family is only used
to tag and to draw the "expected" lines; the halo bands themselves are
measured from the image alone.

Measured results (6 deg tolerance), at the time of writing:
  * vs the hand-drawn band angles on the 3 real HAADF-in images:
      22.42.59 (-308 +288): 6 of 6 found, 0 false
      23.29.09 (-267 +183): 6 of 6 found, 0 false
      23.02.05 (-077 +288): 4 of 8 found, 1 false. Pole sits on the ring
        edge here and several hand lines are 6-11 deg apart.
    Without the sharpening step 22.42.59 gives 4 found / 4 false: the
    reading is sensitive to a ~5 px pole error.
  * --benchmark scores the halo bands of HAADF-out images (cut down to the
    ring) against the bands read from their own full pattern.

Things tried for this step that did NOT help and are not in the script:
  * using the unsaturated part of the bright disc to help find the pole
    (worse than the ring alone on most images);
  * fitting each band as a free line and re-intersecting them, both by
    following ridges and by a Radon-style search over the ring (pole got
    worse on the real images; many false chords);
  * choosing the pole by best match to the band family over a wide area
    (lands 20-90 px off; over +-12 px no better than 07).
Sharpening and the peak settings were chosen on the same 17 images they are
scored on, so expect somewhat worse on new images.

Usage:
    python 08_halo_bands.py "<stem already run through 01_preprocess.py>"
    python 08_halo_bands.py --benchmark

Reads:
    ../previews/<stem>_00_original.png
    ../../data/processed/known/kikuchi/full/*.png   (band family, benchmark; read only)
Writes (katie_code/previews only):
    <stem>_60_halo_bands.png          4x crop with the band lines drawn
    <stem>_61_halo_band_profile.png   the angular profile and its peaks
    halo_bands_benchmark.csv          (--benchmark)
"""
import csv
import importlib
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

SCRIPT_DIR = Path(__file__).parent
PREVIEW_DIR = SCRIPT_DIR.parent / "previews"
sys.path.insert(0, str(SCRIPT_DIR))
halo = importlib.import_module("07_halo_pole")
pole05 = halo.pole05

RING_SMOOTH = 1.0          # px, smoothing of the normalised ring
RING_EDGE = 1.5            # px ignored at each ring edge
PROFILE_SMOOTH = 2.5       # deg
PEAK_PROMINENCE = 0.35     # x profile std
PEAK_MIN_SEP = 7           # deg
SHARPEN_WINDOW = 10        # px
SHARPEN_SMOOTH = 2.0       # deg
FULL_INNER_MULT = 2.0      # full-pattern annulus (HAADF-out only)
FULL_OUTER_PX = 230
FULL_POLE_EXCLUDE = 25     # px around the pole left out of the full-pattern profile
FAMILY_PROMINENCE = 0.30
MATCH_TOL = 6.0            # deg, scoring tolerance
CONFIRM_TOL = 5.0          # deg, halo band vs family

# Band angles (deg, 0-180, image coordinates with y down) of the blue lines
# hand-drawn in data/processed/hand_annotated_haadf_in/.
HAND_ANGLES = {
    "22.42.59 FluCam -308 +288": [8.1, 35.4, 63.6, 97.8, 134.7, 161.3],
    "23.29.09 FluCam -267 +183": [14.0, 35.2, 63.9, 98.3, 132.2, 159.3],
    "23.02.05 FluCam -077 +288": [40.3, 51.5, 58.0, 69.1, 97.0, 127.7, 143.5, 155.8],
}


def circ_diff(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def match(found, truth, tol=MATCH_TOL):
    """One-to-one matching. Returns (matched, false, missed)."""
    left, tp = list(truth), 0
    for f in found:
        cands = [t for t in left if circ_diff(f, t) <= tol]
        if cands:
            left.remove(min(cands, key=lambda t: circ_diff(f, t)))
            tp += 1
    return tp, len(found) - tp, len(left)


# ------------------------------------------------------------------ profiles and peaks
def angular_profile(xs, ys, vals, pole, smooth):
    theta = np.degrees(np.arctan2(ys - pole[1], xs - pole[0])) % 180.0
    bins = np.floor(theta).astype(int) % 180
    count = np.bincount(bins, minlength=180)
    prof = np.bincount(bins, vals, 180) / np.maximum(count, 1)
    return ndi.gaussian_filter1d(prof, smooth, mode="wrap")


def profile_peaks(prof, prominence):
    """Bright peaks of a 0-180 deg profile -> list of (angle, height)."""
    prof = prof - np.median(prof)
    pad = np.r_[prof[-20:], prof, prof[:20]]
    idx, _ = find_peaks(pad, prominence=prominence * prof.std(), distance=PEAK_MIN_SEP, height=0)
    out = []
    for k in idx[(idx >= 20) & (idx < 200)] - 20:
        a, b, c = prof[(k - 1) % 180], prof[k], prof[(k + 1) % 180]
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
        out.append(((k + 0.5 + shift) % 180.0, float(b)))
    return out


def ring_samples(gray, center, radius):
    ring, _, rr = halo.normalised_ring(gray, center, radius)
    ring = ndi.gaussian_filter(ring, RING_SMOOTH)
    use = (rr > halo.RING_INNER_MULT * radius + RING_EDGE) & (rr < halo.RING_OUTER_MULT * radius - RING_EDGE)
    ys, xs = np.nonzero(use)
    return xs, ys, ring[use]


def sharpen_pole(xs, ys, vals, pole0):
    """Pole within SHARPEN_WINDOW px of pole0 that makes the angular profile
    most peaked. Returns (pole, accepted). Rejected if the best position is
    on the edge of the window (no real optimum found)."""
    best_s, best_p = -1.0, np.asarray(pole0, dtype=float)
    for dy in np.arange(-SHARPEN_WINDOW, SHARPEN_WINDOW + 0.1, 1.0):
        for dx in np.arange(-SHARPEN_WINDOW, SHARPEN_WINDOW + 0.1, 1.0):
            if dx * dx + dy * dy > SHARPEN_WINDOW ** 2:
                continue
            p = (pole0[0] + dx, pole0[1] + dy)
            s = angular_profile(xs, ys, vals, p, SHARPEN_SMOOTH).std()
            if s > best_s:
                best_s, best_p = s, np.array(p)
    if np.linalg.norm(best_p - pole0) > SHARPEN_WINDOW - 1:
        return np.asarray(pole0, dtype=float), False
    return best_p, True


def halo_bands(gray, center, radius):
    """Returns dict: pole, pole07, confidence, sharpened, profile, bands [(angle, height)]."""
    pole07, conf, stab, _, _ = halo.halo_pole(gray, center, radius)
    trusted = halo.is_trusted(conf, stab)
    xs, ys, vals = ring_samples(gray, center, radius)
    pole, sharpened = pole07, False
    if trusted:
        pole, sharpened = sharpen_pole(xs, ys, vals, pole07)
    prof = angular_profile(xs, ys, vals, pole, PROFILE_SMOOTH)
    return dict(pole=pole, pole07=pole07, confidence=conf, stability=stab, trusted=trusted, sharpened=sharpened,
                profile=prof, bands=profile_peaks(prof, PEAK_PROMINENCE))


# ------------------------------------------------------------------ full pattern / band family
def full_pattern_profile(gray, center, radius, pole):
    """Angular profile about the pole from the whole pattern of a HAADF-out image."""
    r0, r1 = FULL_INNER_MULT * radius, FULL_OUTER_PX
    r_out = int(np.ceil(r1)) + 3
    up, nphi = 2, 720
    polar = cv2.warpPolar(gray.astype(np.float32), (r_out * up, nphi), (float(center[0]), float(center[1])),
                          r_out, cv2.WARP_POLAR_LINEAR + cv2.INTER_CUBIC).astype(np.float64)
    a, b = int(r0 * up), int(r1 * up)
    ann = polar[:, a:b]
    ann = (ann - ann.mean(axis=0)) / (ann.std(axis=0) + 1e-9)
    spec = np.fft.rfft(ann, axis=0)
    spec[:halo.ANGULAR_KCUT + 1] = 0
    ann = np.fft.irfft(spec, nphi, axis=0)
    yy, xx = np.indices(gray.shape)
    rr = np.hypot(xx - center[0], yy - center[1])
    phi = (np.degrees(np.arctan2(yy - center[1], xx - center[0])) % 360) * nphi / 360.0
    use = (rr > r0) & (rr < r1) & (np.hypot(xx - pole[0], yy - pole[1]) > FULL_POLE_EXCLUDE)
    img = np.zeros(gray.shape)
    img[use] = ndi.map_coordinates(np.vstack([ann, ann[:1]]),
                                   [phi[use], np.clip(rr[use] * up - 0.5 - a, 0, ann.shape[1] - 1)],
                                   order=1, mode="nearest")
    img = ndi.gaussian_filter(img, 1.5)
    ys, xs = np.nonzero(use)
    prof = angular_profile(xs, ys, img[use], pole, 1.5)
    prof = prof - np.median(prof)
    return prof / (prof.std() + 1e-9)


def add_full_profiles(known):
    for k in known:
        if not k["haadf_in"] and "full_profile" not in k:
            k["full_profile"] = full_pattern_profile(k["gray"], k["center"], k["radius"], k["ref"])
    return known


def band_family(known, exclude_tilt=None):
    """Median full-pattern profile of the HAADF-out images (minus one tilt)
    and its peak angles. Returns (profile, [angles]) or (None, [])."""
    profs = [k["full_profile"] for k in known
             if not k["haadf_in"] and (exclude_tilt is None or k["tilt"] != exclude_tilt)]
    if len(profs) < 3:
        return None, []
    fam = np.median(profs, axis=0)
    return fam, [a for a, _ in profile_peaks(fam, FAMILY_PROMINENCE)]


# ------------------------------------------------------------------ outputs
def draw_bands(gray, center, radius, result, family_angles, scale=4, half=110):
    cx, cy = int(round(center[0])), int(round(center[1]))
    x0, y0 = max(cx - half, 0), max(cy - half, 0)
    crop = gray[y0:cy + half, x0:cx + half]
    out = cv2.cvtColor(cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC),
                       cv2.COLOR_GRAY2BGR)
    pole = result["pole"]

    def pt(p):
        return int(round((p[0] - x0) * scale)), int(round((p[1] - y0) * scale))

    def line(angle, color, thick):
        d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        cv2.line(out, pt(pole - 400 * d), pt(pole + 400 * d), color, thick, cv2.LINE_AA)

    halo_angles = [a for a, _ in result["bands"]]
    for a in family_angles:                                   # expected but not seen in the halo
        if not any(circ_diff(a, h) <= CONFIRM_TOL for h in halo_angles):
            line(a, (200, 160, 0), 1)
    for a in halo_angles:
        confirmed = any(circ_diff(a, f) <= CONFIRM_TOL for f in family_angles)
        line(a, (0, 0, 255) if confirmed else (0, 220, 255), 2 if confirmed else 1)
    cv2.circle(out, pt(center), int(radius * scale), (0, 255, 0), 1, cv2.LINE_AA)
    for mult in (halo.RING_INNER_MULT, halo.RING_OUTER_MULT):
        cv2.circle(out, pt(center), int(mult * radius * scale), (160, 160, 160), 1, cv2.LINE_AA)
    cv2.drawMarker(out, pt(pole), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 18, 2, cv2.LINE_AA)
    legend = [("halo band, also in band family", (0, 0, 255)),
              ("halo band, not in family", (0, 220, 255)),
              ("family band not seen in halo", (200, 160, 0)),
              (f"pole ({'ok' if result['trusted'] else 'LOW - DO NOT TRUST'}, conf {result['confidence']:.2f}"
               f"{', sharpened' if result['sharpened'] else ''})",
               (255, 255, 255))]
    for i, (text, col) in enumerate(legend):
        cv2.putText(out, text, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return out


def plot_profile(path, stem, result, family, hand):
    prof = result["profile"] - np.median(result["profile"])
    x = np.arange(180) + 0.5
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=110)
    ax.plot(x, prof / (prof.std() + 1e-9), color="tab:red", label="halo, this image")
    if family is not None:
        ax.plot(x, family / (family.std() + 1e-9) - 4, color="tab:blue", label="band family (full patterns), shifted down")
    for a, _ in result["bands"]:
        ax.axvline(a, color="tab:red", lw=0.8, alpha=0.6)
    for i, a in enumerate(hand or []):
        ax.plot([a], [3.2], marker="v", color="k", label="hand-drawn band" if i == 0 else None)
    ax.set_xlim(0, 180)
    ax.set_xlabel("band angle about the pole (deg)")
    ax.set_ylabel("relative brightness")
    ax.set_title(stem, fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def process(stem: str):
    path = PREVIEW_DIR / f"{stem}_00_original.png"
    if not path.exists():
        raise FileNotFoundError(f"Run 01_preprocess.py on this image first (missing {path.name})")
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    center, radius = pole05.find_disc(gray)
    center = np.asarray(center)
    result = halo_bands(gray, center, radius)

    known = add_full_profiles(halo.load_known())
    family, family_angles = band_family(known, exclude_tilt=halo.parse_tilt(stem))
    hand = HAND_ANGLES.get(stem)

    cv2.imwrite(str(PREVIEW_DIR / f"{stem}_60_halo_bands.png"),
                draw_bands(gray, center, radius, result, family_angles))
    plot_profile(PREVIEW_DIR / f"{stem}_61_halo_band_profile.png", stem, result, family, hand)

    pole, conf = result["pole"], result["confidence"]
    print(f"{stem}: pole=({pole[0]:.1f},{pole[1]:.1f})  confidence={conf:.2f}  "
          f"stability={result['stability']:.1f}px [{'ok' if result['trusted'] else 'LOW'}]  "
          f"{'sharpened by %.1fpx' % np.linalg.norm(pole - result['pole07']) if result['sharpened'] else 'pole from 07 unchanged'}")
    print(f"  {len(result['bands'])} bands in the halo (deg): "
          + ", ".join(f"{a:.0f}{'' if any(circ_diff(a, f) <= CONFIRM_TOL for f in family_angles) else '?'}"
                      for a, _ in result["bands"])
          + "    ('?' = not in the band family)")
    if family_angles:
        print("  band family (deg): " + ", ".join(f"{a:.0f}" for a in family_angles))
    if hand:
        tp, fp, fn = match([a for a, _ in result["bands"]], hand)
        print(f"  vs {len(hand)} hand-drawn bands: {tp} found, {fp} false, {fn} missed")
    if not result["trusted"]:
        print("  note: the pole failed 07's checks, so these band angles are NOT trustworthy.")
    return result


def benchmark():
    known = add_full_profiles(halo.load_known())
    rows = []
    print(f"{'image':38s} {'kind':9s} {'conf':>5s} {'truth':>6s} {'n':>3s} {'found':>5s} {'false':>5s} {'missed':>6s}")
    for k in known:
        if k["haadf_in"] and k["name"] not in HAND_ANGLES:
            continue
        result = halo_bands(k["gray"], k["center"], k["radius"])
        if k["haadf_in"]:
            truth, truth_kind, kind = HAND_ANGLES[k["name"]], "hand", "real-in"
        else:
            truth = [a for a, _ in profile_peaks(k["full_profile"], PEAK_PROMINENCE)]
            truth_kind, kind = "full", "simulated"
        found = [a for a, _ in result["bands"]]
        tp, fp, fn = match(found, truth)
        conf = result["confidence"]
        rows.append(dict(image=k["name"], kind=kind, truth=truth_kind, confidence=round(conf, 2),
                         confidence_label="ok" if result["trusted"] else "low",
                         sharpened=result["sharpened"], n_truth=len(truth), found=tp, false=fp, missed=fn,
                         halo_band_angles=" ".join(f"{a:.0f}" for a in found),
                         truth_angles=" ".join(f"{a:.0f}" for a in truth)))
        print(f"{k['name'][:38]:38s} {kind:9s} {conf:5.2f} {truth_kind:>6s} {len(truth):3d} {tp:5d} {fp:5d} {fn:6d}")

    print("\ntotals: found / false / missed   (precision, recall)")
    for label, sel in [("real HAADF-in vs hand", lambda r: r["kind"] == "real-in"),
                       ("simulated, conf ok", lambda r: r["kind"] == "simulated" and r["confidence_label"] == "ok"),
                       ("simulated, conf low", lambda r: r["kind"] == "simulated" and r["confidence_label"] == "low")]:
        sub = [r for r in rows if sel(r)]
        tp, fp, fn = (sum(r[key] for r in sub) for key in ("found", "false", "missed"))
        print(f"  {label:22s} {tp:3d} / {fp:3d} / {fn:3d}   "
              f"({tp / max(tp + fp, 1):.2f}, {tp / max(tp + fn, 1):.2f})  n={len(sub)} images")

    out = PREVIEW_DIR / "halo_bands_benchmark.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {out.name}")
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    if sys.argv[1] == "--benchmark":
        benchmark()
    else:
        process(sys.argv[1])
