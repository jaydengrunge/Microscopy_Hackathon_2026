"""
Step 7: find the Kikuchi pole on HAADF-IN images from the thin halo ring
around the bright disc.

Background. With the HAADF detector in, only a ~15 px wide ring of pattern is
visible between the saturated disc (r ~ 30 px) and the detector shadow
(r ~ 51 px). 05_pole_finder.py's Hough-line method needs long band edges and
cannot work there, and its symmetry method measured 18-52 px off the
hand-annotated poles.

What makes this script possible: the ring is NOT empty. After normalising
each 1-px ring (subtract its mean, divide by its std) and removing the
slowest angular variation, the ring of a HAADF-in image matches the same ring
of its same-tilt HAADF-out image at 0.96-0.98 correlation (3 pairs), while
different tilts do not match. So the ring carries the same band signal with
the detector in or out. (06_ring_boost.py, an earlier attempt since removed,
concluded the opposite; that conclusion was wrong.)

Method (halo estimator).
  1. Find the disc (same as 05).
  2. Ring normalisation, following Cattaneo et al. 2024 (arXiv 2406.14151):
     unwrap the ring r = 1.12-1.62 disc radii to polar, z-score every radius,
     zero the lowest angular Fourier terms (k <= 2).
  3. Local orientation: a structure tensor gives, at every ring pixel, the
     direction of the stripe passing through it and how coherent it is.
     Every pixel therefore defines a short line.
  4. Bands pass through the pole, so the pole is the point closest to all of
     those lines: same robust least squares (IRLS, Cauchy loss, scale 15 px)
     as the lines method in 05, started from the disc centre. The result did
     not depend on the starting point in any test.
  5. Two checks decide "ok" vs "low":
       confidence = weighted fraction of ring pixels whose line passes within
                    8 px of the solution; must be >= 0.60.
       stability  = how far the pole moves when any one 60-degree sector of
                    the ring is left out; must be <= 20 px.
     The stability check was added after the UNKNOWN pair: there the pole is
     roughly 125 px from the disc, the halo estimate was ~118 px wrong, and
     confidence alone still said "ok" (0.70-0.73). Its stability is 46-48 px.
     On the known images every estimate that passes both checks is within
     12.2 px; the cut of 20 px sits in the gap between 16 and 21 px seen on
     those images plus the UNKNOWN pair, so it has not been tested blind.

Benchmark (run with --benchmark). No extra labelling was needed:
  * 14 HAADF-out images are cut down to the same ring ("simulated HAADF-in")
    and labelled with the pole from 05's lines method on the full image.
    That label was itself checked: on the three HAADF-out images that share
    a tilt with a hand-annotated image it is 3.0, 5.0 and 9.3 px from the
    hand-annotated pole.
  * 3 real HAADF-in images are scored against the hand-annotated poles from
    data/processed/hand_annotated_haadf_in/.
Results at the time of writing:
  * real HAADF-in: 5.3, 11.7 and 5.2 px error (symmetry method: 29.7, 51.6,
    18.4; disc centre: 7.9, 42.1, 4.5).
  * simulated, pole within ~85 px of the disc: 3-20 px error.
  * simulated, pole ~125-135 px away (the three alpha = -791 images):
    39-119 px error. The ring is too small to see where bands that far away
    converge; these all get confidence "low".
  * every image with confidence "ok" (8 of 17) is within 12.2 px.
Caveats: the Cauchy scale was compared at 3, 6, 15 and "none" on these same
17 images and 15 kept (also the value 05 uses); the 0.60 confidence cut was
also set on these 17. Neither has been tested on unseen images.

Stage-tilt prior. Pole offset is roughly linear in the stage tilt written in
the filename. Fitted on the HAADF-out images (always leaving out any image
with the same tilt as the one being predicted) it is typically 11-36 px off,
and 78-83 px off for tilt (-267, +183), which does not follow the linear
trend at all. It is therefore printed as a cross-check only and is never
mixed into the halo estimate. Its one real use: on far-off-axis images where
the halo estimator is "low", the prior was the better of the two (4-25 px).

Usage:
    python 07_halo_pole.py "<stem already run through 01_preprocess.py>"
    python 07_halo_pole.py --benchmark

Reads:
    ../previews/<stem>_00_original.png                    (single image)
    ../../data/processed/known/kikuchi/full/*.png         (benchmark, tilt prior; read only)
Writes (katie_code/previews only):
    <stem>_50_halo_ring.png      normalised ring, 4x, what the estimator sees
    <stem>_51_halo_pole.png      4x crop: disc, ring, estimated pole
    halo_benchmark.csv           (--benchmark) one row per image
"""
import csv
import importlib
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

SCRIPT_DIR = Path(__file__).parent
PREVIEW_DIR = SCRIPT_DIR.parent / "previews"
KNOWN_DIR = SCRIPT_DIR.parent.parent / "data" / "processed" / "known" / "kikuchi" / "full"

sys.path.insert(0, str(SCRIPT_DIR))
pole05 = importlib.import_module("05_pole_finder")   # disc finder, HAADF test, lines method

RING_INNER_MULT = 1.12     # ring = these multiples of the disc radius
RING_OUTER_MULT = 1.62
POLAR_UPSAMPLE = 4         # radial samples per pixel when unwrapping
POLAR_NPHI = 720
ANGULAR_KCUT = 2           # zero angular Fourier terms 0..KCUT
GRAD_SIGMA = 1.0           # structure tensor: gradient scale (px)
TENSOR_SIGMA = 2.0         # structure tensor: averaging scale (px)
RING_ERODE = 2.5           # ignore this many px at each ring edge
IRLS_C = 15.0
IRLS_ITERS = 50
INLIER_PX = 8.0
CONF_OK = 0.60
STABILITY_SECTORS = 6      # jackknife: drop one 60-degree sector of the ring at a time
STABILITY_MAX_PX = 20.0    # pole may move at most this far when any one sector is dropped

# Hand-annotated poles (x, y), extracted from the blue lines drawn in
# data/processed/hand_annotated_haadf_in/.
HAND_POLES = {
    "22.42.59 FluCam -308 +288": (259.4, 264.5),
    "23.29.09 FluCam -267 +183": (253.8, 253.0),
    "23.02.05 FluCam -077 +288": (265.9, 212.9),
}
# Not hand-drawn: for the UNKNOWN pair (same tilt, HAADF in / out) the user
# picked by eye, from three candidates drawn on the HAADF-out image, the one
# where the bands meet. Good to roughly +-10 px. Used only to print an error.
EYE_POLES = {
    "23.32.22 FluCam UNKNOWN": (376.8, 148.9),
    "23.33.54 FluCam UNKNOWN": (376.8, 148.9),
}


def parse_tilt(name: str):
    m = re.search(r"FluCam\s*([+-]?\d+)\s+([+-]?\d+)", name)
    return (float(m.group(1)), float(m.group(2))) if m else None


# ------------------------------------------------------------------ halo estimator
def normalised_ring(gray, center, radius):
    """Ring-normalised, angular-high-passed halo, back on the image grid.
    Returns (ring image, ring mask, distance-from-centre map)."""
    r_out = int(np.ceil(RING_OUTER_MULT * radius)) + 3
    polar = cv2.warpPolar(gray.astype(np.float32), (r_out * POLAR_UPSAMPLE, POLAR_NPHI),
                          (float(center[0]), float(center[1])), r_out,
                          cv2.WARP_POLAR_LINEAR + cv2.INTER_CUBIC).astype(np.float64)
    a = int(RING_INNER_MULT * radius * POLAR_UPSAMPLE)
    b = int(RING_OUTER_MULT * radius * POLAR_UPSAMPLE)
    ring = polar[:, a:b]
    ring = (ring - ring.mean(axis=0)) / (ring.std(axis=0) + 1e-9)
    spec = np.fft.rfft(ring, axis=0)
    spec[:ANGULAR_KCUT + 1] = 0
    ring = np.fft.irfft(spec, POLAR_NPHI, axis=0)

    yy, xx = np.indices(gray.shape)
    rr = np.hypot(xx - center[0], yy - center[1])
    phi = (np.degrees(np.arctan2(yy - center[1], xx - center[0])) % 360) * POLAR_NPHI / 360.0
    mask = (rr > RING_INNER_MULT * radius) & (rr < RING_OUTER_MULT * radius)
    out = np.zeros(gray.shape)
    wrapped = np.vstack([ring, ring[:1]])
    cols = np.clip(rr[mask] * POLAR_UPSAMPLE - 0.5 - a, 0, ring.shape[1] - 1)
    out[mask] = ndi.map_coordinates(wrapped, [phi[mask], cols], order=1, mode="nearest")
    return out, mask, rr


def _intersect(A, rho, w0, init):
    p = np.asarray(init, dtype=float)
    for _ in range(IRLS_ITERS):
        res = A @ p - rho
        w = w0 / (1.0 + (res / IRLS_C) ** 2)
        wa = A * w[:, None]
        p_new = np.linalg.lstsq(wa.T @ A, wa.T @ rho, rcond=None)[0]
        done = np.linalg.norm(p_new - p) < 1e-3
        p = p_new
        if done:
            break
    return p


def halo_pole(gray, center, radius):
    """Returns (pole xy, inlier fraction 0-1, stability px, ring image, ring mask).
    Stability = the furthest the pole moves when any one 60-degree sector of
    the ring is left out. Use is_trusted() to turn the two numbers into ok/low."""
    ring, mask, rr = normalised_ring(gray, center, radius)
    gx = ndi.gaussian_filter(ring, GRAD_SIGMA, order=(0, 1))
    gy = ndi.gaussian_filter(ring, GRAD_SIGMA, order=(1, 0))
    jxx = ndi.gaussian_filter(gx * gx, TENSOR_SIGMA)
    jyy = ndi.gaussian_filter(gy * gy, TENSOR_SIGMA)
    jxy = ndi.gaussian_filter(gx * gy, TENSOR_SIGMA)
    energy = jxx + jyy
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (energy + 1e-12)
    normal_angle = 0.5 * np.arctan2(2 * jxy, jxx - jyy)     # across the stripe

    use = (rr > RING_INNER_MULT * radius + RING_ERODE) & (rr < RING_OUTER_MULT * radius - RING_ERODE)
    ys, xs = np.nonzero(use)
    th = normal_angle[use]
    w0 = coherence[use] ** 2 * energy[use] / energy[use].max()

    A = np.column_stack([np.cos(th), np.sin(th)])
    rho = A[:, 0] * xs + A[:, 1] * ys
    p = _intersect(A, rho, w0, center)
    res = A @ p - rho
    inlier_frac = float((w0 * (np.abs(res) < INLIER_PX)).sum() / w0.sum())

    sector = ((np.degrees(np.arctan2(ys - center[1], xs - center[0])) % 360)
              // (360.0 / STABILITY_SECTORS)).astype(int)
    stability = 0.0
    for s in range(STABILITY_SECTORS):
        keep = sector != s
        q = _intersect(A[keep], rho[keep], w0[keep], center)
        stability = max(stability, float(np.linalg.norm(q - p)))
    return p, inlier_frac, stability, ring, mask


def is_trusted(inlier_frac, stability):
    return inlier_frac >= CONF_OK and stability <= STABILITY_MAX_PX


# ------------------------------------------------------------------ tilt prior
def load_known():
    """Every known image: disc, HAADF state, tilt, and a reference pole where
    one exists (lines method for HAADF-out, hand annotation for HAADF-in)."""
    rows = []
    if not KNOWN_DIR.exists():
        return rows
    for path in sorted(KNOWN_DIR.glob("*.png")):
        if re.search(r"FluCam\s+00\b", path.stem):     # duplicate frame, no real tilt
            continue
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        center, radius = pole05.find_disc(gray)
        haadf_in = bool(pole05.is_haadf_in(gray, center, radius))
        ref, ref_kind = None, ""
        if haadf_in:
            if path.stem in HAND_POLES:
                ref, ref_kind = np.array(HAND_POLES[path.stem]), "hand"
        else:
            theta, rho, _ = pole05.detect_band_lines(gray, center, radius)
            ref, _, _ = pole05.robust_intersection(theta, rho, center)
            ref_kind = "lines"
        rows.append(dict(name=path.stem, gray=gray, center=np.asarray(center), radius=radius,
                         haadf_in=haadf_in, tilt=parse_tilt(path.stem), ref=ref, ref_kind=ref_kind))
    return rows


def tilt_prior(tilt, known):
    """Pole offset predicted from stage tilt by a linear fit on HAADF-out
    images, leaving out every image with this same tilt. None if not possible."""
    if tilt is None:
        return None
    train = [k for k in known if not k["haadf_in"] and k["tilt"] is not None and k["tilt"] != tilt]
    if len(train) < 4:
        return None
    X = np.array([[*k["tilt"], 1.0] for k in train])
    Y = np.array([k["ref"] - k["center"] for k in train])
    coef = np.linalg.lstsq(X, Y, rcond=None)[0]
    return np.array([*tilt, 1.0]) @ coef


# ------------------------------------------------------------------ outputs
def ring_preview(ring, mask, center, radius, scale=4):
    half = int(RING_OUTER_MULT * radius) + 6
    cx, cy = int(round(center[0])), int(round(center[1]))
    crop = ring[cy - half:cy + half, cx - half:cx + half]
    m = mask[cy - half:cy + half, cx - half:cx + half]
    v = np.clip(crop / (2.5 * crop[m].std() + 1e-9) * 0.5 + 0.5, 0, 1) * 255
    v[~m] = 0
    return cv2.resize(v.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def pole_overlay(gray, center, radius, pole, confidence, ok, prior=None, ref=None, scale=4, half=110):
    cx, cy = int(round(center[0])), int(round(center[1]))
    x0, y0 = max(cx - half, 0), max(cy - half, 0)
    crop = gray[y0:cy + half, x0:cx + half]
    out = cv2.cvtColor(cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC),
                       cv2.COLOR_GRAY2BGR)

    def pt(p):
        return int(round((p[0] - x0) * scale)), int(round((p[1] - y0) * scale))

    cv2.circle(out, pt(center), int(radius * scale), (0, 255, 0), 1, cv2.LINE_AA)
    for mult in (RING_INNER_MULT, RING_OUTER_MULT):
        cv2.circle(out, pt(center), int(mult * radius * scale), (160, 160, 160), 1, cv2.LINE_AA)
    cv2.drawMarker(out, pt(center), (0, 255, 0), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
    color = (0, 0, 255) if ok else (0, 165, 255)
    cv2.drawMarker(out, pt(pole), color, cv2.MARKER_TILTED_CROSS, 22, 2, cv2.LINE_AA)
    legend = [("disc centre", (0, 255, 0)),
              (f"halo pole ({'ok' if ok else 'LOW'} conf {confidence:.2f})", color)]
    if prior is not None:
        cv2.drawMarker(out, pt(prior), (255, 200, 0), cv2.MARKER_DIAMOND, 16, 1, cv2.LINE_AA)
        legend.append(("tilt prior (cross-check only)", (255, 200, 0)))
    if ref is not None:
        cv2.drawMarker(out, pt(ref), (255, 0, 255), cv2.MARKER_SQUARE, 16, 1, cv2.LINE_AA)
        legend.append(("reference pole", (255, 0, 255)))
    for i, (text, col) in enumerate(legend):
        cv2.putText(out, text, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return out


def process(stem: str):
    path = PREVIEW_DIR / f"{stem}_00_original.png"
    if not path.exists():
        raise FileNotFoundError(f"Run 01_preprocess.py on this image first (missing {path.name})")
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    center, radius = pole05.find_disc(gray)
    center = np.asarray(center)
    haadf_in = bool(pole05.is_haadf_in(gray, center, radius))
    pole, conf, stab, ring, mask = halo_pole(gray, center, radius)
    ok = is_trusted(conf, stab)

    offset = tilt_prior(parse_tilt(stem), load_known())
    prior = center + offset if offset is not None else None
    ref_xy = HAND_POLES.get(stem) or EYE_POLES.get(stem)
    ref = np.array(ref_xy) if ref_xy else None

    cv2.imwrite(str(PREVIEW_DIR / f"{stem}_50_halo_ring.png"), ring_preview(ring, mask, center, radius))
    cv2.imwrite(str(PREVIEW_DIR / f"{stem}_51_halo_pole.png"),
                pole_overlay(gray, center, radius, pole, conf, ok, prior, ref))

    off = pole - center
    print(f"{stem}: HAADF {'in' if haadf_in else 'out'}  disc=({center[0]:.1f},{center[1]:.1f}) r={radius:.1f}")
    print(f"  halo pole=({pole[0]:.1f},{pole[1]:.1f})  offset=({off[0]:+.1f},{off[1]:+.1f})  "
          f"|offset|={np.linalg.norm(off):.1f}px  confidence={conf:.2f}  stability={stab:.1f}px "
          f"[{'ok' if ok else 'LOW: do not trust this pole'}]")
    if prior is not None:
        print(f"  tilt prior=({prior[0]:.1f},{prior[1]:.1f})  differs from halo pole by "
              f"{np.linalg.norm(prior - pole):.1f}px  (cross-check only)")
    if ref is not None:
        kind = "hand-annotated" if stem in HAND_POLES else "eye-picked (+-10px)"
        print(f"  {kind} pole=({ref[0]:.1f},{ref[1]:.1f})  halo error={np.linalg.norm(pole - ref):.1f}px")
    if not haadf_in:
        print("  note: HAADF is out on this image; 05_pole_finder.py's lines method is the better tool.")
    return pole, conf, stab


def benchmark():
    known = load_known()
    if not known:
        raise FileNotFoundError(f"No images found in {KNOWN_DIR}")
    rows = []
    print(f"{'image':38s} {'kind':9s} {'|off|':>5s} {'halo':>6s} {'conf':>5s} {'stab':>5s} {'prior':>6s} {'disc':>6s}")
    for k in known:
        if k["ref"] is None:
            continue
        pole, conf, stab, _, _ = halo_pole(k["gray"], k["center"], k["radius"])
        offset = tilt_prior(k["tilt"], known)
        e_halo = float(np.linalg.norm(pole - k["ref"]))
        e_prior = float(np.linalg.norm(k["center"] + offset - k["ref"])) if offset is not None else float("nan")
        e_disc = float(np.linalg.norm(k["center"] - k["ref"]))
        kind = "real-in" if k["haadf_in"] else "simulated"
        rows.append(dict(image=k["name"], kind=kind, reference=k["ref_kind"],
                         true_offset_px=round(e_disc, 1), halo_pole_x=round(float(pole[0]), 1),
                         halo_pole_y=round(float(pole[1]), 1), halo_err_px=round(e_halo, 1),
                         confidence=round(conf, 2), stability_px=round(stab, 1),
                         confidence_label="ok" if is_trusted(conf, stab) else "low",
                         tilt_prior_err_px=round(e_prior, 1), disc_centre_err_px=round(e_disc, 1)))
        print(f"{k['name'][:38]:38s} {kind:9s} {e_disc:5.0f} {e_halo:6.1f} {conf:5.2f} {stab:5.1f} {e_prior:6.1f} {e_disc:6.1f}")

    def med(sel, key):
        vals = [r[key] for r in rows if sel(r)]
        return (np.median(vals), max(vals), len(vals)) if vals else (np.nan, np.nan, 0)

    print("\nerror in px: median / max / n")
    for label, sel in [("real HAADF-in", lambda r: r["kind"] == "real-in"),
                       ("simulated", lambda r: r["kind"] == "simulated"),
                       ("confidence ok", lambda r: r["confidence_label"] == "ok"),
                       ("confidence low", lambda r: r["confidence_label"] == "low")]:
        h, p, d = med(sel, "halo_err_px"), med(sel, "tilt_prior_err_px"), med(sel, "disc_centre_err_px")
        print(f"  {label:15s} halo {h[0]:5.1f}/{h[1]:5.1f}  prior {p[0]:5.1f}/{p[1]:5.1f}  "
              f"disc centre {d[0]:5.1f}/{d[1]:5.1f}  n={h[2]}")

    out = PREVIEW_DIR / "halo_benchmark.csv"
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
