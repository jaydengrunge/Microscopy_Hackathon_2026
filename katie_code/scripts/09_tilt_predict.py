"""
Step 9: predict the stage tilt (alpha, beta) of a Kikuchi image from where its
pole sits on the detector, and say how far to tilt to reach the zone axis.

What the filename numbers are. "FluCam -308 +288" means alpha = -3.08 deg,
beta = +2.88 deg (units of 0.01 deg). Confirmed from the Scanning Acquire
.emi metadata recorded at that tilt: Tilt1 = -0.053797 rad, Tilt2 = +0.050279
rad.

Model. The pole is fixed to the crystal, so tilting the stage slides it across
the detector. Over these small tilts (< 8 deg) that is linear:

    pole_xy = J @ (alpha, beta) + c          (J is 2x2 px per 0.01 deg)

J and c are fitted by least squares to every known image that has a pole:
the lines method from 05 on HAADF-out images, and the hand-annotated poles
(07's HAND_POLES) for the HAADF-in ones. For a new image:

    (alpha, beta)          = J^-1 (pole - c)
    correction to zone axis = J^-1 (beam centre - pole)   (does not need c)

What we measured (2026-12-15):
  * alpha moves the pole ~23 px/deg (almost straight up the detector for +alpha),
    beta ~41 px/deg (to the right for +beta).
  * Independent physics check: the scale bar burned into the TIF exports is
    53 px = 20 nm^-1. At 300 kV (lambda = 1.9687 pm) that is 2.256 deg, i.e.
    23.5 px/deg of real crystal tilt. alpha matches it; beta reads ~1.7x too
    "sensitive", which suggests the beta readout under-reports the real
    tilt. The script prints both: knob units (from the fit) and real degrees
    of crystal rotation (from the scale bar).
  * The session splits in two. The first 12 images (22:42-23:21, beta 2.88-3.29)
    fit to ~4 px on their own, but they span only 0.4 deg of beta and
    extrapolate badly. The last 5 (23:23-23:30, beta 1.83-2.14) do not agree
    with them: -2.67/+1.83 has its pole on-axis, the same as -3.08/+2.88.
    Both the lines method and the hand annotation agree on that pole, so the
    beta reading is the suspect (backlash after beta was reversed is our
    guess). Using all 17 is the most honest fit; leave-one-out error is about
    0.5 deg in alpha and 0.6 deg in beta, and that is the quoted uncertainty.
  * UNKNOWN check: the HAADF scan taken 2 min after the unknown FluCam pair
    (23.35.10 Scanning Acquire UNKNOWN.emi) records Stage A = 1.15 deg,
    Stage B = 5.06 deg. The script reads this and prints the error, assuming
    the FluCam images were taken at the same tilt.

HAADF-in images get their pole from 07's halo method. When 07 rates it LOW
(pole far from the disc) the tilt prediction is printed but marked
untrustworthy.

Usage:
    python 09_tilt_predict.py                    # both UNKNOWN images
    python 09_tilt_predict.py --holdout          # treat each known image as unknown in turn
    python 09_tilt_predict.py <image.png|.tif> [--pole X,Y]
        --pole overrides the automatic pole (e.g. a pole picked by eye).
    Any mode also takes --edges loose|strict (default loose = src/find_centers.py's
    edge setting; strict = 05's). The other setting is always run as a second
    estimate and their disagreement is added to the uncertainty.
    A known image passed by path is left out of the calibration (with its
    same-tilt twin) and checked against its filename tilt.

Writes (figures only, nothing else):
    ../previews/<stem>_70_tilt.png
        left:  the pattern with the band lines used, the beam centre, the pole,
               the arrow to the zone axis, and +1 deg alpha / beta arrows
        right: the tilt map -- every known pole labelled with its tilt, the
               fitted grid of constant alpha / constant beta, and where this
               image lands on it (plus where the metadata tilt says it should)
    ../previews/09_holdout.png   (--holdout) predicted vs labelled tilt
"""
import importlib
import re
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).parent
PREVIEW_DIR = SCRIPT_DIR.parent / "previews"
DATA_DIR = SCRIPT_DIR.parent.parent / "data"
UNKNOWN_FULL = DATA_DIR / "processed" / "unknown" / "kikuchi" / "full"
UNKNOWN_RAW = DATA_DIR / "new_data" / "Unknown"

sys.path.insert(0, str(SCRIPT_DIR))
halo07 = importlib.import_module("07_halo_pole")     # load_known(), halo_pole(), HAND/EYE poles
pole05 = halo07.pole05                               # disc finder, HAADF test, lines method

# Scale-bar calibration (see docstring)
SCALEBAR_PX = 53.0
SCALEBAR_INV_NM = 20.0
WAVELENGTH_NM = 1.9687e-3                            # 300 kV electrons
PX_PER_DEG = SCALEBAR_PX / np.degrees(SCALEBAR_INV_NM * WAVELENGTH_NM)

# Two edge settings for the HAADF-out lines method (everything else identical):
#   "loose"  -- as in src/find_centers.py (read, not imported or edited):
#               skimage's default Canny thresholds, keeps ~6% of pixels as
#               edges -> 21-36 lines per image spread over many directions.
#   "strict" -- as in 05_pole_finder.py: quantile thresholds 0.90/0.97, keeps
#               ~1% -> 8-30 lines, often bunched into one or two directions.
# Poles agree within 5 px on 12 of 15 HAADF-out images, 7-15 px on the rest;
# neither is clearly better on tilt consistency. The primary one is used for
# calibration and prediction; the other is a second estimate, and half the
# distance between them is added (through J^-1) to the tilt uncertainty.
EDGE_MODE = "loose"        # override with --edges strict


def detect_lines_loose(gray, center, radius):
    """Reimplementation of src/find_centers.detect_lines."""
    from scipy import ndimage as ndi
    img = gray.astype(np.float64)
    hp = ndi.gaussian_filter(img, pole05.BANDPASS_SIGMA_LO) - ndi.gaussian_filter(img, pole05.BANDPASS_SIGMA_HI)
    edges = pole05.canny(hp, sigma=pole05.CANNY_SIGMA, low_threshold=None, high_threshold=None,
                         use_quantiles=False)
    h, w = img.shape
    yy, xx = np.indices((h, w))
    rr = np.hypot(xx - center[0], yy - center[1])
    edges &= rr > radius * pole05.INNER_MASK_MULT
    edges &= rr < h * pole05.OUTER_MASK_FRAC
    edges &= img > np.percentile(img, pole05.DARK_MASK_PCT)
    thetas = np.linspace(-np.pi / 2, np.pi / 2, 360, endpoint=False)
    hs, th, rh = pole05.hough_line(edges, theta=thetas)
    _, t, r = pole05.hough_line_peaks(hs, th, rh, num_peaks=pole05.N_HOUGH_LINES,
                                      min_distance=pole05.HOUGH_MIN_DISTANCE, min_angle=pole05.HOUGH_MIN_ANGLE)
    return np.asarray(t), np.asarray(r), edges


def lines_pole(gray, center, radius, mode):
    detect = detect_lines_loose if mode == "loose" else pole05.detect_band_lines
    theta, rho, _ = detect(gray, center, radius)
    p, sigma, inl = pole05.robust_intersection(theta, rho, center)
    return p, sigma, theta, rho, inl


def set_line_refs(known):
    """Recompute the HAADF-out known poles with both edge settings; the
    primary one (EDGE_MODE) becomes 'ref' for calibration."""
    other = "strict" if EDGE_MODE == "loose" else "loose"
    for k in known:
        if k["ref_kind"] == "lines":
            k["ref"] = lines_pole(k["gray"], k["center"], k["radius"], EDGE_MODE)[0]
            k["ref_alt"] = lines_pole(k["gray"], k["center"], k["radius"], other)[0]
    return known


# ------------------------------------------------------------------ calibration
def fit_affine(tilts, poles):
    X = np.column_stack([tilts, np.ones(len(tilts))])
    C, *_ = np.linalg.lstsq(X, poles, rcond=None)
    return C[:2].T, C[2]                             # J (2x2), c (2,)


def calibrate(known=None, verbose=True):
    known = known if known is not None else halo07.load_known()
    rows = [k for k in known if k["ref"] is not None and k["tilt"] is not None]
    T = np.array([k["tilt"] for k in rows], float)
    P = np.array([k["ref"] for k in rows], float)
    J, c = fit_affine(T, P)

    loo = []
    for i in range(len(rows)):
        keep = np.arange(len(rows)) != i
        Ji, ci = fit_affine(T[keep], P[keep])
        loo.append(np.linalg.solve(Ji, P[i] - ci) - T[i])
    loo = np.array(loo)
    unc = np.sqrt((loo ** 2).mean(axis=0))           # 0.01-deg units
    beam = np.mean([k["center"] for k in known], axis=0)

    if verbose:
        resid = np.hypot(*(P - (T @ J.T + c)).T)
        print(f"Calibration: {len(rows)} known poles "
              f"({sum(k['ref_kind'] == 'lines' for k in rows)} lines, "
              f"{sum(k['ref_kind'] == 'hand' for k in rows)} hand)")
        for name, col in (("alpha", 0), ("beta", 1)):
            v = J[:, col] * 100
            print(f"  +1 deg {name:5s} moves pole ({v[0]:+.1f}, {v[1]:+.1f}) px = {np.hypot(*v):.1f} px/deg")
        print(f"  scale-bar physics: {PX_PER_DEG:.1f} px per deg of real crystal tilt")
        print(f"  fit residual rms {np.sqrt((resid ** 2).mean()):.1f} px; "
              f"leave-one-out tilt error rms alpha {unc[0] / 100:.2f} deg, beta {unc[1] / 100:.2f} deg")
        za = np.linalg.solve(J, beam - c)
        print(f"  zone axis (pole on beam centre) at alpha {za[0] / 100:+.2f}, beta {za[1] / 100:+.2f} deg")
    return dict(J=J, c=c, unc=unc, beam=beam, loo=loo, rows=rows)


# ------------------------------------------------------------------ one image
def load_gray(path: Path):
    """Processed PNGs are used as-is. Raw TIF exports get the same recipe that
    made data/processed/*/kikuchi/full (log1p, then 1-99.5 percentile stretch),
    after dropping the 21-px info bar under the 512x512 frame. The TIF exports
    are upside-down relative to the .emi data the PNGs were made from
    (flipped they correlate 0.95-0.96 with the PNG, unflipped 0.72), and the
    calibration lives in PNG coordinates, so they are flipped back here."""
    if path.suffix.lower() in (".tif", ".tiff"):
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[:512][::-1].astype(float)
        img = np.log1p(img)
        lo, hi = np.percentile(img, [1, 99.5])
        return (np.clip((img - lo) / (hi - lo + 1e-12), 0, 1) * 255).astype(np.uint8)
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def find_pole(gray):
    """Returns dict: center, radius, pole, method, ok, and (lines method only)
    theta / rho / inliers of the band lines, for drawing."""
    center, radius = pole05.find_disc(gray)
    center = np.asarray(center)
    out = dict(center=center, radius=radius, theta=None, rho=None, inliers=None)
    if pole05.is_haadf_in(gray, center, radius):
        p, conf, stab, _, _ = halo07.halo_pole(gray, center, radius)
        out.update(pole=p, ok=halo07.is_trusted(conf, stab),
                   method=f"halo (HAADF in) conf={conf:.2f} stability={stab:.0f}px")
        return out
    p, sigma, theta, rho, inl = lines_pole(gray, center, radius, EDGE_MODE)
    other = "strict" if EDGE_MODE == "loose" else "loose"
    p2, _, _, _, inl2 = lines_pole(gray, center, radius, other)
    out.update(pole=p, ok=True, theta=theta, rho=rho, inliers=inl, alt_pole=p2, alt_name=other,
               method=f"lines, {EDGE_MODE} edges: {int(inl.sum())} lines sigma={sigma:.2f}  |  "
                      f"{other} edges: ({p2[0]:.0f},{p2[1]:.0f}) {int(inl2.sum())} lines, "
                      f"{np.linalg.norm(p - p2):.0f}px apart")
    return out


def metadata_tilt(stem: str):
    """The tilt to check a prediction against. Known images: the filename.
    UNKNOWN images: Stage A/B from the Scanning Acquire .emi taken at the same
    tilt."""
    t = halo07.parse_tilt(stem) or halo07.parse_tilt(stem.replace("CCD", "").replace("FluCam", "FluCam "))
    if t is not None and not re.search(r"FluCam\s+00\b", stem):
        return np.array(t, float), "filename"
    if "UNKNOWN" not in stem.upper() and "UNKNOW" not in stem.upper():
        return None
    for emi in UNKNOWN_RAW.glob("*Scanning Acquire*.emi"):
        s = emi.read_bytes().decode("latin1")
        a = re.search(r"<Label>Stage A</Label><Value>([-\d.]+)</Value>", s)
        b = re.search(r"<Label>Stage B</Label><Value>([-\d.]+)</Value>", s)
        if a and b:
            return np.array([float(a.group(1)), float(b.group(1))]) * 100, emi.name
    return None


def predict(cal, center, pole):
    J, c = cal["J"], cal["c"]
    tilt = np.linalg.solve(J, pole - c)
    corr = np.linalg.solve(J, center - pole)
    real_deg = np.linalg.norm(center - pole) / PX_PER_DEG
    return tilt, corr, real_deg


def tilt_uncertainty(cal, pole, alt_pole=None):
    """Per-axis tilt uncertainty (deg): calibration leave-one-out rms, plus --
    when a second pole estimate exists -- half the gap between the two pole
    estimates, mapped through J^-1, added in quadrature."""
    u = cal["unc"] / 100
    if alt_pole is None:
        return u
    d = np.abs(np.linalg.solve(cal["J"], (np.asarray(alt_pole) - pole) / 2)) / 100
    return np.sqrt(u ** 2 + d ** 2)


def report(cal, name, center, pole, method, trusted, truth=None, alt_pole=None):
    tilt, corr, real_deg = predict(cal, center, pole)
    u = tilt_uncertainty(cal, pole, alt_pole)
    print(f"\n{name}")
    print(f"  pole ({pole[0]:.1f}, {pole[1]:.1f}) via {method}"
          + ("" if trusted else "  [LOW: pole not trusted, prediction below is unreliable]"))
    print(f"  predicted tilt: alpha {tilt[0] / 100:+.2f} +- {u[0]:.2f} deg, "
          f"beta {tilt[1] / 100:+.2f} +- {u[1]:.2f} deg   (filename style {tilt[0]:+.0f} {tilt[1]:+.0f})")
    print(f"  to reach zone axis: change alpha by {corr[0] / 100:+.2f} deg, beta by {corr[1] / 100:+.2f} deg "
          f"(knob units); pole is {real_deg:.2f} deg of real tilt off-axis")
    if truth is not None:
        t, src = truth
        err = (tilt - t) / 100
        print(f"  check: {src} says alpha {t[0] / 100:+.2f}, beta {t[1] / 100:+.2f} deg "
              f"-> error alpha {err[0]:+.2f}, beta {err[1]:+.2f} deg")
    return tilt


# ------------------------------------------------------------------ figures
LATE_BETA = 250          # beta (0.01 deg) below which a known image is from the late (23:23-23:30) set


def _draw_lines(ax, theta, rho, inliers, w, h):
    xs = np.array([0.0, w])
    for t, r, ok in zip(theta, rho, inliers):
        if abs(np.sin(t)) > 1e-3:
            ax.plot(xs, (r - xs * np.cos(t)) / np.sin(t), lw=0.6,
                    color="cyan" if ok else "0.45", alpha=0.8 if ok else 0.5)
        else:
            ax.axvline(r / np.cos(t), lw=0.6, color="cyan" if ok else "0.45")


def _tilt_grid(ax, cal, xlim, ylim):
    """Lines of constant alpha (every 1 deg) and constant beta (every 1 deg)."""
    J, c = cal["J"], cal["c"]
    x_left = xlim[0] + 3
    y_top = ylim[1] + 3
    for a in range(-1500, 1501, 100):
        b = np.linspace(-1000, 1500, 60)
        p = np.outer(a * np.ones_like(b), J[:, 0]) + np.outer(b, J[:, 1]) + c
        ax.plot(p[:, 0], p[:, 1], color="tab:blue", lw=0.7, alpha=0.45)
        bb = (x_left - c[0] - J[0, 0] * a) / J[0, 1]          # label where the line meets the left edge
        y = J[1, 0] * a + J[1, 1] * bb + c[1]
        if ylim[1] + 8 < y < ylim[0] - 8:
            ax.text(x_left, y, f"α {a / 100:+.0f}°", color="tab:blue", fontsize=7, va="bottom")
    for b in range(-1000, 1501, 100):
        a = np.linspace(-1500, 1500, 60)
        p = np.outer(a, J[:, 0]) + np.outer(b * np.ones_like(a), J[:, 1]) + c
        ax.plot(p[:, 0], p[:, 1], color="tab:orange", lw=0.7, alpha=0.5)
        aa = (y_top - c[1] - J[1, 1] * b) / J[1, 0]           # label where the line meets the top edge
        x = J[0, 0] * aa + J[0, 1] * b + c[0]
        if xlim[0] + 8 < x < xlim[1] - 8:
            ax.text(x, y_top, f"β {b / 100:+.0f}°", color="tab:orange", fontsize=7, va="top", ha="center")


def save_figure(cal, name, gray, found, pole, ok, method, tilt, corr, real_deg, truth=None, eye=None):
    PREVIEW_DIR.mkdir(exist_ok=True)
    J = cal["J"]
    center = found["center"]
    alt = found.get("alt_pole") if pole is found["pole"] else None
    u = tilt_uncertainty(cal, pole, alt)
    h, w = gray.shape
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 7.4), gridspec_kw=dict(width_ratios=[1, 1.15]))

    # ---- left: the pattern
    ax1.imshow(gray, cmap="gray", vmin=0, vmax=255)
    if found["theta"] is not None:
        _draw_lines(ax1, found["theta"], found["rho"], found["inliers"], w, h)
    ax1.add_patch(plt.Circle(center, found["radius"], fill=False, color="lime", lw=1))
    ax1.plot(*center, "+", color="lime", ms=14, mew=2, label="beam centre (= zone axis target)")
    pc = "red" if ok else "orange"
    ax1.plot(*pole, "x", color=pc, ms=14, mew=3,
             label=f"pole used ({pole[0]:.0f}, {pole[1]:.0f})" + ("" if ok else " — LOW, not trusted"))
    if alt is not None:
        ax1.plot(*alt, "s", mfc="none", mec="orange", ms=11, mew=2,
                 label=f"2nd estimate, {found['alt_name']} edges ({alt[0]:.0f}, {alt[1]:.0f})")
    if eye is not None:
        ax1.plot(*eye, "D", mfc="none", mec="magenta", ms=10, mew=2, label="eye-picked pole")
    ax1.annotate("", xy=center, xytext=pole,
                 arrowprops=dict(arrowstyle="-|>", color="yellow", lw=2))
    mid = (center + pole) / 2
    ax1.text(mid[0] + 6, mid[1], f"to zone axis:\nΔα {corr[0] / 100:+.2f}°\nΔβ {corr[1] / 100:+.2f}°",
             color="yellow", fontsize=9, va="center",
             bbox=dict(fc="black", ec="none", alpha=0.55, pad=2))
    origin = np.array([w - 95.0, h - 40.0])                  # +1 deg tilt arrows
    for col, lab, colr in ((0, "+1° α", "tab:blue"), (1, "+1° β", "tab:orange")):
        d = J[:, col] * 100
        ax1.annotate("", xy=origin + d, xytext=origin,
                     arrowprops=dict(arrowstyle="-|>", color=colr, lw=2))
        ax1.text(*(origin + d * 1.15), lab, color=colr, fontsize=9, ha="center", va="center",
                 bbox=dict(fc="black", ec="none", alpha=0.5, pad=1))
    ax1.set_xlim(0, w)
    ax1.set_ylim(h, 0)
    ax1.legend(loc="upper left", fontsize=8, framealpha=0.7)
    ax1.set_title(f"{name}\n{method}", fontsize=9)
    ax1.axis("off")

    # ---- right: the tilt map
    rows = cal["rows"]
    P = np.array([r["ref"] for r in rows], float)
    T = np.array([r["tilt"] for r in rows], float)
    pts = np.vstack([P, pole[None], center[None]] + ([eye[None]] if eye is not None else []))
    if truth is not None:
        tp = J @ truth[0] + cal["c"]
        pts = np.vstack([pts, tp[None]])
    lo, hi = pts.min(0) - 45, pts.max(0) + 45
    xlim, ylim = (lo[0], hi[0]), (hi[1], lo[1])
    _tilt_grid(ax2, cal, xlim, ylim)
    late = T[:, 1] < LATE_BETA
    ax2.scatter(*P[~late].T, s=30, c="tab:green", label="known, 22:42–23:21", zorder=3)
    ax2.scatter(*P[late].T, s=30, c="tab:red", marker="s", label="known, 23:23–23:30 (β reading suspect)", zorder=3)
    done = []                                            # one label per tilt (HAADF in/out pairs overlap)
    for p, t in zip(P, T):
        if any(np.allclose(t, d) for d in done):
            continue
        done.append(t)
        ax2.text(p[0] + 4, p[1] - 4, f"{t[0] / 100:+.2f}, {t[1] / 100:+.2f}", fontsize=7, color="0.15",
                 bbox=dict(fc="white", ec="none", alpha=0.6, pad=0.5))
    ax2.plot(*center, "+", color="green", ms=14, mew=2, label="beam centre")
    ax2.plot(*pole, "*", color=pc, ms=18, mec="k", label="this image", zorder=4)
    if alt is not None:
        ax2.plot(*alt, "s", mfc="none", mec="orange", ms=11, mew=2, label="this image, 2nd estimate", zorder=4)
    if eye is not None:
        ax2.plot(*eye, "D", mfc="none", mec="magenta", ms=10, mew=2, label="eye-picked pole")
    if truth is not None:
        ax2.plot(*tp, "o", mfc="none", mec="purple", ms=14, mew=2,
                 label=f"where the fit puts the {'filename' if truth[1] == 'filename' else 'metadata'} tilt "
                       f"({truth[0][0] / 100:+.2f}, {truth[0][1] / 100:+.2f})")
    ax2.set_xlim(*xlim)
    ax2.set_ylim(*ylim)
    ax2.set_aspect("equal")
    ax2.set_xlabel("detector x (px)")
    ax2.set_ylabel("detector y (px)")
    ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, framealpha=0.9,
               title="blue: constant α   orange: constant β", title_fontsize=7.5)
    title = (f"predicted α {tilt[0] / 100:+.2f} ± {u[0]:.2f}°,  β {tilt[1] / 100:+.2f} ± {u[1]:.2f}°"
             f"   ({real_deg:.1f}° of real tilt off-axis)")
    if truth is not None:
        err = (tilt - truth[0]) / 100
        title += f"\n{'filename' if truth[1] == 'filename' else 'metadata'} α {truth[0][0] / 100:+.2f}, β {truth[0][1] / 100:+.2f}  →  error {err[0]:+.2f}, {err[1]:+.2f}°"
    ax2.set_title(title, fontsize=10, color="black" if ok else "darkorange")
    fig.tight_layout()
    stem = re.sub(r"[^\w.+\- ]", "_", name)
    out = PREVIEW_DIR / f"{stem}_70_tilt.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"  figure: {out.relative_to(SCRIPT_DIR.parent)}")


def run_one(cal, path, pole_override=None):
    gray = load_gray(path)
    found = find_pole(gray)
    pole, method, ok = found["pole"], found["method"], found["ok"]
    if pole_override is not None:
        pole, method, ok = np.asarray(pole_override, float), "pole given on command line", True
    truth = metadata_tilt(path.stem)
    alt = found.get("alt_pole") if pole_override is None else None
    tilt = report(cal, path.stem, found["center"], pole, method, ok, truth, alt)
    _, corr, real_deg = predict(cal, found["center"], pole)
    eye = halo07.EYE_POLES.get(path.stem)
    if eye is None and "UNKNOW" in path.stem.upper():           # TIF exports of the same frames
        eye = next(iter(halo07.EYE_POLES.values()), None)
    eye = np.asarray(eye, float) if eye is not None else None
    save_figure(cal, path.stem, gray, found, pole, ok, method, tilt, corr, real_deg, truth, eye)


# ------------------------------------------------------------------ modes
def run_unknowns(cal):
    for path in sorted(UNKNOWN_FULL.glob("*.png")):
        run_one(cal, path)
        eye = halo07.EYE_POLES.get(path.stem)
        if eye is not None:
            report(cal, path.stem + "  [eye-picked pole]", find_pole(load_gray(path))["center"],
                   np.array(eye), "user's eye (+-10 px)", True, metadata_tilt(path.stem))


def run_holdout(known):
    """Each known image in turn: refit without it, predict its tilt from its pole."""
    rows = [k for k in known if k["ref"] is not None and k["tilt"] is not None]
    print(f"{'image':40s} {'label':>14s} {'predicted':>14s} {'error (deg)':>14s}")
    errs = []
    for k in rows:
        rest = [r for r in known if r is not k]
        cal = calibrate(rest, verbose=False)
        tilt, _, _ = predict(cal, k["center"], np.asarray(k["ref"], float))
        e = (tilt - np.array(k["tilt"])) / 100
        errs.append(e)
        lab = np.array(k["tilt"]) / 100
        print(f"{k['name'][:40]:40s} {lab[0]:+6.2f},{lab[1]:+6.2f} "
              f"{tilt[0] / 100:+6.2f},{tilt[1] / 100:+6.2f} {e[0]:+6.2f},{e[1]:+6.2f}")
    errs = np.array(errs)
    rms = np.sqrt((errs ** 2).mean(axis=0))
    print(f"rms error: alpha {rms[0]:.2f} deg, beta {rms[1]:.2f} deg")

    labels = np.array([k["tilt"] for k in rows], float) / 100
    preds = labels + errs
    late = labels[:, 1] < LATE_BETA / 100
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.3))
    for ax, col, nm in ((axes[0], 0, "α"), (axes[1], 1, "β")):
        lo, hi = min(labels[:, col].min(), preds[:, col].min()) - 0.4, max(labels[:, col].max(), preds[:, col].max()) + 0.4
        ax.fill_between([lo, hi], [lo - rms[col], hi - rms[col]], [lo + rms[col], hi + rms[col]],
                        color="0.85", label=f"± rms {rms[col]:.2f}°")
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="perfect")
        ax.scatter(labels[~late, col], preds[~late, col], c="tab:green", label="22:42–23:21")
        ax.scatter(labels[late, col], preds[late, col], c="tab:red", marker="s", label="23:23–23:30")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{nm} from filename (deg)")
        ax.set_ylabel(f"{nm} predicted with that image left out (deg)")
        ax.legend(fontsize=8)
        ax.set_title(f"{nm}: leave-one-out prediction")
    ax = axes[2]                                   # error vectors in tilt space
    ax.quiver(labels[:, 0], labels[:, 1], errs[:, 0], errs[:, 1], angles="xy", scale_units="xy", scale=1,
              color=np.where(late, "tab:red", "tab:green"), width=0.006)
    ax.scatter(labels[:, 0], labels[:, 1], c=np.where(late, "tab:red", "tab:green"), s=15)
    both = np.vstack([labels, preds])
    ax.set_xlim(both[:, 0].min() - 0.5, both[:, 0].max() + 0.5)
    ax.set_ylim(both[:, 1].min() - 0.3, both[:, 1].max() + 0.3)
    ax.set_xlabel("α (deg)")
    ax.set_ylabel("β (deg)")
    ax.set_title("filename tilt → predicted tilt (arrows)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    PREVIEW_DIR.mkdir(exist_ok=True)
    out = PREVIEW_DIR / "09_holdout.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"figure: {out.relative_to(SCRIPT_DIR.parent)}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0)
    if "--edges" in args:
        i = args.index("--edges")
        EDGE_MODE = args[i + 1]
        if EDGE_MODE not in ("loose", "strict"):
            sys.exit("--edges must be 'loose' (find_centers.py style) or 'strict' (05 style)")
        del args[i:i + 2]
    print(f"Edge setting for HAADF-out lines: {EDGE_MODE} (2nd estimate: "
          f"{'strict' if EDGE_MODE == 'loose' else 'loose'})")
    known = set_line_refs(halo07.load_known())
    if args and args[0] == "--holdout":
        run_holdout(known)
        sys.exit(0)
    if not args:
        run_unknowns(calibrate(known))
        sys.exit(0)
    # A known image must not calibrate its own prediction: drop every known
    # image at the same tilt (also its HAADF-in/out twin) before fitting.
    t = metadata_tilt(Path(args[0]).stem)
    if t is not None and t[1] == "filename":
        same = [k for k in known if k["tilt"] is not None and np.allclose(k["tilt"], t[0])]
        known = [k for k in known if not any(k is s for s in same)]
        print(f"Known image: left out {len(same)} image(s) at tilt "
              f"{t[0][0] / 100:+.2f}, {t[0][1] / 100:+.2f} from the calibration "
              f"({', '.join(s['name'] for s in same)})")
    cal = calibrate(known)
    override = None
    if "--pole" in args:
        override = [float(v) for v in args[args.index("--pole") + 1].split(",")]
    run_one(cal, Path(args[0]), override)
