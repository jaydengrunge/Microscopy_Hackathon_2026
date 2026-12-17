"""Locate the bright-disk centre and the Kikuchi-band convergence point (pole)
in every processed FluCam pattern, then relate their offset to stage tilt.

Pipeline (per image, using data/processed/<split>/kikuchi/full/*.png):
  1. Disk centre  – centroid of the largest near-saturated blob.
  2. Pole         – Kikuchi band edges are straight lines that converge on the
                    zone axis. Detect them with Canny + Hough, then find the
                    point closest (robust least squares) to all lines.
  3. Calibration  – on the known-tilt images fit a linear map
                        [alpha, beta] = A @ (pole - disk) + b
                    b is the stage tilt at which the pole sits on the disk
                    (i.e. the zone axis); A gives tilt direction and scale.
  4. Correction   – for each image: d_tilt = -A @ (pole - disk).

Outputs:
  data/processed/<split>/kikuchi/annotated/*.png   labelled images
  data/tables/tilt_results.csv                     per-image numbers
Tilt values are in the same units as the filenames (to be confirmed, likely 0.1 deg).
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.feature import canny
from skimage.transform import hough_line, hough_line_peaks

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TABLES = ROOT / "data" / "tables"
SPLITS = ("known", "unknown")


# ----------------------------------------------------------------------------- parsing
def parse_tilt(name: str):
    """'22.42.59 FluCam -308 +288 no HAADF' -> (-308, 288); 'FluCam 00' -> (0, 0)."""
    m = re.search(r"FluCam\s*([+-]?\d+)\s+([+-]?\d+)", name)
    if m:
        return float(m.group(1)), float(m.group(2))
    if re.search(r"FluCam\s+00\b", name):
        return 0.0, 0.0
    return None


# ----------------------------------------------------------------------------- detection
def find_disk(img: np.ndarray):
    """Centre (x, y) and radius of the bright central disk."""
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


def detect_lines(img, disk_c, disk_r, n_lines=40):
    """Hough lines (theta, rho) from band edges, ignoring the disk rim."""
    sm = ndi.gaussian_filter(img, 1.5)
    # remove the slow radial fall-off so band edges dominate
    bg = ndi.gaussian_filter(img, 25)
    hp = sm - bg
    edges = canny(hp, sigma=2.5, low_threshold=None, high_threshold=None,
                  use_quantiles=False)
    yy, xx = np.indices(img.shape)
    rr = np.hypot(xx - disk_c[0], yy - disk_c[1])
    edges &= rr > disk_r * 1.35          # drop the disk edge
    edges &= rr < img.shape[0] * 0.45     # drop noisy outer region
    edges &= img > np.percentile(img, 40)  # drop dark noisy background
    thetas = np.linspace(-np.pi / 2, np.pi / 2, 360, endpoint=False)
    h, th, rho = hough_line(edges, theta=thetas)
    _, t, r = hough_line_peaks(h, th, rho, num_peaks=n_lines,
                               min_distance=6, min_angle=4)
    return np.array(t), np.array(r), edges


def intersect_lines(theta, rho, init, iters=30, c=15.0):
    """Robust (Cauchy IRLS) point minimising distance to lines x cos t + y sin t = rho."""
    if len(theta) < 2:
        return init, np.inf, np.zeros(len(theta), bool)
    A = np.column_stack([np.cos(theta), np.sin(theta)])
    p = np.asarray(init, float)
    w = np.ones(len(theta))
    for _ in range(iters):
        res = A @ p - rho
        w = 1.0 / (1.0 + (res / c) ** 2)
        W = A * w[:, None]
        p_new = np.linalg.lstsq(W.T @ A, W.T @ rho, rcond=None)[0]
        if np.linalg.norm(p_new - p) < 1e-3:
            p = p_new
            break
        p = p_new
    res = A @ p - rho
    inl = np.abs(res) < 2 * c
    spread = np.sqrt(np.average(res ** 2, weights=w)) / np.sqrt(max(inl.sum() - 2, 1))
    return p, spread, inl


def find_pole(img, disk_c, disk_r):
    theta, rho, edges = detect_lines(img, disk_c, disk_r)
    # start from the disk centre; the pole is normally within a few disk radii
    pole, sigma, inl = intersect_lines(theta, rho, disk_c)
    return pole, sigma, theta, rho, inl


# ----------------------------------------------------------------------------- HAADF-in handling
def shadow_radius(img, disk_c, disk_r, thresh=80):
    """Radius where the HAADF detector shadow begins, or None if HAADF is out.

    With the HAADF detector inserted, everything beyond ~1.8 disk radii is
    blocked: processed intensity at 1.9-2.2 r is ~35-40 vs >115 with HAADF out.
    """
    yy, xx = np.indices(img.shape)
    ri = np.hypot(xx - disk_c[0], yy - disk_c[1]).astype(int)
    prof = np.bincount(ri.ravel(), img.ravel()) / np.maximum(np.bincount(ri.ravel()), 1)
    outer = prof[int(1.9 * disk_r):int(2.2 * disk_r) + 1].mean()
    if outer > thresh:
        return None
    k = next((k for k in range(int(1.2 * disk_r), int(2.5 * disk_r)) if prof[k] < 0.5 * prof[int(1.2 * disk_r)]),
             int(1.8 * disk_r))
    return k


def symmetry_pole(img, disk_c, disk_r, rmax, sig=2.0, search=80):
    """Pole = centre of 2-fold point symmetry of the Kikuchi pattern.

    Kikuchi bands pass through the pole, so the pattern is roughly
    centrosymmetric about it. Cross-correlating the (radially flattened,
    band-passed) image with its 180-degree rotation peaks at 2*pole.
    Uses every visible pixel, so it works on the small ring left when the
    HAADF detector blocks the outer pattern.
    """
    from scipy.signal import fftconvolve
    lg = img.astype(float)
    yy, xx = np.indices(img.shape)
    rr = np.hypot(xx - disk_c[0], yy - disk_c[1])
    ri = rr.astype(int)
    prof = np.bincount(ri.ravel(), lg.ravel()) / np.maximum(np.bincount(ri.ravel()), 1)
    f = lg - ndi.uniform_filter1d(prof, 3)[ri]
    f = ndi.gaussian_filter(f, sig) - ndi.gaussian_filter(f, 8 * sig)
    w = ((rr < rmax - 3) & ~((rr > 0.85 * disk_r) & (rr < 1.2 * disk_r))).astype(float)
    fw = f * w
    num = fftconvolve(fw, fw, mode="full")
    # overlap energy sum_x w(x) f(x)^2 w(s-x); identical for both halves by x -> s-x
    den = np.abs(fftconvolve(w * f ** 2, w, mode="full")) + 1e-9
    ov = fftconvolve(w, w, mode="full")
    C = np.where(ov > 0.3 * ov.max(), num / den, -1)
    cy, cx = 2 * disk_c[1], 2 * disk_c[0]
    y0, x0 = int(cy - 2 * search), int(cx - 2 * search)
    sub = C[y0:y0 + 4 * search, x0:x0 + 4 * search]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    return np.array([(x0 + ix) / 2, (y0 + iy) / 2]), float(sub.max())


# ----------------------------------------------------------------------------- calibration
def fit_tilt_map(D, T, k=2.5, max_iter=10):
    """Robust fit of T = D @ A.T + b with iterative outlier rejection.

    Returns A (2x2), b (2,), leave-one-out RMS per axis (on inliers), inlier mask.
    """
    X = np.column_stack([D, np.ones(len(D))])
    keep = np.ones(len(D), bool)
    for _ in range(max_iter):
        coef, *_ = np.linalg.lstsq(X[keep], T[keep], rcond=None)
        res = np.linalg.norm((T - X @ coef) / T[keep].std(axis=0), axis=1)
        scale = 1.4826 * np.median(res[keep]) + 1e-9
        new = res < k * scale
        if new.sum() < 5 or np.array_equal(new, keep):
            break
        keep = new
    A, b = coef[:2].T, coef[2]
    idx = np.flatnonzero(keep)
    loo = []
    for i in idx:
        m = keep.copy()
        m[i] = False
        ci, *_ = np.linalg.lstsq(X[m], T[m], rcond=None)
        loo.append(T[i] - X[i] @ ci)
    rms = np.sqrt(np.mean(np.square(loo), axis=0))
    return A, b, rms, keep


# ----------------------------------------------------------------------------- plotting
def annotate(img, name, disk_c, disk_r, pole, theta, rho, inl, text, out):
    h, w = img.shape
    fig, ax = plt.subplots(figsize=(6, 6), dpi=110)
    ax.imshow(img, cmap="gray")
    xs = np.array([0, w])
    for t, r, ok in zip(theta, rho, inl):
        if abs(np.sin(t)) > 1e-3:
            ys = (r - xs * np.cos(t)) / np.sin(t)
            ax.plot(xs, ys, lw=0.6, alpha=0.6, color="tab:cyan" if ok else "tab:gray")
        else:
            ax.axvline(r / np.cos(t), lw=0.6, alpha=0.6, color="tab:cyan")
    ax.add_patch(plt.Circle(disk_c, disk_r, fill=False, color="lime", lw=1))
    ax.plot(*disk_c, "+", color="lime", ms=14, mew=2, label="disk center")
    ax.plot(*pole, "x", color="red", ms=14, mew=2.5, label="band convergence (pole)")
    ax.annotate("", xy=pole, xytext=disk_c,
                arrowprops=dict(arrowstyle="->", color="yellow", lw=1.5))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_title(name, fontsize=9)
    # ax.text(0.01, 0.01, text, transform=ax.transAxes, color="white", fontsize=8,
            # va="bottom", family="monospace",
            # bbox=dict(facecolor="black", alpha=0.6, lw=0))
    ax.legend(loc="upper right", fontsize=7)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--enhanced", action="store_true",
                    help="detect bands on kikuchi/enhanced/*.png (from src/enhance.py); disk and "
                         "HAADF shadow are still measured on the raw kikuchi/full image")
    ap.add_argument("--cnn", action="store_true",
                    help="use CNN predictions from src/haadf_restore.py predict: HAADF-in pole from the "
                         "CNN, all annotations drawn on the CNN-restored pattern (implies --enhanced)")
    ap.add_argument("--cnn-max-unc", type=float, default=15.0,
                    help="fall back to the symmetry method if the CNN pole uncertainty exceeds this (px)")
    args = ap.parse_args()
    if args.cnn:
        args.enhanced = True
    tag = "_cnn" if args.cnn else ("_enhanced" if args.enhanced else "")
    cnn = {}
    if args.cnn:
        import json
        cnn = json.loads((PROC / "haadf_restore" / "predictions.json").read_text())

    rows = []
    for split in SPLITS:
        for p in sorted((PROC / split / "kikuchi" / "full").glob("*.png")):
            raw = np.asarray(Image.open(p).convert("L"), float)
            disk_c, disk_r = find_disk(raw)
            rs = shadow_radius(raw, disk_c, disk_r)
            img = raw
            if args.enhanced:
                ep = PROC / split / "kikuchi" / "enhanced" / p.name
                if not ep.exists():
                    print(f"[skip] no enhanced image for {p.name} (run src/enhance.py)")
                    continue
                img = np.asarray(Image.open(ep).convert("L"), float)
            pred = cnn.get(f"{split}/{p.stem}")
            show = img
            cnn_unc = None
            if pred is not None:
                show = np.asarray(Image.open(pred["restored"]).convert("L"), float)
                cnn_unc = pred["unc"]
            if rs is None:                                   # HAADF out: band-line method
                pole, sigma, theta, rho, inl = find_pole(img, disk_c, disk_r)
                method = "lines"
            elif pred is not None and pred["unc"] <= args.cnn_max_unc:   # HAADF in: CNN pole
                cnn_pole = np.array(pred["pole"])
                sym_pole, _ = symmetry_pole(img, disk_c, disk_r, rs)
                _, _, theta, rho, _ = find_pole(show, disk_c, disk_r)     # lines for display only
                inl = np.zeros(len(theta), bool)
                # CV: symmetry is more precise when the pole is inside the visible ring (0.8-2.3 px),
                # CNN when it is outside (12 vs 52 px). Use symmetry when both agree.
                if np.linalg.norm(sym_pole - cnn_pole) < 10:
                    pole, sigma, method = sym_pole, 3.0, "symmetry (HAADF in, confirmed by cnn)"
                else:
                    pole, sigma, method = cnn_pole, max(pred["unc"], 12.0), "cnn (HAADF in)"
            else:                                            # HAADF in: symmetry method
                pole, score = symmetry_pole(img, disk_c, disk_r, rs)
                theta, rho, inl = np.array([]), np.array([]), np.zeros(0, bool)
                # pole further out than the visible ring cannot be trusted
                sigma = 5.0 if np.linalg.norm(pole - disk_c) < rs else 30.0
                method = f"symmetry (HAADF in, ring r<{rs})" + (" [cnn unc too high]" if pred else "")
            rows.append(dict(split=split, name=p.stem, path=p, img=show,
                             disk=disk_c, r=disk_r, pole=pole, sigma=sigma, cnn_unc=cnn_unc,
                             theta=theta, rho=rho, inl=inl, method=method, haadf=rs is not None,
                             tilt=parse_tilt(p.stem) if split == "known" else None))

    # calibrate only on HAADF-out known images with a confident pole.
    # HAADF-in poles are estimated from a ~20 px ring and are too unreliable for calibration.
    # "FluCam 00" has the same timestamp and identical pattern as "-267 +183" -> not a real (0, 0) tilt
    cal = [r for r in rows if r["tilt"] is not None and not r["haadf"] and r["inl"].sum() >= 6
           and not re.search(r"FluCam\s+00\b", r["name"])]
    D = np.array([r["pole"] - r["disk"] for r in cal])
    T = np.array([r["tilt"] for r in cal])
    A, b, rms, keep = fit_tilt_map(D, T)
    for r, k in zip(cal, keep):
        r["cal"] = "inlier" if k else "outlier"
    print(f"Calibration on {keep.sum()}/{len(cal)} images "
          f"(outliers: {[r['name'] for r, k in zip(cal, keep) if not k]})")
    print(f"  zone-axis tilt b = alpha {b[0]:+.1f}, beta {b[1]:+.1f}")
    print(f"  A (tilt per px) =\n{A}")
    print(f"  leave-one-out RMS: alpha {rms[0]:.1f}, beta {rms[1]:.1f}")
    # pixel direction in which the pole moves for +1 alpha / +1 beta
    Ainv = np.linalg.inv(A)
    for k, ax_name in enumerate(("alpha", "beta")):
        v = Ainv[:, k]
        print(f"  +1 {ax_name} moves pole by ({v[0]:+.2f}, {v[1]:+.2f}) px (x right, y down)")

    out_csv = TABLES / f"tilt_results{tag}.csv"
    with open(out_csv, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["split", "name", "disk_x", "disk_y", "pole_x", "pole_y", "dx", "dy",
                     "n_lines", "pole_sigma_px", "alpha_true", "beta_true",
                     "alpha_est", "beta_est", "d_alpha", "d_beta", "d_alpha_unc", "d_beta_unc",
                     "calibration", "method", "pole_cnn_unc_px"])
        for r in rows:
            d = r["pole"] - r["disk"]
            est = A @ d + b                     # estimated current stage tilt
            corr = -A @ d                       # tilt change to bring pole onto disk
            # uncertainty: calibration LOO error + pole-localisation error propagated
            loc = np.abs(A) @ np.array([r["sigma"], r["sigma"]])
            unc = np.sqrt(rms ** 2 + loc ** 2)
            ta, tb = r["tilt"] if r["tilt"] else (np.nan, np.nan)
            cu = r.get("cnn_unc")
            wr.writerow([r["split"], r["name"], *np.round(r["disk"], 1), *np.round(r["pole"], 1),
                         *np.round(d, 1), int(r["inl"].sum()), round(float(r["sigma"]), 2),
                         ta, tb, *np.round(est, 1), *np.round(corr, 1), *np.round(unc, 1),
                         r.get("cal", "not used"), r["method"],
                         round(float(cu), 2) if cu is not None else ""])

            if not r["haadf"]:
                conf = f"lines {r['inl'].sum()}\n"
            elif r["method"].startswith("cnn"):
                conf = f"HAADF in: CNN ±{r['sigma']:.0f}px\n"
            elif "confirmed" in r["method"]:
                conf = "HAADF in: sym+CNN agree\n"
            else:
                conf = "HAADF in: LOW CONF\n"
            text = (f"disk  ({r['disk'][0]:.0f},{r['disk'][1]:.0f})\n"
                    f"pole  ({r['pole'][0]:.0f},{r['pole'][1]:.0f})  " + conf)
            if r["tilt"]:
                text += f"true  a={ta:+.0f} b={tb:+.0f}\n"
            text += (f"est   a={est[0]:+.0f} b={est[1]:+.0f}\n"
                     f"TILT  da={corr[0]:+.0f}±{unc[0]:.0f}  db={corr[1]:+.0f}±{unc[1]:.0f}")
            out_dir = PROC / r["split"] / "kikuchi" / f"annotated{tag}"
            out_dir.mkdir(parents=True, exist_ok=True)
            annotate(r["img"], r["name"], r["disk"], r["r"], r["pole"], r["theta"],
                     r["rho"], r["inl"], text, out_dir / f"{r['name']}.png")
            print(f"{r['split']:7s} {r['name']:40s} d=({d[0]:+6.1f},{d[1]:+6.1f}) "
                  f"true=({ta:+5.0f},{tb:+5.0f}) est=({est[0]:+5.0f},{est[1]:+5.0f}) "
                  f"tilt by ({corr[0]:+5.0f},{corr[1]:+5.0f})")
    print(f"\nWrote {out_csv.relative_to(ROOT)} and annotated images.")


if __name__ == "__main__":
    main()
