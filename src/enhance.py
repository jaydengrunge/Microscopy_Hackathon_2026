"""
Contrast enhancement for Kikuchi (FluCam) patterns.

Methods (select with method=...):
  flatfield   denoise -> divide by Gaussian(25) background -> CLAHE -> stretch (original)
  radial      denoise -> subtract & divide by the azimuthal-mean radial profile around the
              disk (removes disk glow AND the HAADF shadow step) -> clip -> stretch
  radial_clahe  radial + CLAHE
  radial_nlm  non-local-means denoise -> radial -> CLAHE

Default = radial (ranked best by compare_enhance.py on the same-tilt pairs).

The radial methods need the disk centre/radius; if not given it is found automatically.
In the radial methods each pixel is expressed as a local z-score relative to all pixels
at the same distance from the disk centre, so a faint ring of bands just outside the
disk (all that is visible with HAADF in) gets the same contrast as the full pattern.
The disk interior is set to mid-grey so it does not dominate.

Usage:
    .venv/bin/python src/enhance.py                      # all */kikuchi/full -> */kikuchi/enhanced
    .venv/bin/python src/enhance.py --method flatfield
    .venv/bin/python src/compare_enhance.py              # rank methods on same-tilt pairs
"""
import argparse
import glob
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
METHODS = ("auto", "flatfield", "radial", "radial_clahe", "radial_nlm")
DEFAULT_METHOD = "auto"   # radial for HAADF-in (best band agreement), flatfield for HAADF-out (best calibration)


def haadf_in(x, c, r):
    """True if the HAADF detector shadow blocks the pattern beyond ~1.8 disk radii."""
    yy, xx = np.indices(x.shape)
    rho = np.hypot(xx - c[0], yy - c[1]) / r
    return float(x[(rho > 1.9) & (rho < 2.2)].mean()) < 80


def _gray(img):
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3].astype(np.uint8), cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32)


def _stretch(x, lo_p=0.5, hi_p=99.5, mask=None):
    v = x[mask] if mask is not None else x
    lo, hi = np.percentile(v, (lo_p, hi_p))
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def _find_disk(x):
    sm = cv2.GaussianBlur(x, (0, 0), 2)
    m = (sm >= np.percentile(sm, 99.0) * 0.97).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.array([x.shape[1] / 2, x.shape[0] / 2]), 20.0
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return cen[k], float(np.sqrt(st[k, cv2.CC_STAT_AREA] / np.pi))


def _radial_norm(x, c, r):
    """(x - mean(rho)) / std(rho), stats per 1-px radial bin, smoothed."""
    yy, xx = np.indices(x.shape)
    rr = np.hypot(xx - c[0], yy - c[1])
    ri = rr.astype(int)
    n = np.maximum(np.bincount(ri.ravel()), 1)
    mu = np.bincount(ri.ravel(), x.ravel()) / n
    var = np.bincount(ri.ravel(), (x ** 2).ravel()) / n - mu ** 2
    k = np.ones(5) / 5
    mu = np.convolve(mu, k, "same")
    sd = np.sqrt(np.maximum(np.convolve(var, k, "same"), 1e-6))
    z = (x - mu[ri]) / sd[ri]
    z[rr < 1.1 * r] = 0                        # neutral disk
    return np.clip(z, -3, 3), rr


def enhance_kikuchi(img, method=DEFAULT_METHOD, disk=None, bg_sigma=25.0, clip=3.0, tiles=8):
    """Grayscale image -> float32 [0, 1] with boosted Kikuchi band contrast."""
    x = _gray(img)
    if method == "auto":
        c, r = disk if disk is not None else _find_disk(x)
        method = "radial" if haadf_in(x, c, r) else "flatfield"
        disk = (c, r)
    if method == "flatfield":
        x = cv2.GaussianBlur(x, (0, 0), 1.0)
        bg = cv2.GaussianBlur(x, (0, 0), bg_sigma)
        x = x / (bg + 0.05 * max(float(bg.mean()), 1e-6))
        x8 = (_stretch(x) * 255).astype(np.uint8)
        x8 = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(x8)
        return _stretch(x8.astype(np.float32))

    c, r = disk if disk is not None else _find_disk(x)
    if method == "radial_nlm":
        x8 = np.clip(x, 0, 255).astype(np.uint8)
        x = cv2.fastNlMeansDenoising(x8, None, h=12, templateWindowSize=7, searchWindowSize=21).astype(np.float32)
        x = cv2.GaussianBlur(x, (0, 0), 0.7)
    else:
        x = cv2.GaussianBlur(x, (0, 0), 1.2)
    z, rr = _radial_norm(x, c, r)
    out = (z + 3) / 6
    if method in ("radial_clahe", "radial_nlm"):
        x8 = (out * 255).astype(np.uint8)
        x8 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(tiles, tiles)).apply(x8)
        out = x8.astype(np.float32) / 255
    out[rr < 1.1 * r] = 0.5
    return _stretch(out, mask=rr >= 1.1 * r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=None, help="glob (default: data/processed/*/kikuchi/full/*.png)")
    ap.add_argument("--out", default=None, help="output dir (default: sibling 'enhanced' folder)")
    ap.add_argument("--method", default=DEFAULT_METHOD, choices=METHODS)
    a = ap.parse_args()
    paths = sorted(glob.glob(a.input) if a.input else glob.glob(str(PROC / "*/kikuchi/full/*.png")))
    for p in paths:
        p = Path(p)
        out = Path(a.out) if a.out else p.parent.parent / "enhanced"
        out.mkdir(parents=True, exist_ok=True)
        e = enhance_kikuchi(cv2.imread(str(p), cv2.IMREAD_UNCHANGED), method=a.method)
        cv2.imwrite(str(out / p.name), (e * 255).astype(np.uint8))
    print(f"wrote {len(paths)} images ({a.method})")


if __name__ == "__main__":
    main()
