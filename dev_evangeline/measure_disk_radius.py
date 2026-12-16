"""Robust CBED disk centre + radius with a per-image uncertainty.

Why this exists
---------------
The degree-per-pixel scale depends on the disk radius, but the three earlier
estimates disagreed:

  * find_disk / detect_disk.py (blob)      ~30.5 px  -- the SATURATED CORE
  * Emily's circle fit (thresh frac 0.15)  ~34.7 px  -- the HALO / shoulder,
                                                         and only on the ~4-6
                                                         images with a full rim
  * azimuthal half-max of the raw profile  ~50   px  -- the outer DIFFUSE HALO

A FluCam diffraction pattern is not a bright disk on a dark field. It has a
saturated bright core (edge ~30 px), a diffuse shoulder, and a sharp outer
halo rim at ~51 px. The feature that defines the convergence disk -- and the
one the independent tilt-data SVD validates (24.46 mrad / 0.805 mrad/px =
30.4 px) -- is the CORE edge, not the halo.

Method
------
1. Centre: intensity-weighted centroid of the near-saturated core
   (>= 0.97 * 99th percentile after a sigma=2 blur). This is stable across the
   set (optical axis is fixed) and is the same seed find_disk uses.
2. Cast `nray` rays from the centre. On each ray, read the sub-pixel radial
   intensity profile and take the FIRST outward crossing of a fixed fraction
   `frac` of that ray's own core-plateau level. A per-ray, local level is
   immune to the diffuse halo and to the global background changing between
   images.
3. Robustly combine the per-ray edge points: MAD-based rejection removes the
   minority of rays where a Kikuchi band cuts the rim, then a bounded Taubin
   circle fit refines the centre (clamped to <=3 px of the core seed so bands
   cannot drag it off the optical axis).
4. radius_px   = mean radius of the inlier edge points about the final centre.
   radius_sigma_px = standard deviation of those inlier radii = the azimuthal
   scatter of the edge. It is small (~0.3-0.7 px) on clean rims and large
   (2-4 px) when bands corrupt much of the rim, so it is an honest per-image
   confidence that still produces a number on band-cut images.

Only numpy + OpenCV are required (no scipy/skimage).
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

# ----- parameters -----------------------------------------------------------
FRAC = 0.92        # fraction of the core plateau that defines the edge level
NRAY = 360         # rays cast per image
RMAX = 56.0        # px, outer sampling limit (stays inside the ~51 px halo rim)
RSTEP = 0.25       # px, radial sampling step
RAY_SIGMA = 1.2    # px, smoothing along each ray
CORE_SEED_BLUR = 2.0
CENTER_CLAMP = 3.0  # px, max centre move away from the core seed
MAD_K = 2.5         # inlier gate in robust sigmas


def core_centroid(img: np.ndarray) -> tuple[float, float]:
    """Intensity-weighted centroid of the near-saturated core (stable seed)."""
    sm = cv2.GaussianBlur(img, (0, 0), CORE_SEED_BLUR)
    mask = sm >= np.percentile(sm, 99.0) * 0.97
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return img.shape[1] / 2.0, img.shape[0] / 2.0
    w = sm[mask]
    return float(np.average(xs, weights=w)), float(np.average(ys, weights=w))


def _taubin(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Taubin algebraic circle fit -> (centre_x, centre_y)."""
    xm, ym = x.mean(), y.mean()
    u, v = x - xm, y - ym
    Suu, Svv, Suv = (u * u).sum(), (v * v).sum(), (u * v).sum()
    A = np.array([[Suu, Suv], [Suv, Svv]])
    b = 0.5 * np.array([(u * u * u).sum() + (u * v * v).sum(),
                        (v * v * v).sum() + (v * u * u).sum()])
    uc, vc = np.linalg.solve(A, b)
    return float(uc + xm), float(vc + ym)


def _edge_points(img, cx, cy, frac=FRAC, nray=NRAY, rmax=RMAX, step=RSTEP):
    """First outward crossing of frac*plateau on each ray -> edge point cloud."""
    H, W = img.shape
    angs = np.linspace(0, 2 * np.pi, nray, endpoint=False)
    Rs = np.arange(1.0, rmax, step)
    ex, ey, er = [], [], []
    for a in angs:
        xs = cx + Rs * np.cos(a)
        ys = cy + Rs * np.sin(a)
        if not ((xs >= 0).all() and (xs < W - 1).all()
                and (ys >= 0).all() and (ys < H - 1).all()):
            continue
        vals = cv2.remap(img.astype(np.float32),
                         xs.astype(np.float32).reshape(-1, 1),
                         ys.astype(np.float32).reshape(-1, 1),
                         cv2.INTER_LINEAR).ravel()
        v = cv2.GaussianBlur(vals.reshape(-1, 1), (0, 0), RAY_SIGMA).ravel()
        plateau = np.median(v[(Rs >= 2) & (Rs <= 8)])
        lev = plateau * frac
        idx = np.where((v[:-1] >= lev) & (v[1:] < lev) & (Rs[:-1] >= 10))[0]
        if len(idx) == 0:
            continue
        k = idx[0]
        t = (v[k] - lev) / (v[k] - v[k + 1] + 1e-9)
        R = Rs[k] + t * step
        ex.append(cx + R * np.cos(a))
        ey.append(cy + R * np.sin(a))
        er.append(R)
    return np.array(ex), np.array(ey), np.array(er)


def measure_disk(img: np.ndarray) -> dict:
    """Return centre, radius, sigma and bookkeeping for one grayscale image."""
    cx0, cy0 = core_centroid(img)
    cx, cy = cx0, cy0
    ex = ey = er = None
    keep = None
    for _ in range(3):
        ex, ey, er = _edge_points(img, cx, cy)
        if len(er) < 8:
            break
        r0 = np.median(er)
        mad = np.median(np.abs(er - r0)) * 1.4826 + 1e-9
        keep = np.abs(er - r0) < MAD_K * mad
        tcx, tcy = _taubin(ex[keep], ey[keep])
        if np.hypot(tcx - cx0, tcy - cy0) <= CENTER_CLAMP:  # stay on optical axis
            cx, cy = tcx, tcy
    rr = np.hypot(ex - cx, ey - cy)
    r0 = np.median(rr)
    mad = np.median(np.abs(rr - r0)) * 1.4826 + 1e-9
    inl = np.abs(rr - r0) < MAD_K * mad
    return {
        "disk_x": round(cx, 2),
        "disk_y": round(cy, 2),
        "radius_px": round(float(rr[inl].mean()), 2),
        "radius_sigma_px": round(float(rr[inl].std(ddof=1)), 2),
        "method": "radial_edge_frac0.92",
        "n_inlier": int(inl.sum()),
        "n_ray": len(er),
    }


def load_gray(path: Path) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(path)
    if raw.ndim == 3:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    return raw.astype(np.float64)


def run(image_dir: str, out_csv: str, pattern: str = "*.png") -> None:
    image_dir = Path(image_dir)
    rows = []
    for p in sorted(image_dir.glob(pattern)):
        m = measure_disk(load_gray(p))
        m["name"] = p.stem
        rows.append(m)
    fields = ["name", "disk_x", "disk_y", "radius_px", "radius_sigma_px", "method"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    r = np.array([m["radius_px"] for m in rows])
    print(f"wrote {out_csv}: {len(rows)} rows")
    print(f"radius mean={r.mean():.2f} std={r.std(ddof=1):.2f} "
          f"min={r.min():.2f} max={r.max():.2f} CV={100*r.std(ddof=1)/r.mean():.1f}%")


if __name__ == "__main__":
    import sys
    img_dir = sys.argv[1] if len(sys.argv) > 1 else "data/processed/known/kikuchi/full"
    out = sys.argv[2] if len(sys.argv) > 2 else "dev_evangeline/disk_radius.csv"
    run(img_dir, out)
