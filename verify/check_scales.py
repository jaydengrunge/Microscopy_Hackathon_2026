"""Do the independent pixel-to-angle "rulers" agree, and do same-tilt images give the same answer?

Run from the repo root:
    .venv/bin/python verify/check_scales.py

Rulers (all end up as mrad per pixel):
  A  disk radius        convergence semi-angle / disk radius in px
  B  alpha slope        pole motion per alpha unit, assuming 1 unit = UNIT_DEG
  C  beta slope         same, from pairs of images differing mostly in beta
  D  band widths        Bragg: width = wavelength / plane spacing (coarse exclusion test)
Also: twin consistency, and leave-one-out tilt error in stage units.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.load_data import load_file  # noqa: E402

POLES_CSV = ROOT / "data/processed/tilt_results_cnn.csv"
DISKS_CSV = ROOT / "data/processed/known/kikuchi/annotated_disks/disk_measurements.csv"
IMG_DIR = ROOT / "data/new_data"

KV = 300.0           # HAADF TIF metadata
CONV_MRAD = 24.46    # HAADF TIF metadata (convergence semi-angle)
A_LATT = 5.653       # angstrom, GaAs; AlGaAs is within ~0.15%
UNIT_DEG = 0.01      # ASSUMED degrees per filename tilt unit (unconfirmed)
SUSPECT = "-267"     # the +183 pair whose label looks off
AGREE_TOL = 0.25     # rulers within 25% count as agreeing
TWIN_TOL_PX = 5.0

FAMILIES = [(1, 1, 1), (0, 0, 2), (2, 2, 0), (1, 1, 3), (0, 0, 4)]  # low-order bands in [110]


def wavelength_angstrom(kv):
    v = kv * 1e3
    return 12.2643 / math.sqrt(v * (1 + 0.97845e-6 * v))


def band_width_mrad(hkl, lam, a=A_LATT):
    d = a / math.sqrt(sum(x * x for x in hkl))
    return 1000.0 * lam / d


def load_rows():
    rows = []
    for r in csv.DictReader(open(POLES_CSV)):
        for k in ("disk_x", "disk_y", "pole_x", "pole_y", "dx", "dy", "alpha_true", "beta_true"):
            r[k] = float(r[k])
        rows.append(r)
    return rows


def find_image(name):
    stem = name[:8]
    for p in sorted(IMG_DIR.rglob(f"{stem}*.emi")):
        if "Scanning" not in p.name and "removed" not in str(p):
            return p
    return None


def verdict(a, b):
    r = abs(a / b - 1)
    return f"{r*100:4.0f}% apart  " + ("OK" if r <= AGREE_TOL else "** DISAGREE **")


# ----------------------------------------------------------------- rulers A, B, C
def ruler_disk():
    ev = ROOT / "dev_evangeline/disk_radius.csv"
    if ev.exists():                       # per-image core-edge fits, all 17 known images (median 30.8 px)
        R = np.array([float(r["radius_px"]) for r in csv.DictReader(open(ev)) if "FluCam 00" not in r["name"]])
        s = CONV_MRAD / R
        return float(np.median(s)), float(np.percentile(s, 16)), float(np.percentile(s, 84)), float(np.median(R)), len(R), len(R)
    # partial-arc circle fits are unreliable (radii 21-48 px); use complete circles only
    rows = [r for r in csv.DictReader(open(DISKS_CSV))
            if "no aperture" not in r["filename"] and "FluCam 00" not in r["filename"]]
    good = [r for r in rows if float(r["arc_span_deg"]) >= 340 and float(r["fit_rms_px"]) < 0.5]
    R = np.array([float(r["radius_px"]) for r in good])
    s = CONV_MRAD / R
    return float(np.median(s)), float(s.min()), float(s.max()), float(np.median(R)), len(good), len(rows)


def alpha_series(known):
    S = [r for r in known if r["beta_true"] == 288]
    a = np.array([r["alpha_true"] for r in S])
    d = np.array([[r["dx"], r["dy"]] for r in S])
    slope = np.array([np.polyfit(a, d[:, 0], 1)[0], np.polyfit(a, d[:, 1], 1)[0]])
    rng = np.random.default_rng(0)
    mags = []
    for _ in range(2000):
        i = rng.integers(0, len(a), len(a))
        if len(set(a[i])) < 3:
            continue
        mags.append(np.hypot(np.polyfit(a[i], d[i, 0], 1)[0], np.polyfit(a[i], d[i, 1], 1)[0]))
    return slope, len(S), np.percentile(mags, [16, 84])


def beta_pairs(known, a_slope):
    mags = []
    for i, p in enumerate(known):
        for q in known[i + 1:]:
            da, db = q["alpha_true"] - p["alpha_true"], q["beta_true"] - p["beta_true"]
            if abs(da) <= 15 and abs(db) >= 10:
                v = np.array([q["dx"] - p["dx"], q["dy"] - p["dy"]]) - a_slope * da
                mags.append(float(np.linalg.norm(v) / abs(db)))
    return np.array(mags)


def mrad_per_px(px_per_unit):
    return UNIT_DEG * math.pi / 180 * 1000 / px_per_unit


# ----------------------------------------------------------------- ruler D (band widths)
def flatfield_z(img, disk):
    Y, X = np.indices(img.shape)
    Rb = np.hypot(X - disk[0], Y - disk[1]).round().astype(int)
    prof = np.zeros(Rb.max() + 1)
    for k in range(len(prof)):
        m = Rb == k
        prof[k] = np.median(img[m]) if m.sum() >= 3 else (prof[k - 1] if k else 1.0)
    z = (img - prof[Rb]) / np.sqrt(3 * np.maximum(prof[Rb], 1))
    return uniform_filter(z, 3)


def _sample(z, pole, disk, ang, t=0.0, S=np.arange(40, 101.0), rmin=36, rmax=115, need=25):
    u = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    n = np.array([-u[1], u[0]])
    vals = []
    for sg in (1, -1):
        x = pole[0] + sg * S * u[0] + t * n[0]
        y = pole[1] + sg * S * u[1] + t * n[1]
        v = map_coordinates(z, [y, x], order=1, mode="constant", cval=np.nan)
        rr = np.hypot(x - disk[0], y - disk[1])
        v[(rr < rmin) | (rr > rmax)] = np.nan
        vals.append(v)
    v = np.concatenate(vals)
    v = v[np.isfinite(v)]
    return v.mean() if len(v) > need else np.nan


def _fwhm(c, ts):
    i = int(np.argmax(np.where(np.abs(ts) <= 8, c, -np.inf)))
    h, b = c[i], np.percentile(c, 25)
    half = (h + b) / 2
    lo = i
    while lo > 0 and c[lo] > half:
        lo -= 1
    hi = i
    while hi < len(c) - 1 and c[hi] > half:
        hi += 1
    if lo == 0 or hi == len(c) - 1:
        return None, h - b
    xl = ts[lo] + (half - c[lo]) / (c[lo + 1] - c[lo])
    xr = ts[hi - 1] + (c[hi - 1] - half) / (c[hi - 1] - c[hi])
    return xr - xl, h - b


def band_widths_px(z, pole, disk):
    angs = np.arange(0, 180, 1.0)
    P = np.array([_sample(z, pole, disk, a) for a in angs])
    P = np.where(np.isfinite(P), P, np.nanmedian(P))
    ext = np.r_[P[-3:], P, P[:3]]
    Ps = np.convolve(ext, np.ones(5) / 5, "same")[3:-3]
    thr = np.median(Ps) + 0.8 * Ps.std()
    peaks = [i for i in range(180) if Ps[i] == Ps[np.arange(i - 6, i + 7) % 180].max() and Ps[i] > thr]
    peaks = sorted(peaks, key=lambda i: -Ps[i])[:4]
    ts = np.arange(-30, 31, 1.0)
    out = []
    for i in peaks:
        c = np.array([_sample(z, pole, disk, angs[i], t, need=20) for t in ts])
        if np.isfinite(c).sum() < 50:
            continue
        w, contrast = _fwhm(np.where(np.isfinite(c), c, np.nanmedian(c)), ts)
        if w and 3 < w < 45 and contrast > 0.3:
            out.append(w)
    return out


# ----------------------------------------------------------------- leave-one-out
def loo_rms(rows):
    d = np.array([[r["dx"], r["dy"]] for r in rows])
    t = np.array([[r["alpha_true"], r["beta_true"]] for r in rows])
    X = np.hstack([d, np.ones((len(d), 1))])
    err = []
    for i in range(len(d)):
        keep = np.arange(len(d)) != i
        coef = np.linalg.lstsq(X[keep], t[keep], rcond=None)[0]
        err.append(X[i] @ coef - t[i])
    return np.sqrt((np.array(err) ** 2).mean(0))


def main():
    rows = load_rows()
    known = [r for r in rows if r["split"] == "known" and "FluCam 00" not in r["name"]]
    unknown = [r for r in rows if r["split"] == "unknown"]
    lam = wavelength_angstrom(KV)
    print(f"inputs: {POLES_CSV.name} | {len(known)} known, {len(unknown)} unknown | {KV:.0f} kV (lambda {lam:.5f} A) | "
          f"convergence {CONV_MRAD} mrad | assumed unit {UNIT_DEG} deg/label-unit\n")

    print("=" * 74, "\nRULERS  (mrad per pixel; the four should agree)\n" + "=" * 74, sep="")
    sA, sA_lo, sA_hi, Rmed, n_good, n_all = ruler_disk()
    print(f"A  disk radius  : {sA:.3f}   (median radius {Rmed:.1f}px from {n_good} of {n_all} fits; "
          f"68% range {sA_lo:.3f}-{sA_hi:.3f}; the earlier 34.7 px shoulder estimate would give 0.705)")

    a_slope, n_a, ci = alpha_series(known)
    a_mag = float(np.linalg.norm(a_slope))
    sB = mrad_per_px(a_mag)
    print(f"B  alpha slope  : {sB:.3f}   ({n_a} images at beta=288, {a_mag:.3f} px/unit, 68% CI on scale "
          f"{mrad_per_px(ci[1]):.3f}-{mrad_per_px(ci[0]):.3f})   vs A: {verdict(sB, sA)}")

    bm = beta_pairs(known, a_slope)
    sC = mrad_per_px(float(np.median(bm)))
    print(f"C  beta slope   : {sC:.3f}   ({len(bm)} image pairs, median {np.median(bm):.3f} px/unit, range "
          f"{bm.min():.3f}-{bm.max():.3f}; pairs share images)   vs A: {verdict(sC, sA)}")
    beta_unit = float(np.median(bm)) * sA / 1000 * 180 / math.pi
    alpha_unit = a_mag * sA / 1000 * 180 / math.pi
    print(f"   => if the optics are the same for both axes, one label unit is {alpha_unit:.4f} deg for alpha "
          f"and {beta_unit:.4f} deg for beta (assumed {UNIT_DEG})")

    print("\nD  band widths  : (coarse; FWHM is only good to ~30%)")
    widths = []
    for r in known:
        if r["method"] != "lines":
            continue
        p = find_image(r["name"])
        if p is None:
            continue
        z = flatfield_z(load_file(p).data.astype(float), (r["disk_x"], r["disk_y"]))
        widths += band_widths_px(z, (r["pole_x"], r["pole_y"]), (r["disk_x"], r["disk_y"]))
    widths = np.array(widths)
    P = [band_width_mrad(h, lam) for h in FAMILIES]
    lo, hi = 0.7 * min(P), 1.3 * max(P)
    print(f"   measured {len(widths)} bands: median {np.median(widths):.1f}px (middle half "
          f"{np.percentile(widths, 25):.0f}-{np.percentile(widths, 75):.0f}px)")
    print(f"   Bragg prediction for {', '.join(str(h).replace(', ', '') for h in FAMILIES)}: "
          f"{min(P):.1f}-{max(P):.1f} mrad (allowed window {lo:.1f}-{hi:.1f})")
    for lab, s in (("A disk", sA), ("B alpha", sB), ("C beta", sC)):
        m = float(np.median(widths)) * s
        print(f"   with ruler {lab:8s}: median band = {m:5.1f} mrad  " + ("consistent" if lo <= m <= hi else "** INCONSISTENT **"))

    print("\n" + "=" * 74, "\nTWINS  (same stage tilt, HAADF in vs out -> same pole)\n" + "=" * 74, sep="")
    groups = {}
    for r in known:
        groups.setdefault((r["alpha_true"], r["beta_true"]), []).append(r)
    for (al, be), g in groups.items():
        if len(g) >= 2:
            d = math.hypot(g[0]["dx"] - g[1]["dx"], g[0]["dy"] - g[1]["dy"])
            print(f"  known  tilt ({al:+.0f},{be:+.0f}): twins differ by {d:5.1f} px   "
                  + ("OK" if d <= TWIN_TOL_PX else "** FLAG **"))
    if len(unknown) == 2:
        u0, u1 = unknown
        d = math.hypot(u0["dx"] - u1["dx"], u0["dy"] - u1["dy"])
        print(f"  UNKNOWN pair: poles differ by {d:6.1f} px   " + ("OK" if d <= TWIN_TOL_PX else "** FLAG **"))
        print("    (assumes the two UNKNOWN FluCam shots are one stage position -- UNCONFIRMED: filenames/timestamps")
        print("     fit the known in/out pattern, but image-registration tests could not separate same from different tilt)")
        for u in unknown:
            print(f"    {u['name'][:28]:28s} pole offset ({u['dx']:.1f},{u['dy']:.1f})  method: {u['method']}  "
                  f"cnn_unc={u.get('pole_cnn_unc_px', '')}px")

    print("\n" + "=" * 74, "\nLEAVE-ONE-OUT tilt error, stage units (lower is better)\n" + "=" * 74, sep="")
    for lab, sel in (("all known", known), (f"without the {SUSPECT} pair", [r for r in known if SUSPECT not in r["name"]])):
        e = loo_rms(sel)
        print(f"  {lab:28s} n={len(sel):2d}   alpha {e[0]:5.1f}   beta {e[1]:5.1f}   "
              f"(= {e[0]*UNIT_DEG:.2f} / {e[1]*UNIT_DEG:.2f} deg if 1 unit = {UNIT_DEG} deg)")


if __name__ == "__main__":
    main()
