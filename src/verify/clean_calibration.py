"""Calibrate pole offset -> stage tilt on the images that behave, and say what the others imply.

Run from the repo root:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl .venv/bin/python -W ignore -m src.verify.clean_calibration

Model (forward):   pole offset (px) = c + alpha * a_vec + beta * b_vec        (a_vec, b_vec in px per label unit)
Fitted twice:      free (b_vec any direction)   and   constrained (b_vec perpendicular to a_vec, as for a
                   double-tilt holder).
Degrees:           the physical pixel scale comes from the disk radius / convergence angle (ruler A in
                   check_scales.py), so a label unit becomes degrees without assuming 0.01.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src.verify import check_scales as cs  # noqa: E402

CSV = ROOT / "data/tables/tilt_results_cnn.csv"
CLEAN_BETA_MIN = 288   # images below this beta do not move the way the 288-and-up images do (see pole_uncertainty.py)


def load():
    rows = []
    for r in csv.DictReader(open(CSV)):
        if r["split"] != "known" or "FluCam 00" in r["name"]:
            continue
        rows.append(dict(name=r["name"], t=np.array([float(r["alpha_true"]), float(r["beta_true"])]),
                         d=np.array([float(r["dx"]), float(r["dy"])]), method=r["method"]))
    return rows


def load_unknown():
    out = []
    for r in csv.DictReader(open(CSV)):
        if r["split"] == "unknown":
            out.append(dict(name=r["name"], d=np.array([float(r["dx"]), float(r["dy"])]), method=r["method"],
                            cnn_unc=r.get("pole_cnn_unc_px", "")))
    return out


def fit_free(T, D):
    X = np.column_stack([T, np.ones(len(T))])
    coef = np.linalg.lstsq(X, D, rcond=None)[0]           # rows: a_vec, b_vec, c
    return coef[0], coef[1], coef[2]


def fit_perp(T, D):
    a0, b0, _ = fit_free(T, D)
    n = np.array([-a0[1], a0[0]]) / np.linalg.norm(a0)
    n *= np.sign(n @ b0) or 1.0                           # perpendicular to alpha, on beta's side
    rows, y = [], []
    for t, d in zip(T, D):                                # unknowns: a_x, a_y, k, c_x, c_y
        rows.append([t[0], 0, t[1] * n[0], 1, 0]); y.append(d[0])
        rows.append([0, t[0], t[1] * n[1], 0, 1]); y.append(d[1])
    p = np.linalg.lstsq(np.array(rows), np.array(y), rcond=None)[0]
    return p[:2], p[2] * n, p[3:]


def to_tilt(a, b, c, d):
    return np.linalg.solve(np.column_stack([a, b]), d - c)


def loo(T, D, fitter):
    err_px, err_t = [], []
    for i in range(len(T)):
        m = np.arange(len(T)) != i
        a, b, c = fitter(T[m], D[m])
        err_px.append(np.linalg.norm(c + T[i, 0] * a + T[i, 1] * b - D[i]))
        err_t.append(to_tilt(a, b, c, D[i]) - T[i])
    return np.array(err_px), np.array(err_t)


def units_deg(a, b, px_per_deg):
    return np.linalg.norm(a) / px_per_deg, np.linalg.norm(b) / px_per_deg


def main():
    rows = load()
    clean = [r for r in rows if r["t"][1] >= CLEAN_BETA_MIN]
    odd = [r for r in rows if r["t"][1] < CLEAN_BETA_MIN]
    T = np.array([r["t"] for r in clean]); D = np.array([r["d"] for r in clean])

    s_mrad, *_ = cs.ruler_disk()
    px_per_deg = (math.pi / 180 * 1000) / s_mrad
    print(f"clean images (beta >= {CLEAN_BETA_MIN}): {len(clean)}   set aside: {len(odd)}   "
          f"physical scale {s_mrad:.3f} mrad/px = {px_per_deg:.1f} px/deg (disk radius / 24.46 mrad)\n")

    fits = {"free": fit_free(T, D), "perpendicular": fit_perp(T, D)}
    for name, (a, b, c) in fits.items():
        ua, ub = units_deg(a, b, px_per_deg)
        ang = math.degrees(math.acos(abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b)))
        t0 = to_tilt(a, b, c, np.zeros(2))
        ep, et = loo(T, D, fit_free if name == "free" else fit_perp)
        print(f"{name.upper()} fit")
        print(f"  alpha moves the pole {np.linalg.norm(a):.3f} px/unit   beta {np.linalg.norm(b):.3f} px/unit   "
              f"(angle between axes {ang:.0f} deg)")
        print(f"  => 1 alpha unit = {ua:.4f} deg   1 beta unit = {ub:.4f} deg   (ratio beta/alpha {ub / ua:.1f}x)")
        print(f"  aligned (pole at disk centre) at alpha {t0[0]:+.0f}, beta {t0[1]:+.0f} label units")
        print(f"  leave-one-out: pole {np.median(ep):.1f} px median ({ep.mean():.1f} mean, {ep.max():.1f} worst); "
              f"tilt  alpha {np.sqrt((et[:, 0] ** 2).mean()):.1f}  beta {np.sqrt((et[:, 1] ** 2).mean()):.1f} label units"
              f"  = {np.sqrt((et[:, 0] ** 2).mean()) * ua:.2f} / {np.sqrt((et[:, 1] ** 2).mean()) * ub:.2f} deg\n")

    a, b, c = fits["perpendicular"]
    rng = np.random.default_rng(0)
    uas, ubs = [], []
    for _ in range(500):
        i = rng.integers(0, len(T), len(T))
        if len(set(T[i, 0])) < 3 or len(set(T[i, 1])) < 2:
            continue
        aa, bb, _ = fit_perp(T[i], D[i])
        u = units_deg(aa, bb, px_per_deg); uas.append(u[0]); ubs.append(u[1])
    print(f"bootstrap over images (68%): alpha unit {np.percentile(uas, 16):.4f}-{np.percentile(uas, 84):.4f} deg, "
          f"beta unit {np.percentile(ubs, 16):.4f}-{np.percentile(ubs, 84):.4f} deg   "
          f"(physical scale itself is good to ~4%)")

    angs = []
    rng2 = np.random.default_rng(1)
    for _ in range(500):
        i = rng2.integers(0, len(T), len(T))
        if len(set(T[i, 0])) < 3:
            continue
        aa, _, _ = fit_free(T[i], D[i])
        angs.append(math.degrees(math.atan2(aa[1], aa[0])) % 180)
    a_ang = math.degrees(math.atan2(a[1], a[0])) % 180
    lo_a, hi_a = np.percentile(angs, [16, 84])
    print(f"\nALPHA-AXIS DIRECTION in the image (a line, so angle mod 180; image x right, y down): "
          f"{a_ang:.1f} deg (68% {lo_a:.1f}-{hi_a:.1f})")
    cands = [("metadata 'STEM rotation correction' 103.5", 103.5),
             ("Emily's fit: 14.5 deg from image -y (one sign)", (-90 + 14.5) % 180),
             ("Emily's fit: 14.5 deg from image -y (other sign)", (-90 - 14.5) % 180),
             ("metadata 'STEM rotation' -8", -8 % 180)]
    for lab, v in cands:
        dd = (v - a_ang + 90) % 180 - 90
        print(f"   {lab:52s} {v:6.1f}   differs by {dd:+5.1f} deg   " + ("inside 68% range" if lo_a <= v <= hi_a else ""))
    print("   caution: with several candidates and +-3 deg tolerance, a chance match is ~1 in 4; a match to the one candidate "
          "chosen in advance (103.5) is more telling than a hit among many.")

    ua, ub = units_deg(a, b, px_per_deg)
    _, et = loo(T, D, fit_perp)
    sa, sb = np.sqrt((et ** 2).mean(0))
    t0 = to_tilt(a, b, c, np.zeros(2))
    lo, hi = T.min(0), T.max(0)
    print("\nPRELIMINARY CORRECTIONS FOR THE UNKNOWN IMAGES (perpendicular clean fit; tilt that brings the pole to the disk centre)")
    print(f"  calibrated range: alpha {lo[0]:.0f}..{hi[0]:.0f}, beta {lo[1]:.0f}..{hi[1]:.0f} label units; "
          f"LOO tilt error alpha +-{sa:.0f} ({sa * ua:.2f} deg), beta +-{sb:.0f} ({sb * ub:.2f} deg)")
    for u in load_unknown():
        if u["method"] != "lines":
            print(f"  {u['name']}: NOT USABLE - method '{u['method']}' (CNN uncertainty {u['cnn_unc']} px)")
            continue
        t = to_tilt(a, b, c, u["d"])
        corr = t0 - t
        out = [f"{k} {t[i]:+.0f} is {max(lo[i] - t[i], t[i] - hi[i]):.0f} units outside the calibrated range"
               for i, k in enumerate(("alpha", "beta")) if t[i] < lo[i] or t[i] > hi[i]]
        print(f"  {u['name']}: pole offset ({u['d'][0]:.0f},{u['d'][1]:.0f}) px")
        print(f"     implied tilt  alpha {t[0]:+.0f}, beta {t[1]:+.0f} label units   (aligned position: {t0[0]:+.0f}, {t0[1]:+.0f})")
        print(f"     CORRECTION    d_alpha {corr[0]:+.0f} units = {corr[0] * ua:+.2f} deg,   d_beta {corr[1]:+.0f} units = {corr[1] * ub:+.2f} deg")
        print(f"     uncertainty   calibration +-{sa * ua:.2f} / +-{sb * ub:.2f} deg, plus pole noise (~7 px at this distance) "
              f"~ +-{7 / np.linalg.norm(a) * ua:.2f} / +-{7 / np.linalg.norm(b) * ub:.2f} deg")
        if out:
            print("     CAUTION: " + "; ".join(out) + " -> extrapolation, treat as less certain")

    print("\nWHAT THE SET-ASIDE IMAGES' POLES IMPLY (perpendicular clean fit) vs their labels")
    print(f"  {'image':38s} {'label (a,b)':>14s}  {'implied (a,b)':>15s}  {'label - implied':>16s}")
    for r in sorted(odd, key=lambda r: (r["t"][1], r["t"][0])):
        ti = to_tilt(a, b, c, r["d"])
        diff = r["t"] - ti
        print(f"  {r['name'][:38]:38s} ({r['t'][0]:+5.0f},{r['t'][1]:+4.0f})  ({ti[0]:+6.0f},{ti[1]:+5.0f})   "
              f"({diff[0]:+6.0f},{diff[1]:+5.0f})")
    print("  (if these labels were just offset by a constant, the last column would be the same for every row)")


if __name__ == "__main__":
    main()
