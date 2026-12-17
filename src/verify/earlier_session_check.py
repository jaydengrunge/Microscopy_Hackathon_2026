"""Does the calibration hold on an independent session?  (the earlier FluCam dataset)

Run from the repo root:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl .venv/bin/python -W ignore -m src.verify.earlier_session_check

The earlier session's raw files were removed from the repo (they are in git history before the cleanup commit). What this check needs
from them, the Hough pole position of each of its 23 HAADF-out images, is stored in data/tables/earlier_session_poles.csv.
The old session has a long alpha series (beta = +24) and a long
beta series (alpha = -80), so it pins down both axes much better than the new data (beta values 288, 302, 329 only).
  1  each series on its own: slope, direction, linearity
  2  a perpendicular-axes fit on all old images: units, aligned position, leave-one-out error
  3  transfer: take the axes and scales fitted on the NEW data and predict the OLD images (only a 2-number offset is fitted)
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.predict_tilt import DEFAULT_POLES, build_linear, fit_perp, load_rows, physical_px_per_deg  # noqa: E402


def load_earlier_session():
    with open(ROOT / "data/tables/earlier_session_poles.csv") as f:
        return [dict(name=r["name"], t=np.array([float(r["alpha_true"]), float(r["beta_true"])]),
                     d=np.array([float(r["dx"]), float(r["dy"])])) for r in csv.DictReader(f)]


def series_fit(x, d, label):
    fx, fy = np.polyfit(x, d[:, 0], 1), np.polyfit(x, d[:, 1], 1)
    v = np.array([fx[0], fy[0]])
    res = np.hypot(np.polyval(fx, x) - d[:, 0], np.polyval(fy, x) - d[:, 1])
    loo = []
    for i in range(len(x)):
        m = np.arange(len(x)) != i
        px, py = np.polyfit(x[m], d[m, 0], 1), np.polyfit(x[m], d[m, 1], 1)
        loo.append(math.hypot(np.polyval(px, x[i]) - d[i, 0], np.polyval(py, x[i]) - d[i, 1]))
    q = np.polyfit(x, np.hypot(*(d - d.mean(0)).T) * np.sign((d - d.mean(0)) @ v), 2)
    print(f"  {label}: n={len(x)}, range {x.min():.0f}..{x.max():.0f}; pole moves {np.linalg.norm(v):.3f} px/unit along "
          f"{math.degrees(math.atan2(v[1], v[0])) % 180:.1f} deg; in-sample {np.sqrt((res ** 2).mean()):.1f} px, leave-one-out {np.median(loo):.1f} px median")
    return v


def main():
    rows = load_earlier_session()
    print(f"old session: {len(rows)} labelled HAADF-out FluCam images")
    T = np.array([r["t"] for r in rows]); D = np.array([r["d"] for r in rows])

    print("\n1  SERIES ON THEIR OWN")
    a_sel = T[:, 1] == 24
    b_sel = T[:, 0] == -80
    va = series_fit(T[a_sel, 0], D[a_sel], "alpha series (beta = +24)")
    vb = series_fit(T[b_sel, 1], D[b_sel], "beta series  (alpha = -80)")
    ang = math.degrees(math.acos(abs(va @ vb) / np.linalg.norm(va) / np.linalg.norm(vb)))
    print(f"  angle between the two axes: {ang:.1f} deg;  beta / alpha sensitivity = {np.linalg.norm(vb) / np.linalg.norm(va):.2f}")
    print("  new data for comparison: alpha 0.249 px/unit at 100.4 deg, beta 1.06 px/unit, 90 deg apart, ratio 4.3")
    xb = T[b_sel, 1]; db = D[b_sel]
    s = np.sign((db - db.mean(0)) @ vb) * np.hypot(*(db - db.mean(0)).T)
    neg, pos = xb <= np.median(xb), xb >= np.median(xb)
    print(f"  beta response by half: beta <= {np.median(xb):.0f}: {np.polyfit(xb[neg], s[neg], 1)[0]:.2f} px/unit;  beta >= {np.median(xb):.0f}: {np.polyfit(xb[pos], s[pos], 1)[0]:.2f} px/unit")

    pxdeg = physical_px_per_deg()
    a, b, c = fit_perp(T, D)
    A = np.column_stack([a, b])
    err = []
    for i in range(len(T)):
        m = np.arange(len(T)) != i
        aa, bb, cc = fit_perp(T[m], D[m])
        err.append(np.linalg.solve(np.column_stack([aa, bb]), D[i] - cc) - T[i])
    err = np.array(err); rmse = np.sqrt((err ** 2).mean(0))
    ua, ub = np.linalg.norm(a) / pxdeg, np.linalg.norm(b) / pxdeg
    print("\n2  PERPENDICULAR FIT ON ALL OLD IMAGES")
    print(f"  alpha {np.linalg.norm(a):.3f} px/unit, beta {np.linalg.norm(b):.3f} px/unit -> 1 alpha unit = {ua:.4f} deg, 1 beta unit = {ub:.4f} deg (ratio {ub / ua:.1f})")
    t0 = -np.linalg.solve(A, c)
    print(f"  aligned (pole at disk centre) at alpha {t0[0]:+.0f}, beta {t0[1]:+.0f}   (new data: -283, +287)")
    print(f"  leave-one-out tilt error: alpha {rmse[0]:.1f} units ({rmse[0] * ua:.2f} deg), beta {rmse[1]:.1f} units ({rmse[1] * ub:.2f} deg)")

    print("\n3  TRANSFER: axes and scales fitted on the NEW data, applied to the OLD images")
    new_rows = load_rows(DEFAULT_POLES)
    m = build_linear(new_rows, lambda r: r["label"][1] >= 288, "clean")
    pred_rel = (m.J @ D.T).T                              # tilt relative to that session's aligned position
    off = (T - pred_rel).mean(0)                          # the only thing fitted on the old data: a 2-number offset
    res = T - (pred_rel + off)
    r2 = np.sqrt((res ** 2).mean(0))
    print(f"  fitted offset only: alpha {off[0]:+.0f}, beta {off[1]:+.0f}")
    print(f"  RMS error: alpha {r2[0]:.1f} units ({r2[0] * m.deg_per_unit[0]:.2f} deg), beta {r2[1]:.1f} units ({r2[1] * m.deg_per_unit[1]:.2f} deg)")
    worst = np.argsort(-np.abs(res).max(1))[:4]
    for i in worst:
        print(f"    worst: label ({T[i, 0]:+5.0f},{T[i, 1]:+4.0f})  error ({res[i, 0]:+5.0f},{res[i, 1]:+4.0f}) units   {rows[i]['name'][:30]}")


if __name__ == "__main__":
    main()
