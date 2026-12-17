"""How far can the tilt calibration be trusted beyond its training data, and which images skew beta?

Run from the repo root:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl .venv/bin/python -W ignore -m src.verify.extrapolation_tests

Part 1  train on part of the alpha or beta range, predict the rest (clean images only, beta >= 288).
Part 2  refit with different groups of images removed and watch the beta sensitivity, aligned position,
        accuracy and the unknown image's correction move.
Errors in degrees are inferred true tilt (physical pixel scale; see src/predict_tilt.py).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.predict_tilt import DEFAULT_POLES, build_linear, fit_perp, load_rows, physical_px_per_deg, predict  # noqa: E402


def split_test(train, test, pxdeg):
    T = np.array([r["label"] for r in train]); D = np.array([r["d"] for r in train])
    a, b, c = fit_perp(T, D)
    A = np.column_stack([a, b])
    ua, ub = np.linalg.norm(a) / pxdeg, np.linalg.norm(b) / pxdeg
    err = np.array([np.linalg.solve(A, r["d"] - c) - r["label"] for r in test])
    return err, ua, ub, np.linalg.norm(b)


def part1(rows, pxdeg):
    clean = [r for r in rows if r["label"] is not None and r["label"][1] >= 288]
    lab = lambda r, k: r["label"][k]
    tests = [
        ("BETA extrapolation: train beta 288+302, predict beta 329",
         [r for r in clean if lab(r, 1) <= 302], [r for r in clean if lab(r, 1) == 329]),
        ("BETA interpolation: train beta 288+329, predict beta 302",
         [r for r in clean if lab(r, 1) in (288, 329)], [r for r in clean if lab(r, 1) == 302]),
        ("ALPHA extrapolation up: train alpha <= -308, predict higher",
         [r for r in clean if lab(r, 0) <= -308], [r for r in clean if lab(r, 0) > -308]),
        ("ALPHA extrapolation down: train alpha >= -526, predict -791",
         [r for r in clean if lab(r, 0) >= -526], [r for r in clean if lab(r, 0) < -526]),
    ]
    print("PART 1: EXTRAPOLATION TESTS")
    for title, train, test in tests:
        err, ua, ub, bs = split_test(train, test, pxdeg)
        rms = np.sqrt((err ** 2).mean(0))
        print(f"\n  {title}\n    train n={len(train)}, test n={len(test)}; beta sensitivity {bs:.2f} px/unit")
        for r, e in zip(test, err):
            print(f"      label ({r['label'][0]:+5.0f},{r['label'][1]:+4.0f})  alpha {e[0]:+5.0f} units ({e[0] * ua:+.2f} deg)   beta {e[1]:+4.0f} units ({e[1] * ub:+.2f} deg)")
        print(f"    RMS: alpha {rms[0]:.0f} units ({rms[0] * ua:.2f} deg), beta {rms[1]:.0f} units ({rms[1] * ub:.2f} deg)")


def part2(rows):
    known = [r for r in rows if r["label"] is not None]
    three = {r["name"] for r in known if r["label"][1] in (202, 214)}
    pair = {r["name"] for r in known if r["label"][1] == 183}
    unknown = [r for r in rows if r["split"] == "unknown" and r["usable"]]
    variants = [
        ("all 17 known images", set()),
        ("drop the 3 images at beta 202/214", three),
        ("drop only the -267/+183 pair", pair),
        ("drop all five (the 'clean' set)", three | pair),
    ]
    print("\n\nPART 2: WHICH IMAGES SKEW BETA?")
    print(f"  {'variant':36s} {'n':>2s} {'beta px/unit':>12s} {'alpha px/unit':>13s} {'beta unit (deg)':>15s} {'aligned (a,b)':>14s} "
          f"{'LOO a/b units':>14s} {'LOO a/b deg':>12s}  unknown 23.33.54 correction")
    for lab, drop in variants:
        m = build_linear(rows, lambda r, d=drop: r["name"] not in d, lab)
        A = np.linalg.inv(m.J)
        p = predict(m, unknown[0]) if unknown else None
        corr = f"d_alpha {p['corr'][0]:+.0f}, d_beta {p['corr'][1]:+.0f} units ({p['corr'][1] * m.deg_per_unit[1]:+.1f} deg)" if p else "-"
        print(f"  {lab:36s} {len(m.training):2d} {np.linalg.norm(A[:, 1]):12.2f} {np.linalg.norm(A[:, 0]):13.3f} {m.deg_per_unit[1]:15.4f} "
              f"({m.t0[0]:+5.0f},{m.t0[1]:+4.0f}) {m.cal_sigma[0]:6.0f}/{m.cal_sigma[1]:<6.0f} "
              f"{m.cal_sigma[0] * m.deg_per_unit[0]:5.2f}/{m.cal_sigma[1] * m.deg_per_unit[1]:<5.2f}  {corr}")


def main():
    rows = load_rows(DEFAULT_POLES)
    part1([r for r in rows if r["label"] is not None], physical_px_per_deg())
    part2(rows)


if __name__ == "__main__":
    main()
