"""Does any prediction depend on the tilt label of the image being predicted?

Run from the repo root:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl .venv/bin/python -W ignore -m src.verify.leak_test

The correction for an image must depend only on its pole offset (plus a calibration fitted on OTHER images and
instrument constants). Checks:
  1  own-label independence   change an image's label to garbage; its prediction (model fitted without it) must not move
  2  positive control         a deliberately leaky predictor must FAIL check 1, otherwise the check is blind
  3  detector audit           the pole-finding functions in src/find_centers.py never mention tilts or labels
  4  unknown images           no label, never in any calibration set
  5  shuffle control          calibration fitted on shuffled labels must be far worse than on the real labels
  6  in-sample HAADF-in poles which HAADF-in poles come from a CNN that saw their own HAADF-out twin in training,
                              and how much that flatters the numbers
"""
import inspect
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import find_centers as fc  # noqa: E402
from src.predict_tilt import CLEAN_BETA_MIN, DEFAULT_POLES, build_linear, load_rows, predict  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))


def numbers(p):
    return np.concatenate([p["tilt"], p["corr"], p["sigma"]])


def own_label_shift(predictor, rows):
    """largest change in any image's prediction when its own label is replaced by garbage."""
    worst = 0.0
    for i, row in enumerate(rows):
        if row["label"] is None or not row["usable"]:
            continue
        model = build_linear(rows, lambda r, n=row["name"]: r["name"] != n and r["label"][1] >= CLEAN_BETA_MIN, "clean")
        base = numbers(predictor(model, row))
        for garbage in (None, np.array([0.0, 0.0]), np.array([777.0, -555.0]), np.array([-1234.0, 4321.0])):
            changed = dict(row, label=garbage)
            worst = max(worst, float(np.abs(numbers(predictor(model, changed)) - base).max()))
    return worst


def leaky(model, row):
    p = predict(model, row)
    if row["label"] is not None:
        p = dict(p, tilt=row["label"].astype(float))
    return p


def main():
    rows = load_rows(DEFAULT_POLES)
    known = [r for r in rows if r["label"] is not None]
    unknown = [r for r in rows if r["label"] is None]

    print("1  OWN-LABEL INDEPENDENCE")
    w = own_label_shift(predict, rows)
    check("prediction unchanged when the image's own label is replaced by garbage", w == 0.0, f"largest change {w:.2e} (units/px)")

    print("\n2  POSITIVE CONTROL (a leaky predictor must be caught)")
    wl = own_label_shift(leaky, rows)
    check("the same check detects a predictor that reads its own label", wl > 1.0, f"largest change {wl:.0f} units")

    print("\n3  DETECTOR AUDIT (src/find_centers.py)")
    for fn in ("find_disk", "detect_lines", "intersect_lines", "find_pole", "shadow_radius", "symmetry_pole"):
        src = inspect.getsource(getattr(fc, fn))
        hit = re.findall(r"parse_tilt|alpha|beta|tilt", src)
        check(f"{fn}() uses no tilt information", not hit, f"mentions {sorted(set(hit))}" if hit else "")
    print("     (the CNN code in src/haadf_restore.py is not on this branch, so it is not audited here; see check 6)")

    print("\n4  UNKNOWN IMAGES")
    check("unknown images carry no label", all(r["label"] is None for r in unknown), f"{len(unknown)} unknown rows")
    for kind, sel in (("clean", lambda r: r["label"][1] >= CLEAN_BETA_MIN), ("all", lambda r: True)):
        m = build_linear(rows, sel, kind)
        check(f"no unknown image is in the '{kind}' calibration set", not ({r["name"] for r in unknown} & m.training))

    print("\n5  SHUFFLE CONTROL (calibration on shuffled labels)")
    clean = [r for r in known if r["label"][1] >= CLEAN_BETA_MIN]
    real = build_linear(clean, lambda r: True, "real").cal_sigma
    rng = np.random.default_rng(0)
    shuf = []
    for _ in range(20):
        perm = rng.permutation(len(clean))
        shuffled = [dict(r, label=clean[j]["label"]) for r, j in zip(clean, perm)]
        shuf.append(build_linear(shuffled, lambda r: True, "shuf").cal_sigma)
    shuf = np.array(shuf)
    check("shuffled labels give a much worse leave-one-out error",
          bool((np.median(shuf, axis=0) > 5 * real).all()),
          f"real {real[0]:.0f}/{real[1]:.0f} units, shuffled median {np.median(shuf[:, 0]):.0f}/{np.median(shuf[:, 1]):.0f} units")

    print("\n6  IN-SAMPLE HAADF-IN POLES")
    hin = [r for r in known if r["haadf_in"]]
    for r in hin:
        print(f"     {r['name'][:34]:34s} pole method: {r['method']}")
    print("     A 'cnn' pole comes from a model trained on that image's own HAADF-out twin (src/haadf_restore.py: real pairs are")
    print("     mixed into training unless held out), so its agreement with the twin is in-sample. Held-out (leave-one-pair-out) errors")
    print("     from data/processed/haadf_restore/cv_results.json are the honest ones.")
    with_hin = build_linear(rows, lambda r: r["label"][1] >= CLEAN_BETA_MIN, "clean").cal_sigma
    no_hin = build_linear(rows, lambda r: r["label"][1] >= CLEAN_BETA_MIN and not r["haadf_in"], "clean-out-only").cal_sigma
    print(f"     leave-one-out error, clean set with HAADF-in rows: {with_hin[0]:.1f}/{with_hin[1]:.1f} units; HAADF-out only: {no_hin[0]:.1f}/{no_hin[1]:.1f} units")
    check("accuracy does not rely on the HAADF-in rows", bool((no_hin <= 1.5 * with_hin + 2).all()))

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
