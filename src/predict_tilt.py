"""Detector output (disk centre + pole per image) -> alpha/beta tilt correction with uncertainty and flags.

    python -m src.predict_tilt --name "23.33.54"                    # one image
    python -m src.predict_tilt --all                                # every image; known ones are scored against their labels
    python -m src.predict_tilt --all --calibration all|emily        # other calibrations
    python -m src.predict_tilt --all --out results.csv              # also write a table

The detector stage is whatever produced --poles (default: data/tables/tilt_results_cnn.csv). To use another
detector, write a CSV with the same columns (name, split, disk_x, disk_y, pole_x, pole_y, dx, dy, method,
pole_sigma_px, pole_cnn_unc_px, and alpha_true/beta_true for known images).

A correction is the change to apply to the stage readout (the numbers in the filenames, "label units") that
brings the pole to the disk centre. Negative = lower the reading. Degrees use the physical pixel scale
(24.46 mrad convergence angle / complete-circle disk radius) and assume both axes share the same optics. For beta
that makes one label unit ~0.043 deg of inferred true tilt even though the stage display shows 0.01 deg per unit, so the
label-unit correction is what to dial and the beta degrees are an inference.

Calibrations:
  clean   (default) perpendicular-axes fit on known images with beta >= 288; the lower-beta labels disagree with how
          the pattern moves (probably stage drift or hysteresis; see WRITEUP.md and src/verify/clean_performance.py)
  all     same fit on every known image
  emily   src/tilt_calibration.py (calibrate_from_csv); uses her convention that one label unit is 0.01 deg
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_POLES = ROOT / "data/tables/tilt_results_cnn.csv"
DISKS = ROOT / "data/processed/known/kikuchi/annotated_disks/disk_measurements.csv"
DISK_RADIUS_CSV = ROOT / "data/tables/disk_radius.csv"
CONV_MRAD = 24.46
DEG_SCALE_REL_ERR = 0.12      # degree values are uncertain by this much: disk radius 30.8 px (core edge) vs 34.7 px (shoulder)
CLEAN_BETA_MIN = 288
FAR_PX = 100
POLE_SIGMA_NEAR, POLE_SIGMA_FAR = 4.0, 7.0     # px; bootstrap of the Hough lines (src/verify/pole_uncertainty.py)
MIN_HAADF_IN_SIGMA = 5.0
# slope error that grows with distance from the aligned position (src/verify/earlier_session_check.py): alpha 7% between sessions
# (0.267 vs 0.249 px/unit); beta slope differs between tilt windows (~0.6 vs 1.06 px/unit), 25% assumed within a nearby window
SLOPE_REL_ERR = np.array([0.07, 0.25])
ALPHA_TESTED_UNITS = 250                      # alpha extrapolation tested to this distance (src/verify/extrapolation_tests.py)


# ----------------------------------------------------------------------------- input
def load_rows(path):
    """Full CSV (as written by find_centers.py --cnn) or a minimal one.

    Minimal detector CSV: name, disk_x, disk_y, pole_x, pole_y; optional pole_sigma_px, method, haadf_in (0/1), usable (0/1).
    Anything else (split, tilt labels, HAADF-in flag) is looked up by image name in DEFAULT_POLES.
    """
    path = Path(path)
    ref = {} if path.resolve() == DEFAULT_POLES.resolve() else {r["name"]: r for r in csv.DictReader(open(DEFAULT_POLES))}
    flag = lambda v: str(v).strip().lower() in ("1", "true", "yes")
    rows = []
    for r in csv.DictReader(open(path)):
        if "FluCam 00" in r["name"]:                       # duplicate of 23.29.09
            continue
        base = ref.get(r["name"], {})
        split = r.get("split") or base.get("split") or "unknown"
        disk = np.array([float(r["disk_x"]), float(r["disk_y"])])
        pole = np.array([float(r["pole_x"]), float(r["pole_y"])])
        d = np.array([float(r["dx"]), float(r["dy"])]) if r.get("dx") else pole - disk
        label = None
        if split == "known":
            src = r if r.get("alpha_true") else base
            if not src.get("alpha_true"):
                raise KeyError(f"{r['name']}: known image with no tilt label (add alpha_true/beta_true or use a name from {DEFAULT_POLES.name})")
            label = np.array([float(src["alpha_true"]), float(src["beta_true"])])
        method = r.get("method") or "external"
        if r.get("haadf_in"):
            haadf_in = flag(r["haadf_in"])
        else:
            haadf_in = not (base.get("method") or method).startswith("lines")
        rows.append(dict(
            name=r["name"], split=split, d=d, label=label, method=method,
            sigma_csv=float(r.get("pole_sigma_px") or 5.0), cnn_unc=r.get("pole_cnn_unc_px") or "",
            cal_flag=r.get("calibration") or base.get("calibration", ""), haadf_in=haadf_in,
            usable=("too high" not in method) and (not r.get("usable") or flag(r["usable"]))))
    return rows


def pole_sigma(row):
    s = POLE_SIGMA_FAR if np.hypot(*row["d"]) >= FAR_PX else POLE_SIGMA_NEAR
    return max(s, row["sigma_csv"], MIN_HAADF_IN_SIGMA) if row["haadf_in"] else s


def disk_radius_px():
    """Median disk radius: Evangeline's per-image core-edge fits (17 images, 30.8 px) if present, else Emily's complete circles (34.7 px, 4 images)."""
    if DISK_RADIUS_CSV.exists():
        return float(np.median([float(r["radius_px"]) for r in csv.DictReader(open(DISK_RADIUS_CSV)) if "FluCam 00" not in r["name"]]))
    radii = [float(r["radius_px"]) for r in csv.DictReader(open(DISKS))
             if "no aperture" not in r["filename"] and "FluCam 00" not in r["filename"]
             and float(r["arc_span_deg"]) >= 340 and float(r["fit_rms_px"]) < 0.5]
    return float(np.median(radii))


def physical_px_per_deg():
    return (math.pi / 180 * 1000) / (CONV_MRAD / disk_radius_px())


# ----------------------------------------------------------------------------- calibrations
@dataclass
class Model:
    name: str
    J: np.ndarray            # pixel offset -> tilt relative to the aligned position (label units)
    t0: np.ndarray           # aligned position (label units)
    cal_sigma: np.ndarray    # calibration error, label units (alpha, beta)
    lo: np.ndarray           # calibrated label range
    hi: np.ndarray
    deg_per_unit: np.ndarray
    training: set
    note: str = ""


def fit_perp(T, D):
    """pole offset = c + alpha*a + beta*b with b perpendicular to a (px per label unit)."""
    X = np.column_stack([T, np.ones(len(T))])
    free = np.linalg.lstsq(X, D, rcond=None)[0]
    n = np.array([-free[0][1], free[0][0]]) / np.linalg.norm(free[0])
    n *= np.sign(n @ free[1]) or 1.0
    rows, y = [], []
    for t, d in zip(T, D):
        rows.append([t[0], 0, t[1] * n[0], 1, 0]); y.append(d[0])
        rows.append([0, t[0], t[1] * n[1], 0, 1]); y.append(d[1])
    p = np.linalg.lstsq(np.array(rows), np.array(y), rcond=None)[0]
    return p[:2], p[2] * n, p[3:]


def build_linear(rows, select, name):
    train = [r for r in rows if r["label"] is not None and select(r)]
    T = np.array([r["label"] for r in train]); D = np.array([r["d"] for r in train])
    a, b, c = fit_perp(T, D)
    A = np.column_stack([a, b]); J = np.linalg.inv(A)
    err = []
    for i in range(len(T)):
        m = np.arange(len(T)) != i
        aa, bb, cc = fit_perp(T[m], D[m])
        err.append(np.linalg.solve(np.column_stack([aa, bb]), D[i] - cc) - T[i])
    sigma = np.sqrt((np.array(err) ** 2).mean(0))
    pxdeg = physical_px_per_deg()
    return Model(name, J, -J @ c, sigma, T.min(0), T.max(0),
                 np.array([np.linalg.norm(a), np.linalg.norm(b)]) / pxdeg,
                 {r["name"] for r in train}, f"{len(train)} images; stated calibration error is leave-one-out")


def build_emily(path, rows):
    from src.tilt_calibration import calibrate_from_csv, zone_axis_tilt_deg
    with contextlib.redirect_stdout(io.StringIO()):
        cal, _ = calibrate_from_csv(path)
    train = [r for r in rows if r["cal_flag"] == "inlier" and r["label"] is not None]
    T = np.array([r["label"] for r in train])
    return Model("emily", 100.0 * cal.matrix, 100.0 * np.array(zone_axis_tilt_deg(cal)),
                 100.0 * np.array([cal.rmse_alpha_deg, cal.rmse_beta_deg]), T.min(0), T.max(0),
                 np.array([0.01, 0.01]), {r["name"] for r in train},
                 "in-sample error (her fit has no leave-one-out); 0.01 deg per label unit on both axes")


def get_model(kind, rows, path):
    if kind == "clean":
        return build_linear(rows, lambda r: r["label"][1] >= CLEAN_BETA_MIN, "clean")
    if kind == "all":
        return build_linear(rows, lambda r: True, "all")
    return build_emily(path, rows)


# ----------------------------------------------------------------------------- prediction
def predict(model, row):
    rel = model.J @ row["d"]
    tilt = model.t0 + rel
    sp = pole_sigma(row)
    sigma = np.sqrt(model.cal_sigma ** 2 + (sp * np.sqrt((model.J ** 2).sum(1))) ** 2 + (SLOPE_REL_ERR * np.abs(rel)) ** 2)
    flags = []
    if not row["usable"]:
        flags.append("NOT USABLE: HAADF-in pole too uncertain")
    elif row["haadf_in"]:
        flags.append("HAADF-in: pole from precomputed CNN/symmetry result")
    if np.hypot(*row["d"]) >= FAR_PX:
        flags.append(f"far pole ({np.hypot(*row['d']):.0f} px)")
    for k, nm in enumerate(("alpha", "beta")):
        over = max(model.lo[k] - tilt[k], tilt[k] - model.hi[k])
        if k == 0 and model.cal_sigma[0] < over <= ALPHA_TESTED_UNITS:
            flags.append(f"note: alpha {over:.0f} units beyond calibrated range (tested to ~{ALPHA_TESTED_UNITS} units; adds ~0.2-0.3 deg)")
        elif over > model.cal_sigma[k]:
            flags.append(f"extrapolating {nm} {over:.0f} units beyond calibrated range")
    if row["label"] is not None and row["name"] not in model.training:
        flags.append("not in the calibration set")
    return dict(tilt=tilt, corr=-rel, sigma=sigma, flags=flags, pole_sigma=sp)


def words(v):
    return ("raise" if v > 0 else "lower") + f" by {abs(v):.0f}"


def unit_s(v):
    return "unit" if round(abs(v)) == 1 else "units"


def describe(model, row, p):
    deg = p["corr"] * model.deg_per_unit
    sdeg = p["sigma"] * model.deg_per_unit
    print(f"{row['name']}   [{row['method'].split(' [')[0]}; pole {np.hypot(*row['d']):.0f} px from disk]")
    if not row["usable"]:
        extra = f" (CNN uncertainty {row['cnn_unc']} px)" if row["cnn_unc"] else " (run with the CNN detector: --detector cnn)"
        print("  NO PREDICTION: " + p["flags"][0] + extra)
        return
    for k, nm in enumerate(("alpha", "beta ")):
        print(f"  {nm}  {words(p['corr'][k]):>14s} {unit_s(p['corr'][k])} ({deg[k]:+.2f} deg)   +- {p['sigma'][k]:.0f} units ({sdeg[k]:.2f} deg)")
    print(f"  implied current tilt ({p['tilt'][0]:+.0f}, {p['tilt'][1]:+.0f}); aligned at ({model.t0[0]:+.0f}, {model.t0[1]:+.0f}) label units")
    if row["label"] is not None:
        err = p["tilt"] - row["label"]
        print(f"  labelled tilt ({row['label'][0]:+.0f}, {row['label'][1]:+.0f}); prediction error ({err[0]:+.0f}, {err[1]:+.0f}) units")
    for f in p["flags"]:
        print("  ! " + f)
    print(f"  (degrees carry an extra +-{DEG_SCALE_REL_ERR:.0%} scale uncertainty; the unit corrections do not)")


# ----------------------------------------------------------------------------- batch
def evaluate(model, rows, kind):
    """Predict every usable known image without using its own label: leave-one-out for images in the calibration set."""
    in_key = "in calibration (in-sample)" if kind == "emily" else "in calibration (leave-one-out)"
    scored, records = {in_key: [], "not in calibration": []}, []
    for row in rows:
        if row["label"] is None or not row["usable"]:
            continue
        m = model
        in_cal = row["name"] in model.training
        if in_cal and kind in ("clean", "all"):
            keep = (lambda r: r["label"][1] >= CLEAN_BETA_MIN and r["name"] != row["name"]) if kind == "clean" \
                else (lambda r: r["name"] != row["name"])
            m = build_linear(rows, keep, kind)
        p = predict(m, row)
        if in_cal:
            p["flags"] = [f for f in p["flags"] if "calibration set" not in f] + ["held out (own label not used)"]
        err = p["tilt"] - row["label"]
        scored[in_key if in_cal else "not in calibration"].append(err)
        records.append((row, p, err))
    return records, scored, in_key


def write_csv(records, model, out):
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "split", "method", "pole_dist_px", "corr_alpha_units", "corr_beta_units", "corr_alpha_deg", "corr_beta_deg",
                    "sigma_alpha_units", "sigma_beta_units", "label_alpha", "label_beta", "pred_alpha", "pred_beta", "flags"])
        for row, p, err in records:
            lab = row["label"] if row["label"] is not None else (float("nan"), float("nan"))
            deg = p["corr"] * model.deg_per_unit
            w.writerow([row["name"], row["split"], row["method"], f"{np.hypot(*row['d']):.1f}", *np.round(p["corr"], 1), *np.round(deg, 3),
                        *np.round(p["sigma"], 1), *lab, *np.round(p["tilt"], 1), "; ".join(p["flags"])])


def run_all(model, rows, kind, path, out):
    records = []
    print(f"calibration: {model.name} ({model.note})")
    print(f"  aligned at alpha {model.t0[0]:+.0f}, beta {model.t0[1]:+.0f}; calibrated range alpha {model.lo[0]:.0f}..{model.hi[0]:.0f}, "
          f"beta {model.lo[1]:.0f}..{model.hi[1]:.0f}; 1 unit = {model.deg_per_unit[0]:.4f} / {model.deg_per_unit[1]:.4f} deg; "
          f"stated sigma {model.cal_sigma[0]:.0f} / {model.cal_sigma[1]:.0f} units\n")
    records, scored, in_key = evaluate(model, rows, kind)
    print(f"{'image':38s} {'label (a,b)':>13s} {'predicted (a,b)':>16s} {'error units (a,b)':>18s}  flags")
    for row, p, err in sorted(records, key=lambda x: (x[0]["label"][1], x[0]["label"][0])):
        print(f"{row['name'][:38]:38s} ({row['label'][0]:+5.0f},{row['label'][1]:+4.0f})  ({p['tilt'][0]:+6.0f},{p['tilt'][1]:+5.0f})   "
              f"({err[0]:+6.0f},{err[1]:+5.0f})  {'; '.join(f for f in p['flags'] if 'calibration set' not in f)}")
    print()
    for grp, errs in scored.items():
        if errs:
            e = np.array(errs); rms = np.sqrt((e ** 2).mean(0))
            print(f"  {grp:32s} n={len(e):2d}  RMS error alpha {rms[0]:5.1f} units ({rms[0] * model.deg_per_unit[0]:.2f} deg)   "
                  f"beta {rms[1]:5.1f} units ({rms[1] * model.deg_per_unit[1]:.2f} deg)")
    print("\nUNKNOWN IMAGES")
    for row in rows:
        if row["split"] == "unknown":
            p = predict(model, row)
            describe(model, row, p)
            records.append((row, p, None))
    if out:
        write_csv(records, model, out)
        print(f"\nwrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--poles", default=str(DEFAULT_POLES))
    ap.add_argument("--calibration", choices=("clean", "all", "emily"), default="clean")
    ap.add_argument("--name", help="substring of an image name")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    if not (args.name or args.all):
        ap.error("give --name or --all")
    rows = load_rows(args.poles)
    model = get_model(args.calibration, rows, args.poles)
    if args.all:
        run_all(model, rows, args.calibration, args.poles, args.out)
    else:
        hits = [r for r in rows if args.name.lower() in r["name"].lower()]
        if not hits:
            sys.exit(f"no image matching {args.name!r}")
        print(f"calibration: {model.name} ({model.note})\n")
        for r in hits:
            describe(model, r, predict(model, r))
            print()


if __name__ == "__main__":
    main()
