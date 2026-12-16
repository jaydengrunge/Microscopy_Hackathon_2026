"""End-to-end Kikuchi zone-axis pipeline: detect -> fit -> correct.

Detection comes from src.find_centers (robust IRLS line intersection, with the
2-fold-symmetry fallback for HAADF-in frames).  Calibration is a pure
data-driven 2x2 + bias fit from src.tilt_calibration, trained on the known
tilts in the filenames.

Sign convention, fixed in one place and used everywhere:
    deviation  =  M @ d        current stage tilt minus zone-axis tilt
    correction = -M @ d        the tilt change to dial in to reach the pole
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.find_centers import (
    annotate,
    find_disk,
    find_pole,
    parse_tilt,
    shadow_radius,
    symmetry_pole,
)
from src.tilt_calibration import (
    fit_calibration_matrix,
    tilt_to_center,
    zone_axis_tilt_deg,
)

PROC = ROOT / "data" / "processed"
SPLITS = ("known", "unknown")
OUT_CSV = PROC / "zone_axis_pipeline.csv"

TILT_UNIT_SCALE = 100.0        # filename numbers are centidegrees
MIN_LINES_FOR_TRAINING = 6
MIN_KEEP = 6                   # never shrink the training set below this
CONVERGENCE_MRAD = 24.46       # borrowed from Scanning Acquire metadata
ALPHA_ROT_DEG = -14.5          # fitted; NOT the -8 deg STEM scan rotation
WRITE_IMAGES = True


# --------------------------------------------------------------------- detect
def detect_one(path: Path, split: str) -> dict:
    """Run disk + pole detection on one processed PNG. No calibration here."""
    img = np.asarray(Image.open(path).convert("L"), float)
    disk_c, disk_r = find_disk(img)
    rs = shadow_radius(img, disk_c, disk_r)

    if rs is None:                              # HAADF out -> band-line method
        pole, sigma, theta, rho, inl = find_pole(img, disk_c, disk_r)
        method = "lines"
    else:                                       # HAADF in -> symmetry method
        pole, _score = symmetry_pole(img, disk_c, disk_r, rs)
        theta, rho, inl = np.array([]), np.array([]), np.zeros(0, bool)
        sigma = 5.0 if np.linalg.norm(pole - disk_c) < rs else 30.0
        method = f"symmetry (HAADF in, ring r<{rs})"

    tilt_units = parse_tilt(path.stem) if split == "known" else None
    tilt_deg = (
        (tilt_units[0] / TILT_UNIT_SCALE, tilt_units[1] / TILT_UNIT_SCALE)
        if tilt_units is not None
        else None
    )

    return dict(
        split=split, name=path.stem, img=img,
        disk=disk_c, disk_radius_px=float(disk_r),
        pole=np.asarray(pole, float),
        offset=np.asarray(pole, float) - disk_c,
        sigma=float(sigma), n_lines=int(inl.sum()),
        haadf_in=rs is not None, method=method,
        theta=theta, rho=rho, inl=inl, tilt_deg=tilt_deg,
    )


def build_detections() -> list[dict]:
    dets = []
    for split in SPLITS:
        folder = PROC / split / "kikuchi" / "full"
        if not folder.is_dir():
            print(f"  skip: {folder} not found")
            continue
        for p in sorted(folder.glob("*.png")):
            dets.append(detect_one(p, split))
    return dets


# ---------------------------------------------------------------- train/select
def is_trainable(d: dict) -> bool:
    """Known tilt, HAADF out, enough supporting lines, not the duplicate frame."""
    return (
        d["split"] == "known"
        and d["tilt_deg"] is not None
        and not d["haadf_in"]
        and d["n_lines"] >= MIN_LINES_FOR_TRAINING
        # '23.29.09 FluCam 00' duplicates '-267 +183' -> not a real (0, 0) tilt
        and not re.search(r"FluCam\s+00\b", d["name"])
    )


def fit_robust(tilts_deg, offsets_px, *, k=2.5, max_iter=10):
    """fit_calibration_matrix wrapped in iterative MAD outlier rejection.

    Residuals are normalised per tilt axis before comparison, so the ~6x wider
    alpha range does not swamp beta in the rejection decision.
    """
    T = np.asarray(tilts_deg, float)
    D = np.asarray(offsets_px, float)
    keep = np.ones(len(T), bool)
    cal = None

    for _ in range(max_iter):
        cal = fit_calibration_matrix(T[keep].tolist(), D[keep].tolist())
        za = np.array(zone_axis_tilt_deg(cal))
        res = T - (za + (cal.matrix @ D.T).T)
        axis_scale = np.maximum(T[keep].std(axis=0), 1e-6)
        norm_res = np.linalg.norm(res / axis_scale, axis=1)
        mad = 1.4826 * np.median(norm_res[keep]) + 1e-9
        new = norm_res < k * mad
        if new.sum() < MIN_KEEP or np.array_equal(new, keep):
            break
        keep = new

    return cal, keep


def loo_rms(tilts_deg, offsets_px) -> np.ndarray:
    """Leave-one-out RMS error per tilt axis, in degrees."""
    T = np.asarray(tilts_deg, float)
    D = np.asarray(offsets_px, float)
    n = len(T)
    if n < MIN_KEEP:
        return np.array([np.nan, np.nan])
    errs = []
    for i in range(n):
        m = np.ones(n, bool)
        m[i] = False
        c = fit_calibration_matrix(T[m].tolist(), D[m].tolist())
        za = np.array(zone_axis_tilt_deg(c))
        errs.append(T[i] - (za + c.matrix @ D[i]))
    return np.sqrt(np.mean(np.square(errs), axis=0))


# ------------------------------------------------------------ NEW: extrapolation
def leverage(train_offsets, query_offsets) -> np.ndarray:
    """Hat-matrix leverage h = x0' (X'X)^-1 x0 for each query offset.

    h <= 1 inside the training design; larger means extrapolation. Prediction
    standard error scales as sqrt(1 + h), so this is what turns a flat LOO
    number into an honest per-image uncertainty.
    """
    Xt = np.column_stack([np.ones(len(train_offsets)),
                          np.asarray(train_offsets, float)])
    G = np.linalg.pinv(Xt.T @ Xt)
    X = np.column_stack([np.ones(len(query_offsets)),
                         np.asarray(query_offsets, float)])
    return np.einsum("ij,jk,ik->i", X, G, X)


# ------------------------------------------------------------ NEW: physics check
def physics_crosscheck(train: list[dict], za: np.ndarray) -> None:
    """Regress the physics-path projection against the true deviation.

    Slope ~ +1  : 24.46 mrad and the -14.5 deg rotation reproduce the labels.
    Slope ~ -1  : the physics sign convention is inverted relative to M @ d.
    |slope| off : the convergence angle or the disk radius is wrong.
    """
    phys, true = [], []
    for d in train:
        tc = tilt_to_center(
            tuple(d["disk"]), d["disk_radius_px"], tuple(d["pole"]),
            convergence_mrad=CONVERGENCE_MRAD,
            alpha_axis_rotation_deg=ALPHA_ROT_DEG,
        )
        phys.append([tc.delta_alpha_deg, tc.delta_beta_deg])
        true.append(np.asarray(d["tilt_deg"]) - za)
    P, T = np.asarray(phys), np.asarray(true)

    print("Physics cross-check (independent of the fit):")
    for i, ax in enumerate(("alpha", "beta")):
        denom = float(T[:, i] @ T[:, i])
        if denom < 1e-12:
            print(f"  {ax}: no spread in the labels, cannot regress")
            continue
        slope = float(P[:, i] @ T[:, i]) / denom
        resid = P[:, i] - slope * T[:, i]
        print(f"  {ax}: slope {slope:+.3f}  "
              f"scatter {float(np.std(resid)):.3f} deg")
    print()


# -------------------------------------------------------------------- predict
def predict(d, M, za, rms, h) -> dict:
    """Deviation, absolute tilt estimate, and the correction to dial in."""
    dev = M @ d["offset"]            # current tilt - zone-axis tilt
    correction = -dev                # what to apply to reach the pole
    abs_tilt = za + dev

    loc = np.abs(M) @ np.array([d["sigma"], d["sigma"]])
    unc = np.sqrt(rms**2 * (1.0 + h) + loc**2)

    return dict(dev=dev, correction=correction, abs_tilt=abs_tilt,
                unc=unc, leverage=h)


# --------------------------------------------------------------------- report
def main() -> None:
    print("Detecting...")
    dets = build_detections()
    print(f"  {len(dets)} images\n")

    train = [d for d in dets if is_trainable(d)]
    if len(train) < MIN_KEEP:
        raise SystemExit(
            f"Only {len(train)} trainable images (need >= {MIN_KEEP}). "
            "Loosen MIN_LINES_FOR_TRAINING or check detection."
        )

    T = [d["tilt_deg"] for d in train]
    D = [tuple(d["offset"]) for d in train]
    cal, keep = fit_robust(T, D)
    for d, k in zip(train, keep):
        d["role"] = "inlier" if k else "outlier"

    M = cal.matrix
    za = np.array(zone_axis_tilt_deg(cal))
    kept_T = [t for t, k in zip(T, keep) if k]
    kept_D = [o for o, k in zip(D, keep) if k]
    rms = loo_rms(kept_T, kept_D)

    print(f"Calibration: {int(keep.sum())}/{len(train)} images")
    dropped = [d["name"] for d, k in zip(train, keep) if not k]
    if dropped:
        print(f"  dropped: {dropped}")
    print(f"  M (deg/px) = [{M[0,0]:+.5f} {M[0,1]:+.5f}]")
    print(f"               [{M[1,0]:+.5f} {M[1,1]:+.5f}]")
    print(f"  zone-axis tilt: alpha {za[0]:+.3f} deg, beta {za[1]:+.3f} deg")
    print(f"  leave-one-out RMS: alpha {rms[0]:.3f}, beta {rms[1]:.3f} deg")

    a_u = M[0] / np.linalg.norm(M[0])
    b_u = M[1] / np.linalg.norm(M[1])
    skew = np.degrees(np.arccos(np.clip(abs(float(a_u @ b_u)), -1, 1)))
    print(f"  alpha/beta axis angle: {skew:.1f} deg (90 = orthogonal)")
    print(f"  scale: alpha {1/np.linalg.norm(M[0]):.2f} px/deg, "
          f"beta {1/np.linalg.norm(M[1]):.2f} px/deg")
    print(f"  cond(M) = {np.linalg.cond(M):.2f}\n")

    physics_crosscheck([d for d, k in zip(train, keep) if k], za)

    h_all = leverage(kept_D, [tuple(d["offset"]) for d in dets])
    h_train = leverage(kept_D, kept_D)
    h_max = float(h_train.max())
    print(f"Max training leverage: {h_max:.2f} "
          f"(anything above this is extrapolation)\n")

    rows = []
    for d, h in zip(dets, h_all):
        p = predict(d, M, za, rms, float(h))
        ta, tb = d["tilt_deg"] if d["tilt_deg"] else (np.nan, np.nan)
        extrap = bool(h > h_max)
        rows.append({
            "split": d["split"], "name": d["name"],
            "disk_x": round(float(d["disk"][0]), 2),
            "disk_y": round(float(d["disk"][1]), 2),
            "disk_radius_px": round(d["disk_radius_px"], 2),
            "pole_x": round(float(d["pole"][0]), 2),
            "pole_y": round(float(d["pole"][1]), 2),
            "dx": round(float(d["offset"][0]), 2),
            "dy": round(float(d["offset"][1]), 2),
            "n_lines": d["n_lines"],
            "pole_sigma_px": round(d["sigma"], 2),
            "haadf_in": d["haadf_in"],
            "leverage": round(float(h), 3),
            "extrapolated": extrap,
            "alpha_true_deg": round(ta, 3), "beta_true_deg": round(tb, 3),
            "alpha_est_deg": round(float(p["abs_tilt"][0]), 3),
            "beta_est_deg": round(float(p["abs_tilt"][1]), 3),
            "alpha_correction_deg": round(float(p["correction"][0]), 3),
            "beta_correction_deg": round(float(p["correction"][1]), 3),
            "alpha_unc_deg": round(float(p["unc"][0]), 3),
            "beta_unc_deg": round(float(p["unc"][1]), 3),
            "role": d.get("role", "not used"), "method": d["method"],
        })

        mark = "  EXTRAP" if extrap else ""
        print(f"{d['split']:7s} {d['name'][:38]:38s} "
              f"d=({d['offset'][0]:+6.1f},{d['offset'][1]:+6.1f}) "
              f"h={h:4.2f} true=({ta:+6.2f},{tb:+6.2f}) "
              f"tilt by ({p['correction'][0]:+6.2f}+-{p['unc'][0]:.2f},"
              f"{p['correction'][1]:+6.2f}+-{p['unc'][1]:.2f}){mark}")

        if WRITE_IMAGES:
            text = (
                f"disk ({d['disk'][0]:.0f},{d['disk'][1]:.0f}) "
                f"r={d['disk_radius_px']:.1f}\n"
                f"pole ({d['pole'][0]:.0f},{d['pole'][1]:.0f}) "
                + (f"lines {d['n_lines']}\n" if not d["haadf_in"]
                   else "HAADF in: LOW CONF\n")
                + (f"true a={ta:+.2f} b={tb:+.2f}\n" if d["tilt_deg"] else "")
                + f"est  a={p['abs_tilt'][0]:+.2f} b={p['abs_tilt'][1]:+.2f}\n"
                + f"TILT da={p['correction'][0]:+.2f}+-{p['unc'][0]:.2f} "
                  f"db={p['correction'][1]:+.2f}+-{p['unc'][1]:.2f} deg"
                + (f"\nEXTRAPOLATED h={h:.2f}" if extrap else "")
            )
            out_dir = PROC / d["split"] / "kikuchi" / "pipeline_annotated"
            out_dir.mkdir(parents=True, exist_ok=True)
            annotate(d["img"], d["name"], d["disk"], d["disk_radius_px"],
                     d["pole"], d["theta"], d["rho"], d["inl"], text,
                     out_dir / f"{d['name']}.png")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {OUT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()