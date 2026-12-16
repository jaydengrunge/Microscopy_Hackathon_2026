"""Blind leave-one-out validation of the Kikuchi tilt pipeline.

Runs detection + the data-driven calibration on filename/metadata-stripped
PNGs (dev_evangeline/validation/blind_png), so the code cannot read any
ground-truth tilt from the input. Truth comes ONLY from the secret key
(key_mapping.csv): as training labels for the *other* images in each
leave-one-out fold, and revealed for the held-out image only to score it.

    python dev_evangeline/validation/validate_blind.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                      # repo root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.find_centers import find_disk, find_pole, shadow_radius, symmetry_pole
from src.tilt_calibration import fit_calibration_matrix, zone_axis_tilt_deg

BLIND = HERE / "blind_png"
KEY = HERE / "key_mapping.csv"
OUT = HERE / "blind_validation_results.csv"

MIN_LINES = 6
MIN_KEEP = 6
K_REJECT = 2.5
MAX_ITER = 10


def detect(path: Path) -> dict:
    """Pixel-only detection (run_pipeline.detect_one minus the parse_tilt call)."""
    img = np.asarray(Image.open(path).convert("L"), float)
    disk_c, disk_r = find_disk(img)
    rs = shadow_radius(img, disk_c, disk_r)
    if rs is None:                                  # HAADF out -> band-line method
        pole, sigma, _theta, _rho, inl = find_pole(img, disk_c, disk_r)
    else:                                           # HAADF in -> symmetry method
        pole, _score = symmetry_pole(img, disk_c, disk_r, rs)
        inl = np.zeros(0, bool)
        sigma = 5.0 if np.linalg.norm(np.asarray(pole) - disk_c) < rs else 30.0
    pole = np.asarray(pole, float)
    return dict(disk=disk_c, pole=pole, offset=pole - disk_c,
                n_lines=int(inl.sum()), haadf_in=rs is not None, sigma=float(sigma))


def fit_robust(tilts_deg, offsets_px):
    """Mirror of run_pipeline.fit_robust: fit_calibration_matrix + MAD rejection."""
    T = np.asarray(tilts_deg, float)
    D = np.asarray(offsets_px, float)
    keep = np.ones(len(T), bool)
    cal = None
    for _ in range(MAX_ITER):
        cal = fit_calibration_matrix(T[keep].tolist(), D[keep].tolist())
        za = np.array(zone_axis_tilt_deg(cal))
        res = T - (za + (cal.matrix @ D.T).T)
        axis_scale = np.maximum(T[keep].std(axis=0), 1e-6)
        norm_res = np.linalg.norm(res / axis_scale, axis=1)
        mad = 1.4826 * np.median(norm_res[keep]) + 1e-9
        new = norm_res < K_REJECT * mad
        if new.sum() < MIN_KEEP or np.array_equal(new, keep):
            break
        keep = new
    return cal


def main() -> None:
    # ground truth — from the secret key only
    key = {}
    with open(KEY, newline="") as fh:
        for r in csv.DictReader(fh):
            a, b = r["alpha_true_deg"], r["beta_true_deg"]
            key[r["blind_id"]] = dict(
                original=r["original_name"],
                alpha=float(a) if a else None,
                beta=float(b) if b else None,
                duplicate=r["is_duplicate_frame"].strip().lower() == "yes",
            )

    # pixel-only detection on every blinded image
    dets = {p.stem: detect(p) for p in sorted(BLIND.glob("*.png"))}

    def trainable(bid: str) -> bool:
        k, d = key.get(bid, {}), dets[bid]
        return (k.get("alpha") is not None and not k.get("duplicate", False)
                and not d["haadf_in"] and d["n_lines"] >= MIN_LINES)

    train_ids = [b for b in dets if trainable(b)]
    if len(train_ids) < MIN_KEEP + 1:
        raise SystemExit(f"Only {len(train_ids)} trainable blinded images (need >= {MIN_KEEP + 1}).")

    rows = []
    for bid in sorted(dets):
        d, k = dets[bid], key[bid]
        pool = [b for b in train_ids if b != bid]       # leave-one-out
        T = [(key[b]["alpha"], key[b]["beta"]) for b in pool]
        D = [tuple(dets[b]["offset"]) for b in pool]
        cal = fit_robust(T, D)
        za = np.array(zone_axis_tilt_deg(cal))
        pred = za + cal.matrix @ d["offset"]
        a_err = None if k["alpha"] is None else float(pred[0] - k["alpha"])
        b_err = None if k["beta"] is None else float(pred[1] - k["beta"])
        rows.append(dict(
            blind_id=bid, original_name=k["original"],
            tested=trainable(bid), duplicate=k["duplicate"],
            haadf_in=d["haadf_in"], n_lines=d["n_lines"],
            alpha_true=k["alpha"], alpha_pred=round(float(pred[0]), 3),
            alpha_err=None if a_err is None else round(a_err, 3),
            beta_true=k["beta"], beta_pred=round(float(pred[1]), 3),
            beta_err=None if b_err is None else round(b_err, 3),
        ))

    scored = [r for r in rows if r["tested"] and r["alpha_err"] is not None]
    ea = np.array([r["alpha_err"] for r in scored])
    eb = np.array([r["beta_err"] for r in scored])
    print(f"Blind LOO over {len(scored)} HAADF-out images:")
    print(f"  alpha  RMS {np.sqrt((ea**2).mean()):.3f}  max|err| {np.abs(ea).max():.3f} deg")
    print(f"  beta   RMS {np.sqrt((eb**2).mean()):.3f}  max|err| {np.abs(eb).max():.3f} deg\n")
    for r in sorted(rows, key=lambda r: (not r["tested"], r["blind_id"])):
        ae, be = r["alpha_err"], r["beta_err"]
        tag = "" if r["tested"] else ("  DUP" if r["duplicate"]
                                      else "  not scored (HAADF-in / few lines)")
        print(f"  {r['blind_id']}  true=({r['alpha_true']},{r['beta_true']}) "
              f"pred=({r['alpha_pred']:+.2f},{r['beta_pred']:+.2f}) "
              f"err=({'' if ae is None else f'{ae:+.2f}'},"
              f"{'' if be is None else f'{be:+.2f}'}){tag}")

    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()