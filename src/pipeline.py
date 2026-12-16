"""Raw Kikuchi image -> detector -> tilt correction, in one call.

    python -m src.pipeline --image "data/new_data/Unknown/23.33.54 FluCam UNKNOWN.emi"
    python -m src.pipeline --all                              # every FluCam image; checks poles against Jayden's CSV
    python -m src.pipeline --all --detector cnn               # adds the HAADF-in restorer (torch + weights needed)

Steps (the decision rules are copied from src/find_centers.py so the results can be checked against its CSV):
  1  8-bit view      stretch(log1p(raw)), as exported by the notebook
  2  disk, HAADF     find_disk, shadow_radius (HAADF detector in the way?)
  3  enhance         src/enhance.py, auto method
  4  pole            HAADF out: Hough lines.  HAADF in: restorer CNN, confirmed or replaced by the symmetry method
                     (--detector hough has no CNN, so HAADF-in images are reported as not usable)
  5  correction      src/predict_tilt.py (calibration fitted on the known images in tilt_results_cnn.csv)

--detector cnn needs: pip install torch segmentation-models-pytorch, and the weights, which are not staged by default:
    git restore --source=origin/dev-jayden --worktree -- data/processed/haadf_restore/model.pt
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))            # enhance.py / haadf_restore.py import their siblings by bare name

import find_centers as fc                        # noqa: E402
from enhance import enhance_kikuchi              # noqa: E402
from src.predict_tilt import DEFAULT_POLES, describe, get_model, load_rows, predict  # noqa: E402


def to_full8(raw):
    x = np.log1p(np.asarray(raw, float))
    lo, hi = np.percentile(x, [1, 99.5])
    return (np.clip((x - lo) / (hi - lo + 1e-12), 0, 1) * 255).astype(np.uint8)


def load_full8(path):
    p = Path(path)
    if p.suffix.lower() == ".png":
        return np.asarray(Image.open(p).convert("L"))
    from src.load_data import load_file
    return to_full8(load_file(p).data)


def detect(full8, name, split="unknown", cnn_model=None, device="cpu", cnn_max_unc=15.0):
    raw = full8.astype(float)
    disk_c, disk_r = fc.find_disk(raw)
    rs = fc.shadow_radius(raw, disk_c, disk_r)
    img = (enhance_kikuchi(full8, method="auto") * 255).astype(np.uint8).astype(float)
    cnn_unc = None
    if rs is None:                                                   # HAADF out
        pole, sigma, *_ = fc.find_pole(img, disk_c, disk_r)
        method = "lines"
    else:                                                            # HAADF in
        pred = None
        if cnn_model is not None:
            from haadf_restore import restore
            _, _, p, u = restore(cnn_model, raw, disk_c, disk_r, device)
            pred, cnn_unc = dict(pole=np.asarray(p), unc=float(u)), float(u)
        if pred is not None and pred["unc"] <= cnn_max_unc:
            sym_pole, _ = fc.symmetry_pole(img, disk_c, disk_r, rs)
            if np.linalg.norm(sym_pole - pred["pole"]) < 10:
                pole, sigma, method = sym_pole, 3.0, "symmetry (HAADF in, confirmed by cnn)"
            else:
                pole, sigma, method = pred["pole"], max(pred["unc"], 12.0), "cnn (HAADF in)"
        else:
            pole, _ = fc.symmetry_pole(img, disk_c, disk_r, rs)
            sigma = 5.0 if np.linalg.norm(pole - disk_c) < rs else 30.0
            method = f"symmetry (HAADF in, ring r<{rs})" + (" [cnn unc too high]" if pred else " [no cnn]")
    pole = np.asarray(pole, float)
    return dict(name=name, split=split, d=pole - disk_c, label=None, method=method, sigma_csv=float(sigma),
                cnn_unc="" if cnn_unc is None else f"{cnn_unc:.1f}", cal_flag="", haadf_in=rs is not None,
                usable=(rs is None) or method.startswith(("cnn", "symmetry (HAADF in, confirmed")),
                disk=np.asarray(disk_c, float), pole=pole)


def discover():
    out = []
    for split, pat in (("known", "data/new_data/kikuchi/*FluCam*.emi"), ("unknown", "data/new_data/Unknown/*FluCam*.emi")):
        for p in sorted(ROOT.glob(pat)):
            if "FluCam 00" not in p.name and "Scanning" not in p.name:
                out.append((split, p))
    return out


def load_cnn():
    import torch
    from haadf_restore import CKPT, load_model
    if not Path(CKPT).exists():
        sys.exit(f"CNN weights not found: {CKPT}\n  git restore --source=origin/dev-jayden --worktree -- data/processed/haadf_restore/model.pt")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return load_model(dev), dev


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--detector", choices=("hough", "cnn"), default="hough")
    ap.add_argument("--calibration", choices=("clean", "all", "emily"), default="clean")
    args = ap.parse_args()
    if not (args.image or args.all):
        ap.error("give --image or --all")
    cnn_model, dev = (load_cnn() if args.detector == "cnn" else (None, "cpu"))
    ref_rows = load_rows(DEFAULT_POLES)
    model = get_model(args.calibration, ref_rows, DEFAULT_POLES)

    if args.image:
        p = Path(args.image)
        row = detect(load_full8(p), p.stem, "unknown", cnn_model, dev)
        print(f"detector ({args.detector}): {row['method']}; pole {row['disk'][0] + row['d'][0]:.1f},{row['disk'][1] + row['d'][1]:.1f}; "
              f"disk centre {row['disk'][0]:.1f},{row['disk'][1]:.1f}; sigma {row['sigma_csv']:.1f} px\n")
        describe(model, row, predict(model, row))
        return

    ref = {r["name"]: r for r in csv.DictReader(open(DEFAULT_POLES))}
    print(f"{'image':38s} {'live method':34s} {'ref method':34s} {'pole vs CSV':>11s}")
    diffs, rows = [], []
    for split, p in discover():
        row = detect(load_full8(p), p.stem, split, cnn_model, dev)
        rows.append(row)
        r = ref.get(p.stem)
        dpx = float(np.hypot(row["disk"][0] + row["d"][0] - float(r["pole_x"]), row["disk"][1] + row["d"][1] - float(r["pole_y"]))) if r else float("nan")
        same = r is not None and row["method"].split(" [")[0] == r["method"].split(" [")[0]
        diffs.append((dpx, row["haadf_in"], same))
        print(f"{p.stem[:38]:38s} {row['method'][:34]:34s} {(r['method'] if r else '-')[:34]:34s} {dpx:9.1f}px" + ("" if same else "  (method differs)"))
    d_out = [d for d, hin, _ in diffs if not hin and np.isfinite(d)]
    print(f"\nHAADF-out poles vs Jayden's CSV: median {np.median(d_out):.1f} px, max {np.max(d_out):.1f} px over {len(d_out)} images")
    print("\nUNKNOWN IMAGES")
    for row in rows:
        if row["split"] == "unknown":
            describe(model, row, predict(model, row))


if __name__ == "__main__":
    main()
