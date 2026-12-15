"""Evaluate pole finders on HAADF-in images against the same-tilt HAADF-out image.

Reference pole = band-line pole on the flat-field-enhanced HAADF-out image.
Candidates on the HAADF-in image: enhancement x {lines, symmetry}.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from enhance import enhance_kikuchi                                  # noqa: E402
from find_centers import find_pole, symmetry_pole, shadow_radius     # noqa: E402
from haadf_restore import scan, pairs_of                             # noqa: E402


def main():
    pairs = pairs_of(scan())
    refs = [find_pole(enhance_kikuchi(b["raw"], "flatfield") * 255, b["c"], b["r"])[0] for _, b in pairs]
    print("reference poles (HAADF out):", [tuple(np.round(p, 1)) for p in refs])
    for m in ("flatfield", "radial", "radial_clahe", "radial_nlm"):
        for finder in ("lines", "symmetry"):
            errs = []
            for (a, _), ref in zip(pairs, refs):
                e = enhance_kikuchi(a["raw"], m, disk=(a["c"], a["r"])) * 255
                if finder == "lines":
                    p = find_pole(e, a["c"], a["r"])[0]
                else:
                    p = symmetry_pole(e, a["c"], a["r"], shadow_radius(a["raw"], a["c"], a["r"]))[0]
                errs.append(np.linalg.norm(p - ref))
            print(f"{m:13s} {finder:9s} errors px: {np.round(errs, 1)}  mean {np.mean(errs):.1f}")


if __name__ == "__main__":
    main()
