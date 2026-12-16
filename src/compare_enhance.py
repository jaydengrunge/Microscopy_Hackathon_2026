"""Compare contrast-enhancement methods on the same-tilt HAADF in/out pairs.

Metric: correlation of band detail (band-passed) between the enhanced HAADF-in
image and the enhanced HAADF-out image of the same tilt, inside the ring that
is still visible with HAADF in (1.15-1.7 disk radii) and over the HAADF-out
pattern region. Higher = bands in the HAADF-in image look more like the truth.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from enhance import enhance_kikuchi, METHODS          # noqa: E402
from haadf_restore import scan, pairs_of               # noqa: E402


def band(img):
    return ndi.gaussian_filter(img, 1.0) - ndi.gaussian_filter(img, 6.0)


def main():
    items = scan()
    pairs = pairs_of(items)
    print(f"{'method':14s} " + " ".join(f"{a['name'][:8]:>9s}" for a, _ in pairs) + "   mean")
    for m in METHODS:
        cs = []
        for a, b in pairs:
            ea = enhance_kikuchi(a["raw"], method=m, disk=(a["c"], a["r"]))
            eb = enhance_kikuchi(b["raw"], method=m, disk=(b["c"], b["r"]))
            yy, xx = np.indices(ea.shape)
            rho = np.hypot(xx - b["c"][0], yy - b["c"][1]) / b["r"]
            ring = (rho > 1.15) & (rho < 1.7)
            cs.append(np.corrcoef(band(ea)[ring], band(eb)[ring])[0, 1])
        print(f"{m:14s} " + " ".join(f"{c:9.3f}" for c in cs) + f"   {np.mean(cs):.3f}")


if __name__ == "__main__":
    main()
