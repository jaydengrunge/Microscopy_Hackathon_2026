"""How well is each pole actually known?  (HAADF-out images, classical Hough lines)

Run from the repo root:
    MPLBACKEND=Agg .venv/bin/python -W ignore -m src.verify.pole_uncertainty

For every HAADF-out image we re-find the Kikuchi lines (src/find_centers.py), then estimate the pole
uncertainty three ways and compare against the one number that is not self-reported:

  reported   the sigma find_centers.py prints
  bootstrap  resample the trusted lines, re-intersect, take the spread of the poles
  geometry   analytic spread + how much the line directions fan out (near-parallel lines -> far,
             poorly pinned pole)
  actual     leave-one-out error of a forward model  pole_offset = f(stage tilt label)
             (needs labels, so only for known images)

If actual >> bootstrap, the lines are not the limit: the estimator, the labels, or line correlation is.
Caveat: Hough peaks are not independent (every band gives two edge lines), so bootstrap and geometry
numbers are optimistic by construction; "actual" is the honest column.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.find_centers import PROC, TABLES, find_disk, find_pole, intersect_lines, parse_tilt, shadow_radius  # noqa: E402

N_BOOT = 300
FAR_PX = 100          # pole farther than this from the disk centre counts as "far"
FLAG_ELONG = 3.0      # long/short uncertainty axis ratio
FLAG_BOOT_PX = 10.0
JAYDEN_CSV = TABLES / "tilt_results_cnn.csv"


def line_geometry(theta, rho, pole):
    """Analytic 1-sigma ellipse of the intersection and angular spread of the lines."""
    A = np.column_stack([np.cos(theta), np.sin(theta)])
    r = A @ pole - rho
    n = len(theta)
    s2 = float((r ** 2).sum() / max(n - 2, 1))
    cov = s2 * np.linalg.inv(A.T @ A)
    ev, evec = np.linalg.eigh(cov)
    semi = np.sqrt(np.maximum(ev, 0))                     # ascending: short, long
    long_dir = math.degrees(math.atan2(evec[1, 1], evec[0, 1])) % 180
    R = abs(np.mean(np.exp(2j * theta)))                  # 1 = all parallel, 0 = evenly fanned out
    ang_std = math.degrees(math.sqrt(max(-2 * math.log(max(R, 1e-9)), 0))) / 2
    return semi[1], semi[0], long_dir, ang_std


def bootstrap(theta, rho, init, rng):
    pts = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(theta), len(theta))
        p, _, _ = intersect_lines(theta[i], rho[i], init)
        pts.append(p)
    pts = np.array(pts)
    d = pts - np.median(pts, axis=0)
    return float(np.sqrt((d ** 2).sum(1).mean())), pts


def forward_loo(labels, offsets):
    """Leave-one-out px error predicting each pole offset from its stage tilt (linear model)."""
    T = np.column_stack([labels, np.ones(len(labels))])
    err = []
    for i in range(len(T)):
        keep = np.arange(len(T)) != i
        coef = np.linalg.lstsq(T[keep], offsets[keep], rcond=None)[0]
        err.append(np.linalg.norm(T[i] @ coef - offsets[i]))
    return np.array(err)


def series_diagnostic(known):
    """Where does the 'actual' error live?  Fit the cleanest series (beta=288, vary alpha) per image axis,
    then ask what the other beta values leave over."""
    S = [r for r in known if r["label"][1] == 288]
    a = np.array([r["label"][0] for r in S], float)
    d = np.array([r["off"] for r in S])
    fits = [np.polyfit(a, d[:, k], 1) for k in range(2)]
    loo = []
    for i in range(len(a)):
        m = np.arange(len(a)) != i
        e = [np.polyval(np.polyfit(a[m], d[m, k], 1), a[i]) - d[i, k] for k in range(2)]
        loo.append(math.hypot(*e))
    ax = np.array([fits[0][0], fits[1][0]])
    ax_deg = math.degrees(math.atan2(ax[1], ax[0]))
    print(f"\nSERIES DIAGNOSTIC")
    print(f"  alpha series (beta=288, n={len(S)}): pole moves {np.linalg.norm(ax):.3f} px/unit along {ax_deg:+.0f} deg; "
          f"leave-one-out error median {np.median(loo):.1f} px, worst {max(loo):.1f} px")
    print("  what the other beta values leave over (pole offset minus alpha-series prediction):")
    print(f"    {'beta':>5s} {'n':>2s} {'leftover (px)':>16s} {'dir':>6s} {'vs alpha axis':>13s} {'within-group spread':>20s}")
    groups = {}
    for r in known:
        be = r["label"][1]
        if be != 288:
            pred = np.array([np.polyval(fits[k], r["label"][0]) for k in range(2)])
            groups.setdefault(be, []).append(r["off"] - pred)
    for be in sorted(groups, reverse=True):
        v = np.array(groups[be])
        mean = v.mean(0)
        ang = math.degrees(math.atan2(mean[1], mean[0]))
        rel = (ang - ax_deg + 180) % 180
        spread = float(np.sqrt(((v - mean) ** 2).sum(1).mean())) if len(v) > 1 else float("nan")
        print(f"    {be:5.0f} {len(v):2d} ({mean[0]:+6.1f},{mean[1]:+6.1f}) {ang:+5.0f}d {rel:11.0f}d {spread:17.1f} px")
    print("    (a pure beta tilt should leave a vector 90 deg to the alpha axis, growing in proportion to beta-288)")
    clean = [r for r in known if r["label"][1] >= 288]
    err = forward_loo(np.array([r["label"] for r in clean], float), np.array([r["off"] for r in clean]))
    print(f"  forward leave-one-out using only beta>=288 images (n={len(clean)}): median {np.median(err):.1f} px, "
          f"mean {err.mean():.1f} px, worst {err.max():.1f} px")


def jayden_poles():
    if not JAYDEN_CSV.exists():
        return {}
    return {r["name"]: (float(r["pole_x"]), float(r["pole_y"])) for r in csv.DictReader(open(JAYDEN_CSV))}


def main():
    rng = np.random.default_rng(0)
    ref = jayden_poles()
    recs = []
    for split in ("known", "unknown"):
        for p in sorted((PROC / split / "kikuchi" / "full").glob("*.png")):
            raw = np.asarray(Image.open(p).convert("L"), float)
            disk_c, disk_r = find_disk(raw)
            if shadow_radius(raw, disk_c, disk_r) is not None:      # HAADF in -> different method
                continue
            pole, sigma, theta, rho, inl = find_pole(raw, disk_c, disk_r)
            th, rh = theta[inl], rho[inl]
            if len(th) < 4:
                continue
            boot, cloud = bootstrap(th, rh, disk_c, rng)
            long_s, short_s, long_dir, ang_std = line_geometry(th, rh, pole)
            off = pole - disk_c
            recs.append(dict(name=p.stem, split=split, off=off, dist=float(np.hypot(*off)), n=len(th),
                             reported=float(sigma), boot=boot, long=long_s, short=short_s,
                             long_dir=long_dir, ang=ang_std, label=parse_tilt(p.stem),
                             vs_jayden=(float(np.hypot(*(pole - np.array(ref[p.stem])))) if p.stem in ref else None)))

    known = [r for r in recs if r["split"] == "known" and r["label"] is not None]
    lab = np.array([r["label"] for r in known], float)
    off = np.array([r["off"] for r in known])
    actual = forward_loo(lab, off)
    for r, a in zip(known, actual):
        r["actual"] = float(a)

    print(f"{len(recs)} HAADF-out images ({len(known)} known, {len(recs) - len(known)} unknown); "
          f"{N_BOOT} bootstrap draws each\n")
    hdr = (f"{'image':36s} {'pole dist':>9s} {'lines':>5s} {'reported':>8s} {'bootstrap':>9s} "
           f"{'elong':>5s} {'fan-out':>7s} {'ACTUAL':>7s}  {'vs Jayden':>9s}  flags")
    print(hdr + "\n" + "-" * len(hdr))
    for r in sorted(recs, key=lambda r: r["dist"]):
        elong = r["long"] / max(r["short"], 1e-9)
        flags = []
        if r["dist"] >= FAR_PX:
            flags.append("far")
        if elong >= FLAG_ELONG:
            flags.append("elongated")
        if r["boot"] >= FLAG_BOOT_PX:
            flags.append("wobbly")
        if r.get("actual") is not None and r["actual"] > 3 * max(r["boot"], 1.0):
            flags.append("actual>>boot")
        act = f"{r['actual']:6.1f}" if "actual" in r else "     -"
        vj = f"{r['vs_jayden']:7.1f}px" if r["vs_jayden"] is not None else "        -"
        print(f"{r['name'][:36]:36s} {r['dist']:7.0f}px {r['n']:5d} {r['reported']:6.1f}px {r['boot']:7.1f}px "
              f"{elong:5.1f} {r['ang']:6.0f}d {act}px  {vj}  {' '.join(flags)}")

    med = lambda k: float(np.median([r[k] for r in known]))
    print("\nSUMMARY (known images)")
    print(f"  median reported sigma      {med('reported'):5.1f} px")
    print(f"  median bootstrap spread    {med('boot'):5.1f} px")
    print(f"  median ACTUAL (fwd LOO)    {med('actual'):5.1f} px   (mean {np.mean(actual):.1f}, worst {actual.max():.1f})")
    far = [r for r in known if r["dist"] >= FAR_PX]
    near = [r for r in known if r["dist"] < FAR_PX]
    if far and near:
        print(f"  near (<{FAR_PX}px) n={len(near):2d}: bootstrap {np.median([r['boot'] for r in near]):5.1f}  "
              f"actual {np.median([r['actual'] for r in near]):5.1f}")
        print(f"  far  (>={FAR_PX}px) n={len(far):2d}: bootstrap {np.median([r['boot'] for r in far]):5.1f}  "
              f"actual {np.median([r['actual'] for r in far]):5.1f}")
    vj = [r["vs_jayden"] for r in recs if r["vs_jayden"] is not None]
    if vj:
        print(f"  raw-PNG Hough vs Jayden's enhanced-image Hough: median {np.median(vj):.1f} px, max {np.max(vj):.1f} px "
              f"(preprocessing sensitivity)")
    sus = [r for r in known if "-267" in r["name"]]
    keep = [r for r in known if "-267" not in r["name"]]
    if sus and len(keep) > 7:
        a2 = forward_loo(np.array([r["label"] for r in keep], float), np.array([r["off"] for r in keep]))
        print(f"  ACTUAL without the -267 pair: median {np.median(a2):.1f} px, mean {a2.mean():.1f}")
    series_diagnostic(known)
    unk = [r for r in recs if r["split"] == "unknown"]
    for r in unk:
        print(f"\nUNKNOWN {r['name']}: pole offset ({r['off'][0]:.0f},{r['off'][1]:.0f}) = {r['dist']:.0f} px from disk; "
              f"bootstrap +-{r['boot']:.1f}px; uncertainty ellipse {r['long']:.1f} x {r['short']:.1f}px "
              f"(long axis at {r['long_dir']:.0f} deg); lines fan out over ~{r['ang']:.0f} deg")


if __name__ == "__main__":
    main()
