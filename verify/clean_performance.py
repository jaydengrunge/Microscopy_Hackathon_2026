"""How well does the system do on the consistent images, and why are the other five set aside?

Run from the repo root:
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl .venv/bin/python -W ignore verify/clean_performance.py

"Clean" = the 12 known images with beta >= 288 (all acquired 22:42-23:21).  "Set aside" = the 5 acquired 23:23-23:30 (beta 183-214), which we
attribute to stage drift/hysteresis after the beta reversal (hypothesis, not proven).  Every number is leave-one-out: an image is predicted by a
calibration fitted without it.  Degrees carry an extra +-12% scale uncertainty.
  Part 1  performance on the clean images: per image, summary, subsets
  Part 2  evidence for setting the other five aside: separate fits, shift-only test, time control, timeline
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.predict_tilt import CLEAN_BETA_MIN, DEFAULT_POLES, build_linear, fit_perp, load_rows, physical_px_per_deg, predict  # noqa: E402

rows = load_rows(DEFAULT_POLES)
known = [r for r in rows if r["label"] is not None]
clean = [r for r in known if r["label"][1] >= CLEAN_BETA_MIN]
odd = [r for r in known if r["label"][1] < CLEAN_BETA_MIN]
full = build_linear(rows, lambda r: r["label"][1] >= CLEAN_BETA_MIN, "clean")
du = full.deg_per_unit
pxdeg = physical_px_per_deg()


def loo(rs, select):
    out = []
    for r in rs:
        m = build_linear(rows, lambda x, n=r["name"]: x["name"] != n and select(x), "loo")
        p = predict(m, r)
        out.append((r, p["tilt"] - r["label"], p))
    return out


def stats(errs, label):
    e = np.array(errs)
    ed = e * du
    mis = np.hypot(*ed.T)
    print(f"  {label:34s} n={len(e):2d}  RMS alpha {np.sqrt((e[:, 0]**2).mean()):4.0f} u ({np.sqrt((ed[:, 0]**2).mean()):.2f} deg)  beta {np.sqrt((e[:, 1]**2).mean()):3.0f} u ({np.sqrt((ed[:, 1]**2).mean()):.2f} deg)"
          f"   misalignment left after correcting: median {np.median(mis):.2f} deg, worst {mis.max():.2f} deg")


def part1():
    print("PART 1: PERFORMANCE ON THE CLEAN IMAGES (leave-one-out)\n")
    res = loo(clean, lambda x: x["label"][1] >= CLEAN_BETA_MIN)
    print(f"  {'image':36s} {'pole':>6s} {'label':>12s} {'error (a,b) units':>18s} {'error deg (a,b)':>16s} {'left over':>9s}")
    for r, e, p in sorted(res, key=lambda t: (t[0]["label"][1], t[0]["label"][0])):
        ed = e * du
        print(f"  {r['name'][:36]:36s} {np.hypot(*r['d']):4.0f}px ({r['label'][0]:+5.0f},{r['label'][1]:+4.0f})  ({e[0]:+5.0f},{e[1]:+4.0f})        ({ed[0]:+.2f},{ed[1]:+.2f})     {np.hypot(*ed):.2f} deg")
    print()
    E = [e for _, e, _ in res]
    stats(E, "all 12 clean images")
    stats([e for r, e, _ in res if not r["haadf_in"]], "HAADF out only (10)")
    stats([e for r, e, _ in res if r["haadf_in"]], "HAADF in (2; their poles are CNN-assisted)")
    stats([e for r, e, _ in res if np.hypot(*r["d"]) < 100], "pole < 100 px from disk")
    stats([e for r, e, _ in res if np.hypot(*r["d"]) >= 100], "pole >= 100 px from disk (far)")
    mis = np.array([np.hypot(*(e * du)) for e in E])
    print(f"\n  after applying our correction, the remaining tilt error is under 0.3 deg for {np.mean(mis < 0.3) * 100:.0f}% and under 0.5 deg for {np.mean(mis < 0.5) * 100:.0f}% of the clean images")
    px = []
    for r in clean:
        T = np.array([x["label"] for x in clean if x is not r]); D = np.array([x["d"] for x in clean if x is not r])
        a, b, c = fit_perp(T, D)
        px.append(np.linalg.norm(c + r["label"][0] * a + r["label"][1] * b - r["d"]))
    print(f"  pole-level: a held-out image's pole is predicted from its tilt to {np.median(px):.1f} px median, {np.max(px):.1f} px worst")
    print("\n  held out in groups (train on part of the range, predict the rest; see verify/extrapolation_tests.py for the full set):")
    for title, tr, te in (
        ("alpha: train on alpha <= -308, predict higher", lambda r: r["label"][0] <= -308, lambda r: r["label"][0] > -308),
        ("alpha: train on alpha >= -526, predict -791", lambda r: r["label"][0] >= -526, lambda r: r["label"][0] < -526),
        ("beta: train on 288 + 329, predict 302", lambda r: r["label"][1] in (288, 329), lambda r: r["label"][1] == 302),
        ("beta: train on 288 + 302, predict 329", lambda r: r["label"][1] <= 302, lambda r: r["label"][1] == 329),
    ):
        T = np.array([r["label"] for r in clean if tr(r)]); D = np.array([r["d"] for r in clean if tr(r)])
        a, b, c = fit_perp(T, D)
        A = np.column_stack([a, b])
        du_g = np.array([np.linalg.norm(a), np.linalg.norm(b)]) / pxdeg
        e = np.array([np.linalg.solve(A, r["d"] - c) - r["label"] for r in clean if te(r)])
        print(f"    {title:48s} alpha {np.sqrt((e[:, 0]**2).mean()):3.0f} u ({np.sqrt((e[:, 0]**2).mean()) * du_g[0]:.2f} deg)   beta {np.sqrt((e[:, 1]**2).mean()):3.0f} u ({np.sqrt((e[:, 1]**2).mean()) * du_g[1]:.2f} deg)")
    print("  (the last one, extrapolating beta, is the weak spot: only three beta values exist, so its slope is poorly pinned.)")


def tilt_fit(rs):
    T = np.array([r["label"] for r in rs]); D = np.array([r["d"] for r in rs])
    return fit_perp(T, D)


def part2():
    print("\n\nPART 2: WHY THE OTHER FIVE ARE SET ASIDE\n")
    ab, bb, cb = tilt_fit(clean)
    ao, bo, co = tilt_fit(odd)
    for nm, rs, (a, b, c) in (("clean", clean, (ab, bb, cb)), ("set aside", odd, (ao, bo, co))):
        T = np.array([r["label"] for r in rs]); D = np.array([r["d"] for r in rs])
        res = np.hypot(*(D - (c + T[:, :1] * a + T[:, 1:] * b)).T)
        print(f"  fitted separately, {nm:9s} n={len(rs):2d}: alpha {np.linalg.norm(a):.3f} px/unit, beta {np.linalg.norm(b):.3f} px/unit, mean residual {res.mean():5.1f} px")
    T = np.array([r["label"] for r in odd]); D = np.array([r["d"] for r in odd])
    resid = D - (T[:, :1] * ab + T[:, 1:] * bb)
    scatter = np.hypot(*(resid - resid.mean(0)).T)
    print(f"  shift-only test (clean axes fixed, one offset fitted for the five): scatter {np.round(scatter, 1).tolist()} px, mean {scatter.mean():.0f} px  (clean images: ~4 px)")
    print("  -> the five are not the clean relationship around a different aligned position; they are not consistent with each other either.")
    early = [r for r in clean if r["name"][:5] < "23.00"]; late = [r for r in clean if r["name"][:5] >= "23.00"]
    offs = []
    for nm, rs in (("before 23:00", early), ("after 23:00", late)):
        T2 = np.array([r["label"] for r in rs]); D2 = np.array([r["d"] for r in rs])
        r2 = D2 - (T2[:, :1] * ab + T2[:, 1:] * bb); offs.append(r2.mean(0))
        print(f"  control, clean images {nm}: offset ({r2.mean(0)[0]:.1f}, {r2.mean(0)[1]:.1f}) px, scatter {np.hypot(*(r2 - r2.mean(0)).T).mean():.1f} px")
    print(f"  -> the two clean halves agree to {np.linalg.norm(offs[0] - offs[1]):.1f} px, so the clean relationship is stable from 22:42 to 23:21.")
    print("\n  timeline (the label is the stage readout):")
    seq = sorted([(r["name"][:8], r["label"], "clean" if r in clean else "SET ASIDE") for r in known if "FluCam 00" not in r["name"]] +
                 [(r["name"][:8], None, "UNKNOWN") for r in rows if r["split"] == "unknown"], key=lambda t: t[0])
    for t, lab, grp in seq:
        if t >= "23.14":
            print(f"    {t}  {('(%+d, %+d)' % (lab[0], lab[1])) if lab is not None else '(hidden)':>14s}  {grp}")
    print("  beta rises 288 -> 302 -> 329 up to 23:21, then reverses to 214/202/183; alpha reverses after 23:24. The unknowns come after all of this.")
    u = [r for r in rows if r["split"] == "unknown" and r["usable"]][0]
    for nm, (a, b) in (("clean calibration", (ab, bb)), ("set-aside group alone (poor fit)", (ao, bo))):
        c = -np.linalg.solve(np.column_stack([a, b]), u["d"])
        print(f"  unknown 23.33.54 under the {nm}: d_alpha {c[0]:+.0f}, d_beta {c[1]:+.0f} units")


if __name__ == "__main__":
    part1()
    part2()
