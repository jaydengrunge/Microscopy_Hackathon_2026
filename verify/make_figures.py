"""Two verification figures for the writeup.

    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl .venv/bin/python -W ignore verify/make_figures.py [--outdir results]

  scale_agreement.png   four independent estimates of mrad per pixel (disk radius, alpha slope, band widths, beta slope)
  two_sessions.png      the same pole-vs-tilt response in the new session and in the earlier one (data/old_data)
"""
import argparse
import glob
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src", ROOT / "verify"):
    sys.path.insert(0, str(p))
import check_scales as cs  # noqa: E402
import find_centers as fc  # noqa: E402
from src.pipeline import detect, load_full8  # noqa: E402
from src.predict_tilt import DEFAULT_POLES, fit_perp, load_rows  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#171a16", "#575c53", "#e0e1d9"


def style(ax):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED)


def scale_agreement(out):
    rows = cs.load_rows()
    known = [r for r in rows if r["split"] == "known" and "FluCam 00" not in r["name"]]
    lam = cs.wavelength_angstrom(cs.KV)
    sA, lo_a, hi_a, *_ = cs.ruler_disk()
    a_slope, _, ci = cs.alpha_series(known)
    sB = cs.mrad_per_px(float(np.linalg.norm(a_slope)))
    sB_lo, sB_hi = cs.mrad_per_px(ci[1]), cs.mrad_per_px(ci[0])
    bm = cs.beta_pairs(known, a_slope)
    sC, sC_lo, sC_hi = cs.mrad_per_px(float(np.median(bm))), cs.mrad_per_px(bm.max()), cs.mrad_per_px(bm.min())
    widths = []
    for r in known:
        if r["method"] != "lines":
            continue
        p = cs.find_image(r["name"])
        if p is not None:
            z = cs.flatfield_z(cs.load_file(p).data.astype(float), (r["disk_x"], r["disk_y"]))
            widths += cs.band_widths_px(z, (r["pole_x"], r["pole_y"]), (r["disk_x"], r["disk_y"]))
    med_w = float(np.median(widths))
    P = [cs.band_width_mrad(h, lam) for h in cs.FAMILIES]
    sD_lo, sD_hi = 0.7 * min(P) / med_w, 1.3 * max(P) / med_w

    fig, ax = plt.subplots(figsize=(10, 3.9))
    fig.patch.set_facecolor("white")
    style(ax)
    ax.axvspan(lo_a, hi_a, color=BLUE, alpha=0.10, zorder=1)
    items = [
        ("disk radius  /  24.46 mrad", sA, lo_a, hi_a, BLUE, f"{sA:.3f}"),
        ("alpha slope  (1 unit = 0.01 deg)", sB, sB_lo, sB_hi, BLUE, f"{sB:.3f}"),
        ("band widths  (Bragg, 300 kV, GaAs)", None, sD_lo, sD_hi, MUTED, f"{sD_lo:.2f} to {sD_hi:.1f}  (coarse window)"),
        ("beta slope  (1 unit = 0.01 deg)", sC, sC_lo, sC_hi, ORANGE, f"{sC:.3f}  ({sC_lo:.2f} to {sC_hi:.2f})"),
    ]
    for i, (lab, v, lo, hi, color, txt) in enumerate(items):
        y = len(items) - 1 - i
        ax.plot([lo, hi], [y, y], color=color, linewidth=6 if v is None else 2, alpha=0.45 if v is None else 1, solid_capstyle="round", zorder=3)
        if v is not None:
            ax.plot(v, y, "o", color=color, markersize=10, markeredgecolor="white", markeredgewidth=2, zorder=4)
        ax.text(2.9, y, txt, va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([it[0] for it in items][::-1], color=INK, fontsize=10)
    ax.set_xscale("log")
    ax.set_xlim(0.08, 2.6)
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2])
    ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2"])
    ax.set_xlabel("mrad per pixel   (log scale)", color=INK)
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.set_title("Four independent pixel-to-angle scales. Shaded band = the disk-radius value.", loc="left", fontsize=11, color=INK)
    ax.plot([], [], "o", color=BLUE, label="agrees with physics")
    ax.plot([], [], "o", color=ORANGE, label="does not")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.text(0.01, 0.01, "Assumes 300 kV, 24.46 mrad convergence (both from the TIF metadata), a = 5.653 A, and 1 label unit = 0.01 deg as shown on the stage. "
             "Bars are ranges, not formal errors.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 0.80, 1))
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"scale agreement: disk {sA:.3f}, alpha {sB:.3f}, bands {sD_lo:.2f}-{sD_hi:.2f}, beta {sC:.3f}")


def two_sessions(out):
    new = [r for r in load_rows(DEFAULT_POLES) if r["label"] is not None]
    clean = [r for r in new if r["label"][1] >= 288]
    T = np.array([r["label"] for r in clean]); D = np.array([r["d"] for r in clean])
    a, b, c = fit_perp(T, D)
    ea = a / np.linalg.norm(a)
    eb = np.array([-ea[1], ea[0]])
    eb *= np.sign(eb @ b)

    old = []
    for p in sorted(glob.glob(str(ROOT / "data/old_data/raw/*FluCam*.emi"))):
        name = Path(p).stem
        lab = fc.parse_tilt(name)
        if lab is None:
            continue
        r = detect(load_full8(p), name, "known")
        if not r["haadf_in"]:
            old.append(dict(t=np.array(lab, float), d=r["d"]))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    fig.patch.set_facecolor("white")
    # --- alpha
    ax = axes[0]; style(ax)
    nx = np.array([r["label"][0] for r in clean if r["label"][1] == 288]); ny = np.array([r["d"] @ ea for r in clean if r["label"][1] == 288])
    ox = np.array([r["t"][0] for r in old if r["t"][1] == 24]); oy = np.array([r["d"] @ ea for r in old if r["t"][1] == 24])
    for x, y, color, marker, lab in ((nx, ny, BLUE, "o", "new session, beta = 288"), (ox, oy, INK, "s", "earlier session, beta = 24")):
        s = np.polyfit(x, y, 1)
        xs = np.linspace(x.min() - 30, x.max() + 30, 2)
        ax.plot(xs, np.polyval(s, xs), color=color, linewidth=1.2, alpha=0.6, zorder=2)
        ax.plot(x, y, marker, color=color, markersize=8, markeredgecolor="white", markeredgewidth=1.5, label=f"{lab}: {s[0]:.3f} px/unit", zorder=3)
    ax.axhline(0, color="#8b8f85", linewidth=1)
    ax.set_xlabel("alpha label (stage readout units)", color=INK)
    ax.set_ylabel("pole offset along the alpha axis (px)", color=INK)
    ax.set_title("alpha: same slope on two different days", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    # --- beta
    ax = axes[1]; style(ax)
    for r in new:
        c_ = BLUE if r["label"][1] >= 288 else ORANGE
        ax.plot(r["label"][1], r["d"] @ eb, "o", color=c_, markersize=8, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    bs = np.array([r["label"][1] for r in clean]); bv = np.array([r["d"] @ eb for r in clean])
    sn = np.polyfit(bs, bv, 1)
    xs = np.array([150, 345])
    ax.plot(xs, np.polyval(sn, xs), color=BLUE, linestyle=":", linewidth=1.4, zorder=2)
    osel = [r for r in old if r["t"][0] == -80]
    for r in osel:
        glitch = r["t"][1] <= -107
        ax.plot(r["t"][1], r["d"] @ eb, "x" if glitch else "s", color=INK, markersize=8 if glitch else 7,
                markeredgecolor="white" if not glitch else INK, markeredgewidth=1.5 if not glitch else 1.8, zorder=3)
    ob = np.array([r["t"][1] for r in osel if -100 <= r["t"][1] <= 50]); ov = np.array([r["d"] @ eb for r in osel if -100 <= r["t"][1] <= 50])
    so = np.polyfit(ob, ov, 1)
    xo = np.array([-100, 60])
    ax.plot(xo, np.polyval(so, xo), color=INK, linestyle="--", linewidth=1.2, zorder=2)
    ax.axhline(0, color="#8b8f85", linewidth=1)
    ax.set_xlabel("beta label (stage readout units)", color=INK)
    ax.set_ylabel("pole offset along the beta axis (px)", color=INK)
    ax.set_title("beta: size and even direction differ between sessions", loc="left", fontsize=11, color=INK)
    ax.plot([], [], "o", color=BLUE, label=f"new session, beta >= 288: {sn[0]:.2f} px/unit")
    ax.plot([], [], "o", color=ORANGE, label="new session, last five images")
    ax.plot([], [], "s", color=INK, label=f"earlier session, beta -100..+50: {so[0]:.2f} px/unit")
    ax.plot([], [], "x", color=INK, label="earlier session, detector jumped")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.suptitle("Pole position against stage tilt in two sessions. Lines are straight-line fits to the plotted ranges.", x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.01, "The aligned position differs between sessions (different specimen area), so only the slopes are comparable. "
             "A negative slope means the pole moves the opposite way for the same stage move.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"two sessions: new beta slope {sn[0]:.2f}, old beta slope {so[0]:.2f} px/unit")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    scale_agreement(out / "scale_agreement.png")
    two_sessions(out / "two_sessions.png")


if __name__ == "__main__":
    main()
