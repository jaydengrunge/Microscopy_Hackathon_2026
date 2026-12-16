"""Results package: predictions CSV and two figures.

    python -m src.make_report [--calibration clean|all|emily] [--poles CSV] [--outdir results]

Writes  predictions.csv         correction, uncertainty and flags for every image (known ones scored without using their own label)
        predicted_vs_known.png  predicted vs labelled alpha and beta
        tilt_map.png            where every image sits in tilt space, and the correction for the unknown image
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.predict_tilt import DEFAULT_POLES, evaluate, get_model, load_rows, predict, write_csv  # noqa: E402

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


def rms(errs, k):
    return float(np.sqrt(np.mean(np.array(errs)[:, k] ** 2)))


def fig_predicted_vs_known(records, model, scored, in_key, path, kind):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.patch.set_facecolor("white")
    for k, (ax, nm) in enumerate(zip(axes, ("alpha", "beta"))):
        style(ax)
        lo = min(min(r["label"][k], p["tilt"][k]) for r, p, _ in records) - 40
        hi = max(max(r["label"][k], p["tilt"][k]) for r, p, _ in records) + 40
        ax.plot([lo, hi], [lo, hi], color="#8b8f85", linewidth=1.2, zorder=1)
        for in_cal, color, label in ((True, BLUE, "in calibration (held out)"), (False, ORANGE, "set aside, not in calibration")):
            pts = [(r["label"][k], p["tilt"][k], p["sigma"][k]) for r, p, _ in records if (r["name"] in model.training) == in_cal]
            if not pts:
                continue
            x, y, s = map(np.array, zip(*pts))
            ax.errorbar(x, y, yerr=s, fmt="o", color=color, ecolor=color, elinewidth=1.4, capsize=0, markersize=8,
                        markeredgecolor="white", markeredgewidth=2, label=label, zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"labelled {nm} (stage readout units)", color=INK)
        ax.set_ylabel(f"predicted {nm} (units)", color=INK)
        e_in, e_out = scored[in_key], scored["not in calibration"]
        txt = f"error: {rms(e_in, k):.0f} units held out" + (f"; {rms(e_out, k):.0f} units set-aside images" if e_out else "")
        ax.set_title(f"{nm}   ({txt})", loc="left", fontsize=10, color=INK)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle(f"Predicted vs labelled tilt, {kind} calibration. Grey line = perfect. Bars = stated uncertainty.", x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.01, f"1 alpha unit = {model.deg_per_unit[0]:.4f} deg; 1 beta unit = {model.deg_per_unit[1]:.3f} deg of inferred true tilt (stage display: 0.01 deg).",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_tilt_map(records, unknown, model, path):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.patch.set_facecolor("white")
    style(ax)
    for r, p, _ in records:
        c = BLUE if r["name"] in model.training else ORANGE
        ax.plot([r["label"][0], p["tilt"][0]], [r["label"][1], p["tilt"][1]], color=c, linewidth=1, alpha=0.5, zorder=2)
        ax.plot(*r["label"], "o", markerfacecolor="white", markeredgecolor=c, markeredgewidth=1.6, markersize=8, zorder=3)
        ax.plot(*p["tilt"], "o", color=c, markersize=6, markeredgecolor="white", markeredgewidth=1, zorder=4)
    ax.plot(*model.t0, marker="*", color=INK, markersize=16, zorder=6, linestyle="none")
    ax.annotate("aligned (pole at disk centre)", model.t0, xytext=(8, -16), textcoords="offset points", fontsize=9, color=INK)
    for r, p in unknown:
        if not r["usable"]:
            continue
        ax.errorbar(*p["tilt"], xerr=p["sigma"][0], yerr=p["sigma"][1], fmt="D", color=INK, markersize=9, markerfacecolor="white",
                    markeredgewidth=2, elinewidth=1.4, zorder=7)
        ax.annotate("", xy=model.t0, xytext=p["tilt"], arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=1.6), zorder=6)
        ax.annotate(f"{r['name'].split(' FluCam')[0]} unknown\nlower alpha by {abs(p['corr'][0]):.0f}, beta by {abs(p['corr'][1]):.0f} units",
                    p["tilt"], xytext=(-10, 14), textcoords="offset points", ha="right", fontsize=9, color=INK)
    ax.plot([], [], "o", markerfacecolor="white", markeredgecolor=MUTED, markeredgewidth=1.6, label="labelled position")
    ax.plot([], [], "o", color=MUTED, markersize=6, label="predicted position (own label not used)")
    ax.plot([], [], "o", color=BLUE, label="in calibration"); ax.plot([], [], "o", color=ORANGE, label="set aside")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4)
    lo_y, hi_y = ax.get_ylim()
    ax.set_ylim(lo_y, hi_y + 0.12 * (hi_y - lo_y))
    ax.set_xlabel("alpha (stage readout units)", color=INK)
    ax.set_ylabel("beta (stage readout units)", color=INK)
    ax.set_title("Where each image sits in tilt space. Lines join the labelled position to the predicted one.", loc="left", fontsize=11, color=INK)
    fig.text(0.01, 0.01, f"1 alpha unit = {model.deg_per_unit[0]:.4f} deg, 1 beta unit = {model.deg_per_unit[1]:.3f} deg (inferred true tilt). "
             "The unknown's alpha is beyond this session's calibrated range but inside the old session's linear range (to +312).", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibration", choices=("clean", "all", "emily"), default="clean")
    ap.add_argument("--poles", default=str(DEFAULT_POLES))
    ap.add_argument("--outdir", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.poles)
    model = get_model(args.calibration, rows, args.poles)
    records, scored, in_key = evaluate(model, rows, args.calibration)
    unknown = [(r, predict(model, r)) for r in rows if r["split"] == "unknown"]
    write_csv(records + [(r, p, None) for r, p in unknown], model, out / "predictions.csv")
    fig_predicted_vs_known(records, model, scored, in_key, out / "predicted_vs_known.png", args.calibration)
    fig_tilt_map(records, unknown, model, out / "tilt_map.png")
    print(f"wrote {out}/predictions.csv, predicted_vs_known.png, tilt_map.png")


if __name__ == "__main__":
    main()
