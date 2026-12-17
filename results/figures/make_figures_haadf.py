"""Two presentation figures: HAADF in/out with annotations, and CNN training data.
Run from the repo root:  python results/figures/make_figures_haadf.py
HAADF-in results use cv_23.02.05.pt, which never saw this image or its HAADF-out twin."""
import sys, random
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, cv2, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import haadf_restore as H

OUT = ROOT / "results/figures"
random.seed(0); np.random.seed(0); torch.manual_seed(0)
items = H.scan()
by = lambda key: next(i for i in items if i["name"].startswith(key))
IN, OT = by("23.02.05"), by("22.53.32")

# ---------------- figure 1
_, _, ref = H.reference(OT)
_, _, theta, rho, inl = H.find_pole(H.enhance_kikuchi(OT["raw"], H.OUT_ENH) * 255, OT["c"], OT["r"])
model = H.load_model("cpu", H.OUT_DIR / "cv_23.02.05.pt")
rest_in, _, pole_in, unc = H.restore(model, IN["raw"], IN["c"], IN["r"], "cpu")
rest_out = H.load_raw(H.PROC / "known/kikuchi/restored" / OT["path"].name) / 255
err = np.linalg.norm(pole_in - ref)
print("held-out pole", pole_in, "unc", unc, "ref", ref, "err", err)

CYAN, RED, LIME = "#19d3ff", "#ff3030", "#39ff14"
fig, ax = plt.subplots(2, 2, figsize=(10, 10.9))
def show(a, img, title, vmax):
    a.imshow(img, cmap="gray", vmin=0, vmax=vmax); a.set_title(title, fontsize=12)
    a.set_xlim(0, 511); a.set_ylim(511, 0); a.set_xticks([]); a.set_yticks([])
show(ax[0, 0], IN["raw"], "a) HAADF in: original", 255)
show(ax[0, 1], OT["raw"], "b) HAADF out: original", 255)
show(ax[1, 0], rest_in, "c) HAADF in: CNN output (held out)", 1)
show(ax[1, 1], rest_out, "d) HAADF out: annotated", 1)
xs = np.array([0, 511])
for t, d, ok in zip(theta, rho, inl):
    if ok and abs(np.sin(t)) > 1e-3:
        ax[1, 1].plot(xs, (d - xs * np.cos(t)) / np.sin(t), color=CYAN, lw=0.7, alpha=0.6)
for a, it, p in ((ax[1, 0], IN, pole_in), (ax[1, 1], OT, ref)):
    a.add_patch(plt.Circle(it["c"], it["r"], fill=False, color=LIME, lw=1.4))
    a.plot(*it["c"], "+", color=LIME, ms=11, mew=2)
    a.annotate("", xy=p, xytext=it["c"], arrowprops=dict(arrowstyle="->", color="yellow", lw=1.6))
    a.plot(*p, "x", color=RED, ms=12, mew=2.8)
ax[1, 0].plot(*ref, "o", mfc="none", mec="white", ms=13, mew=1.8)
for a, s in ((ax[1, 0], f"pole error vs HAADF-out: {err:.1f} px"), (ax[1, 1], "lines and pole: Hough fit")):
    a.text(8, 500, s, color="white", fontsize=10, bbox=dict(fc="black", alpha=0.65, lw=0))
h = [Line2D([], [], color=CYAN, lw=2, label="band lines (d)"),
     Line2D([], [], color=LIME, marker="+", ls="", ms=11, mew=2, label="disk centre / edge"),
     Line2D([], [], color=RED, marker="x", ls="", ms=10, mew=2.5, label="pole"),
     Line2D([], [], mfc="#888", mec="white", marker="o", ls="", ms=10, mew=2, label="HAADF-out reference pole (c)")]
fig.legend(handles=h, loc="lower center", ncol=4, fontsize=10, facecolor="#444", labelcolor="white")
fig.suptitle("Same stage tilt (α −77, β +288), HAADF detector in vs out", fontsize=14)
fig.subplots_adjust(left=0.02, right=0.98, bottom=0.06, top=0.92, wspace=0.05, hspace=0.09)
fig.savefig(OUT / "fig1_haadf_in_out.png", dpi=250); plt.close(fig)

# ---------------- figure 2 (training data of the final model, model.pt)
deg = torch.load(H.CKPT, map_location="cpu", weights_only=False)["deg"]
pairs = H.pairs_of(items)
n_out = sum(1 for i in items if not i["haadf"])
rows = [("synthetic", by("22.51.30"), None, 35, False), ("synthetic", by("23.14.35"), None, 160, True),
        ("synthetic", by("23.21.37"), None, 280, False), ("real pair", OT, IN, 0, False)]
fig, ax = plt.subplots(len(rows), 6, figsize=(16, 11.4))
titles = ["source: HAADF out", "input 1: HAADF in", "input 2: radial enhanced",
          "target 1: enhanced\nHAADF out", "target 2: band lines", "target 3: pole heatmap"]
for i, (kind, b, a, ang, flip) in enumerate(rows):
    enh, lines, pole = H.reference(b)
    c, r = b["c"], b["r"]
    M = H.rot_mat(c, ang, flip)
    inp = H.warp(a["raw"], M) if a else H.degrade(H.warp(b["raw"], M), c, r, deg)
    x = H.model_input(inp, c, r)
    t_enh, t_lines = H.warp(enh, M), H.warp(lines, M, cv2.INTER_NEAREST)
    p = H.tpt(M, pole); heat = H.heatmap(p, inp.shape)
    imgs = [(b["raw"], 255), (inp, 255), (x[1], 1), (t_enh, 1), (t_lines, 1), (heat / heat.max(), 1)]
    for j, (im, vm) in enumerate(imgs):
        ax[i, j].imshow(im, cmap="inferno" if j == 5 else "gray", vmin=0, vmax=vm)
        ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        if i == 0: ax[i, j].set_title(titles[j], fontsize=12)
    ax[i, 5].plot(*p, "o", mfc="none", mec="white", ms=12, mew=1.2)
    note = "real HAADF in" if a else f"rotated {ang}°" + (", mirrored" if flip else "")
    ax[i, 0].set_ylabel(f"{kind}\n{b['name'].split()[0]}\n{note}", fontsize=11)
fig.suptitle(f"CNN training data: {n_out} HAADF-out images (synthetic HAADF in) + {len(pairs)} real in/out pairs\n"
             "source is shown unrotated; inputs and targets share the same random rotation / mirror", fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT / "fig2_training_data.png", dpi=200); plt.close(fig)
print(n_out, len(pairs))
