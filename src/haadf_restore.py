"""
CNN that makes HAADF-in Kikuchi patterns give the same pole / tilt as HAADF-out.

With HAADF in only a ring of ~1.7 disk radii is visible. When the pole lies
outside that ring (e.g. 23.02.05 FluCam -077 +288) the symmetry method fails,
so the CNN learns to extrapolate the straight bands from the visible ring.

Training data (no hand annotations):
  * Real same-tilt pairs (HAADF in, HAADF out) -> fit a radial degradation
        in = g(rho) * out + o(rho) + noise(s(rho))        rho = r / disk radius
  * Every HAADF-out image -> synthetic HAADF-in with that model (random rotation about the
    disk, mirror, shadow-radius jitter, gain). Real pairs are mixed in (unless held out).
  * Targets, all from the HAADF-out image with the existing method:
        ch0 flat-field-enhanced HAADF-out pattern   (L1)
        ch1 band-line map (find_pole Hough inliers)  (BCE + Dice)
        ch2 pole heatmap, Gaussian at the line pole  (spatial cross-entropy)
Model: UNet++ / resnet34, input = [raw/255, radial-enhanced] of the (synthetic) HAADF-in image.
Inference: 8-fold test-time augmentation (4 rotations about the disk x mirror). Pole = median of
the 8 heatmap peaks, uncertainty = RMS spread of the 8 peaks.

Usage (repo root):
    .venv/bin/python src/haadf_restore.py cv             # leave-one-pair-out validation
    .venv/bin/python src/haadf_restore.py train          # final model on all data
    .venv/bin/python src/haadf_restore.py predict        # restored images + predictions.json
    .venv/bin/python src/find_centers.py --cnn           # annotated_cnn/ + tilt_results_cnn.csv
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from enhance import enhance_kikuchi                                               # noqa: E402
from find_centers import (PROC, SPLITS, find_disk, find_pole, parse_tilt,          # noqa: E402
                          shadow_radius, symmetry_pole)

OUT_DIR = PROC / "haadf_restore"
CKPT = OUT_DIR / "model.pt"
RHO_BINS = np.arange(0, 12.05, 0.1)
LINE_W = 3
HEAT_SIGMA = 3.0
IN_ENH = "radial"       # model-input enhancement (best band agreement for HAADF in)
OUT_ENH = "flatfield"   # target / reference enhancement (best calibration for HAADF out)


# ----------------------------------------------------------------------------- data
def load_raw(p):
    return np.asarray(Image.open(p).convert("L"), np.float32)


def scan(include_dupes=False):
    items = []
    for split in SPLITS:
        for p in sorted((PROC / split / "kikuchi" / "full").glob("*.png")):
            if not include_dupes and re.search(r"FluCam\s+00\b", p.stem):
                continue                                   # identical copy of -267 +183
            raw = load_raw(p)
            c, r = find_disk(raw)
            items.append(dict(split=split, name=p.stem, path=p, raw=raw, c=c, r=r,
                              haadf=shadow_radius(raw, c, r) is not None,
                              tilt=parse_tilt(p.stem) if split == "known" else None))
    return items


def pairs_of(items):
    out = [i for i in items if not i["haadf"] and i["tilt"]]
    return [(a, b) for a in items if a["haadf"] and a["tilt"]
            for b in out if b["tilt"] == a["tilt"]]


def reference(b):
    """Enhanced HAADF-out image, line map and line pole (the 'truth' for training)."""
    enh = enhance_kikuchi(b["raw"], OUT_ENH)
    pole, _, theta, rho, inl = find_pole(enh * 255, b["c"], b["r"])
    m = np.zeros(enh.shape, np.uint8)
    L = 2 * max(enh.shape)
    for t, d, ok in zip(theta, rho, inl):
        if ok:
            x0, y0, dx, dy = d * np.cos(t), d * np.sin(t), -np.sin(t), np.cos(t)
            cv2.line(m, (int(x0 - L * dx), int(y0 - L * dy)), (int(x0 + L * dx), int(y0 + L * dy)), 1, LINE_W)
    return enh, m.astype(np.float32), np.asarray(pole, np.float64)


# ----------------------------------------------------------------------------- degradation
def fit_degradation(pairs):
    G, O, S = [], [], []
    for a, b in pairs:
        yy, xx = np.indices(a["raw"].shape)
        rho = np.hypot(xx - b["c"][0], yy - b["c"][1]) / b["r"]
        idx = np.digitize(rho.ravel(), RHO_BINS) - 1
        A, B = a["raw"].ravel(), b["raw"].ravel()
        g, o, s = (np.full(len(RHO_BINS), np.nan) for _ in range(3))
        for k in range(len(RHO_BINS)):
            m = idx == k
            if m.sum() < 30:
                continue
            gk = np.polyfit(B[m], A[m], 1)[0] if B[m].std() > 1e-3 else 0.0
            gk = float(np.clip(gk, 0, 1.5))
            ok = float(A[m].mean() - gk * B[m].mean())
            g[k], o[k], s[k] = gk, ok, float(np.std(A[m] - gk * B[m] - ok))
        G.append(g); O.append(o); S.append(s)
    deg = {}
    for k, v in zip("gos", (G, O, S)):
        v = np.nanmean(np.array(v), 0)
        deg[k] = np.nan_to_num(v, nan=float(np.nanmean(v)))
    deg["g"][RHO_BINS > 3] = 0.0
    return deg


def degrade(out_raw, c, r, deg, jitter=0.0):
    yy, xx = np.indices(out_raw.shape)
    rho = np.hypot(xx - c[0], yy - c[1]) / r * (1 + jitter)
    g, o, s = (np.interp(rho, RHO_BINS, deg[k]).astype(np.float32) for k in "gos")
    noise = np.random.normal(0, 1, out_raw.shape).astype(np.float32)
    noise = 0.6 * noise + 0.8 * cv2.GaussianBlur(noise, (0, 0), 1.0)
    return np.clip(g * out_raw + o + s * noise, 0, 255).astype(np.float32)


def model_input(raw, c, r):
    return np.stack([raw / 255.0, enhance_kikuchi(raw, IN_ENH, disk=(c, r))]).astype(np.float32)


# ----------------------------------------------------------------------------- geometry
def rot_mat(c, ang, flip):
    M = np.vstack([cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, 1.0), [0, 0, 1]])
    if flip:
        M = M @ np.array([[-1, 0, 2 * c[0]], [0, 1, 0], [0, 0, 1]], np.float64)
    return M[:2]


def warp(a, M, interp=cv2.INTER_LINEAR):
    return cv2.warpAffine(a, M, a.shape[::-1], flags=interp, borderMode=cv2.BORDER_REFLECT_101)


def tpt(M, p):
    return M @ np.array([p[0], p[1], 1.0])


def heatmap(p, shape):
    yy, xx = np.indices(shape)
    h = np.exp(-((xx - p[0]) ** 2 + (yy - p[1]) ** 2) / (2 * HEAT_SIGMA ** 2))
    return (h / h.sum()).astype(np.float32)


def weight_map(c, r, shape):
    yy, xx = np.indices(shape)
    rr = np.hypot(xx - c[0], yy - c[1])
    w = np.where(rr < 0.45 * shape[0], 1.0, 0.2)
    w[rr < 1.1 * r] = 0.2
    return w.astype(np.float32)


# ----------------------------------------------------------------------------- dataset
class PairDataset(torch.utils.data.IterableDataset):
    def __init__(self, outs, real, deg, p_real=0.25):
        self.deg, self.p_real = deg, p_real
        self.outs = [self._prep(b) for b in outs]
        self.real = [(a["raw"], self._prep(b)) for a, b in real]

    @staticmethod
    def _prep(b):
        enh, lines, pole = reference(b)
        return dict(raw=b["raw"], enh=enh, lines=lines, pole=pole, c=b["c"], r=b["r"])

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        seed = (torch.initial_seed() + (wi.id if wi else 0)) % 2 ** 32
        rng = random.Random(seed)
        np.random.seed(seed)
        while True:
            if self.real and rng.random() < self.p_real:
                a_raw, b = rng.choice(self.real)
            else:
                b, a_raw = rng.choice(self.outs), None
            c, r = b["c"], b["r"]
            M = rot_mat(c, rng.uniform(0, 360), rng.random() < 0.5)
            if a_raw is None:
                a = degrade(warp(b["raw"], M), c, r, self.deg, jitter=rng.uniform(-0.06, 0.06))
            else:
                a = warp(a_raw, M)
            a = np.clip(a * rng.uniform(0.85, 1.15), 0, 255)
            x = model_input(a, c, r)
            shape = a.shape
            y = np.stack([warp(b["enh"], M), warp(b["lines"], M, cv2.INTER_NEAREST),
                          heatmap(tpt(M, b["pole"]), shape)])
            yield torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(weight_map(c, r, shape)[None])


# ----------------------------------------------------------------------------- model
def build_model(weights="imagenet"):
    return smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights=weights, in_channels=2, classes=3)


def loss_fn(logits, y, w):
    l1 = (torch.abs(torch.sigmoid(logits[:, :1]) - y[:, :1]) * w).sum() / w.sum()
    bce = F.binary_cross_entropy_with_logits(logits[:, 1:2], y[:, 1:2], reduction="none",
                                             pos_weight=torch.tensor(10.0, device=y.device))
    bce = (bce * w).sum() / w.sum()
    p, t = torch.sigmoid(logits[:, 1:2]) * w, y[:, 1:2] * w
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    B = logits.shape[0]
    logp = F.log_softmax(logits[:, 2].reshape(B, -1), 1)
    ce = -(y[:, 2].reshape(B, -1) * logp).sum(1).mean()
    return 2 * l1 + bce + dice + 0.2 * ce


def _peak(logit2d):
    """Sub-pixel peak of a heatmap logit map (softmax-weighted centroid around argmax)."""
    p = torch.softmax(logit2d.reshape(-1), 0).reshape(logit2d.shape).cpu().numpy()
    iy, ix = np.unravel_index(np.argmax(p), p.shape)
    y0, y1, x0, x1 = max(iy - 4, 0), iy + 5, max(ix - 4, 0), ix + 5
    win = p[y0:y1, x0:x1]
    yy, xx = np.indices(win.shape)
    s = win.sum()
    return np.array([(xx * win).sum() / s + x0, (yy * win).sum() / s + y0])


@torch.no_grad()
def restore(model, raw, c, r, device):
    """-> restored pattern [0,1], line prob, pole (x, y), pole uncertainty (px)."""
    x0 = model_input(raw, c, r)
    imgs, lines, poles = [], [], []
    for flip in (False, True):
        for ang in (0, 90, 180, 270):
            M = rot_mat(c, ang, flip)
            Mi = cv2.invertAffineTransform(M)
            x = np.stack([warp(ch, M) for ch in x0])
            o = model(torch.from_numpy(x)[None].to(device))[0].float()
            imgs.append(warp(torch.sigmoid(o[0]).cpu().numpy(), Mi))
            lines.append(warp(torch.sigmoid(o[1]).cpu().numpy(), Mi))
            poles.append(tpt(Mi, _peak(o[2])))
    poles = np.array(poles)
    pole = np.median(poles, 0)
    unc = float(np.sqrt(np.mean(np.sum((poles - pole) ** 2, 1))))
    return np.mean(imgs, 0), np.mean(lines, 0), pole, unc


def load_model(device, path=CKPT):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build_model(weights=None).to(device).eval()
    m.load_state_dict(ck["state"])
    return m


# ----------------------------------------------------------------------------- training
def fit(items, pairs, holdout, iters, batch, lr, device, ckpt):
    """Train with the pair whose HAADF-in name contains `holdout` fully excluded."""
    held = [(a, b) for a, b in pairs if holdout and holdout in a["name"]]
    held_out_names = {b["name"] for _, b in held}
    real = [pr for pr in pairs if pr not in held]
    outs = [i for i in items if not i["haadf"] and i["name"] not in held_out_names]
    deg = fit_degradation(real if real else pairs)
    print(f"  train: {len(outs)} HAADF-out (synthetic) + {len(real)} real pairs; "
          f"held out: {[a['name'] for a, _ in held]}")
    ds = PairDataset(outs, real, deg)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=8, persistent_workers=True,
                                     prefetch_factor=4)
    torch.manual_seed(0)
    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=iters)
    it = 0
    for x, y, w in dl:
        it += 1
        x, y, w = x.to(device), y.to(device), w.to(device)
        model.train()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(x)
        loss = loss_fn(logits.float(), y, w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        if it % 500 == 0 or it == iters:
            print(f"  it {it:5d} loss {loss.item():.4f}", flush=True)
        if it >= iters:
            break
    model.eval()
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "deg": deg, "holdout": holdout}, ckpt)
    return model


def evaluate(model, pairs, device):
    res = []
    for a, b in pairs:
        _, _, ref = reference(b)
        rest, _, p, unc = restore(model, a["raw"], a["c"], a["r"], device)
        lp = find_pole(rest * 255, a["c"], a["r"])[0]
        rs = shadow_radius(a["raw"], a["c"], a["r"])
        sp = symmetry_pole(enhance_kikuchi(a["raw"], IN_ENH, disk=(a["c"], a["r"])) * 255,
                           a["c"], a["r"], rs)[0]
        res.append(dict(name=a["name"], ref=ref, cnn=p, unc=unc,
                        err_cnn=float(np.linalg.norm(p - ref)),
                        err_lines_restored=float(np.linalg.norm(lp - ref)),
                        err_symmetry=float(np.linalg.norm(sp - ref)),
                        pole_dist=float(np.linalg.norm(ref - b["c"]))))
    return res


def _pr(r):
    print(f"  {r['name']:28s} ref pole {r['pole_dist']:5.1f}px from disk | "
          f"CNN err {r['err_cnn']:5.1f}px (±{r['unc']:.1f}) | lines-on-restored {r['err_lines_restored']:5.1f} | "
          f"symmetry {r['err_symmetry']:5.1f}")


# ----------------------------------------------------------------------------- commands
def cmd_cv(args, device):
    items = scan()
    pairs = pairs_of(items)
    allres = []
    for a, _ in pairs:
        key = a["name"].split()[0]
        print(f"=== hold out {a['name']}")
        model = fit(items, pairs, key, args.iters, args.batch, args.lr, device,
                    OUT_DIR / f"cv_{key}.pt")
        r = [x for x in evaluate(model, pairs, device) if x["name"] == a["name"]][0]
        _pr(r)
        allres.append(r)
        del model
        torch.cuda.empty_cache()
    print("\n=== leave-one-pair-out summary (pole error vs HAADF-out pole, px)")
    for r in allres:
        _pr(r)
    for k in ("err_cnn", "err_lines_restored", "err_symmetry"):
        print(f"  mean {k:20s} {np.mean([r[k] for r in allres]):.1f}")
    (OUT_DIR / "cv_results.json").write_text(json.dumps(
        [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in allres], indent=2))


def cmd_train(args, device):
    items = scan()
    pairs = pairs_of(items)
    model = fit(items, pairs, None, args.iters, args.batch, args.lr, device, CKPT)
    print(f"saved {CKPT}\n  (training-set check, not a validation:)")
    for r in evaluate(model, pairs, device):
        _pr(r)


def cmd_predict(args, device):
    model = load_model(device)
    preds = {}
    for it in scan(include_dupes=True):
        rest, lines, pole, unc = restore(model, it["raw"], it["c"], it["r"], device)
        d = PROC / it["split"] / "kikuchi" / "restored"
        (d / "lines").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / it["path"].name), (rest * 255).astype(np.uint8))
        cv2.imwrite(str(d / "lines" / it["path"].name), (lines * 255).astype(np.uint8))
        preds[f"{it['split']}/{it['name']}"] = dict(pole=pole.tolist(), unc=unc, haadf=it["haadf"],
                                                    restored=str(d / it["path"].name))
        print(f"{it['split']:7s} {it['name']:40s} haadf_in={it['haadf']!s:5s} "
              f"pole=({pole[0]:.1f},{pole[1]:.1f}) ±{unc:.1f}px")
    (OUT_DIR / "predictions.json").write_text(json.dumps(preds, indent=2))
    print(f"wrote {OUT_DIR / 'predictions.json'}; now run: src/find_centers.py --cnn")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["cv", "train", "predict"])
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    {"cv": cmd_cv, "train": cmd_train, "predict": cmd_predict}[a.cmd](a, dev)
