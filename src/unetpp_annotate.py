"""
Train a UNet++ to reproduce the hand annotations in
data/processed/hand_annotated_haadf_in and apply it to unannotated images.

Annotation colours (RGB) -> output channels (multi-label, sigmoid):
    (0,198,255) / (0,175,255)  blue strokes  -> channel 0 "lines"  (Kikuchi lines)
    (255,0,0)                  red strokes   -> channel 1 "disk"   (central HAADF disk)
Thin strokes are dilated to LINE_WIDTH px so the targets are learnable.
The red marks are dashed, so the disk target is the filled circle fitted to them.
Pure-white pixels near the disk are ignored in the loss (ambiguous).

Usage (from repo root, GPU):
    .venv/bin/python src/unetpp_annotate.py train
    .venv/bin/python src/unetpp_annotate.py predict                 # unannotated HAADF-in images
    .venv/bin/python src/unetpp_annotate.py predict --input "data/processed/known/kikuchi/full/*.png"
    .venv/bin/python src/unetpp_annotate.py train --val "23.29.09"  # hold one image out to check
"""
import argparse
import glob
import os
import random
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from enhance import enhance_kikuchi

ROOT = Path(__file__).resolve().parents[1]
ANN_DIR = ROOT / "data/processed/hand_annotated_haadf_in"
IMG_DIR = ROOT / "data/processed/known/kikuchi/full"
OUT_DIR = ROOT / "data/processed/unetpp"
CLASSES = ["lines", "disk"]
LINE_COLORS = [(0, 198, 255), (0, 175, 255)]
DISK_COLORS = [(255, 0, 0)]
IGNORE_COLORS = [(255, 255, 255)]
LINE_WIDTH = 5
CROP = 384


ENHANCE = True   # flat-field + CLAHE (src/enhance.py) before the network; --no-enhance to disable


# ----------------------------------------------------------------------------- data
def read_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if ENHANCE:
        return enhance_kikuchi(img)
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    img = img.astype(np.float32)
    lo, hi = np.percentile(img, (0.5, 99.8))
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def _match(rgb, colors):
    return np.any([np.all(rgb == c, -1) for c in colors], 0).astype(np.uint8)


def read_target(path):
    rgb = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (LINE_WIDTH, LINE_WIDTH))
    lines = cv2.dilate(_match(rgb, LINE_COLORS), k)
    red = _match(rgb, DISK_COLORS)
    disk = np.zeros_like(red)
    if red.sum() >= 5:
        ys, xs = np.nonzero(red)
        (cx, cy), r = cv2.minEnclosingCircle(np.column_stack([xs, ys]).astype(np.float32))
        cv2.circle(disk, (int(round(cx)), int(round(cy))), int(round(r)), 1, -1)
    valid = 1 - cv2.dilate(_match(rgb, IGNORE_COLORS), k) * (1 - disk)   # ignore white outside disk
    return np.stack([lines, disk]).astype(np.float32), valid.astype(np.float32)


def load_pairs(names=None):
    pairs = []
    for ann in sorted(ANN_DIR.glob("*.png")):
        if names and not any(n in ann.name for n in names):
            continue
        img = IMG_DIR / ann.name
        if not img.exists():
            print(f"[skip] no original for {ann.name}")
            continue
        y, v = read_target(ann)
        pairs.append((ann.name, read_gray(img), y, v))
    return pairs


def augment(x, y, v):
    H, W = x.shape
    # random scale + rotation (lines are arbitrary angles)
    ang, sc = random.uniform(-180, 180), random.uniform(0.8, 1.25)
    M = cv2.getRotationMatrix2D((W / 2 + random.uniform(-40, 40), H / 2 + random.uniform(-40, 40)), ang, sc)
    warp = lambda a, interp: cv2.warpAffine(a, M, (W, H), flags=interp, borderMode=cv2.BORDER_REFLECT_101)
    x = warp(x, cv2.INTER_LINEAR)
    y = np.stack([warp(c, cv2.INTER_NEAREST) for c in y])
    v = warp(v, cv2.INTER_NEAREST)
    if random.random() < 0.5:
        x, y, v = x[:, ::-1], y[:, :, ::-1], v[:, ::-1]
    # random crop
    y0, x0 = random.randint(0, H - CROP), random.randint(0, W - CROP)
    x, y, v = x[y0:y0 + CROP, x0:x0 + CROP], y[:, y0:y0 + CROP, x0:x0 + CROP], v[y0:y0 + CROP, x0:x0 + CROP]
    # intensity: gamma, contrast, noise, blur
    x = np.clip(x, 0, 1) ** random.uniform(0.6, 1.6)
    x = x * random.uniform(0.7, 1.3) + random.uniform(-0.1, 0.1)
    if random.random() < 0.5:
        x = cv2.GaussianBlur(x, (0, 0), random.uniform(0.3, 1.5))
    x = x + np.random.normal(0, random.uniform(0, 0.08), x.shape).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(y), np.ascontiguousarray(v)


def batch(pairs, n, device):
    xs, ys, vs = [], [], []
    for _ in range(n):
        _, x, y, v = random.choice(pairs)
        x, y, v = augment(x, y, v)
        xs.append(x[None]); ys.append(y); vs.append(v[None])
    t = lambda a: torch.from_numpy(np.stack(a)).to(device)
    return t(xs), t(ys), t(vs)


# ----------------------------------------------------------------------------- model
def build_model(encoder="resnet34", weights="imagenet"):
    return smp.UnetPlusPlus(encoder_name=encoder, encoder_weights=weights, in_channels=1,
                            classes=len(CLASSES))


def loss_fn(logits, y, v, pos_weight):
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight)
    bce = (bce * v).sum() / (v.sum() * y.shape[1])
    p = torch.sigmoid(logits) * v
    yv = y * v
    inter = (p * yv).sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((0, 2, 3)) + yv.sum((0, 2, 3)) + 1)
    return bce + dice.mean()


@torch.no_grad()
def predict_full(model, x, device):
    """x: HxW float [0,1] -> CxH xW probabilities (pads to /32, flip TTA)."""
    H, W = x.shape
    ph, pw = (-H) % 32, (-W) % 32
    t = torch.from_numpy(np.pad(x, ((0, ph), (0, pw)), mode="reflect"))[None, None].to(device)
    p = 0
    for dims in ([], [3], [2], [2, 3]):
        tt = t.flip(dims) if dims else t
        o = torch.sigmoid(model(tt))
        p = p + (o.flip(dims) if dims else o)
    return (p / 4)[0, :, :H, :W].cpu().numpy()


def dice_np(p, y, v):
    p, y = (p > 0.5) * v, y * v
    return [float((2 * (a * b).sum() + 1) / (a.sum() + b.sum() + 1)) for a, b in zip(p, y)]


# ----------------------------------------------------------------------------- train
def train(args):
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = load_pairs()
    val = [p for p in pairs if args.val and args.val in p[0]]
    tr = [p for p in pairs if p not in val] if val else pairs
    print(f"train: {[p[0] for p in tr]}\nval:   {[p[0] for p in val]}  device={device}")

    model = build_model(args.encoder).to(device)
    pos = np.mean([p[2].reshape(2, -1).mean(1) for p in tr], 0)
    pos_weight = torch.tensor(np.clip((1 - pos) / np.maximum(pos, 1e-4), 1, 30),
                              dtype=torch.float32, device=device).view(1, -1, 1, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iters)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = OUT_DIR / "unetpp.pt"

    for it in range(1, args.iters + 1):
        model.train()
        x, y, v = batch(tr, args.batch, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(x)
        loss = loss_fn(logits.float(), y, v, pos_weight)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update(); sched.step()
        if it % 100 == 0 or it == args.iters:
            model.eval()
            msg = f"it {it:5d}  loss {loss.item():.4f}"
            for name, x0, y0, v0 in (val or tr):
                d = dice_np(predict_full(model, x0, device), y0, v0)
                msg += f" | {name[:8]} dice " + " ".join(f"{c}={s:.3f}" for c, s in zip(CLASSES, d))
            print(msg, flush=True)
    torch.save({"state": model.state_dict(), "encoder": args.encoder, "enhance": ENHANCE}, ckpt)
    print(f"saved {ckpt}")


# ----------------------------------------------------------------------------- predict
def overlay(x, prob, thr):
    base = cv2.cvtColor((np.clip(x, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    out = base.copy()
    out[prob[0] > thr] = (255, 198, 0)        # BGR of (0,198,255) like the hand annotation
    disk = (prob[1] > thr).astype(np.uint8)
    cnts, _ = cv2.findContours(disk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, (0, 0, 255), 2)
    return out


def predict(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(OUT_DIR / "unetpp.pt", map_location=device)
    global ENHANCE
    ENHANCE = ck.get("enhance", False)       # use the same preprocessing as in training
    model = build_model(ck["encoder"], weights=None).to(device).eval()
    model.load_state_dict(ck["state"])
    if args.input:
        paths = sorted(glob.glob(args.input))
    else:   # HAADF-in images (no "no haadf" in name) that were not hand annotated
        done = {p.name for p in ANN_DIR.glob("*.png")}
        paths = sorted(str(p) for p in IMG_DIR.glob("*.png")
                       if "no haadf" not in p.name.lower() and p.name not in done)
    out = OUT_DIR / "predictions"
    for sub in ("overlay", "lines", "disk"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for p in paths:
        x = read_gray(p)
        prob = predict_full(model, x, device)
        name = Path(p).stem
        cv2.imwrite(str(out / "overlay" / f"{name}.png"), overlay(x, prob, args.thr))
        for i, c in enumerate(CLASSES):
            cv2.imwrite(str(out / c / f"{name}.png"), ((prob[i] > args.thr) * 255).astype(np.uint8))
        print(f"{name}: lines {int((prob[0] > args.thr).sum())} px, disk {int((prob[1] > args.thr).sum())} px")
    print(f"results in {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--iters", type=int, default=3000)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--encoder", default="resnet34")
    t.add_argument("--val", default=None, help="substring of an annotated image to hold out")
    t.add_argument("--no-enhance", action="store_true", help="train on raw contrast (no flat-field/CLAHE)")
    p = sp.add_parser("predict")
    p.add_argument("--input", default=None, help="glob of images (default: unannotated HAADF-in)")
    p.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    if a.cmd == "train" and a.no_enhance:
        ENHANCE = False
    train(a) if a.cmd == "train" else predict(a)
