#!/usr/bin/env python3
"""DDR study (2026-12-15): how well can a small CNN tell lesions from
patches? A ResNet-18 (the patch encoder of IPS, ImageNet weights) with one
output per lesion type is trained on the patches of the DDR lesion-
segmentation training images and scored, per lesion type, by AUROC and
average precision on the patches of the 149 validation images (and of the
225 test images).

    python analysis/lesion_patches.py --out DIR [--patch 64] [--epochs 10] [--smoke]

Data: DDR lesion_segmentation/{train,valid,test}: the images, and masks of
EX (hard exudates), HE (haemorrhages), MA (microaneurysms), SE (soft
exudates). Every image and mask is framed and resized as the suite does it
(retina geometry, 896 px, masks with nearest neighbour), then cut into the
non-overlapping grid of patches of the size asked (896 = 14 x 64): the
patches IPS chooses from.

Labels: a patch is positive for a type when one pixel of its mask is in
the patch; 'any' is the union. Patches with less than 25 % of retina
(pixels brighter than 12 in grey, as the framing uses) are left out of
training and of the main scores (background is trivially negative and would
inflate them); scores on every patch are also reported.

Training (fixed before the results, no choice made on the validation
images): AdamW, lr 1e-4 with the suite's schedule (warm-up over 20 % of the
epochs, then cosine), weight decay 0.1, batch 256, binary cross-entropy per
type with positive weight neg/pos capped at 20 (MA is rare), random flips
and 90 degree rotations; the model of the last epoch is scored. Validation
scores of every epoch are kept in the history for reading only.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ips_suite.config.experiments import make_conf                    # noqa: E402
from ips_suite.data.datasets import DDRDataset                         # noqa: E402
from ips_suite.models.encoder import PatchEncoder                      # noqa: E402
from ips_suite.training.schedule import adjust_learning_rate           # noqa: E402

TYPES = ('EX', 'HE', 'MA', 'SE')
LABEL_DIRS = ('label', 'segmentation label')
IMG_EXT = ('.jpg', '.jpeg', '.png', '.tif', '.JPG')
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def framer(conf):
    """The suite's DDR reader without its split and cache: only _open."""
    r = DDRDataset.__new__(DDRDataset)
    r.img_size, r.geometry, r._frames = conf.img_size, conf.get('ddr_geometry', 'retina'), {}
    return r


def lesion_items(data_dir, split):
    """[(image path, {type: mask path})] of one lesion-segmentation split.
    Images from the split's image folder (any folder that is not a label
    folder), else from DR_grading by file stem."""
    root = Path(data_dir) / 'lesion_segmentation' / split
    masks = {}
    for lab in LABEL_DIRS:
        d = root / lab
        if d.exists():
            for t in TYPES:
                for mp in (d / t).glob('*') if (d / t).exists() else []:
                    masks.setdefault(mp.stem, {})[t] = mp
    images = {}
    if root.exists():
        for d in root.iterdir():
            if d.is_dir() and d.name not in LABEL_DIRS:
                for f in d.rglob('*'):
                    if f.suffix in IMG_EXT:
                        images[f.stem] = f
    grading = Path(data_dir) / 'DR_grading'
    out = []
    for stem in sorted(masks):
        img = images.get(stem)
        if img is None:
            hits = [p for sp in ('train', 'valid', 'test') for p in (grading / sp).glob(stem + '.*')]
            img = hits[0] if hits else None
        if img is not None:
            out.append((img, masks[stem]))
    return out


def patches_of(reader, items, p, max_images=None):
    """uint8 patches (N, 3, p, p), labels (N, 4) bool, retina share (N,),
    image index (N,)."""
    S = reader.img_size
    k = S // p
    X, Y, R, I = [], [], [], []
    for n, (ip, mp) in enumerate(items[:max_images]):
        img = np.asarray(reader._open(ip, Image.BILINEAR, 'RGB'), dtype=np.uint8)
        m = np.zeros((len(TYPES), S, S), bool)
        for j, t in enumerate(TYPES):
            if t in mp:
                m[j] = np.asarray(reader._open(mp[t], Image.NEAREST, 'L', frame_from=ip)) > 0
        grey = img.mean(2) > 12
        x = img[:k * p, :k * p].reshape(k, p, k, p, 3).transpose(0, 2, 4, 1, 3).reshape(-1, 3, p, p)
        y = m[:, :k * p, :k * p].reshape(len(TYPES), k, p, k, p).any((2, 4)).reshape(len(TYPES), -1).T
        r = grey[:k * p, :k * p].reshape(k, p, k, p).mean((1, 3)).reshape(-1)
        X.append(x), Y.append(y), R.append(r), I.append(np.full(len(x), n))
    return (np.concatenate(X), np.concatenate(Y), np.concatenate(R), np.concatenate(I))


class LesionNet(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.enc = PatchEncoder(3, pretrained=pretrained, n_res_blocks=4)
        self.head = nn.Linear(self.enc.out_dim, len(TYPES))

    def forward(self, x):                      # uint8 (B, 3, p, p) on device
        x = (x.float() / 255.0 - MEAN.to(x.device)) / STD.to(x.device)
        return self.head(self.enc(x))


def augment(x):
    if torch.rand(()) < 0.5:
        x = x.flip(3)
    if torch.rand(()) < 0.5:
        x = x.flip(2)
    return torch.rot90(x, int(torch.randint(0, 4, ())), (2, 3))


@torch.no_grad()
def predict(net, X, bs=1024):
    net.eval()
    out = []
    for s in range(0, len(X), bs):
        out.append(torch.sigmoid(net(torch.from_numpy(X[s:s + bs]).to(device))).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, len(TYPES)))


def scores(prob, Y, keep):
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = {}
    Yk, Pk = Y[keep], prob[keep]
    cols = list(TYPES) + ['any']
    Yk = np.concatenate([Yk, Yk.any(1, keepdims=True)], 1)
    Pk = np.concatenate([Pk, Pk.max(1, keepdims=True)], 1)    # 'any': the largest output
    for j, t in enumerate(cols):
        y, s = Yk[:, j], Pk[:, j]
        n_pos = int(y.sum())
        ok = 0 < n_pos < len(y)
        out[t] = {'n_patches': int(len(y)), 'n_pos': n_pos, 'prevalence': float(y.mean()) if len(y) else float('nan'),
                  'auroc': float(roc_auc_score(y, s)) if ok else float('nan'),
                  'ap': float(average_precision_score(y, s)) if ok else float('nan')}
    return out


def run(conf, p, epochs, out, max_images=None, bs=256, min_retina=0.25):
    reader = framer(conf)
    t0 = time.perf_counter()
    data = {}
    for split in ('train', 'valid', 'test'):
        items = lesion_items(conf.data_dir, split)
        X, Y, R, I = patches_of(reader, items, p, max_images)
        data[split] = (X, Y, R, I, len(items[:max_images]))
        print(f"  {split}: {data[split][4]} images, {len(X)} patches of {p} px, "
              f"{int((R >= min_retina).sum())} with >= {min_retina:.0%} retina; positives "
              + ', '.join(f"{t} {int(Y[R >= min_retina, j].sum())}" for j, t in enumerate(TYPES)), flush=True)
    print(f"  data read in {time.perf_counter() - t0:.0f} s", flush=True)
    X, Y, R, _, _ = data['train']
    keep = R >= min_retina
    Xt, Yt = X[keep], Y[keep].astype(np.float32)
    pos = Yt.sum(0)
    pw = torch.tensor(np.minimum((len(Yt) - pos) / np.maximum(pos, 1), 20.0), dtype=torch.float32, device=device)
    torch.manual_seed(42)
    np.random.seed(42)
    net = LesionNet(conf.pretrained).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.1)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    n_step = max(1, -(-len(Xt) // bs))
    it, hist = 0, []
    Xv, Yv, Rv, _, _ = data['valid']
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(len(Xt))
        tot, t1 = 0.0, time.perf_counter()
        for s in range(0, len(perm), bs):
            idx = perm[s:s + bs]
            x = augment(torch.from_numpy(Xt[idx]).to(device))
            y = torch.from_numpy(Yt[idx]).to(device)
            it += 1
            adjust_learning_rate(0.2 * epochs, epochs, 1e-4, opt, n_step, it)
            opt.zero_grad()
            loss = crit(net(x), y)
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        sv = scores(predict(net, Xv), Yv, Rv >= min_retina)
        hist.append({'epoch': ep + 1, 'loss': tot / max(len(perm), 1), 's': time.perf_counter() - t1,
                     **{f'val_{t}_auroc': sv[t]['auroc'] for t in sv},
                     **{f'val_{t}_ap': sv[t]['ap'] for t in sv}})
        print('  ', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in hist[-1].items()}, flush=True)
    res = {'patch': p, 'epochs': epochs, 'min_retina': min_retina, 'pos_weight': pw.tolist(),
           'n_images': {s: data[s][4] for s in data}, 'history': hist}
    for split in ('valid', 'test'):
        X, Y, R, _, n = data[split]
        if not n:
            continue
        prob = predict(net, X)
        res[split] = {'retina_patches': scores(prob, Y, R >= min_retina),
                      'all_patches': scores(prob, Y, np.ones(len(Y), bool))}
    return res


def table(res):
    lines = []
    for split in ('valid', 'test'):
        if split not in res:
            continue
        lines.append(f"\n{split} ({res['n_images'][split]} images), patches of {res['patch']} px "
                     f"with >= {res['min_retina']:.0%} retina\n")
        lines.append('| type | patches | positive | prevalence | AUROC | AP |')
        lines.append('|---|---|---|---|---|---|')
        for t, v in res[split]['retina_patches'].items():
            lines.append(f"| {t} | {v['n_patches']} | {v['n_pos']} | {v['prevalence']:.4f} | "
                         f"{v['auroc']:.3f} | {v['ap']:.3f} |")
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--patch', default='64', help="patch sizes, comma separated")
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--smoke', action='store_true', help="a few images, one epoch")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    conf = make_conf('ddr_ips64', 42)
    allres = {'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
              'torch': torch.__version__, 'data_dir': str(conf.data_dir), 'smoke': a.smoke, 'runs': {}}
    md = ['# Lesion detection from patches (DDR lesion segmentation)']
    for p in (int(v) for v in a.patch.split(',')):
        print(f"patch {p}", flush=True)
        res = run(conf, p, 1 if a.smoke else a.epochs, out, max_images=4 if a.smoke else None)
        allres['runs'][str(p)] = res
        md.append(table(res))
        (out / 'summary.json').write_text(json.dumps(allres, indent=1))
    (out / 'summary.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
