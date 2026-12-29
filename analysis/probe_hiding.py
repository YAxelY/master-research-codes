#!/usr/bin/env python3
"""Interpretability of trained models: right place, and really used
(benchmark/criteria.md, proposal of 2026-12-21).

    python analysis/probe_hiding.py --artifacts DIR --results DIR --out DIR --runs a,b

Every model names its ten regions of 66 px, its explanation:
  patch models   the patches they selected
  full image     the ten separate 66 px squares with the most Grad-CAM mass
  GMIC           the same squares on its own saliency map (GMICNet.explain)

1. Right place (annotated images): share of the regions that touch a lesion,
   chance being the same share over all squares of the 66 px grid, and the
   share of the lesion area inside the regions.
2. Really used (all images): the regions are hidden IN THE IMAGE and the whole
   model runs again, selection included. Control: the same mask turned or
   mirrored (3 of the 7 other symmetries of the square, drawn per image), so
   the same area, the same shape and the same distance from the centre.
     lost(kappa) = kappa(intact) - kappa(hidden)
     used        = lost with its regions - mean lost with the controls
   95 % intervals: bootstrap over the images, paired.

A hidden pixel takes the local mean of the visible retina around it. The black
frame is left as it is. The test split only measures; nothing is chosen on it.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_common import np, torch, device, load_trained, dataset               # noqa: E402
import torch.nn.functional as F                                                # noqa: E402
from ips_suite.evaluation.localisation import (_box_sum, _ddr_lesion_index, _integral,   # noqa: E402
                                               _lesion_masks, gradcam_one)
from ips_suite.models.batching import _embed_single                            # noqa: E402

P, N_REGIONS, N_CONTROL = 66, 10, 3
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
CONDITIONS = ['intact', 'hidden'] + [f'control{j}' for j in range(N_CONTROL)]


# ------------------------------------------------------------- regions, masks
def top_squares(cam, p=P, n=N_REGIONS, stride=8):
    """n separate p x p squares with the most mass of the map cam (S, S) >= 0,
    chosen one after the other. Top-left corners (n, 2)."""
    S = cam.shape[0]
    ii = np.zeros((S + 1, S + 1), np.float64)
    ii[1:, 1:] = np.asarray(cam, np.float64).cumsum(0).cumsum(1)
    q = np.unique(np.append(np.arange(0, S - p + 1, stride), S - p))
    r, c = (x.ravel() for x in np.meshgrid(q, q, indexing='ij'))
    v = _box_sum(ii, r, c, p)
    out = []
    for _ in range(n):
        j = int(v.argmax())
        out.append((r[j], c[j]))
        v[(np.abs(r - r[j]) < p) & (np.abs(c - c[j]) < p)] = -np.inf
    return np.asarray(out, np.int64)


def region_mask(rc, S, p=P):
    m = np.zeros((S, S), bool)
    for r, c in rc:
        m[r:r + p, c:c + p] = True
    return m


def symmetries(mask):
    """The 7 other images of a square mask under rotations and mirrors."""
    return [np.rot90(mask, k) for k in (1, 2, 3)] + [np.rot90(mask[:, ::-1], k) for k in range(4)]


def _box_sums(x, k):
    """Sum of x (C, H, W) over a k x k window (k odd), outside = 0. Running
    sums: the cost does not depend on k."""
    for d in (1, 2):
        n = x.shape[d]
        c = F.pad(x.double().cumsum(d), (1, 0) if d == 2 else (0, 0, 1, 0))
        j = torch.arange(n, device=x.device)
        x = c.index_select(d, (j + k // 2 + 1).clamp(max=n)) - c.index_select(d, (j - k // 2).clamp(min=0))
    return x


def hide(img, mask):
    """img (3, S, S) normalised -> the same, masked retina pixels replaced by
    the mean of the visible retina within 133 px, wider if there is none."""
    mean, std = MEAN.to(img), STD.to(img)
    rgb = img * std + mean
    m = torch.as_tensor(np.ascontiguousarray(mask), device=img.device)
    retina = rgb.amax(0) > 0.06
    hole = m & retina
    seen = (retina & ~m).to(rgb.dtype)[None]
    fill, todo = torch.zeros_like(rgb), hole.clone()
    for k in (133, 265, 2 * img.shape[1] - 1):
        if not bool(todo.any()):
            break
        den = _box_sums(seen, k)
        ok = todo & (den[0] > 0.05 * min(k, img.shape[1]) ** 2 if k < img.shape[1] else den[0] > 0)
        fill = torch.where(ok, (_box_sums(rgb * seen, k) / den.clamp(min=1)).to(rgb.dtype), fill)
        todo = todo & ~ok
    return torch.where(hole, (fill - mean) / std, img)


# -------------------------------------------------------------------- models
class Trained:
    """A trained model of the suite: its regions, and its probabilities."""

    def __init__(self, name, seed, artifacts):
        self.name = name
        self.conf, self.net = load_trained(name, seed, artifacts)
        self.gmic = self.conf.model == 'gmic'
        self.full = self.conf.model == 'baseline' or self.gmic
        self.zero_maps = 0

    def _select(self, img):
        self.net.reseed(self.conf.seed + 1000)
        return self.net.ips(img)[:self.conf.M]

    @torch.no_grad()
    def probs(self, img, coords=None):
        if self.full:
            z = self.net(img[None])
        else:
            z = self.net.classify(_embed_single(self.net, img, self._select(img) if coords is None else coords))
        return torch.softmax(z, -1)[0].float().cpu().numpy()

    def explain(self, img):
        """(regions (n, 2), probabilities on the intact image)."""
        if self.full:
            cam = self.net.explain(img)[0] if self.gmic else gradcam_one(self.net, self.conf, img)[0]
            self.zero_maps += int(cam.max() <= 0)
            return top_squares(cam), self.probs(img)
        with torch.no_grad():
            coords = self._select(img)
        return coords[:, 1:].cpu().numpy(), self.probs(img, coords)


# ---------------------------------------------------------------- evaluation
def evaluate(models, images, masks_of=lambda i: {}, seed=0, n_total=None):
    """images: iterable of (normalised image, label, index). Returns
    {model: {'y', 'probs' (n, conditions, C), 'area', 'overlap', 'lesions'}}."""
    out = {m.name: dict(y=[], idx=[], probs=[], area=[], overlap=[], lesions=[]) for m in models}
    t0 = time.perf_counter()
    for n, (img, label, i) in enumerate(images):
        img, S = img.to(device), img.shape[-1]
        masks = masks_of(int(i))
        # the same three symmetries for every model
        picks = np.random.default_rng([seed, int(i)]).choice(7, N_CONTROL, replace=False)
        for mod in models:
            o = out[mod.name]
            rc, p0 = mod.explain(img)
            m = region_mask(rc, S)
            sym = symmetries(m)
            controls = [sym[k] for k in picks]
            o['probs'].append([p0] + [mod.probs(hide(img, x)) for x in [m] + controls])
            o['y'].append(int(label))
            o['idx'].append(int(i))
            o['area'].append(m.mean())
            o['overlap'].append(np.mean([(m & x).sum() / m.sum() for x in controls]))
            for t, les in masks.items():
                ii = _integral(les)
                g = np.arange(0, S, P)
                gr, gc = (x.ravel() for x in np.meshgrid(g, g, indexing='ij'))
                o['lesions'].append(dict(img=int(i), type=t,
                                         hit=float((_box_sum(ii, rc[:, 0], rc[:, 1], P) > 0).mean()),
                                         chance=float((_box_sum(ii, gr, gc, P) > 0).mean()),
                                         cover=float((les & m).sum() / les.sum())))
        if n % 250 == 249:
            print(f"{n + 1} / {n_total or '?'} images, {time.perf_counter() - t0:.0f} s", flush=True)
    return out


def qwk_counts(C):
    """Quadratic kappa of confusion counts (..., K, K)."""
    K = C.shape[-1]
    W = (np.arange(K)[:, None] - np.arange(K)) ** 2
    E = C.sum(-1)[..., :, None] * C.sum(-2)[..., None, :] / C.sum((-1, -2))[..., None, None]
    return 1 - (W * C).sum((-1, -2)) / (W * E).sum((-1, -2))


def summarise(o, n_boot=2000, seed=0):
    """Numbers of one model, with paired bootstrap intervals."""
    y, pr = np.asarray(o['y']), np.asarray(o['probs'])                 # (n, cond, C)
    n, nc, K = pr.shape
    pred = pr.argmax(-1)
    code = y[:, None] * K + pred                                       # (n, cond)

    def kappas(w):
        return np.array([qwk_counts(np.bincount(code[:, j], w, K * K).reshape(K, K)) for j in range(nc)])

    def used(k):
        return (k[0] - k[1]) - (k[0] - k[2:].mean())
    k = kappas(np.ones(n))
    rng = np.random.default_rng(seed)
    B = np.array([kappas(np.bincount(rng.integers(0, n, n), minlength=n).astype(float)) for _ in range(n_boot)])
    ci = lambda v: np.nanpercentile(v, [2.5, 97.5]).round(4).tolist()                     # noqa: E731
    # probability of the grade given on the intact image, where it is not grade 0
    d = pr[np.arange(n)[:, None], np.arange(nc)[None], pred[:, :1]]
    sick = pred[:, 0] > 0
    s = {'n': int(n), 'kappa_intact': float(k[0]), 'kappa_hidden': float(k[1]),
         'kappa_control': float(k[2:].mean()),
         'lost': float(k[0] - k[1]), 'lost_ci': ci(B[:, 0] - B[:, 1]),
         'lost_control': float(k[0] - k[2:].mean()), 'lost_control_ci': ci(B[:, 0] - B[:, 2:].mean(1)),
         'used': float(used(k)), 'used_ci': ci(np.array([used(b) for b in B])),
         'hidden_area': float(np.mean(o['area'])), 'control_overlap': float(np.mean(o['overlap']))}
    if sick.any():
        e = (d[:, 2:].mean(1) - d[:, 1])[sick]
        b = np.array([e[rng.integers(0, len(e), len(e))].mean() for _ in range(n_boot)])
        s.update(n_graded_sick=int(sick.sum()), prob_used=float(e.mean()), prob_used_ci=ci(b),
                 changed_hidden=float((pred[:, 1] != pred[:, 0])[sick].mean()),
                 changed_control=float((pred[:, 2:] != pred[:, :1])[sick].mean()))
    for t in sorted({r['type'] for r in o['lesions']}):
        L = np.array([[r['hit'], r['chance'], r['cover']] for r in o['lesions'] if r['type'] == t])
        b = L[rng.integers(0, len(L), (n_boot, len(L)))].mean(1)
        s[f'lesion_{t}'] = {'n_img': len(L), 'hit': float(L[:, 0].mean()), 'hit_ci': ci(b[:, 0]),
                            'chance': float(L[:, 1].mean()), 'cover': float(L[:, 2].mean()),
                            'cover_ci': ci(b[:, 2])}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifacts', required=True)
    ap.add_argument('--results', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split', default='test')
    ap.add_argument('--max-images', type=int, default=0, help='local tests only')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    models = [Trained(r, a.seed, a.artifacts) for r in a.runs.split(',')]
    conf = models[0].conf
    assert all(m.conf.img_size == conf.img_size and m.conf.dataset == 'ddr' for m in models)
    ds = dataset(conf, a.split)
    idx = range(min(len(ds), a.max_images or len(ds)))
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=None,
                                         num_workers=3 if torch.cuda.is_available() else 0)
    les = _ddr_lesion_index(conf)
    res = evaluate(models, loader, lambda i: _lesion_masks(ds, conf, i, les), n_total=len(idx))
    summary = {'split': a.split, 'seed': a.seed, 'regions': N_REGIONS, 'px': P, 'models': {}}
    for m in models:
        s = summarise(res[m.name])
        s['zero_gradcam_maps'] = m.zero_maps
        rj = Path(a.results) / m.name / 'experiments' / f"{m.conf.run_name}_result.json"
        if a.results and rj.exists():
            r = json.loads(rj.read_text())
            s['kappa_recorded'] = (r.get(a.split) or {}).get('kappa')
            s['kappa_check_ok'] = abs(s['kappa_recorded'] - s['kappa_intact']) < 0.005
        summary['models'][m.name] = s
        o = res[m.name]
        np.savez_compressed(out / f'{m.conf.run_name}_{a.split}_hiding.npz', y_true=o['y'], ids=o['idx'],
                            probs=np.asarray(o['probs'], np.float32), area=o['area'],
                            conditions=np.asarray(CONDITIONS))
        (out / f'{m.conf.run_name}_{a.split}_lesions.json').write_text(json.dumps(o['lesions']))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
