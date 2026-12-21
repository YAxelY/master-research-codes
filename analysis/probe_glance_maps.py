#!/usr/bin/env python3
"""Did the glance fail because its maps are wrong, or because counting does not help?

    python analysis/probe_glance_maps.py --artifacts DIR --out DIR [--runs a,b]

Annotated DDR images, one position every 32 px (66 px patch centred there):
  glance   evidence the indexer predicts from the whole image (the student)
  judge    evidence the encoder gives to the patch itself (the teacher)
  score    the indexer's selection score, for comparison
1. place    AUC per image: positions whose patch touches a lesion against the
            others; mean over the images
            and the same among the patches the model selected (judge only)
2. copy     R2 of the glance against the judge, on log(1 + evidence)
3. amount   Spearman over the images between the mean evidence of the image and
            its lesion area
A model without glance has the judge and the score only.
Reading: judge good, glance bad = the maps failed. Both good = the maps are
right and the count does not help the grade. Judge bad = the evidence itself is
not about lesions. The test split only measures.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_common import np, torch, device, load_trained, dataset              # noqa: E402
from scipy.stats import rankdata, spearmanr                                    # noqa: E402
from ips_suite.evaluation.localisation import (_box_sum, _ddr_lesion_index,    # noqa: E402
                                               _integral, _lesion_masks)

STEP = 2                                   # one cell of 16 px out of two


def auc(v, pos):
    """P(v at a positive > v at a negative), ties 1/2; nan without both."""
    pos = np.asarray(pos, bool)
    a, b = int(pos.sum()), int((~pos).sum())
    if not a or not b:
        return float('nan')
    return float((rankdata(v)[pos].sum() - a * (a + 1) / 2) / (a * b))


def r2(pred, target):
    """Per column: 1 - squared error / variance of the target."""
    err = ((pred - target) ** 2).sum(0)
    var = ((target - target.mean(0)) ** 2).sum(0)
    return 1 - err / np.maximum(var, 1e-12)


@torch.no_grad()
def evidence_at(net, img, step=STEP, batch=512):
    """Positions (n, 2) top-left, glance (n, K) or None, judge (n, K), score (n,)."""
    net.indexer.eval()
    x, e = img[None].to(device), None
    if net.glance:
        s, e = net.indexer.score_and_evidence(x)
        e = e[0]
    else:
        s = net.indexer(x)
    s = s[0]
    H, W = img.shape[1:]
    ok = net.inside(*s.shape, H, W, s.device)
    keep = torch.zeros_like(ok)
    keep[::step, ::step] = True
    cells = (ok & keep).nonzero()
    rc = cells * net.stride + net.stride // 2 - net.p // 2
    judge = torch.cat([net.evidence.values(net.embed_coords(img, net._with_sid(part)))
                       for part in rc.split(batch)])
    y, x = cells[:, 0], cells[:, 1]
    return (rc.cpu().numpy(), None if e is None else e[:, y, x].t().float().cpu().numpy(),
            judge.float().cpu().numpy(), s[y, x].float().cpu().numpy())


@torch.no_grad()
def selected_evidence(net, img):
    """Top-left corners of the selected patches and their judge evidence."""
    keep = net.ips(img)[:net.M]
    return (keep[:, 1:].cpu().numpy(),
            net.evidence.values(net.embed_coords(img, keep)).float().cpu().numpy())


def boot(v, n=2000, seed=0):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    m = np.random.default_rng(seed).choice(v, (n, len(v))).mean(1)
    return {'mean': float(v.mean()), 'ci': np.percentile(m, [2.5, 97.5]).round(4).tolist(), 'n_img': len(v)}


def boot_rho(a, b, n=2000, seed=0):
    a, b = np.asarray(a), np.asarray(b)
    g = np.random.default_rng(seed)
    d = [spearmanr(a[i], b[i])[0] for i in (g.integers(0, len(a), len(a)) for _ in range(n))]
    return {'rho': float(spearmanr(a, b)[0]), 'ci': np.nanpercentile(d, [2.5, 97.5]).round(4).tolist()}


def study(net, images):
    """images: iterable of (img, {type: mask}, grade)."""
    A, G, J, rows, chosen = {}, [], [], [], []
    for img, masks, grade in images:
        rc, g, j, s = evidence_at(net, img)
        lj = np.log1p(j)
        J.append(lj)
        maps = {'judge': lj.sum(1), 'score': s}
        if g is not None:
            G.append(np.log1p(g))
            maps['glance'] = G[-1].sum(1)
        for t, m in masks.items():
            hit = _box_sum(_integral(m), rc[:, 0], rc[:, 1], net.p) > 0
            for k, v in maps.items():
                A.setdefault(t, {}).setdefault(k, []).append(auc(v, hit))
        rows.append(dict(grade=int(grade), area=float(masks['any'].mean()),
                         judge=float(j.sum(1).mean()), **({} if g is None else {'glance': float(g.sum(1).mean())})))
        rs, js = selected_evidence(net, img)
        chosen.append(auc(np.log1p(js).sum(1), _box_sum(_integral(masks['any']), rs[:, 0], rs[:, 1], net.p) > 0))
    src = [k for k in ('glance', 'judge') if k in rows[0]]
    J = np.concatenate(J)
    col = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    out = {'n_images': len(rows), 'positions_per_image': len(J) // len(rows),
           'place_auc': {t: {k: boot(v) for k, v in d.items()} for t, d in A.items()},
           'judge_auc_among_selected': boot(chosen),
           'judge_mean_per_type': J.mean(0).round(4).tolist(),
           'amount_vs_area': {k: boot_rho(col[k], col['area']) for k in src},
           'amount_vs_grade': {k: boot_rho(col[k], col['grade']) for k in src + ['area']}}
    if G:
        G = np.concatenate(G)
        out.update(judge_minus_glance_auc_any=boot(np.subtract(A['any']['judge'], A['any']['glance'])),
                   copy_r2_total=float(r2(G.sum(1, keepdims=True), J.sum(1, keepdims=True))[0]),
                   copy_r2_per_type=r2(G, J).round(4).tolist(),
                   glance_mean_per_type=G.mean(0).round(4).tolist())
    return out, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifacts', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', default='ddr_idx66_c16_glance')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split', default='test')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    loaded = [load_trained(r, a.seed, a.artifacts) for r in a.runs.split(',')]
    conf = loaded[0][0]
    assert all(c.img_size == conf.img_size for c, _ in loaded)
    ds = dataset(conf, a.split)
    les = _ddr_lesion_index(conf)

    def annotated():
        for i in range(len(ds)):
            if ds.items[i][0].stem not in les:
                continue
            m = _lesion_masks(ds, conf, i, les)
            if m:
                yield ds[i][0].to(device), m, ds.items[i][1]
    res, rows = {'seed': a.seed, 'split': a.split, 'models': {}}, {}
    for c, net in loaded:
        res['models'][c.name], rows[c.name] = study(net, annotated())
    (out / 'summary.json').write_text(json.dumps(res, indent=1))
    (out / 'images.json').write_text(json.dumps(rows))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
