#!/usr/bin/env python3
"""Qualitative figure of the paper: where each model looks, on a few annotated
test images.

    python analysis/probe_figure.py --artifacts DIR --out DIR --runs a,b,c [--n 4]

Rows: test images with lesion masks, chosen without looking at any model: the
first n annotated images of grade >= 2 in the split's order, one per grade
first (2, 3, 4), then the next ones. Columns: the image with the lesion
outline, then each model's ten regions (patch models: the patches they kept;
full image: the ten 66 px squares with the most Grad-CAM mass; GMIC: the same
squares on its saliency map, and its K crops dashed) over its own map
(Grad-CAM, the indexer score, or GMIC's saliency). Every model shows the same
images. Writes figure.png, figure.pdf and regions.json (coordinates at the
display size, predicted and true grades).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_common import np, torch, device, dataset                          # noqa: E402
import probe_hiding as H                                                     # noqa: E402
from ips_suite.evaluation.localisation import _ddr_lesion_index, _lesion_masks, gradcam_one   # noqa: E402

LABEL = {'baseline': 'Full image (Grad-CAM)', 'selector': 'IPS', 'indexer': 'c16 (ours)', 'gmic': 'GMIC'}


def pick(ds, les, n):
    """First annotated images of grade >= 2, one per grade first."""
    cand = [i for i in range(len(ds.items)) if ds.items[i][0].stem in les and int(ds.items[i][1]) >= 2]
    first = []
    for g in (2, 3, 4):
        for i in cand:
            if int(ds.items[i][1]) == g:
                first.append(i)
                break
    rest = [i for i in cand if i not in first]
    return [ds.items[i][0].stem for i in (first + rest)[:n]]


def resize(m, S):
    """(H, W) or (C, H, W) array -> the same at S x S, bilinear."""
    a = np.asarray(m, np.float32)
    t = torch.as_tensor(a if a.ndim == 3 else a[None])[None]
    out = torch.nn.functional.interpolate(t, size=(S, S), mode='bilinear', align_corners=False)[0].numpy()
    return out if a.ndim == 3 else out[0]


def rgb_of(img):
    return (img.cpu() * H.STD + H.MEAN).clamp(0, 1).permute(1, 2, 0).numpy()


def model_map(mod, img):
    """The model's own dense map (S, S) in [0, 1], or None."""
    c, net = mod.conf, mod.net
    with torch.no_grad():
        if c.model == 'gmic':
            return net.explain(img)[0]
        if c.model == 'indexer' and hasattr(net, 'index_scores'):
            s = net.index_scores(img).float().cpu().numpy()
            s = (s - s.min()) / max(float(s.max() - s.min()), 1e-12)
            return resize(s, img.shape[-1])
    if c.model == 'baseline':
        return gradcam_one(net, c, img)[0]
    return None


def study(mods, stems, S, artifacts_split='test'):
    """{stem: {'rgb', 'mask', 'grade', models: {name: (regions, map, pred, crops)}}} at display size S."""
    out = {}
    for mod in mods:
        ds = dataset(mod.conf, artifacts_split)
        les = _ddr_lesion_index(mod.conf)
        where = {p.stem: i for i, (p, _) in enumerate(ds.items)}
        for st in stems:
            i = where[st]
            img = ds[i][0].to(device)
            k = S / img.shape[-1]
            rc, probs = mod.explain(img)
            m = model_map(mod, img)
            crops = None
            if mod.conf.model == 'gmic':
                crops = (mod.net.coords_rows()[0][0][:, 1:] * k).round().astype(int).tolist()
            e = out.setdefault(st, {'models': {}})
            if 'rgb' not in e:
                masks = _lesion_masks(ds, mod.conf, i, les)
                e['rgb'] = resize(rgb_of(img).transpose(2, 0, 1), S).transpose(1, 2, 0) if k != 1 else rgb_of(img)
                e['mask'] = resize(masks['any'].astype(np.float32), S) > 0.5 if masks else np.zeros((S, S), bool)
                e['grade'] = int(ds.items[i][1])
            e['models'][mod.name] = dict(regions=(np.asarray(rc) * k).round().astype(int).tolist(),
                                         size=int(round(H.P * k)),
                                         map=None if m is None else resize(m, S),
                                         pred=int(np.argmax(probs)), crops=crops,
                                         crop=int(round(getattr(mod.net, 'crop', H.P) * k)))
    return out


def draw(res, names, labels, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    rows, cols = len(res), 1 + len(names)
    fig, ax = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.1 * rows), squeeze=False)
    for r, (st, e) in enumerate(res.items()):
        a = ax[r, 0]
        a.imshow(e['rgb'])
        a.contour(e['mask'], levels=[0.5], colors='cyan', linewidths=0.6)
        a.set_ylabel(f"grade {e['grade']}", fontsize=8)
        if r == 0:
            a.set_title('Image, lesions', fontsize=8)
        for j, n in enumerate(names, 1):
            a, m = ax[r, j], e['models'][n]
            a.imshow(e['rgb'])
            if m['map'] is not None:
                a.imshow(m['map'], cmap='inferno', alpha=0.45, vmin=0, vmax=1)
            a.contour(e['mask'], levels=[0.5], colors='cyan', linewidths=0.4)
            for y, x in m['regions']:
                a.add_patch(Rectangle((x, y), m['size'], m['size'], fill=False, ec='lime', lw=0.8))
            for y, x in (m['crops'] or []):
                a.add_patch(Rectangle((x, y), m['crop'], m['crop'], fill=False, ec='white', lw=0.8, ls='--'))
            a.text(4, 16, f"pred {m['pred']}", color='white', fontsize=7)
            if r == 0:
                a.set_title(labels[n], fontsize=8)
    S = next(iter(res.values()))['rgb'].shape[0]
    for a in ax.ravel():
        a.set_xlim(0, S)
        a.set_ylim(S, 0)
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout(pad=0.2)
    fig.savefig(path.with_suffix('.png'), dpi=200)
    fig.savefig(path.with_suffix('.pdf'))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifacts', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split', default='test')
    ap.add_argument('--n', type=int, default=4)
    ap.add_argument('--size', type=int, default=448, help='display size')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = a.runs.split(',')
    mods = [H.Trained(n, a.seed, a.artifacts) for n in names]
    ref = next((m for m in mods if m.conf.img_size == a.size), mods[0])
    ds = dataset(ref.conf, a.split)
    stems = pick(ds, _ddr_lesion_index(ref.conf), a.n)
    res = study(mods, stems, a.size, a.split)
    labels = {m.name: LABEL.get(m.conf.model, m.name) for m in mods}
    draw(res, names, labels, out / 'figure')
    (out / 'regions.json').write_text(json.dumps(
        {st: {'grade': e['grade'], 'models': {n: {k: v for k, v in m.items() if k != 'map'}
                                               for n, m in e['models'].items()}} for st, e in res.items()}, indent=1))
    print(json.dumps({st: {n: m['pred'] for n, m in e['models'].items()} for st, e in res.items()}))


if __name__ == '__main__':
    main()
