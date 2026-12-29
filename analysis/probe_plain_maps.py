#!/usr/bin/env python3
"""Are the maps of models WITHOUT a severity head on lesions? The same
measure as probe_severity_maps.py (place AUC per annotated test image), for
the explanations these models have:

    python analysis/probe_plain_maps.py --artifacts DIR --out DIR --runs a,b,c

  full image        Grad-CAM of the predicted grade at layer4, one value per
                    cell of side S / 14 (as the severity head's cells)
  patch models      'attn'   attention logit of a 66 px patch every 32 px
                             (each patch alone: the logit does not depend on
                             the others), and the attention weights of the
                             patches the model kept ('kept')
  indexer models    also 'index': the indexer's score at the patch centre
  GMIC              'saliency': its summed normalised saliency maps (GMICNet.explain),
                    one value per cell as Grad-CAM; 'kept': its K crops with
                    their gated-attention weights

AUC: regions touching a lesion against the others, per image, mean with a
bootstrap interval over the images. Amount: Spearman between the map's mass on
the kept regions (Grad-CAM: the whole map) and the lesion area. The test split
only measures.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_common import np, torch, device, load_trained, dataset              # noqa: E402
from probe_glance_maps import auc, boot, boot_rho                              # noqa: E402
from ips_suite.evaluation.localisation import (_box_sum, _ddr_lesion_index,    # noqa: E402
                                               _integral, _lesion_masks, gradcam_one)
from ips_suite.models.batching import _embed_single                            # noqa: E402

STEP_PX, CELLS = 32, 14


def cell_means(cam, n=CELLS):
    """(S, S) map -> (n, n) means over cells of side S / n, and their top-left corners."""
    S = cam.shape[0]
    c = S // n
    m = np.asarray(cam, np.float64)[:n * c, :n * c].reshape(n, c, n, c).mean((1, 3))
    r = np.arange(n) * c
    return m, np.stack([x.ravel() for x in np.meshgrid(r, r, indexing='ij')], 1), c


@torch.no_grad()
def attn_logits(net, img, rc, batch=512):
    rc = torch.as_tensor(np.asarray(rc), dtype=torch.long, device=device)
    out = []
    for part in rc.split(batch):
        sid = torch.cat([torch.zeros_like(part[:, :1]), part], 1)
        emb = net.embed_coords(img, sid)[None]
        out.append(net.transf.get_logits(emb)[0])
    return torch.cat(out).float().cpu().numpy()


@torch.no_grad()
def index_at(net, img, rc):
    s = net.index_scores(img)
    cells = net.cells_of(torch.as_tensor(np.asarray(rc), device=s.device), s.shape)
    return s[cells[:, 0], cells[:, 1]].float().cpu().numpy()


def regions(net, conf, img):
    """{name: (top-left corners, values, size)}, and the mass for 'amount'."""
    S = img.shape[-1]
    if conf.model == 'baseline':
        cam, _ = gradcam_one(net, conf, img)
        m, rc, c = cell_means(cam)
        return {'gradcam': (rc, m.ravel(), c)}, float(m.sum())
    if conf.model == 'gmic':
        cam, _ = net.explain(img)
        m, rc, c = cell_means(cam)
        rows, w = net.coords_rows()
        return {'saliency': (rc, m.ravel(), c),
                'kept': (rows[0][:, 1:], w[0], net.crop)}, float(m.sum())
    net.eval()
    p = net.spec.sizes[0]
    with torch.no_grad():
        keep = net.ips(img)
        emb = _embed_single(net, img, keep)
        w = net.transf.get_scores(emb)[0].float().cpu().numpy()[:len(keep)]
    q = np.unique(np.append(np.arange(0, S - p + 1, STEP_PX), S - p))
    rc = np.stack([x.ravel() for x in np.meshgrid(q, q, indexing='ij')], 1)
    out = {'attn': (rc, attn_logits(net, img, rc), p), 'kept': (keep[:, 1:].cpu().numpy(), w, p)}
    if hasattr(net, 'index_scores'):
        out['index'] = (rc, index_at(net, img, rc), p)
    return out, float(w.sum())


def study(net, conf, images):
    A, rows = {}, []
    for img, masks, grade in images:
        reg, s = regions(net, conf, img)
        for t, m in masks.items():
            ii = _integral(m)
            for k, (rc, val, size) in reg.items():
                A.setdefault(t, {}).setdefault(k, []).append(auc(val, _box_sum(ii, rc[:, 0], rc[:, 1], size) > 0))
        rows.append(dict(grade=int(grade), area=float(masks['any'].mean()), mass=s))
    col = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return {'n_images': len(rows), 'place_auc': {t: {k: boot(v) for k, v in d.items()} for t, d in A.items()},
            'mass_vs_area': boot_rho(col['mass'], col['area'])}, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifacts', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split', default='test')
    ap.add_argument('--max-images', type=int, default=0, help='local tests only')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res, allrows = {'seed': a.seed, 'split': a.split, 'models': {}}, {}
    for name in a.runs.split(','):
        conf, net = load_trained(name, a.seed, a.artifacts)
        ds = dataset(conf, a.split)
        les = _ddr_lesion_index(conf)

        def annotated():
            n = 0
            for i in range(len(ds)):
                if ds.items[i][0].stem in les:
                    m = _lesion_masks(ds, conf, i, les)
                    if m:
                        yield ds[i][0].to(device), m, ds.items[i][1]
                        n += 1
                        if a.max_images and n >= a.max_images:
                            return
        res['models'][name], allrows[name] = study(net, conf, annotated())
        print(name, json.dumps(res['models'][name]['place_auc'].get('any')), flush=True)
    (out / 'summary.json').write_text(json.dumps(res, indent=1))
    (out / 'images.json').write_text(json.dumps(allrows))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
