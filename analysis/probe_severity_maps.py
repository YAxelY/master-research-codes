#!/usr/bin/env python3
"""Is the evidence of the severity head on lesions? (design 2026-12-22_severity-head §3, step 1)

    python analysis/probe_severity_maps.py --artifacts DIR --out DIR --runs a,b,c

Annotated DDR test images. Regions and their share g_i e_i of the severity:
  selection models  a patch every 32 px (dense map) and the patches the model kept
  full image        the cells of layer4 (14 x 14 at 448 px)
1. place   AUC per image, regions touching a lesion against the others, mean
2. amount  Spearman over the images between the severity s and the lesion area
A region of a full image is a cell of side S / 14; a patch is 66 px of its own
image (896 or 448 px): the areas differ, so AUCs compare models only roughly.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_common import np, torch, device, load_trained, dataset              # noqa: E402
from probe_glance_maps import auc, boot, boot_rho                              # noqa: E402
from ips_suite.evaluation.localisation import (_box_sum, _ddr_lesion_index,    # noqa: E402
                                               _integral, _lesion_masks)
from ips_suite.models.batching import _embed_single                            # noqa: E402

STEP_PX = 32


@torch.no_grad()
def patch_parts(net, img, rc, batch=512):
    """Share g e of each patch alone (top-left rc (n, 2)): the logits and the
    evidence of a patch do not depend on the others."""
    rc = torch.as_tensor(np.asarray(rc), dtype=torch.long, device=device)
    out = []
    for part in rc.split(batch):
        emb = net.embed_coords(img, net._with_sid(part) if hasattr(net, '_with_sid') else
                               torch.cat([torch.zeros_like(part[:, :1]), part], 1))[None]
        m = net.summary_scale_at(img, part)[None] if getattr(net, 'summary', None) else None
        out.append(net.severity.parts(emb, net.transf.get_logits(emb), scale=m)[0])
    return torch.cat(out).float().cpu().numpy()


@torch.no_grad()
def regions(net, conf, img):
    """{'dense': (rc, parts, size), 'kept': (rc, parts, size) or None}, severity s."""
    S = img.shape[-1]
    if conf.model == 'baseline':
        net(img[None])
        m = net.last_parts[0].float().cpu().numpy()
        c = S // m.shape[0]
        r = np.arange(m.shape[0]) * c
        rc = np.stack([x.ravel() for x in np.meshgrid(r, r, indexing='ij')], 1)
        return {'dense': (rc, m.ravel(), c), 'kept': None}, float(m.sum())
    p = net.spec.sizes[0]
    keep = net.ips(img)
    net.classify(_embed_single(net, img, keep))
    kept = net.last_parts[0].float().cpu().numpy()[:len(keep)]
    q = np.arange(0, S - p + 1, STEP_PX)
    rc = np.stack([x.ravel() for x in np.meshgrid(q, q, indexing='ij')], 1)
    return ({'dense': (rc, patch_parts(net, img, rc), p),
             'kept': (keep[:, 1:].cpu().numpy(), kept, p)}, float(kept.sum()))


def study(net, conf, images):
    A, rows = {}, []
    for img, masks, grade in images:
        reg, s = regions(net, conf, img)
        for t, m in masks.items():
            ii = _integral(m)
            for k, v in reg.items():
                if v is None:
                    continue
                rc, val, size = v
                A.setdefault(t, {}).setdefault(k, []).append(auc(val, _box_sum(ii, rc[:, 0], rc[:, 1], size) > 0))
        rows.append(dict(grade=int(grade), area=float(masks['any'].mean()), s=s))
    col = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return {'n_images': len(rows), 'place_auc': {t: {k: boot(v) for k, v in d.items()} for t, d in A.items()},
            's_vs_area': boot_rho(col['s'], col['area']), 's_vs_grade': boot_rho(col['s'], col['grade']),
            'area_vs_grade': boot_rho(col['area'], col['grade'])}, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifacts', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--split', default='test')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res, allrows = {'seed': a.seed, 'split': a.split, 'models': {}}, {}
    for name in a.runs.split(','):
        conf, net = load_trained(name, a.seed, a.artifacts)
        ds = dataset(conf, a.split)
        les = _ddr_lesion_index(conf)

        def annotated():
            for i in range(len(ds)):
                if ds.items[i][0].stem in les:
                    m = _lesion_masks(ds, conf, i, les)
                    if m:
                        yield ds[i][0].to(device), m, ds.items[i][1]
        res['models'][name], allrows[name] = study(net, conf, annotated())
        print(name, json.dumps(res['models'][name]['place_auc'].get('any')), flush=True)
    (out / 'summary.json').write_text(json.dumps(res, indent=1))
    (out / 'images.json').write_text(json.dumps(allrows))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
