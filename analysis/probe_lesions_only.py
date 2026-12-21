#!/usr/bin/env python3
"""Do the lesions alone give the grade? (Axel's question, 2026-12-21)

    python analysis/probe_lesions_only.py --results DIR --out DIR --runs a,b

A small classifier sees ONLY DDR's lesion masks, as numbers per lesion type
(MA, HE, EX, SE): count, area, largest, quadrants reached, distance of the
closest one to the image centre. It is fitted on the annotated training
images; its settings are chosen by cross-validation inside them. It is scored
on the annotated test images against the saved predictions of trained models.

Fair comparison:
  - same images; every model answers among grades 1 to 4, since images with a
    mask are (nearly) all of these grades: the few of grade 0 are left out;
  - the trained models saw all training images, the mask classifier only the
    annotated ones. Control `whole_imagenet`: the same kind of classifier, on
    the same few images, on features of the WHOLE image from a ResNet-18
    trained on ImageNet only (448 px).

Reading rule, fixed before the results. Paired bootstrap of the kappa on the
test images, masks minus the full image at 448 px (ddr_base448):
  interval above or containing 0   the masks are not shown to miss anything
                                   (not a proof that they suffice)
  interval below 0                 the masks miss information the grade needs,
                                   or the classifier is short of examples: read
                                   it with the control
Validation + test together is reported as a second, less clean, reading: the
epoch of the trained models was chosen on validation.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_common import np, torch, device, dataset, make_conf                   # noqa: E402
from scipy import ndimage                                                       # noqa: E402
from sklearn.ensemble import RandomForestClassifier                             # noqa: E402
from sklearn.linear_model import LogisticRegression                             # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict          # noqa: E402
from sklearn.pipeline import make_pipeline                                      # noqa: E402
from sklearn.preprocessing import StandardScaler                                # noqa: E402

TYPES = ('MA', 'HE', 'EX', 'SE')
PER_TYPE = ('count', 'area', 'largest', 'quadrants', 'centre')
GRADES = np.arange(1, 5)


def lesion_numbers(masks, S):
    """(20,) numbers of one image from {type: mask (S, S)}."""
    out = []
    for t in TYPES:
        m = masks.get(t)
        if m is None or not m.any():
            out += [0, 0, 0, 0, 1]
            continue
        lab, n = ndimage.label(m, np.ones((3, 3)))
        size = np.bincount(lab.ravel())[1:]
        r, c = np.nonzero(m)
        quads = len(np.unique((2 * r >= S) * 2 + (2 * c >= S)))
        d = np.hypot(r - S / 2, c - S / 2).min() / (S / 2)
        out += [np.log1p(n), np.log1p(size.sum()), np.log1p(size.max()), quads, min(d, 1)]
    return np.asarray(out, np.float64)


def kappa(y, p):
    C = np.bincount((y - 1) * 4 + (p - 1), minlength=16).reshape(4, 4).astype(float)
    W = (np.arange(4)[:, None] - np.arange(4)) ** 2
    e = (W * np.outer(C.sum(1), C.sum(0))).sum() / C.sum()
    return 1 - (W * C).sum() / e if e > 0 else 0.0


def balanced(y, p):
    return float(np.mean([(p[y == g] == g).mean() for g in np.unique(y)]))


def candidates():
    out = {}
    for w in (None, 'balanced'):
        for C in (0.01, 0.1, 1.0, 10.0):
            out[f'logistic C={C} {w}'] = make_pipeline(
                StandardScaler(), LogisticRegression(C=C, class_weight=w, max_iter=3000))
        for leaf in (3, 10):
            out[f'forest leaf={leaf} {w}'] = RandomForestClassifier(
                300, min_samples_leaf=leaf, class_weight=w, random_state=0)
    return out


def fit(X, y):
    """The candidate with the best cross-validated kappa on (X, y), refitted."""
    folds = max(2, min(5, np.bincount(y)[np.unique(y)].min()))
    cv = StratifiedKFold(folds, shuffle=True, random_state=0)
    score = {k: kappa(y, cross_val_predict(m, X, y, cv=cv)) for k, m in candidates().items()}
    best = max(score, key=score.get)
    return candidates()[best].fit(X, y), best, score[best]


def compare(y, preds, ref, n_boot=2000, seed=0):
    """Kappa, accuracy, recall per grade, and kappa minus that of `ref`."""
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    kb = {k: np.array([kappa(y[i], p[i]) for i in draws]) for k, p in preds.items()}
    ci = lambda v: np.percentile(v, [2.5, 97.5]).round(4).tolist()                # noqa: E731
    return {k: {'kappa': kappa(y, p), 'kappa_ci': ci(kb[k]), 'accuracy': float((y == p).mean()),
                'balanced_accuracy': balanced(y, p),
                'recall': {int(g): float((p[y == g] == g).mean()) for g in np.unique(y)},
                f'minus_{ref}': kappa(y, p) - kappa(y, preds[ref]), 'minus_ci': ci(kb[k] - kb[ref])}
            for k, p in preds.items()}


def among_grades(prob):
    return GRADES[np.asarray(prob)[:, 1:5].argmax(1)]


def saved_predictions(results, run, seed, split):
    z = np.load(Path(results) / run / 'predictions' / f'{run}_s{seed}_{split}.npz', allow_pickle=True)
    return dict(zip([str(p) for p in z['paths']], z['y_prob']))


@torch.no_grad()
def imagenet_features(images):
    from torchvision.models import ResNet18_Weights, resnet18
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net = net.eval().to(device)
    out = []
    for img in images:
        x = torch.nn.functional.interpolate(img[None].to(device), size=(448, 448), mode='bilinear',
                                            align_corners=False, antialias=True)
        out.append(net(x)[0].cpu().numpy())
    return np.asarray(out, np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    from ips_suite.evaluation.localisation import _ddr_lesion_index, _lesion_masks
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    conf = make_conf('ddr_base896', a.seed)
    index = _ddr_lesion_index(conf)
    data, summary = {}, {'images': {}, 'seed': a.seed}
    for split in ('train', 'val', 'test'):
        ds = dataset(conf, split)
        X, y, names, imgs = [], [], [], []
        for i, (path, label) in enumerate(ds.items):
            masks = _lesion_masks(ds, conf, i, index)
            if not masks:
                continue
            X.append(lesion_numbers(masks, conf.img_size))
            y.append(int(label))
            names.append(path.name)
            imgs.append(i)
        y = np.asarray(y)
        F_ = imagenet_features(ds[i][0] for i in imgs)
        keep = y >= 1
        summary['images'][split] = {'annotated': len(y), 'left_out_grade_0': int((~keep).sum()),
                                    'grades': {int(g): int((y == g).sum()) for g in np.unique(y)}}
        print(split, summary['images'][split], flush=True)
        data[split] = (np.asarray(X)[keep], F_[keep], y[keep], np.asarray(names)[keep])
        np.savez_compressed(out / f'{split}.npz', numbers=X, features=F_, y=y, names=names)
    Xt, Ft, yt, _ = data['train']
    masks_model, name_m, cv_m = fit(Xt, yt)
    whole_model, name_w, cv_w = fit(Ft, yt)
    summary['chosen'] = {'masks': [name_m, cv_m], 'whole_imagenet': [name_w, cv_w]}
    parts = {}
    for split in ('val', 'test'):
        X, F_, y, names = data[split]
        p = {'masks': masks_model.predict(X), 'whole_imagenet': whole_model.predict(F_),
             'always_most_common': np.full(len(y), np.bincount(yt).argmax())}
        for run in a.runs.split(','):
            prob = saved_predictions(a.results, run, a.seed, split)
            p[run] = among_grades([prob[n] for n in names])
        parts[split] = (y, p)
    both = (np.concatenate([parts[s][0] for s in parts]),
            {k: np.concatenate([parts[s][1][k] for s in parts]) for k in parts['test'][1]})
    ref = a.runs.split(',')[0]
    summary['test'] = compare(*parts['test'], ref)
    summary['val_and_test'] = compare(*both, ref)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
