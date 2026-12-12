#!/usr/bin/env python3
"""Probe 2 (design, 2026-12-12): how much do better patch positions help a
trained IPS model?

    python analysis/probe_positions.py --artifacts DIR --out DIR [--run ddr_ips66]

Validation split only (the test split is never used for design choices).
Every condition gives the SAME trained model 10 patches of 66 px; only their
positions change:

  own          the model's own selection (IPS, grid of 196)
  random_grid  10 grid patches at random (mean of 3 draws)
  oracle_grid  the 10 grid patches with the most lesion pixels
  oracle_free  10 separated free positions (stride 4) with the most lesion pixels
  ips_free     10 separated free positions (stride 8) with the highest IPS
               attention logit: what an indexer copying IPS perfectly would give

The oracles need the lesion masks, so they run on the annotated validation
images (all of grade 1 to 4); oracle positions with no lesion pixel left are
completed with the model's own choices, in its order. Outputs: per image rows
(positions.csv) and a summary (summary.json) with kappa, accuracy, lesion hits
and paired bootstrap differences against `own`. A first check reproduces the
validation kappa of the run with the suite's own evaluation code.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_common import np, torch, device, load_trained, dataset, image, predict, patch_logits  # noqa: E402
import probe_lib as L                                                                        # noqa: E402
from ips_suite.evaluation.localisation import _ddr_lesion_index, _lesion_masks                # noqa: E402
from ips_suite.evaluation.metrics import IPSLoss                                              # noqa: E402
from ips_suite.evaluation.splits import evaluate_split                                        # noqa: E402

CONDITIONS = ['own', 'random_grid', 'oracle_grid', 'oracle_free', 'ips_free']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifacts', required=True)
    ap.add_argument('--results', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--run', default='ddr_ips66')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max-images', type=int, default=0, help="local tests only")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    conf, net = load_trained(a.run, a.seed, a.artifacts)
    p, S, M = net.spec.sizes[0], conf.img_size, conf.M
    ds = dataset(conf, 'val')
    summary = {'run': conf.run_name, 'split': 'val', 'patch': p, 'img_size': S, 'M': M}

    # check: the suite's evaluation of the validation split, as in training
    met, _ = evaluate_split(net, ds, conf, 'val', IPSLoss(conf.eps), save=False)
    summary['check_val_kappa_suite'] = met.get('kappa')
    if a.results:
        rj = Path(a.results) / a.run / 'experiments' / f"{conf.run_name}_result.json"
        if rj.exists():
            r = json.loads(rj.read_text())
            summary['check_val_kappa_recorded'] = (r.get('val') or {}).get('kappa', r.get('best_val'))
    print('check', summary)

    les_index = _ddr_lesion_index(conf)
    grid = L.grid_positions(S, p)
    free4 = L.dense_positions(S, p, 4)
    free8 = L.dense_positions(S, p, 8)
    rng = np.random.default_rng(0)
    rows = []
    n_done = 0
    for i in range(len(ds)):
        masks = _lesion_masks(ds, conf, i, les_index)
        if not masks:
            continue
        m = masks['any']
        img = image(ds, i)
        label = int(ds.items[i][1])
        net.reseed(conf.seed + 1000)
        own = net.ips(img)[:M, 1:].cpu().numpy()
        pos = {'own': own}
        draws = [grid[rng.choice(len(grid), M, replace=False)] for _ in range(3)]
        idx_g, _ = L.oracle_positions(m, grid, p, M)
        pos['oracle_grid'] = L.fill_to_k(grid[idx_g], own, M)
        idx_f, _ = L.oracle_positions(m, free4, p, M, sep=p // 2)
        pos['oracle_free'] = L.fill_to_k(free4[idx_f], own, M)
        lg = patch_logits(net, img, free8, p)
        pos['ips_free'] = free8[L.greedy_separated(free8, lg, M, p // 2)]
        n_from_own = {'oracle_grid': M - len(idx_g), 'oracle_free': M - len(idx_f)}
        row = {'img': ds.items[i][0].name, 'label': label}
        for c in CONDITIONS:
            if c == 'random_grid':
                probs = np.mean([predict(net, img, d) for d in draws], 0)
                hits = np.mean([L.lesion_hits(m, d, p) for d in draws], 0)
            else:
                probs = predict(net, img, pos[c])
                hits = L.lesion_hits(m, pos[c], p)
            row[f'{c}_pred'] = int(probs.argmax())
            row[f'{c}_ptrue'] = float(probs[label])
            row[f'{c}_hit'], row[f'{c}_cover'] = float(hits[0]), float(hits[1])
        row.update({f'{k}_filled_from_own': v for k, v in n_from_own.items()})
        rows.append(row)
        n_done += 1
        if a.max_images and n_done >= a.max_images:
            break

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(out / 'positions.csv', index=False)
    y = df['label'].to_numpy()
    summary['n_images'] = int(len(df))
    summary['grades'] = {int(k): int(v) for k, v in df['label'].value_counts().sort_index().items()}
    acc = lambda t, q: float((np.asarray(t) == np.asarray(q)).mean())   # noqa: E731
    for c in CONDITIONS:
        pr = df[f'{c}_pred'].to_numpy()
        s = {'kappa': L.qwk(y, pr), 'accuracy': acc(y, pr),
             'mean_p_true': float(df[f'{c}_ptrue'].mean()),
             'lesion_hit': float(df[f'{c}_hit'].mean()),
             'lesion_cover': float(df[f'{c}_cover'].mean())}
        if c != 'own':
            s['kappa_minus_own'] = L.paired_bootstrap(y, pr, df['own_pred'].to_numpy(), L.qwk)
            s['accuracy_minus_own'] = L.paired_bootstrap(y, pr, df['own_pred'].to_numpy(), acc)
        summary[c] = s
    for k in ('oracle_grid', 'oracle_free'):
        summary[f'{k}_mean_filled_from_own'] = float(df[f'{k}_filled_from_own'].mean())
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
