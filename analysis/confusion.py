#!/usr/bin/env python3
"""Per-grade confusion matrices of the DDR runs (DDR study, 2026-12-15):
where does the gap between the patch models and the full image come from
(no DR, mild, moderate, severe, proliferative)?

    python analysis/confusion.py RESULTS_ROOT --out DIR [--configs a,b,...] [--splits test,val]

RESULTS_ROOT holds one folder per configuration, each with
predictions/<config>_s<seed>_<split>.npz (y_true, y_prob), as the suite
writes them (Hub mirror or a results branch). The predicted grade is the
argmax of y_prob, as in the aggregate. No GPU, no data set.

Writes, per split:
  confusion_<split>.csv   config, seed, true grade, predicted grade, count
  per_grade_<split>.csv   config, grade, n images, recall (mean and SD over
                          seeds), precision (mean and SD), n seeds
  confusion_<split>.png   one row-normalised matrix per config (seeds pooled)
  confusion_<split>.md    the same counts as tables, and recall per grade
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

GRADES = ['0 none', '1 mild', '2 moderate', '3 severe', '4 proliferative']
N = len(GRADES)
DEFAULT = ('ddr_base896', 'ddr_ips64', 'ddr_ms64_32', 'ddr_h64_32',
           'ddr_ips66', 'ddr_ms66_33', 'ddr_h66_33', 'ddr_h66_33_tc', 'ddr_ips33',
           'ddr_mil66', 'ddr_mil33')
PRED = re.compile(r'^(?P<config>.+)_s(?P<seed>\d+)_(?P<split>val|test)\.npz$')


def confusion(y, p, n=N):
    m = np.zeros((n, n), np.int64)
    np.add.at(m, (np.asarray(y, int), np.asarray(p, int)), 1)
    return m


def find(root, configs, split):
    """{config: {seed: (y_true, y_pred)}} for the predictions present."""
    out = {}
    for f in sorted(Path(root).rglob(f'*_{split}.npz')):
        m = PRED.match(f.name)
        if not m or m['config'] not in configs or f.parent.name != 'predictions':
            continue
        d = np.load(f, allow_pickle=True)
        out.setdefault(m['config'], {})[int(m['seed'])] = (d['y_true'].astype(int),
                                                           d['y_prob'].argmax(1))
    return out


def per_grade(mats):
    """Recall and precision per grade, mean and SD over the seeds' matrices."""
    rec = np.array([np.diag(m) / np.maximum(m.sum(1), 1) for m in mats])
    pre = np.array([np.diag(m) / np.maximum(m.sum(0), 1) for m in mats])
    sd = (lambda a: a.std(0, ddof=1)) if len(mats) > 1 else (lambda a: np.full(N, np.nan))
    return rec.mean(0), sd(rec), pre.mean(0), sd(pre)


def plot(found, split, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(found)
    cols = min(4, len(names))
    rows = -(-len(names) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for ax, name in zip(axes.flat, names):
        m = sum(confusion(y, p) for y, p in found[name].values())
        r = m / np.maximum(m.sum(1, keepdims=True), 1)
        ax.axis('on')
        ax.imshow(r, vmin=0, vmax=1, cmap='Blues')
        for i in range(N):
            for j in range(N):
                ax.text(j, i, f'{100 * r[i, j]:.0f}', ha='center', va='center', fontsize=7,
                        color='white' if r[i, j] > 0.5 else 'black')
        ax.set_xticks(range(N), [g.split()[0] for g in GRADES])
        ax.set_yticks(range(N), [g.split()[0] for g in GRADES])
        ax.set_xlabel('predicted grade', fontsize=8)
        ax.set_ylabel('true grade', fontsize=8)
        ax.set_title(f"{name} ({len(found[name])} seed{'s' if len(found[name]) > 1 else ''})", fontsize=9)
    fig.suptitle(f'DDR {split}: share of each true grade (row) predicted as each grade, %', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--out', required=True)
    ap.add_argument('--configs', default=','.join(DEFAULT))
    ap.add_argument('--splits', default='test,val')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    configs = a.configs.split(',')
    for split in a.splits.split(','):
        found = find(a.root, configs, split)
        found = {c: found[c] for c in configs if c in found}       # in the order asked
        if not found:
            print(f"{split}: no predictions found")
            continue
        rows, grade_rows, md = [], [], [f"# DDR {split}: confusion matrices\n",
                                       "Rows: true grade; columns: predicted grade (argmax). "
                                       "Counts summed over the seeds listed.\n"]
        for name, by_seed in found.items():
            mats = []
            for seed, (y, p) in sorted(by_seed.items()):
                m = confusion(y, p)
                mats.append(m)
                rows += [dict(config=name, seed=seed, true=i, pred=j, count=int(m[i, j]))
                         for i in range(N) for j in range(N)]
            rm, rs, pm, ps = per_grade(mats)
            n_img = mats[0].sum(1)
            for g in range(N):
                grade_rows.append(dict(config=name, grade=g, n_images=int(n_img[g]),
                                       recall=rm[g], recall_sd=rs[g],
                                       precision=pm[g], precision_sd=ps[g], n_seeds=len(mats)))
            tot = sum(mats)
            md.append(f"\n## {name} (seeds {', '.join(str(s) for s in sorted(by_seed))})\n")
            md.append('| true \\ pred | ' + ' | '.join(GRADES) + ' | recall |')
            md.append('|---' * (N + 2) + '|')
            for g in range(N):
                rec = f"{rm[g]:.3f}" + (f" ± {rs[g]:.3f}" if len(mats) > 1 else '')
                md.append(f"| {GRADES[g]} | " + ' | '.join(str(int(v)) for v in tot[g]) + f" | {rec} |")
        pd.DataFrame(rows).to_csv(out / f'confusion_{split}.csv', index=False)
        pd.DataFrame(grade_rows).to_csv(out / f'per_grade_{split}.csv', index=False)
        (out / f'confusion_{split}.md').write_text('\n'.join(md) + '\n')
        try:
            plot(found, split, out / f'confusion_{split}.png')
        except ImportError:
            print("  matplotlib missing: no figure")
        print(f"{split}: {len(found)} configs -> {out}")


if __name__ == '__main__':
    main()
