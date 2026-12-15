#!/usr/bin/env python3
"""DDR study (2026-12-15): validation and test kappa of IPS against the
share of the image seen and the patch size, varied independently (group
'seen' of config/experiments.py).

    python analysis/plot_seen.py AGGREGATE_DIR --out DIR

AGGREGATE_DIR is the output of aggregate-ips-suite-v3.py (configs.csv:
mean and SD over seeds per config). The share seen is M p^2 / 896^2, from
the registry. Writes seen.csv (one row per config of the group found) and
seen.png: (left) kappa against the share seen, one line per patch size;
(right) kappa against the patch size at equal share seen. Error bars are
the SD over seeds where there is more than one seed.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
os.environ.setdefault('IPS_PRETRAINED', '0')


def table(configs_csv):
    from ips_suite.config.experiments import REGISTRY, seen_fraction
    agg = pd.read_csv(configs_csv).set_index('config')
    rows = []
    for name, (d, groups, _) in REGISTRY.items():
        if 'seen' not in groups or name not in agg.index:
            continue
        r = agg.loc[name]
        rows.append(dict(config=name, patch=d['scales'][0], M=d['M'],
                         seen=seen_fraction(d),
                         test=r.get('test'), test_sd=r.get('test_sd', np.nan),
                         val=r.get('val'), val_sd=r.get('val_sd', np.nan),
                         n_seeds=r.get('n_seeds', 1)))
    return pd.DataFrame(rows).sort_values(['patch', 'M'])


def plot(t, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    colour = {p: f'C{i}' for i, p in enumerate(sorted(t.patch.unique()))}
    for p, g in t.groupby('patch'):
        a1.errorbar(100 * g.seen, g.test, yerr=g.test_sd.fillna(0), fmt='o-', color=colour[p],
                    capsize=3, label=f'{p} px, test')
        a1.errorbar(100 * g.seen, g.val, yerr=g.val_sd.fillna(0), fmt='s--', color=colour[p],
                    alpha=0.5, capsize=3, label=f'{p} px, validation')
    a1.set_xscale('log')
    ticks = [1, 2, 5, 10, 20, 40]
    a1.xaxis.set_major_locator(FixedLocator(ticks))
    a1.xaxis.set_minor_locator(NullLocator())
    a1.set_xticklabels([str(v) for v in ticks])
    a1.set_xlabel('share of the image seen, % (M p² / 896², log scale)')
    a1.set_ylabel('quadratic kappa')
    a1.set_title('IPS on DDR: more of the image, at each patch size')
    a1.legend(fontsize=7, ncol=2)
    # equal share seen: the shares of the design (5, 10, 20, 41 %), each
    # config put with the nearest one when within 25 % of it (128 px with
    # M = 2 sees 4.1 %, shown with the 5 % ones)
    targets = np.array([5.1, 10.2, 20.4, 40.8])
    pct = 100 * t.seen.to_numpy()
    near = targets[np.abs(np.log(pct[:, None] / targets[None])).argmin(1)]
    ok = np.abs(pct / near - 1) <= 0.25
    t = t.assign(seen_pct=np.where(ok, near, np.nan))
    for s, g in t.dropna(subset=['seen_pct']).groupby('seen_pct'):
        if g.patch.nunique() < 2:
            continue
        g = g.sort_values('patch')
        a2.errorbar(g.patch, g.test, yerr=g.test_sd.fillna(0), fmt='o-', capsize=3, label=f'about {s:.0f} % seen')
    a2.set_xscale('log', base=2)
    a2.set_xticks(sorted(t.patch.unique()), [str(p) for p in sorted(t.patch.unique())])
    a2.set_xlabel('patch size, px')
    a2.set_ylabel('test quadratic kappa')
    a2.set_title('patch size at equal share seen')
    a2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('aggregate')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = table(Path(a.aggregate) / 'configs.csv')
    t.to_csv(out / 'seen.csv', index=False)
    print(t.to_string(index=False))
    if len(t):
        plot(t, out / 'seen.png')


if __name__ == '__main__':
    main()
