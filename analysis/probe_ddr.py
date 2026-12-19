"""Short DDR probe of CountNet training (design v4 §8f, 2026-12-19).

Two full DDR runs failed in the first epochs (ddr_count64: count grew to
about 3000; ddr_count64e: count fell to 0, nothing read). This probe trains
several variants briefly on a stratified part of DDR train, with the suite's
own loader, augmentation and epoch loop, and records per epoch what went
wrong before: the count and the windows read by grade, and validation kappa.

    python analysis/probe_ddr.py --out DIR [--variants a,b] [--smoke]

Reading rule (fixed before the results): a variant is "stable" if its mean
count on validation grade-0 images stays below 1 and on grade 3-4 images
above grade 0's at every epoch from epoch 2, and it reads at least one window
on average on grade 3-4 images; among stable variants, the one with the
highest validation kappa at the last epoch goes to a full run. Kappa here is
on 500 validation images after a few epochs: it ranks variants, it is not
comparable with the full runs.
"""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('IPS_WORKERS', '3')
os.environ.setdefault('IPS_DDR_GEOMETRY', 'retina')
# no image cache: the probe keeps a part of each split by cutting ds.items,
# and a cache built on the full list would pair images with the wrong labels
os.environ['IPS_CACHE_DIR'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # /kaggle/working
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))  # the repository

import numpy as np                                                       # noqa: E402
import torch                                                             # noqa: E402

from ips_suite.config.environment import CUDA, device, set_seed          # noqa: E402
from ips_suite.config.experiments import make_conf                       # noqa: E402
from ips_suite.data.datasets import build_dataset, build_loader          # noqa: E402
from ips_suite.evaluation.metrics import IPSLoss, compute_metrics        # noqa: E402
from ips_suite.models.factory import build_model                         # noqa: E402
from ips_suite.training.epoch import run_epoch                           # noqa: E402

# (base configuration, overrides)
VARIANTS = {
    'e': ('ddr_count64e', {}),                                       # control: the failed run, batch 16
    'e_floor8': ('ddr_count64e', dict(train_min_windows=8)),
    'e_soft10': ('ddr_count64e', dict(logit_mult=10.0)),
    'e_warm': ('ddr_count64e', dict(empty_from_epoch=1)),
    'e_floor8_soft10': ('ddr_count64e', dict(train_min_windows=8, logit_mult=10.0)),
    'noempty_floor8': ('ddr_count64', dict(train_min_windows=8)),
}


def by_label(records, labels, key):
    lab = np.asarray(labels)
    return {str(int(c)): float(np.mean([r[key] for r, y in zip(records, lab) if y == c]))
            for c in np.unique(lab)}


def run_variant(name, n_train, n_val, epochs, seed=42, log=print):
    base, over = VARIANTS[name]
    conf = copy.deepcopy(make_conf(base, seed))
    for k, v in over.items():
        setattr(conf, k, v)
    conf.n_epoch, conf.n_epoch_warmup = epochs, 1
    set_seed(seed)
    ds_tr = build_dataset(conf, 'train')
    ds_va = build_dataset(conf, 'val')
    # stratified part of train (same images for every variant); evenly spaced
    # validation images (the label files are sorted by grade)
    rng = np.random.default_rng(0)
    by = {}
    for i, (_, y) in enumerate(ds_tr.items):
        by.setdefault(y, []).append(i)
    frac = min(1.0, n_train / len(ds_tr.items))
    keep = sorted(i for ii in by.values() for i in rng.permutation(ii)[:max(1, round(frac * len(ii)))])
    ds_tr.items = [ds_tr.items[i] for i in keep]
    pick = np.linspace(0, len(ds_va.items) - 1, min(n_val, len(ds_va.items))).round().astype(int)
    ds_va.items = [ds_va.items[i] for i in pick]
    tr_loader = build_loader(conf, ds_tr, train=True)
    va_loader = build_loader(conf, ds_va, train=False)
    net = build_model(conf, device)
    groups = net.optim_groups(conf)
    opt = torch.optim.AdamW(groups, lr=0, weight_decay=conf.wd)
    crit = IPSLoss(conf.eps)
    hist = []
    for ep in range(epochs):
        net.reseed(seed * 1000 + ep)
        net.set_epoch(ep)
        tr_loader.generator.manual_seed(seed + ep)
        t0 = time.perf_counter()
        tr = run_epoch(net, tr_loader, conf, device, opt, ep, crit, True)
        t_tr = time.perf_counter() - t0
        tlog = net.pop_log()
        net.reseed(seed + 1000)
        t0 = time.perf_counter()
        va = run_epoch(net, va_loader, conf, device, None, ep, crit, True, collect=True)
        t_va = time.perf_counter() - t0
        m = compute_metrics(va['y_true'], va['y_pred'], va['y_prob'], 'ordinal')
        rec = va['support']
        row = {'epoch': ep + 1, 'train_loss': tr['loss'], 'train_s': t_tr, 'val_s': t_va,
               'train': tlog, 'val_kappa': m['kappa'], 'val_accuracy': m['accuracy'],
               'val_confusion': m.get('confusion'),
               'val_N_by_label': by_label(rec, va['y_true'], 'N'),
               'val_windows_by_label': by_label(rec, va['y_true'], 'windows'),
               'val_prior_mass_by_label': by_label(rec, va['y_true'], 'prior_mass'),
               'head': {'theta0': float(net.theta0), 'lr_head': opt.param_groups[-1]['lr']}}
        hist.append(row)
        log(f"  {name} ep {ep + 1}: kappa {m['kappa']:.3f} acc {m['accuracy']:.3f} "
            f"N {row['val_N_by_label']} win {row['val_windows_by_label']} "
            f"train {tlog.get('windows_mean', 0):.1f} win, N {tlog.get('N_mean', 0):.2f} "
            f"[{t_tr:.0f}s + {t_va:.0f}s]", flush=True)
    return {'settings': {'base': base, **over, 'n_train': len(ds_tr), 'n_val': len(ds_va),
                         'epochs': epochs, 'B': tr_loader.batch_size}, 'history': hist}


def stable(R):
    """The reading rule of the docstring."""
    for row in R['history'][1:]:
        N = row['val_N_by_label']
        hi = [N[k] for k in ('3', '4') if k in N]
        if N.get('0', 0.0) >= 1.0 or not hi or min(hi) <= N.get('0', 0.0):
            return False
    W = R['history'][-1]['val_windows_by_label']
    hw = [W[k] for k in ('3', '4') if k in W]
    return bool(hw) and float(np.mean(hw)) >= 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--variants', default=','.join(VARIANTS))
    ap.add_argument('--smoke', action='store_true', help="CPU check: 24 / 16 images, 2 epochs")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not CUDA and not a.smoke:
        sys.exit("probe_ddr needs a GPU (or --smoke)")
    n_tr, n_va, epochs = (24, 16, 2) if a.smoke else (2000, 500, 5)
    res = {'gpu': torch.cuda.get_device_name(0) if CUDA else 'cpu', 'torch': torch.__version__,
           'smoke': a.smoke, 'variants': {}}
    for v in a.variants.split(','):
        print(f"== {v}", flush=True)
        try:
            R = run_variant(v, n_tr, n_va, epochs)
            R['stable'] = stable(R)
        except Exception as exc:                    # one variant failing must not lose the others
            import traceback
            traceback.print_exc()
            R = {'error': repr(exc)}
        res['variants'][v] = R
        (out / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    ok = {v: R['history'][-1]['val_kappa'] for v, R in res['variants'].items() if R.get('stable')}
    res['chosen'] = max(ok, key=ok.get) if ok else None
    (out / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    print('stable:', ok, 'chosen:', res['chosen'], flush=True)


if __name__ == '__main__':
    main()
