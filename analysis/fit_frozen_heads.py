#!/usr/bin/env python3
"""Frozen-feature check, step 2: fit heads on the bags of a trained model (CPU).

    python analysis/fit_frozen_heads.py --bags DIR --run ddr_idx66_c16_448 [--out FILE]

The bags (analysis/extract_bag_features.py) are the kept patches' embeddings h_i
and the trained aggregator's attention logits l_i. Every head below reads the
same frozen bags; selection with early stopping on val kappa; kappa = quadratic.

  own            the trained model's logits (no fit): the reference
  softmax        softmax(l) pooling, linear, softmax: refitted, checks the procedure
  severity_b-3   severity head, gate sigmoid(l), evidence bias -3 (as the runs)
  severity_b0    the same, evidence bias 0 (steeper start)
  severity_mlp   the same, evidence from a two-layer network per patch (D-256-1)
  steps          step head (four types, fixed threshold)
  additive       sum over patches of sigmoid(l_i) W h_i, softmax (signed, not ordinal)
  pooled_score   one non-negative score from the softmax(l)-pooled bag, ordinal thresholds
                 (ordinal single score without the sum over patches)
If severity_* fit as well as softmax, the patch models' failure comes from
training (start, gradient to the encoder); if only `additive` or
`pooled_score` do, it comes from the sum of non-negative evidence or from
the single ordinal score.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ips_suite.models.severity import SeverityHead, StepHead, optim_groups   # noqa: E402

W5 = (np.arange(5)[:, None] - np.arange(5)[None]) ** 2


def kappa(y, p, n=5):
    W = (np.arange(n)[:, None] - np.arange(n)[None]) ** 2
    c = np.bincount(y * n + p, minlength=n * n).reshape(n, n)
    e = np.outer(c.sum(1), c.sum(0)) / c.sum()
    return 1 - (W * c).sum() / (W * e).sum()


def load(d, run, split, seed=42):
    z = np.load(Path(d) / f'{run}_s{seed}_{split}_bags.npz')
    return dict(h=torch.tensor(z['emb'].astype(np.float32)), l=torch.tensor(z['gate']),
                m=torch.tensor((z['rc'][..., 0] >= 0).astype(np.float32)),
                y=torch.tensor(z['y']).long(), own=z['logits'])


class Pooled(nn.Module):
    def __init__(self, D, C, ordinal=False):
        super().__init__()
        self.ordinal = ordinal
        self.lin = nn.Linear(D, 1 if ordinal else C)
        if ordinal:
            self.sev = SeverityHead(D, C)              # thresholds and log_probs only

    def forward(self, h, l, m):
        a = torch.softmax(l.masked_fill(m == 0, -1e9), 1)
        z = self.lin((a[..., None] * h).sum(1))
        return self.sev.log_probs(F.softplus(z[:, 0])) if self.ordinal else z


class Additive(nn.Module):
    def __init__(self, D, C):
        super().__init__()
        self.lin = nn.Linear(D, C)

    def forward(self, h, l, m):
        return ((torch.sigmoid(l) * m)[..., None] * self.lin(h)).sum(1)


class Sum(nn.Module):
    """Severity or step head on the frozen bag, gate = sigmoid of the trained logits."""
    def __init__(self, D, C, kind, bias=None, mlp=False):
        super().__init__()
        self.head = StepHead(D, C) if kind == 'steps' else SeverityHead(D, C)
        self.pre = nn.Sequential(nn.Linear(D, 256), nn.ReLU()) if mlp else nn.Identity()
        if mlp:
            self.head.value = nn.Linear(256, self.head.value.out_features)
        if bias is not None:
            nn.init.constant_(self.head.value.bias, bias)

    def forward(self, h, l, m):
        return self.head(self.pre(h), l, m)[0]


def heads(D, C):
    return {'softmax': lambda: Pooled(D, C), 'severity_b-3': lambda: Sum(D, C, 'sev'),
            'severity_b0': lambda: Sum(D, C, 'sev', bias=0.0), 'severity_mlp': lambda: Sum(D, C, 'sev', mlp=True),
            'steps': lambda: Sum(D, C, 'steps'), 'additive': lambda: Additive(D, C),
            'pooled_score': lambda: Pooled(D, C, ordinal=True)}


def fit(model, tr, va, te, epochs=60, lr=1e-3, bs=256, seed=0):
    torch.manual_seed(seed)
    sev = getattr(model, 'head', None) or getattr(model, 'sev', None)
    groups = optim_groups(model, sev, None) if sev is not None else [{'params': list(model.parameters())}]
    for g in groups:
        g['lr'] = lr * g.pop('lr_mult', 1.0)
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    n = len(tr['y'])

    def predict(d):
        model.eval()
        with torch.no_grad():
            out = torch.cat([model(d['h'][i:i + 1024], d['l'][i:i + 1024], d['m'][i:i + 1024])
                             for i in range(0, len(d['y']), 1024)])
        return out.argmax(1).numpy()
    best = (-1, None)
    for ep in range(epochs):
        model.train()
        for idx in torch.randperm(n).split(bs):
            loss = F.cross_entropy(model(tr['h'][idx], tr['l'][idx], tr['m'][idx]), tr['y'][idx])
            opt.zero_grad(), loss.backward(), opt.step()
        kv = kappa(va['y'].numpy(), predict(va))
        if kv > best[0]:
            best = (kv, {'epoch': ep + 1, 'train': kappa(tr['y'].numpy(), predict(tr)), 'val': kv,
                         'test': kappa(te['y'].numpy(), predict(te)),
                         'test_pred_classes': np.bincount(predict(te), minlength=5).tolist(),
                         'test_pred': predict(te).tolist()})
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bags', required=True)
    ap.add_argument('--run', default='ddr_idx66_c16_448')
    ap.add_argument('--out')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--only')
    ap.add_argument('--lr', type=float, default=1e-3)
    a = ap.parse_args()
    tr, va, te = (load(a.bags, a.run, s) for s in ('train', 'val', 'test'))
    D, C = tr['h'].shape[-1], tr['own'].shape[-1]
    res = {'own': {s: kappa(d['y'].numpy(), d['own'].argmax(1)) for s, d in
                   (('train', tr), ('val', va), ('test', te))}}
    res['own']['test_pred'] = te['own'].argmax(1).tolist()
    res['test_y'] = te['y'].tolist()
    print('own', {k: v for k, v in res['own'].items() if k != 'test_pred'}, flush=True)
    for name, mk in heads(D, C).items():
        if a.only and name not in a.only.split(','):
            continue
        res[name] = fit(mk(), tr, va, te, epochs=a.epochs, lr=a.lr)
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items() if k != 'test_pred'}, flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
