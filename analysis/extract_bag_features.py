#!/usr/bin/env python3
"""Frozen-feature check (design 2026-12-22_indexer-summary, follow-up of 2026-12-23).

    python analysis/extract_bag_features.py --artifacts DIR --out DIR --runs a[,b] [--splits train,val,test]

For every image of the splits (no augmentation), the trained model's bag as it
classifies it: the embeddings of the kept patches (M_bag, D), the attention
logits of its aggregator (M_bag), its own logits, the label and the positions.
Heads are then fitted on these frozen features on CPU (analysis/fit_frozen_heads.py):
if the severity head fits them as well as the softmax head, its failure on the
patch models comes from training, not from what a sum of patches can express.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_common import np, torch, device, load_trained, dataset              # noqa: E402
from ips_suite.models.batching import _embed_single                            # noqa: E402


@torch.no_grad()
def bag_features(net, img):
    """(emb (M_bag, D), attention logits (M_bag,), logits (C,), top-left corners (M_bag, 2), -1 = empty)."""
    keep = net.ips(img)
    emb = _embed_single(net, img, keep)
    gate = net.transf.get_logits(emb)[0]
    logits = net.classify(emb)[0]
    rc = -np.ones((net.M_bag, 2), np.int32)
    rc[:keep.shape[0]] = keep[:, 1:].cpu().numpy()
    return emb[0].float().cpu().numpy(), gate.float().cpu().numpy(), logits.float().cpu().numpy(), rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifacts', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--splits', default='train,val,test')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.runs.split(','):
        conf, net = load_trained(name, a.seed, a.artifacts)
        net.eval()
        for split in a.splits.split(','):
            ds = dataset(conf, split)
            E, G, L, R, Y, I = [], [], [], [], [], []
            t0 = time.time()
            for i in range(len(ds)):
                img, y = ds[i][0], ds.items[i][1]
                e, g, lo, rc = bag_features(net, img.to(device))
                E.append(e.astype(np.float16)), G.append(g), L.append(lo), R.append(rc)
                Y.append(int(y)), I.append(ds.items[i][0].stem)
                if i % 1000 == 0:
                    print(name, split, i, len(ds), f'{time.time() - t0:.0f}s', flush=True)
            np.savez_compressed(out / f'{name}_s{a.seed}_{split}_bags.npz', emb=np.stack(E), gate=np.stack(G),
                                logits=np.stack(L), rc=np.stack(R), y=np.array(Y), ids=np.array(I))
            print(name, split, 'saved', len(Y), flush=True)


if __name__ == '__main__':
    main()
