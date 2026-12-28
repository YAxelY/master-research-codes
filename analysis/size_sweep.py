#!/usr/bin/env python3
"""Memory and time against input size (paper plan 2027-ddr-indexer, item 4; objective O1).

    python analysis/size_sweep.py --out DIR [--sizes 448,896,1344,1792,2688] [--reps 6] [--batches 16,1] [--models a,b]

Random images, untrained weights: costs only. The models, as trained in the
suite at 448 px, with only the image size changed:
  full   ResNet-18 on the whole image (ddr_base448: baseline_size = image size)
  ips66  IPS, patches of 66 px, M = 10, I = 128 (ddr_ips66_448)
  c16    tiny indexer, cell 16 px, top 10 patches of 66 px (ddr_idx66_c16_448)
  c16t   the same, tiled indexer: tiles of 256 px, distillation on windows
         (ddr_idx66_c16_448_t256, design 2026-12-28_tiled-indexer)
  *_lazy the image stays on the CPU; only tiles, windows and patches reach the GPU
For each size and batch: one training step (B images; the patch models select
image by image, then one step on the B bags, as in training) and inference on
one image. Peaks per phase, GPU memory allocated by PyTorch (weights, optimiser
state and the images on the GPU included). A run that does not fit is
recorded with its error (out of memory is a result).
Without _lazy, the patch models hold the whole image on the GPU (eager
loading), as trained; the plain indexer also reads it in one pass, so its own
memory grows with the image (sweep of 2026-12-28_0808); the tiled one does not.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_common import torch                                                  # noqa: E402
from ips_suite.config.environment import CUDA, Struct                           # noqa: E402
from ips_suite.config.experiments import REGISTRY                               # noqa: E402
from ips_suite.evaluation.benchmark import _bench_one                           # noqa: E402

MODELS = {'full': 'ddr_base448', 'ips66': 'ddr_ips66_448', 'c16': 'ddr_idx66_c16_448',
          'c16t': 'ddr_idx66_c16_448_t256', 'ips66_lazy': 'ddr_ips66_448', 'c16t_lazy': 'ddr_idx66_c16_448_t256'}


def conf_at(model, size, B):
    d = dict(REGISTRY[MODELS[model]][0], img_size=size, B=B, B_seq=min(B, 4))
    if model == 'full':
        d['baseline_size'] = size
    if model.startswith('c16'):
        d['idx_warmup_epochs'] = 0          # the indexer selects from the first step
    if model.endswith('_lazy'):
        d['loading'] = 'lazy'
    return Struct(**d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--sizes', default='448,896,1344,1792,2688')
    ap.add_argument('--batches', default='16,1')
    ap.add_argument('--reps', type=int, default=6)
    ap.add_argument('--models', default=','.join(MODELS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if CUDA else 'cpu'
    rows = []
    for B in map(int, a.batches.split(',')):
        for size in map(int, a.sizes.split(',')):
            for model in a.models.split(','):
                tag = f'{model}_{size}_B{B}'
                try:
                    r = _bench_one(tag, conf_at(model, size, B), n_rep=a.reps)
                    r.update(name=model, size=size, gpu=gpu)
                    print(tag, {k: r[k] for k in r if k.startswith(('peak_', 'ms_'))}, flush=True)
                except Exception as exc:                 # out of memory is a result
                    r = dict(tag=tag, name=model, size=size, B=B, gpu=gpu, error=repr(exc)[:300])
                    print(tag, 'FAILED', r['error'], flush=True)
                    if CUDA:
                        torch.cuda.empty_cache()
                rows.append(r)
                (out / 'size_sweep.json').write_text(json.dumps(rows, indent=1, default=float))
    print('saved', out / 'size_sweep.json', len(rows), 'rows')


if __name__ == '__main__':
    main()
