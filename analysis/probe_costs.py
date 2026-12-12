#!/usr/bin/env python3
"""Probe 1 (design, 2026-12-12): where IPS spends its memory and time, and
what an indexer design would cost. Random images, no data set, one GPU.

    python analysis/probe_costs.py --out DIR

A. IPS 66 training step replicated as the suite runs it (images arrive 4 at a
   time on the GPU, B = 16 images per optimiser step), memory measured at each
   stage; the result is checked against the run's recorded peaks (selection
   0.407 GB, step 0.693 GB, runs.csv of 2026-12-08). Then one change at a time:
   images moved to the GPU one at a time; gradient accumulation over single
   images; the transformer aggregator replaced by gated attention and a
   linear head.
B. Inference time and peak memory per image: IPS 66, the full image, and the
   indexer design (tiny indexer + 10 patches + gated attention), at 896, 1792
   and 3584 px.
C. Training peak of the indexer design at 896, 1792 and 3584 px (same k, r).
"""
import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_common import np, torch, device, set_seed, timed, peak_mb                 # noqa: E402
import probe_lib as L                                                                # noqa: E402
import torch.nn as nn                                                                # noqa: E402
from probe_indexer import Indexer, WIDTHS                                            # noqa: E402
from ips_suite.config.experiments import make_conf                                   # noqa: E402
from ips_suite.data.tiling import extract_patches                                    # noqa: E402
from ips_suite.evaluation.metrics import IPSLoss                                     # noqa: E402
from ips_suite.models.batching import _embed_from_store, _fill_store, _new_store     # noqa: E402
from ips_suite.models.encoder import PatchEncoder                                    # noqa: E402
from ips_suite.models.factory import build_model                                     # noqa: E402

MB = 1e6


CUDA = torch.cuda.is_available()


def alloc():
    return torch.cuda.memory_allocated() / MB if CUDA else float('nan')


def reset():
    if CUDA:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def maxmem():
    if not CUDA:
        return float('nan')
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / MB


def empty():
    if CUDA:
        torch.cuda.empty_cache()


class GatedAttentionHead(nn.Module):
    """Gated attention pooling (Ilse et al. 2018) and a linear head: the logits
    are sum_i a_i (W h_i + b), so each patch's contribution is exact."""

    def __init__(self, d_in=512, d_att=128, n_class=5):
        super().__init__()
        self.V, self.U = nn.Linear(d_in, d_att), nn.Linear(d_in, d_att)
        self.w = nn.Linear(d_att, 1)
        self.head = nn.Linear(d_in, n_class)

    def forward(self, h):                                  # h (B, k, d)
        a = torch.softmax(self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h)))[..., 0], -1)
        e = self.head(h)                                   # (B, k, C)
        return (a.unsqueeze(-1) * e).sum(1), a, e


class IndexerDesign(nn.Module):
    """The candidate design at inference and for its training step."""

    def __init__(self, widths, p=66, k=10, n_class=5):
        super().__init__()
        self.indexer = Indexer(*widths)
        self.encoder = PatchEncoder(pretrained=False)
        self.agg = GatedAttentionHead(self.encoder.out_dim, 128, n_class)
        self.p, self.k = p, k

    @torch.no_grad()
    def select(self, img):                                 # img (3, H, W)
        """k local maxima (5 x 5 cells) of the indexer map, among the cells whose
        patch, centred on the cell centre, lies inside the image."""
        s = self.indexer(img.unsqueeze(0))[0]              # (H/8, W/8)
        H, W = img.shape[1:]
        cy = torch.arange(s.shape[0], device=s.device) * 8 + 4
        cx = torch.arange(s.shape[1], device=s.device) * 8 + 4
        h = self.p // 2
        inside = (((cy >= h) & (cy + self.p - h <= H))[:, None]
                  & ((cx >= h) & (cx + self.p - h <= W))[None, :])
        loc = (s == nn.functional.max_pool2d(s[None, None], 5, 1, 2)[0, 0]) & inside
        flat = torch.where(loc, s, torch.full_like(s, -float('inf'))).flatten()
        top = flat.topk(self.k).indices
        w = s.shape[1]
        return torch.stack([top // w * 8 + 4 - h, top % w * 8 + 4 - h], 1)

    def classify(self, patches, B):                        # patches (B*k, 3, p, p)
        h = self.encoder(patches).view(B, self.k, -1)
        return self.agg(h)[0]


def ips_train_step(net, opt, crit, n_img=16, per_load=4, S=896, images_one_by_one=False,
                   accumulate=False):
    """One optimiser step of IPS as run_epoch does it. Returns stage memories (MB)."""
    out = {}
    store, labels, n = _new_store(len(net.spec.sizes)), [], 0
    reset()
    if accumulate:                                          # one image per backward
        opt.zero_grad()
        for _ in range(n_img):
            img = torch.randn(3, S, S, device=device)
            store = _new_store(len(net.spec.sizes))
            _fill_store(net, store, img, net.ips(img), 0)
            del img
            loss = crit(net.classify(_embed_from_store(net, store, 1)),
                        torch.zeros(1, dtype=torch.long, device=device)) / n_img
            loss.backward()
        opt.step()
        out['peak_step_mb'] = maxmem()
        return out
    for g in range(0, n_img, per_load):
        if images_one_by_one:
            for b in range(per_load):
                img = torch.randn(3, S, S, device=device)
                _fill_store(net, store, img, net.ips(img), n)
                labels.append(0)
                n += 1
                del img
        else:
            imgs = torch.randn(per_load, 3, S, S, device=device)
            for b in range(per_load):
                _fill_store(net, store, imgs[b], net.ips(imgs[b]), n)
                labels.append(0)
                n += 1
            del imgs
    out['peak_select_mb'] = maxmem()
    reset()
    opt.zero_grad()
    loss = crit(net.classify(_embed_from_store(net, store, n)),
                torch.tensor(labels, device=device))
    loss.backward()
    opt.step()
    out['peak_step_mb'] = maxmem()
    return out


def design_train_step(model, opt, crit, n_img=16, S=896, accumulate=False):
    """One optimiser step of the indexer design: images one at a time, k patches each."""
    reset()
    opt.zero_grad()
    groups = [[i] for i in range(n_img)] if accumulate else [list(range(n_img))]
    for grp in groups:
        pats = []
        for _ in grp:
            img = torch.randn(3, S, S, device=device)
            rc = model.select(img)
            pats.append(extract_patches(img, rc, model.p))
            del img
        logits = model.classify(torch.cat(pats), len(grp))
        loss = crit(logits, torch.zeros(len(grp), dtype=torch.long, device=device)) * len(grp) / n_img
        loss.backward()
    opt.step()
    return maxmem()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--smoke', action='store_true', help="CPU test: 4 images, 896 px only")
    a = ap.parse_args()
    n_img = 4 if a.smoke else 16
    sizes = (896,) if a.smoke else (896, 1792, 3584)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not CUDA and not a.smoke:
        sys.exit("probe_costs needs a GPU (or --smoke)")
    set_seed(0)
    crit = IPSLoss()
    res = {'gpu': torch.cuda.get_device_name(0) if CUDA else 'cpu', 'torch': torch.__version__,
           'recorded_ips66': {'peak_select_mb': 407.4, 'peak_step_mb': 693.1,
                              'infer_peak_mb': 433.8, 'infer_ms_img': 42.9,
                              'source': 'focus-v3 results/2026-12-08_aggregate/runs.csv'}}

    # ---------------------------------------------------------------- A
    conf = make_conf('ddr_ips66', 42)
    A = {}
    for variant, kw in [('as_run', {}), ('images_one_by_one', {'images_one_by_one': True}),
                        ('accumulate_single_images', {'accumulate': True})]:
        empty()
        base = alloc()
        net = build_model(conf, device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-6, weight_decay=conf.wd)
        row = {'weights_mb': alloc() - base,
               'params': int(sum(q.numel() for q in net.parameters())),
               'params_aggregator': int(sum(q.numel() for q in net.transf.parameters()))}
        ips_train_step(net, opt, crit, n_img=n_img, **kw)                  # creates the AdamW states
        row['weights_grads_adam_mb'] = alloc() - base
        row.update(ips_train_step(net, opt, crit, n_img=n_img, **kw))
        row = {k: (v - base if k.startswith('peak') else v) for k, v in row.items()}
        A[variant] = row
        del net, opt
        print('A', variant, row, flush=True)
    res['A_ips66_training'] = A

    A2 = {}
    for widths_name in ('S', 'M'):
        for acc in (False, True):
            empty()
            base = alloc()
            model = IndexerDesign(WIDTHS[widths_name]).to(device)
            opt = torch.optim.AdamW([q for n_, q in model.named_parameters()
                                     if not n_.startswith('indexer')], lr=1e-6, weight_decay=0.1)
            design_train_step(model, opt, crit, n_img=n_img, accumulate=acc)
            peak = design_train_step(model, opt, crit, n_img=n_img, accumulate=acc) - base
            A2[f'{widths_name}_accumulate_{acc}'] = {
                'peak_step_mb': peak,
                'params': int(sum(q.numel() for q in model.parameters())),
                'params_aggregator': int(sum(q.numel() for q in model.agg.parameters()))}
            print('A2', widths_name, acc, A2[f'{widths_name}_accumulate_{acc}'], flush=True)
            del model, opt
    res['A_design_training_896'] = A2

    # ---------------------------------------------------------------- B
    B = {}
    for S in sizes:
        row = {}
        img = torch.randn(3, S, S, device=device)
        if True:
            c = copy.deepcopy(make_conf('ddr_ips66', 42))
            c.img_size = S
            net = build_model(c, device).eval()

            def ips_infer():
                with torch.no_grad():
                    store = _new_store(1)
                    _fill_store(net, store, img, net.ips(img), 0)
                    net.classify(_embed_from_store(net, store, 1))
            row['ips66_ms'] = timed(ips_infer, 2, 10)
            row['ips66_peak_mb'] = peak_mb(ips_infer)
            del net
            cb = copy.deepcopy(make_conf('ddr_base896', 42))
            cb.img_size, cb.baseline_size = S, S
            base_net = build_model(cb, device).eval()

            def base_infer():
                with torch.no_grad():
                    base_net(img.unsqueeze(0))
            row['full_image_ms'] = timed(base_infer, 2, 10)
            row['full_image_peak_mb'] = peak_mb(base_infer)
            del base_net
        for wn in ('S', 'M', 'L'):
            model = IndexerDesign(WIDTHS[wn]).to(device).eval()

            def design_infer():
                with torch.no_grad():
                    rc = model.select(img)
                    model.classify(extract_patches(img, rc, model.p), 1)
            row[f'design_{wn}_ms'] = timed(design_infer, 3, 10)
            row[f'design_{wn}_indexer_ms'] = timed(lambda: model.select(img), 3, 10)
            row[f'design_{wn}_peak_mb'] = peak_mb(design_infer)
            del model
        B[S] = row
        del img
        empty()
        print('B', S, row, flush=True)
    res['B_inference_per_image'] = B

    # ---------------------------------------------------------------- C
    C = {}
    for S in sizes:
        empty()
        base = alloc()
        model = IndexerDesign(WIDTHS['M']).to(device)
        opt = torch.optim.AdamW([q for n_, q in model.named_parameters()
                                 if not n_.startswith('indexer')], lr=1e-6)
        design_train_step(model, opt, crit, n_img=n_img, S=S, accumulate=True)
        C[S] = {'peak_step_mb_accumulate': design_train_step(model, opt, crit, n_img=n_img, S=S, accumulate=True) - base,
                'peak_step_mb_batch16': design_train_step(model, opt, crit, n_img=n_img, S=S) - base}
        print('C', S, C[S], flush=True)
        del model, opt
    res['C_design_training_by_size'] = C
    (out / 'summary.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
