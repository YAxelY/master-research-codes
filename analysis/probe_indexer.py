#!/usr/bin/env python3
"""Probe 3 (design, 2026-12-12): can a tiny network learn where a trained IPS
model looks?

    python analysis/probe_indexer.py --artifacts DIR --out DIR [--run ddr_ips66]

Teacher: the attention logit of the trained IPS model for every patch of p px
whose corner lies on a grid of 16 px (52 x 52 positions at 896 px). Students:
tiny fully convolutional networks on the full-resolution image (three widths),
trained to match the teacher's distribution over positions (KL divergence, as
the lightning indexer of DeepSeek-V3.2 is trained on the main attention).
Train: a random subset of the training split; evaluation: a random subset of the
validation split, plus its annotated images for the lesion hits. The test split
is not used.

Reported per student: FLOPs and time per image (896, 1792, 3584 px), recall of
the teacher's 10 best separated positions, rank correlation, and what the
trained IPS model scores (kappa) when it is given the student's 10 positions,
against its own selection, the teacher's 10 best free positions and random ones.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_common import np, torch, device, set_seed, load_trained, dataset, predict, patch_logits, timed, peak_mb  # noqa: E402
import probe_lib as L                                                                         # noqa: E402
import torch.nn as nn                                                                         # noqa: E402
import torch.nn.functional as F                                                               # noqa: E402
from ips_suite.evaluation.localisation import _ddr_lesion_index, _lesion_masks                 # noqa: E402

WIDTHS = {'S': (8, 16, 32), 'M': (16, 32, 64), 'L': (32, 64, 128)}
STRIDE_T = 16       # grid of the teacher positions
STRIDE_S = 8        # output stride of the students


class Indexer(nn.Module):
    """3 strided convolutions (stride 8) and 2 dilated ones: receptive field
    111 px, more than a 66 px patch. One score per 8 x 8 cell."""

    def __init__(self, c1, c2, c3, n_in=3):
        super().__init__()

        def block(i, o, s=1, d=1):
            return [nn.Conv2d(i, o, 3, s, padding=d, dilation=d, bias=False),
                    nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
        self.body = nn.Sequential(*block(n_in, c1, 2), *block(c1, c2, 2), *block(c2, c3, 2),
                                  *block(c3, c3, 1, 2), *block(c3, c3, 1, 4),
                                  nn.Conv2d(c3, 1, 1))

    def forward(self, x):
        return self.body(x)[:, 0]


def receptive_field(net, size=257, n=3):
    """Measured: extent (px) of the input pixels that change the central
    output cell, over n random images (random, so that ReLUs are active)."""
    net.eval()
    seen = torch.zeros(size, size, dtype=torch.bool)
    for k in range(n):
        x = torch.randn(1, 3, size, size, generator=torch.Generator().manual_seed(k)).requires_grad_()
        y = net(x)
        y[0, y.shape[1] // 2, y.shape[2] // 2].backward()
        seen |= x.grad.abs().sum(1)[0] > 0
    g = seen.nonzero()
    return int(g[:, 0].max() - g[:, 0].min() + 1)


def centre_cells(positions, p):
    """Index of the student cell that holds the centre of each patch."""
    return (positions + p // 2) // STRIDE_S


def student_scores(st, x_norm, cells):
    out = st(x_norm)                                     # (B, h, w)
    return out[:, cells[:, 0], cells[:, 1]]              # (B, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifacts', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--run', default='ddr_ips66')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--n-train', type=int, default=1200)
    ap.add_argument('--n-val', type=int, default=500)
    ap.add_argument('--epochs', type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)

    conf, net = load_trained(a.run, a.seed, a.artifacts)
    p, S, M = net.spec.sizes[0], conf.img_size, conf.M
    pos = L.dense_positions(S, p, STRIDE_T)
    cells = torch.as_tensor(centre_cells(pos, p), device=device)
    g = int(round(np.sqrt(len(pos))))           # positions per side
    ds_tr, ds_va = dataset(conf, 'train'), dataset(conf, 'val')
    rng = np.random.default_rng(a.seed)
    tr_idx = rng.choice(len(ds_tr), min(a.n_train, len(ds_tr)), replace=False)
    les_index = _ddr_lesion_index(conf)
    annotated = [i for i in range(len(ds_va)) if _lesion_masks(ds_va, conf, i, les_index)]
    va_idx = np.unique(np.concatenate([rng.choice(len(ds_va), min(a.n_val, len(ds_va)),
                                                  replace=False), annotated])).astype(int)
    norm_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    norm_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def load(ds, idx):
        """uint8 images in memory (raw cache of the data set) and teacher maps."""
        imgs, maps, t0 = [], [], time.perf_counter()
        for n, i in enumerate(idx):
            raw = torch.from_numpy(np.array(ds._raw(int(i)))).permute(2, 0, 1)
            imgs.append(raw)
            x = (raw.to(device).float().div(255).unsqueeze(0) - norm_mean) / norm_std
            maps.append(patch_logits(net, x[0], pos, p))
            if n % 200 == 0:
                print(f"  teacher {n}/{len(idx)}  {time.perf_counter() - t0:.0f}s", flush=True)
        return imgs, np.stack(maps)

    t0 = time.perf_counter()
    tr_imgs, tr_maps = load(ds_tr, tr_idx)
    va_imgs, va_maps = load(ds_va, va_idx)
    t_teacher = (time.perf_counter() - t0) / (len(tr_idx) + len(va_idx))
    p_t = torch.softmax(torch.as_tensor(tr_maps), 1)
    summary = {'run': conf.run_name, 'patch': p, 'img_size': S, 'teacher_grid': STRIDE_T,
               'n_positions': int(len(pos)), 'n_train': int(len(tr_idx)), 'n_val': int(len(va_idx)),
               'n_val_annotated': len(annotated), 'teacher_s_per_image': t_teacher,
               'teacher_entropy_nats_mean': float(-(p_t * p_t.clamp_min(1e-12).log()).sum(1).mean()),
               'uniform_entropy_nats': float(np.log(len(pos)))}

    def norm(batch):
        return (batch.to(device).float().div(255) - norm_mean) / norm_std

    # teacher selections on validation: 10 best separated positions
    sep = p // 2
    teach_sel = [L.greedy_separated(pos, va_maps[j], M, sep) for j in range(len(va_idx))]

    def downstream(selections):
        """Kappa of the trained IPS model with the given positions, and lesion hits."""
        y, pr, hits = [], [], []
        for j, i in enumerate(va_idx):
            x = norm(va_imgs[j].unsqueeze(0))[0]
            y.append(int(ds_va.items[i][1]))
            pr.append(int(predict(net, x, selections[j]).argmax()))
            if i in annotated:
                m = _lesion_masks(ds_va, conf, i, les_index)['any']
                hits.append(L.lesion_hits(m, np.asarray(selections[j]), p))
        hits = np.asarray(hits)
        return np.asarray(y), np.asarray(pr), {'lesion_hit': float(hits[:, 0].mean()),
                                               'lesion_cover': float(np.nanmean(hits[:, 1]))}

    own = []
    for j, i in enumerate(va_idx):
        net.reseed(conf.seed + 1000)
        own.append(net.ips(norm(va_imgs[j].unsqueeze(0))[0])[:M, 1:].cpu().numpy())
    rand = [pos[L.greedy_separated(pos, rng.random(len(pos)), M, sep)] for _ in va_idx]
    ref = {}
    for name, sel in [('own', own), ('teacher_free', [pos[s] for s in teach_sel]), ('random_free', rand)]:
        y, pr, h = downstream(sel)
        ref[name] = (pr, {'kappa': L.qwk(y, pr), **h,
                          'recall_teacher_top10': float(np.mean([L.recall_at_k(pos[teach_sel[j]], np.asarray(sel[j]), sep)
                                                                 for j in range(len(va_idx))]))})
    y_va = y
    summary['reference'] = {k: v[1] for k, v in ref.items()}
    summary['reference']['teacher_free']['kappa_minus_own'] = L.paired_bootstrap(y_va, ref['teacher_free'][0], ref['own'][0], L.qwk)
    summary['reference']['random_free']['kappa_minus_own'] = L.paired_bootstrap(y_va, ref['random_free'][0], ref['own'][0], L.qwk)
    with torch.no_grad():
        x896 = norm(va_imgs[0].unsqueeze(0))[0]
        net.reseed(conf.seed + 1000)
        summary['reference']['own']['ips_select_ms'] = timed(lambda: net.ips(x896), 2, 10)

    results = {}
    for wname, widths in WIDTHS.items():
        set_seed(a.seed)
        st = Indexer(*widths).to(device)
        res = {'widths': widths, 'params': int(sum(q.numel() for q in st.parameters())),
               'receptive_field_px': receptive_field(Indexer(*widths))}
        opt = torch.optim.AdamW(st.parameters(), lr=1e-3, weight_decay=1e-4)
        steps = a.epochs * int(np.ceil(len(tr_idx) / 8))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
        st.train()
        t0, losses = time.perf_counter(), []
        for ep in range(a.epochs):
            order = rng.permutation(len(tr_idx))
            for b in range(0, len(order), 8):
                j = order[b:b + 8]
                x = norm(torch.stack([tr_imgs[k] for k in j]))
                if rng.random() < 0.5:                       # flips: positions flip too
                    x = x.flip(-1)
                    tgt = p_t[j].view(len(j), g, g).flip(-1).reshape(len(j), -1)
                else:
                    tgt = p_t[j]
                q = F.log_softmax(student_scores(st, x, cells), 1)
                loss = F.kl_div(q, tgt.to(device), reduction='batchmean')
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                losses.append(float(loss))
            print(f"  {wname} epoch {ep + 1}: KL {np.mean(losses[-len(order) // 8:]):.4f}", flush=True)
        res['train_s'] = time.perf_counter() - t0
        res['train_kl_last_epoch'] = float(np.mean(losses[-int(np.ceil(len(tr_idx) / 8)):]))
        st.eval()
        sels, rec, rho, kls = [], [], [], []
        with torch.no_grad():
            for j in range(len(va_idx)):
                s = student_scores(st, norm(va_imgs[j].unsqueeze(0)), cells)[0].float().cpu().numpy()
                sel = L.greedy_separated(pos, s, M, sep)
                sels.append(pos[sel])
                rec.append(L.recall_at_k(pos[teach_sel[j]], pos[sel], sep))
                rs, rt = np.argsort(np.argsort(s)), np.argsort(np.argsort(va_maps[j]))
                rho.append(float(np.corrcoef(rs, rt)[0, 1]))
                lt = torch.log_softmax(torch.as_tensor(va_maps[j]), 0)
                kls.append(float((lt.exp() * (lt - torch.log_softmax(torch.as_tensor(s), 0))).sum()))
        y, pr, h = downstream(sels)
        res.update({'val_kl': float(np.mean(kls)), 'recall_teacher_top10': float(np.mean(rec)),
                    'spearman': float(np.mean(rho)), 'kappa': L.qwk(y, pr), **h,
                    'kappa_minus_own': L.paired_bootstrap(y, pr, ref['own'][0], L.qwk),
                    'kappa_minus_teacher_free': L.paired_bootstrap(y, pr, ref['teacher_free'][0], L.qwk)})
        try:
            from torch.utils.flop_counter import FlopCounterMode
            with torch.no_grad(), FlopCounterMode(display=False) as fc:
                st(torch.zeros(1, 3, S, S, device=device))
            res['gflops_896'] = fc.get_total_flops() / 1e9
        except Exception as exc:
            res['gflops_error'] = repr(exc)
        for size in (896, 1792, 3584):
            x = torch.zeros(1, 3, size, size, device=device)
            with torch.no_grad():
                res[f'ms_{size}'] = timed(lambda: st(x), 3, 10)
                res[f'peak_mb_{size}'] = peak_mb(lambda: st(x))
        torch.save(st.state_dict(), out / f'indexer_{wname}.pt')
        results[wname] = res
        print(wname, json.dumps(res, indent=1), flush=True)
    summary['students'] = results
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
