#!/usr/bin/env python3
"""Probe 4 (design v3, 2026-12-12; part C, fair costs, 2026-12-14): costs of SupportNet, and whether its
support finds planted lesions. No data set, one GPU.

    python analysis/probe_support.py --out DIR [--part costs|synth|fair|all] [--smoke]

C. Fair costs (added 2026-12-14 after an audit: part A measured SupportNet's
   training peak above its weights and optimiser state, while probe_costs
   counted them for IPS). See part_fair.

A. Costs, random images, random weights.
   A1. Memory against the number of windows W at 896 px (W forced by the time
       guard on a wide support): the training step should stop growing once
       W exceeds one chunk (enc_chunk = 16).
   A2. At 896, 1792, 3584 px, with beta calibrated so that each image keeps
       about 16 windows (the support size is learned; random weights do not
       tell it): training step peak (16 images, given one at a time from the
       CPU), inference time and peak with every window and with the stopping
       rule. IPS 66 and the full image measured in the same session.
B. Synthetic check (design R1). Version 5 (2026-12-14, --synth-set hier):
   coarse-to-fine selection with exact pruning (design §3c): the null-entry
   model with flat selection against hier_block = 4, hier_bound = 1 and 0.1,
   same training. Then, with each trained model's weights, selection time and
   share of cells given a fine score on synthetic images of 512, 2048 and 3584 px
   (8 images each; spots keep their size, so larger images are sparser).
   Version 3 (2026-12-14, --synth-set explore):
   exploration noise (design §8b S1) on the model with the null entry:
   no noise (reference, same session), eps 0.3 and 1.0 with one draw per
   window, eps 0.3 with one draw per cell; noise decreasing to 0 at 80 % of
   the epochs. Main measure: spot_in_window and spot recall on the test set
   (version 1: the learned support found 4 % of the spots).
   Version 2 Version 2 (2026-12-14): the model with and
   without the null entry (the frozen-scorer control was run in version 1);
   added measures: spot inside a window, distance from each spot to the
   support, accuracy with every window's evidence replaced by the mean
   (content-blind: what the weights alone carry), and the class from the
   number of windows alone.
   Version 1 text: Images of 512 px: smooth background and pixel
   noise; class = number of planted spots (0 to 4, Gaussian, radius 3 to 5 px);
   0 to 3 rings of the same size and contrast as distractors. SupportNet as
   ddr_sup64 (cells of 8, windows of 64 px) trained 12 epochs on 2000 images,
   tested on 500. Control: the same with the scorer frozen at its initial
   weights (it still keeps a support, but never learns where).
   Measured on the test images: accuracy, quadratic kappa; spot recall (share
   of spots with a support cell on them), ring recall, support precision
   (share of support cells on a spot); windows per image by class; windows
   needed by the stopping rule.
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_common import np, torch, device, set_seed, timed, peak_mb                 # noqa: E402
from ips_suite.config.experiments import make_conf                                   # noqa: E402
from ips_suite.evaluation.metrics import IPSLoss                                     # noqa: E402
from ips_suite.models.batching import _embed_from_store, _fill_store, _new_store     # noqa: E402
from ips_suite.models.factory import build_model                                     # noqa: E402
from ips_suite.training.schedule import adjust_learning_rate                          # noqa: E402

MB = 1e6
CUDA = torch.cuda.is_available()


def reset():
    if CUDA:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def maxmem():
    if not CUDA:
        return float('nan')
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / MB


def alloc():
    return torch.cuda.memory_allocated() / MB if CUDA else float('nan')


def sup_conf(S, **kw):
    c = copy.deepcopy(make_conf('ddr_sup64', 42))
    c.img_size = S
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def calibrate_beta(net, S, target=16, n_img=2):
    """log beta such that random images keep about `target` windows."""
    lo, hi = math.log(1.0), math.log(1e6)
    imgs = [torch.randn(3, S, S) for _ in range(n_img)]
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        net.log_beta.data.fill_(mid)
        w = np.mean([len(net.select(x).win_rc) for x in imgs])
        if w > target:
            lo = mid                    # larger beta: sharper scores, fewer cells
        else:
            hi = mid
    net.log_beta.data.fill_(0.5 * (lo + hi))
    return float(np.mean([len(net.select(x).win_rc) for x in imgs]))


def sup_train_peak(net, opt, crit, S, n_img):
    """One optimiser step on n_img images held on the CPU (the model moves
    what it needs). Returns the peak (MB) above what was allocated before."""
    imgs = torch.randn(n_img, 3, S, S)
    lab = torch.zeros(n_img, dtype=torch.long, device=device)
    reset()
    base = alloc()
    opt.zero_grad()
    net.step(imgs, lab, crit, train=True)
    opt.step()
    return maxmem() - base


# ===================================================================== A
def part_costs(sizes, n_img, res):
    crit = IPSLoss()
    # A1: memory against W at 896
    A1 = {}
    for W in ((4, 16) if not CUDA else (4, 8, 16, 32, 64)):
        net = build_model(sup_conf(896, max_windows=W, beta_init=1.0), device).train()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-6, weight_decay=0.1)
        sup_train_peak(net, opt, crit, 896, 2)                       # AdamW states
        A1[W] = {'peak_step_mb': sup_train_peak(net, opt, crit, 896, n_img),
                 'windows_mean': net.pop_log().get('windows_mean')}
        print('A1', W, A1[W], flush=True)
        del net, opt
    res['A1_memory_by_windows_896'] = A1

    # A2: by image size
    A2 = {}
    for S in sizes:
        row = {}
        net = build_model(sup_conf(S, max_windows=None), device)
        net.eval()
        row['windows_calibrated'] = calibrate_beta(net, S)
        row['beta'] = float(net.log_beta.exp())
        net.train()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-6, weight_decay=0.1)
        sup_train_peak(net, opt, crit, S, 2)
        row['sup_train_peak_mb'] = sup_train_peak(net, opt, crit, S, n_img)
        lg = net.pop_log()
        row['sup_train_windows_mean'] = lg.get('windows_mean')
        del opt
        net.eval()
        img = torch.randn(3, S, S, device=device)

        def sup_full():
            with torch.no_grad():
                net.forward_one(img)
        row['sup_ms'] = timed(sup_full, 2, 10)
        row['sup_peak_mb'] = peak_mb(sup_full)
        row['sup_fast_ms'] = timed(lambda: net.predict_fast(img), 2, 10)
        row['sup_fast_windows'] = net.predict_fast(img)[1]
        row['sup_select_ms'] = timed(lambda: net.select(img), 2, 10)
        del net
        if CUDA:
            c = copy.deepcopy(make_conf('ddr_ips66', 42))
            c.img_size = S
            ips = build_model(c, device).eval()

            def ips_infer():
                with torch.no_grad():
                    st = _new_store(1)
                    _fill_store(ips, st, img, ips.ips(img), 0)
                    ips.classify(_embed_from_store(ips, st, 1))
            row['ips66_ms'] = timed(ips_infer, 2, 10)
            row['ips66_peak_mb'] = peak_mb(ips_infer)
            del ips
            cb = copy.deepcopy(make_conf('ddr_base896', 42))
            cb.img_size, cb.baseline_size = S, S
            base = build_model(cb, device).eval()

            def base_infer():
                with torch.no_grad():
                    base(img.unsqueeze(0))
            row['full_image_ms'] = timed(base_infer, 2, 10)
            row['full_image_peak_mb'] = peak_mb(base_infer)
            del base
        del img
        reset()
        A2[S] = row
        print('A2', S, row, flush=True)
    res['A2_by_image_size'] = A2


# ===================================================================== C
def ips_step_accum(net, opt, crit, S, n_img):
    """One optimiser step of IPS over n_img images, each kept on the CPU (lazy
    loading) and back-propagated alone (gradient accumulation): the same
    image feeding as SupportNet.step, a generic trick applied to IPS too."""
    lab = torch.zeros(1, dtype=torch.long, device=device)
    opt.zero_grad()
    for _ in range(n_img):
        img = torch.randn(3, S, S)
        st = _new_store(1)
        _fill_store(net, st, img, net.ips(img), 0)
        (crit(net.classify(_embed_from_store(net, st, 1)), lab) / n_img).backward()
    opt.step()


def part_fair(sizes, n_img, res):
    """Same accounting for every model: peak of ALL allocated GPU memory
    (weights, gradients, AdamW state, activations, images) from an empty GPU;
    same feeding: images on the CPU, one at a time for IPS, a CPU batch for
    SupportNet (which copies crops only). Inference: one image on the CPU,
    IPS with its training group size I = 128 and with every candidate in one
    group (I = N, its fastest exact setting)."""
    crit = IPSLoss()
    out = {}
    for S in sizes:
        row = {}
        for name in ('ips66_orig', 'ips66_suite', 'sup64'):
            reset()
            base0 = alloc()
            if name.startswith('ips'):
                c = copy.deepcopy(make_conf('ddr_ips66_orig' if name == 'ips66_orig' else 'ddr_ips66', 42))
                c.img_size, c.loading = S, 'lazy'
                net = build_model(c, device).train()
                opt = torch.optim.AdamW(net.parameters(), lr=1e-6, weight_decay=0.1)
                step = lambda: ips_step_accum(net, opt, crit, S, n_img)          # noqa: E731
            else:
                net = build_model(sup_conf(S, max_windows=None), device).eval()
                row['sup64_windows_calibrated'] = calibrate_beta(net, S)
                net.train()
                opt = torch.optim.AdamW(net.parameters(), lr=1e-6, weight_decay=0.1)
                lab = torch.zeros(n_img, dtype=torch.long, device=device)
                step = lambda: (opt.zero_grad(), net.step(torch.randn(n_img, 3, S, S), lab, crit, True),  # noqa: E731
                                opt.step())
            step()                                          # creates the AdamW state
            row[f'{name}_static_mb'] = alloc() - base0      # weights, gradients, AdamW
            reset()
            step()
            row[f'{name}_train_peak_mb'] = maxmem() - base0
            row[f'{name}_train_step_ms'] = timed(step, 0, 2) / n_img
            net.eval()
            img = torch.randn(3, S, S)
            if name.startswith('ips'):
                def infer():
                    with torch.no_grad():
                        st = _new_store(1)
                        _fill_store(net, st, img, net.ips(img), 0)
                        net.classify(_embed_from_store(net, st, 1))
                for I in (128, int(net.spec.N)):
                    net.I = I
                    row[f'{name}_infer_ms_I{"N" if I == net.spec.N else I}'] = timed(infer, 2, 10)
                    row[f'{name}_infer_peak_mb_I{"N" if I == net.spec.N else I}'] = peak_mb(infer) - base0
            else:
                row['sup64_infer_ms'] = timed(lambda: net.forward_one(img), 2, 10)
                row['sup64_infer_peak_mb'] = peak_mb(lambda: net.forward_one(img)) - base0
                row['sup64_fast_ms'] = timed(lambda: net.predict_fast(img), 2, 10)
            del net, opt
            reset()
        out[S] = row
        print('C', S, row, flush=True)
    res['C_fair_costs'] = out


# ===================================================================== B
def synth_image(rng, S=512):
    """(S, S) float image (one channel, see rgb), class, spots, rings."""
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    low = rng.normal(0, 1, (8, 8)).astype(np.float32)
    bg = np.kron(low, np.ones((S // 8, S // 8), np.float32))
    k = np.ones(S // 8, np.float32) / (S // 8)                      # box blur: smooth background
    bg = np.apply_along_axis(lambda r: np.convolve(r, k, 'same'), 0, bg)
    bg = np.apply_along_axis(lambda r: np.convolve(r, k, 'same'), 1, bg)
    img = 0.5 * bg + 0.3 * rng.normal(0, 1, (S, S)).astype(np.float32)
    n_spot, n_ring = int(rng.integers(0, 5)), int(rng.integers(0, 4))
    centres = []

    def place():
        for _ in range(100):
            c = rng.integers(24, S - 24, 2)
            if all(np.abs(c - d).max() > 40 for d in centres):
                centres.append(c)
                return c
        c = rng.integers(24, S - 24, 2)
        centres.append(c)
        return c
    spots, rings = [], []
    for _ in range(n_spot):
        cy, cx = place()
        r = rng.uniform(3, 5)
        img += 2.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
        spots.append((int(cy), int(cx), r))
    for _ in range(n_ring):
        cy, cx = place()
        r = rng.uniform(3, 5)
        d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        img += 2.0 * np.exp(-((d - r) ** 2) / 2.0)
        rings.append((int(cy), int(cx), r))
    return torch.from_numpy(img.astype(np.float32)), n_spot, spots, rings


def rgb(x):
    """(S, S) -> (3, S, S): the three channels differ only by a factor."""
    return torch.stack([x, 0.8 * x, 0.6 * x])


def qwk(y, p, n=5):
    O = np.zeros((n, n))
    for a, b in zip(y, p):
        O[a, b] += 1
    w = np.array([[(i - j) ** 2 for j in range(n)] for i in range(n)]) / (n - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1)
    return float(1 - (w * O).sum() / max((w * E).sum(), 1e-12))


def train_synth(freeze_scorer, data_tr, data_te, epochs, seed=0, log=print, null_cell=False,
                **extra):
    set_seed(seed)
    conf = sup_conf(512, null_cell=null_cell, n_epoch=epochs, **extra)
    conf.pad_value = [0.0, 0.0, 0.0]
    net = build_model(conf, device)
    params = [p for n, p in net.named_parameters()
              if not (freeze_scorer and (n.startswith('scorer') or n == 'log_beta'))]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.1)
    crit = IPSLoss()
    B = 16
    hist = []
    n_step_epoch, it = -(-len(data_tr) // B), 0
    for ep in range(epochs):
        net.train()
        net.reseed(seed * 1000 + ep)
        net.set_epoch(ep)
        perm = np.random.default_rng(seed + ep).permutation(len(data_tr))
        tot, t0 = 0.0, time.perf_counter()
        for s in range(0, len(perm), B):
            idx = perm[s:s + B]
            imgs = torch.stack([rgb(data_tr[i][0]) for i in idx])
            lab = torch.tensor([data_tr[i][1] for i in idx], device=device)
            opt.zero_grad()
            it += 1
            # the suite's schedule (original IPS code): warm-up over 20 % of the
            # epochs (10 of 50 in the suite), then cosine to 0.1 % of the peak
            adjust_learning_rate(0.2 * epochs, epochs, 1e-4, opt, n_step_epoch, it)
            _, loss = net.step(imgs, lab, crit, train=True)
            if freeze_scorer:
                net.scorer.zero_grad(set_to_none=True)
                net.log_beta.grad = None
            opt.step()
            tot += float(loss) * len(idx)
        lg = net.pop_log()
        ev = eval_synth(net, data_te[:200])
        hist.append({'epoch': ep + 1, 'loss': tot / len(perm), 's': time.perf_counter() - t0,
                     'train_windows_mean': lg.get('windows_mean'), 'capped': lg.get('capped_images'),
                     'beta': lg.get('beta'), 'null_weight_mean': lg.get('null_weight_mean'),
                     'no_window_images': lg.get('no_window_images'),
                     'probe_images': lg.get('probe_images'), 'mass_mean': lg.get('mass_mean'),
                     'cost_scores_mean': lg.get('cost_scores_mean'),
                     'vote_total_mean': lg.get('vote_total_mean'),
                     'explored_share': lg.get('explored_share_mean'), 'perturb_eps': lg.get('perturb_eps'), **{f'val_{k}': v for k, v in ev.items()
                                                 if not isinstance(v, dict)}})
        log(f"  {'frozen' if freeze_scorer else 'learned'}{' null' if null_cell else ''} {extra} ep {ep + 1}: {hist[-1]}")
    return net, hist


@torch.no_grad()
def eval_synth(net, data):
    net.eval()
    crit = IPSLoss()
    y, p, sr, rr, prec, wins, need = [], [], [], [], [], {}, {}
    swin, dist, nulls, blind_rows, counts = [], [], {}, [], []
    cs, P = net.cell, net.p
    for s in range(0, len(data), 16):
        chunk = data[s:s + 16]
        imgs = torch.stack([rgb(d[0]) for d in chunk])
        lab = torch.tensor([d[1] for d in chunk], device=device)
        logits, _ = net.step(imgs, lab, crit, train=False)
        for d, lg, rec in zip(chunk, logits, net.last):
            y.append(d[1])
            p.append(int(lg.argmax()))
            cells = rec.sel.rc * cs + cs // 2                          # cell centres, px
            near = lambda c, r: (np.abs(cells - np.array(c)).max(1) <= r + cs // 2)  # noqa: E731
            on_spot = np.zeros(len(cells), bool)
            for cy, cx, r in d[2]:
                h = near((cy, cx), r)
                sr.append(float(h.any()))
                on_spot |= h
            for cy, cx, r in d[3]:
                rr.append(float(near((cy, cx), r).any()))
            wpx = rec.sel.win_rc * cs                                     # window top-left, px
            for cy, cx, r in d[2]:
                # the spot centre lies inside some window; distance to the support
                swin.append(float(bool(((wpx[:, 0] <= cy) & (cy < wpx[:, 0] + P)
                                        & (wpx[:, 1] <= cx) & (cx < wpx[:, 1] + P)).any())))
                dist.append(float(np.abs(cells - np.array((cy, cx))).max(1).min())
                            if len(cells) else float('nan'))
            nulls.setdefault(d[1], []).append(rec.sel.a_null)
            counts.append(len(rec.sel.win_rc))
            blind_rows.append((rec, d[1]))
            prec.append(float(on_spot.mean()) if len(cells) else 0.0)
            wins.setdefault(d[1], []).append(len(rec.sel.win_rc))
            need.setdefault(d[1], []).append(rec.needed)
    y, p = np.array(y), np.array(p)
    # content-blind: every window's evidence replaced by the mean window
    # evidence over the set; what is left of the logits comes from the weights
    allc = [rec.contrib for rec, _ in blind_rows if len(rec.sel.A)]
    fbar = (torch.cat([c / torch.as_tensor(rec.sel.A, dtype=c.dtype).unsqueeze(1)
                       for (rec, _), c in zip([b for b in blind_rows if len(b[0].sel.A)], allc)]).mean(0)
            if allc else torch.zeros(net.n_class))
    pb = []
    for rec, _ in blind_rows:
        lg = net.b.detach().cpu() + (1 - rec.sel.a_null) * fbar.to(net.b.dtype) + rec.null_contrib.to(net.b.dtype)
        pb.append(int(lg.argmax()))
    pb = np.array(pb)
    # the class from the number of windows alone: nearest class mean, fitted
    # on one half of the set, scored on the other
    cnt = np.array(counts, float)
    h = len(cnt) // 2
    means = {c: cnt[:h][y[:h] == c].mean() for c in np.unique(y[:h])}
    pc = np.array([min(means, key=lambda c: abs(means[c] - v)) for v in cnt[h:]])
    return {'accuracy': float((y == p).mean()), 'kappa': qwk(y, p),
            'content_blind_accuracy': float((y == pb).mean()), 'content_blind_kappa': qwk(y, pb),
            'count_only_accuracy': float((y[h:] == pc).mean()),
            'spot_in_window': float(np.mean(swin)) if swin else float('nan'),
            'spot_support_distance_px_median': float(np.nanmedian(dist)) if dist else float('nan'),
            'null_by_class': {int(k): float(np.mean(v)) for k, v in sorted(nulls.items())},
            'spot_recall': float(np.mean(sr)) if sr else float('nan'),
            'ring_recall': float(np.mean(rr)) if rr else float('nan'),
            'support_precision': float(np.mean(prec)),
            'windows_by_class': {int(k): float(np.mean(v)) for k, v in sorted(wins.items())},
            'needed_by_class': {int(k): float(np.mean(v)) for k, v in sorted(need.items())}}


SYNTH_SETS = {
    'v2': [('learned_scorer', dict(null_cell=False)),
           ('learned_scorer_null', dict(null_cell=True))],
    'hier': [('null_flat', dict(null_cell=True)),
             ('null_hier4', dict(null_cell=True, hier_block=4, hier_bound=1.0)),
             ('null_hier4_b0.1', dict(null_cell=True, hier_block=4, hier_bound=0.1))],
    'explore': [('null_no_noise', dict(null_cell=True)),
                ('null_eps0.3_window', dict(null_cell=True, perturb=0.3)),
                ('null_eps1.0_window', dict(null_cell=True, perturb=1.0)),
                ('null_eps0.3_cell', dict(null_cell=True, perturb=0.3, perturb_block=1))],
    # amendment §3e: weights on {a >= 0, sum <= 1}; the null model as reference
    'floor': [('null_flat', dict(null_cell=True)),
              ('floor', dict(floor=True)),
              ('floor_eps0.3', dict(floor=True, perturb=0.3)),
              ('floor_hier4', dict(floor=True, hier_block=4, hier_bound=1.0))],
    # amendment §3f: compute cost on the support scores, a log sweep of its weight
    'cost': [('floor', dict(floor=True)),
             ('floor_cost0.01', dict(floor=True, cost=0.01)),
             ('floor_cost0.1', dict(floor=True, cost=0.1)),
             ('floor_cost1', dict(floor=True, cost=1.0))],
    # amendment §3g: weights without the total limit; relative threshold
    'gate': [('floor', dict(floor=True)),
             ('relu', dict(floor=True, gate='relu')),
             ('relu_bg', dict(floor=True, gate='relu_bg'))],
    # amendment §3h: votes divided by the largest window weight
    'max': [('floor', dict(floor=True)),
            ('max', dict(floor=True, gate='max')),
            ('max_cost0.01', dict(floor=True, gate='max', cost=0.01)),
            ('max_cost0.1', dict(floor=True, gate='max', cost=0.1))],
}

# brightness and contrast changes of the test images (set 'gate'): a model
# whose threshold is relative should read about the same windows
SHIFTS = [('plus0.5', 1.0, 0.5), ('minus0.5', 1.0, -0.5), ('contrast1.5', 1.5, 0.0)]


_BIG = {}


@torch.no_grad()
def time_select(net, kw, sizes, n_img=8):
    """Selection time (ms, median) and share of blocks scored, with the
    trained weights, on synthetic images of each size."""
    out = {}
    for S2 in sizes:
        c = sup_conf(S2, **kw)
        c.pad_value = [0.0, 0.0, 0.0]
        n2 = build_model(c, device)
        n2.load_state_dict(net.state_dict())
        n2.eval()
        if S2 not in _BIG:                      # same images for every model
            rng = np.random.default_rng(7)
            _BIG[S2] = [rgb(synth_image(rng, S2)[0]) for _ in range(n_img)]
        imgs = _BIG[S2]
        ms, share, wins = [], [], []
        for x in imgs:
            ms.append(timed(lambda: n2.select(x), 1, 3))
            sel = n2.select(x)
            share.append(sel.fine_share)
            wins.append(len(sel.win_rc))
        out[S2] = {'select_ms_median': float(np.median(ms)), 'fine_scored_share_mean': float(np.mean(share)),
                   'windows_mean': float(np.mean(wins))}
        print('  select', kw, S2, out[S2], flush=True)
        del n2
        reset()
    return out


def part_synth(n_tr, n_te, epochs, res, which='v2'):
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    data = []
    for _ in range(n_tr + n_te):
        x, n, spots, rings = synth_image(rng)
        data.append((x, n, spots, rings))
    print(f"B: {len(data)} synthetic images in {time.perf_counter() - t0:.0f} s", flush=True)
    tr, te = data[:n_tr], data[n_tr:]
    # chance level of the support precision: share of the image within reach of a spot
    res['B_spot_area_share'] = float(np.mean([
        sum((2 * (r + 4) + 1) ** 2 for _, _, r in d[2]) / 512 ** 2 for d in te]))
    B = {}
    res['B_set'] = which
    for name, kw in SYNTH_SETS[which]:
        net, hist = train_synth(False, tr, te, epochs, **kw)
        ev = eval_synth(net, te)
        B[name] = {'test': ev, 'history': hist}
        if which in ('gate', 'max'):
            B[name]['shift'] = {}
            for sname, a, b in SHIFTS:
                te_s = [(a * d[0] + b,) + tuple(d[1:]) for d in te]
                e = eval_synth(net, te_s)
                B[name]['shift'][sname] = {k: e[k] for k in ('accuracy', 'kappa', 'windows_by_class')}
        if which in ('hier', 'floor', 'cost', 'gate', 'max'):
            B[name]['select_by_size'] = time_select(net, kw, (512, 1024) if len(te) < 100 else (512, 2048, 3584))
        print('B', name, ev, flush=True)
        del net
        reset()
    res['B_synthetic'] = B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--part', default='all', choices=('costs', 'synth', 'fair', 'all'))
    ap.add_argument('--costs-sizes', default='896,1792,3584')
    ap.add_argument('--synth-set', default='v2', choices=sorted(SYNTH_SETS))
    ap.add_argument('--smoke', action='store_true', help="CPU test: tiny sizes")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not CUDA and not a.smoke:
        sys.exit("probe_support needs a GPU (or --smoke)")
    set_seed(0)
    res = {'gpu': torch.cuda.get_device_name(0) if CUDA else 'cpu', 'torch': torch.__version__,
           'smoke': a.smoke}
    if a.part in ('costs', 'all'):
        part_costs((896,) if a.smoke else tuple(int(v) for v in a.costs_sizes.split(',')),
                   2 if a.smoke else 16, res)
        (out / 'summary.json').write_text(json.dumps(res, indent=1))
    if a.part in ('fair',):
        part_fair((896,) if a.smoke else tuple(int(v) for v in a.costs_sizes.split(',')),
                  2 if a.smoke else 16, res)
        (out / 'summary.json').write_text(json.dumps(res, indent=1))
    if a.part in ('synth', 'all'):
        if a.smoke:
            part_synth(16, 16, 2, res, a.synth_set)
        else:
            part_synth(2000, 500, 12, res, a.synth_set)
    (out / 'summary.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'B_synthetic'}, indent=1))


if __name__ == '__main__':
    main()
