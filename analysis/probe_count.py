"""Design probe of CountNet (design v4, topic repository
own-work/designs/2026-12-16_lesion-count §6a), on the synthetic spots of
probe_support (same generator, same images), against the v3 floor model
trained in the same run.

    python analysis/probe_count.py --out DIR [--smoke]

Reading rule (fixed before the results, design v4 §6a):
- O6 met if class 0 reads fewer windows than class 4 (test mean) and class 0
  reads at most 2 windows on average;
- O3 if accuracy is no more than about 0.02 below the floor model;
- stop valid if reading everything changes the grade for at most about
  2 alpha of the test images (alpha = 0.01);
- calibration (expected calibration error of p against q), shift test,
  selection time: reported.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_common import np, torch, device, set_seed, timed                  # noqa: E402
from probe_support import (SHIFTS, eval_synth, qwk, rgb, synth_image,           # noqa: E402
                           train_synth)
from ips_suite.config.experiments import make_conf                          # noqa: E402
from ips_suite.models.count import CountNet                                 # noqa: E402
from ips_suite.training.schedule import adjust_learning_rate                 # noqa: E402

CUDA = torch.cuda.is_available()

# settings of CountNet compared in one run (version 2 of the probe, after the
# first run did not converge: logits from log(1/G^2) need a multiplier under
# Adam, and the calibration term as a sum of log-likelihoods, design v4 §4)
VARIANTS = {
    'v1': dict(),
    'm100_sum': dict(logit_mult=100.0, cal_norm='sum'),
    'm300_sum': dict(logit_mult=300.0, cal_norm='sum'),
    # version 3 (after v2: grades off by one, the head barely moved from its
    # start): thresholds fitted after each epoch, or the head's own learning
    # rate (x100, no weight decay)
    'fit': dict(logit_mult=100.0, cal_norm='sum', head_fit=True),
    'hlr': dict(logit_mult=100.0, cal_norm='sum', head_lr_mult=100.0),
    # version 4: the whole-number stop (design v4 §8b)
    'fit_int': dict(logit_mult=100.0, cal_norm='sum', head_fit=True, stop_rule='integer'),
    'fit_int_r2': dict(logit_mult=100.0, cal_norm='sum', head_fit=True, stop_rule='integer', regions=2),
    # version 5: background started low, or the emptiness gate (design v4 §8c)
    'int_mass': dict(logit_mult=100.0, cal_norm='sum', head_fit=True, stop_rule='integer', prior_mass=0.01),
    'int_gate': dict(logit_mult=100.0, cal_norm='sum', head_fit=True, stop_rule='integer', gate=True),
    # version 6: the fast head (hlr) with the whole-number stop, with and without the gate
    'hlr_int': dict(logit_mult=100.0, cal_norm='sum', head_lr_mult=100.0, stop_rule='integer'),
    'hlr_int_gate': dict(logit_mult=100.0, cal_norm='sum', head_lr_mult=100.0, stop_rule='integer', gate=True),
}


def count_conf(S, **kw):
    c = copy.deepcopy(make_conf('ddr_sup64', 42))
    c.img_size = S
    c.pad_value = [0.0, 0.0, 0.0]
    c.n_types, c.alpha, c.rho, c.max_windows = 1, 0.01, 0.05, 64
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def train_count(tr, te, epochs, seed=0, **kw):
    set_seed(seed)
    kw = dict(kw)
    hm = float(kw.pop('head_lr_mult', 1.0))
    conf = count_conf(512, n_epoch=epochs, seed=seed, **kw)
    net = CountNet(conf, device)
    head = set(map(id, net.head_parameters()))
    groups = [{'params': [p for p in net.parameters() if id(p) not in head], 'lr_mult': 1.0},
              {'params': net.head_parameters(), 'lr_mult': hm,
               'weight_decay': 0.0 if hm != 1.0 else 0.1}]
    opt = torch.optim.AdamW(groups, lr=1e-4, weight_decay=0.1)
    B, hist = 16, []
    n_step_epoch, it = -(-len(tr) // B), 0
    for ep in range(epochs):
        net.train()
        net.reseed(seed * 1000 + ep)
        perm = np.random.default_rng(seed + ep).permutation(len(tr))
        tot, t0 = 0.0, time.perf_counter()
        for s in range(0, len(perm), B):
            idx = perm[s:s + B]
            imgs = torch.stack([rgb(tr[i][0]) for i in idx])
            lab = torch.tensor([tr[i][1] for i in idx])
            opt.zero_grad()
            it += 1
            adjust_learning_rate(0.2 * epochs, epochs, 1e-4, opt, n_step_epoch, it)
            for gp in opt.param_groups:             # the schedule sets group 0 (multiplier 1)
                gp['lr'] = opt.param_groups[0]['lr'] * gp['lr_mult']
            _, loss = net.step(imgs, lab, train=True)
            opt.step()
            tot += float(loss) * len(idx)
        lg = net.pop_log()
        if net.head_fit:
            lg['head_fit_nll'] = net.fit_head()
        ev = eval_count(net, te[:200], full=False)
        hist.append({'epoch': ep + 1, 'loss': tot / len(perm), 's': time.perf_counter() - t0,
                     **{f'train_{k}': v for k, v in lg.items()},
                     **{f'val_{k}': v for k, v in ev.items() if not isinstance(v, (dict, list))}})
        print(f"  count {kw} ep {ep + 1}: {hist[-1]}", flush=True)
    return net, hist


def ece(p, q, bins=10):
    """Expected calibration error of the prior p against the posterior q."""
    p, q = np.asarray(p).ravel(), np.asarray(q).ravel()
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if m.any():
            e += m.mean() * abs(p[m].mean() - q[m].mean())
    return float(e)


@torch.no_grad()
def eval_count(net, data, full=True):
    net.eval()
    y, g, wins, Ns, nsp, changed, hit, pp, qq, cellspot = [], [], {}, {}, [], [], [], [], [], []
    mass, gated, gate_e = {}, {}, {}
    cs = net.cell
    for d in data:
        x = rgb(d[0])
        gr, s = net.predict(x)
        y.append(d[1])
        g.append(gr)
        nsp.append(len(d[2]))
        wins.setdefault(d[1], []).append(s.n_order)
        mass.setdefault(d[1], []).append(float(s.p.sum()))            # prior mass before any read
        gated.setdefault(d[1], []).append(float(getattr(s, 'gated', False)))
        if getattr(s, 'gate_e', None) is not None:
            gate_e.setdefault(d[1], []).append(s.gate_e)
        Ns.setdefault(d[1], []).append(float(s.N.sum()))
        for cy, cx, r in d[2]:
            hit.append(float(s.read[min(cy // cs, net.G - 1), min(cx // cs, net.G - 1)]))
        if full:
            ga, sa = net.predict(x, read_all=True)
            changed.append(float(ga != gr))
            pp.append(sa.p[0].ravel())
            qq.append(sa.q[0].ravel())
            spot = np.zeros((net.G, net.G), bool)
            for cy, cx, r in d[2]:
                spot[min(cy // cs, net.G - 1), min(cx // cs, net.G - 1)] = True
            cellspot.append((sa.q[0][spot].tolist(), sa.q[0][~spot].mean(), sa.p[0][spot].tolist(),
                             sa.p[0][~spot].mean()))
    y, g = np.array(y), np.array(g)
    allN = np.concatenate([v for v in Ns.values()])
    allY = np.concatenate([[k] * len(v) for k, v in Ns.items()])
    cm = np.zeros((net.n_class, net.n_class), int)
    for a_, b_ in zip(y, g):
        cm[a_, b_] += 1
    out = {'accuracy': float((y == g).mean()), 'kappa': qwk(y, g), 'confusion': cm.tolist(),
           'windows_by_class': {int(k): float(np.mean(v)) for k, v in sorted(wins.items())},
           'N_by_class': {int(k): float(np.mean(v)) for k, v in sorted(Ns.items())},
           'prior_mass_by_class': {int(k): float(np.mean(v)) for k, v in sorted(mass.items())},
           'gated_by_class': {int(k): float(np.mean(v)) for k, v in sorted(gated.items())},
           'gate_e_quartiles_by_class': {int(k): np.percentile(v, [25, 50, 75]).tolist()
                                         for k, v in sorted(gate_e.items())},
           'N_spots_corr': float(np.corrcoef(allN, allY)[0, 1]) if len(set(allY)) > 1 else float('nan'),
           'spot_cell_read': float(np.mean(hit)) if hit else float('nan')}
    if full:
        out['stop_changed_share'] = float(np.mean(changed))
        out['ece_prior_vs_posterior'] = ece(np.concatenate(pp), np.concatenate(qq))
        sq = [v for c in cellspot for v in c[0]]
        sp = [v for c in cellspot for v in c[2]]
        out['q_spot_cell_mean'] = float(np.mean(sq)) if sq else float('nan')
        out['q_other_cell_mean'] = float(np.mean([c[1] for c in cellspot]))
        out['p_spot_cell_mean'] = float(np.mean(sp)) if sp else float('nan')
        out['p_other_cell_mean'] = float(np.mean([c[3] for c in cellspot]))
    return out


@torch.no_grad()
def time_plan(net, sizes, n_img=8, **kw):
    """Time (ms, median) of prior + read order + reads with the stop, and windows."""
    out = {}
    for S2 in sizes:
        c = count_conf(S2, seed=0, **kw)
        n2 = CountNet(c, device)
        n2.load_state_dict(net.state_dict())
        n2.eval()
        rng = np.random.default_rng(7)
        imgs = [rgb(synth_image(rng, S2)[0]) for _ in range(n_img)]
        ms, wins = [], []
        for x in imgs:
            ms.append(timed(lambda: n2.select(x), 1, 3))
            wins.append(n2.select(x).n_order)
        out[S2] = {'select_ms_median': float(np.median(ms)), 'windows_mean': float(np.mean(wins))}
        print('  time', S2, out[S2], flush=True)
        del n2
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--no-floor', action='store_true', help="skip the v3 floor reference")
    ap.add_argument('--variants', default='v1', help="comma-separated keys of VARIANTS")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not CUDA and not a.smoke:
        sys.exit("probe_count needs a GPU (or --smoke)")
    n_tr, n_te, epochs = (16, 16, 2) if a.smoke else (2000, 500, 12)
    res = {'gpu': torch.cuda.get_device_name(0) if CUDA else 'cpu', 'torch': torch.__version__,
           'smoke': a.smoke, 'n_train': n_tr, 'n_test': n_te, 'epochs': epochs}
    rng = np.random.default_rng(0)                     # same images as probe_support
    data = [synth_image(rng) for _ in range(n_tr + n_te)]
    tr, te = data[:n_tr], data[n_tr:]

    for vname in a.variants.split(','):
        kw = VARIANTS[vname]
        net, hist = train_count(tr, te, epochs, **kw)
        ev = eval_count(net, te)
        R = {'settings': kw, 'test': ev, 'history': hist, 'shift': {}, 'alpha': {}}
        for sname, sa, sb in SHIFTS:
            te_s = [(sa * d[0] + sb,) + tuple(d[1:]) for d in te]
            e = eval_count(net, te_s, full=False)
            R['shift'][sname] = {k: e[k] for k in ('accuracy', 'kappa', 'windows_by_class', 'gated_by_class')}
        for al in (0.1, 0.01, 0.001):
            net.alpha = al
            e = eval_count(net, te, full=False)
            R['alpha'][str(al)] = {k: e[k] for k in ('accuracy', 'kappa', 'windows_by_class', 'gated_by_class')}
        # full-read mode (stop target 'complete', inference only): same weights,
        # stop when no lesion is likely left unread (design v4 §8d)
        R['complete'] = {}
        net.stop_target = 'complete'
        for al in (0.1, 0.01):
            net.alpha = al
            e = eval_count(net, te, full=False)
            R['complete'][str(al)] = {k: e[k] for k in ('accuracy', 'kappa', 'windows_by_class',
                                                        'spot_cell_read')}
        net.stop_target = 'grade'
        net.alpha = 0.01
        R['select_by_size'] = time_plan(net, (512, 1024) if a.smoke else (512, 2048, 3584),
                                        **{k: v for k, v in kw.items() if k != 'head_lr_mult'})
        res.setdefault('count', {})[vname] = R
        print('count', vname, ev, flush=True)
        (out / 'summary.json').write_text(json.dumps(res, indent=1))
        del net

    if not a.no_floor:
        fnet, fh = train_synth(False, tr, te, epochs, floor=True)
        fev = eval_synth(fnet, te)
        F = {'test': fev, 'history': fh, 'shift': {}}
        for sname, sa, sb in SHIFTS:
            te_s = [(sa * d[0] + sb,) + tuple(d[1:]) for d in te]
            e = eval_synth(fnet, te_s)
            F['shift'][sname] = {k: e[k] for k in ('accuracy', 'kappa', 'windows_by_class')}
        res['floor'] = F
    (out / 'summary.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ('count', 'floor')}, indent=1))


if __name__ == '__main__':
    main()
