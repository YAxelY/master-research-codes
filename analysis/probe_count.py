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
    conf = count_conf(512, n_epoch=epochs, seed=seed, **kw)
    net = CountNet(conf, device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.1)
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
            _, loss = net.step(imgs, lab, train=True)
            opt.step()
            tot += float(loss) * len(idx)
        lg = net.pop_log()
        ev = eval_count(net, te[:200], full=False)
        hist.append({'epoch': ep + 1, 'loss': tot / len(perm), 's': time.perf_counter() - t0,
                     **{f'train_{k}': v for k, v in lg.items()},
                     **{f'val_{k}': v for k, v in ev.items() if not isinstance(v, dict)}})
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
    cs = net.cell
    for d in data:
        x = rgb(d[0])
        gr, s = net.predict(x)
        y.append(d[1])
        g.append(gr)
        nsp.append(len(d[2]))
        wins.setdefault(d[1], []).append(s.n_order)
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
            cellspot.append((sa.q[0][spot].tolist(), sa.q[0][~spot].mean()))
    y, g = np.array(y), np.array(g)
    allN = np.concatenate([v for v in Ns.values()])
    allY = np.concatenate([[k] * len(v) for k, v in Ns.items()])
    out = {'accuracy': float((y == g).mean()), 'kappa': qwk(y, g),
           'windows_by_class': {int(k): float(np.mean(v)) for k, v in sorted(wins.items())},
           'N_by_class': {int(k): float(np.mean(v)) for k, v in sorted(Ns.items())},
           'N_spots_corr': float(np.corrcoef(allN, allY)[0, 1]) if len(set(allY)) > 1 else float('nan'),
           'spot_cell_read': float(np.mean(hit)) if hit else float('nan')}
    if full:
        out['stop_changed_share'] = float(np.mean(changed))
        out['ece_prior_vs_posterior'] = ece(np.concatenate(pp), np.concatenate(qq))
        sq = [v for a, _ in cellspot for v in a]
        out['q_spot_cell_mean'] = float(np.mean(sq)) if sq else float('nan')
        out['q_other_cell_mean'] = float(np.mean([b for _, b in cellspot]))
    return out


@torch.no_grad()
def time_plan(net, sizes, n_img=8):
    """Time (ms, median) of prior + read order + reads with the stop, and windows."""
    out = {}
    for S2 in sizes:
        c = count_conf(S2, seed=0)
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

    net, hist = train_count(tr, te, epochs)
    ev = eval_count(net, te)
    R = {'test': ev, 'history': hist, 'shift': {}, 'alpha': {}}
    for sname, sa, sb in SHIFTS:
        te_s = [(sa * d[0] + sb,) + tuple(d[1:]) for d in te]
        e = eval_count(net, te_s, full=False)
        R['shift'][sname] = {k: e[k] for k in ('accuracy', 'kappa', 'windows_by_class')}
    for al in (0.1, 0.01, 0.001):
        net.alpha = al
        e = eval_count(net, te, full=False)
        R['alpha'][str(al)] = {k: e[k] for k in ('accuracy', 'kappa', 'windows_by_class')}
    net.alpha = 0.01
    R['select_by_size'] = time_plan(net, (512, 1024) if a.smoke else (512, 2048, 3584))
    res['count'] = R
    print('count', ev, flush=True)
    (out / 'summary.json').write_text(json.dumps(res, indent=1))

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
