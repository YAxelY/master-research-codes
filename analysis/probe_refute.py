#!/usr/bin/env python3
"""Probe 5 (2026-12-14): falsification suite of design v3. Synthetic tasks
built so that SupportNet should FAIL on some of them, each run against IPS
as the original code (ddr_ips66_orig settings, no projector), same images,
same optimiser, same epochs. Verification protocol step 3 (research
framework, "Checking what an agent proposes"); design v3 §5a.

    python analysis/probe_refute.py --out DIR [--tasks count,many,xor,quadrant,faint] [--smoke]

Images of 512 px: smooth background and pixel noise as probe_support part B.
Tasks, and the claim each one attacks:

  count     class = number of bright spots (0-4), 0-3 rings as distractors.
            Reference task (probe_support B).
  many      class = (number of spots) / 4, with 0, 4, 8, 12 or 16 spots.
            Attacks "no hand-set count": IPS keeps M = 10 patches; SupportNet
            has no budget but its weights sum to 1 (and a time guard of 64).
  xor       spots present or not, rings present or not (1-2 of each);
            class 1 if exactly one kind is present. Attacks the additive
            read-out (design §5a): with evidence computed per window, the
            logit difference of an image with both kinds is a weighted
            average of window evidence that, on images with one kind, must
            favour class 1. IPS's transformer read-out is not bound by this.
  quadrant  class = number of image quadrants holding spots (0-4); each
            such quadrant holds 1 to 3 spots, so the count of spots does not
            give the class. Attacks position: neither model gives the
            encoder the position of a patch (as in the original IPS).
            Clinical analogue: the 4-2-1 rule of severe non-proliferative DR
            counts quadrants, not lesions.
  faint     class = density level l (0-4), 8 l faint spots (amplitude 0.5,
            noise 0.3). Attacks sparse local evidence: the class is spread
            over many weak cells; few windows see little of it.

Measured on 500 test images per task: accuracy, quadratic kappa, confusion
matrix; share of objects (spots and rings) whose centre is inside a window or
patch looked at; windows encoded (SupportNet; IPS always encodes M).
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_common import np, torch, device, set_seed                                  # noqa: E402
from probe_support import CUDA, qwk, reset, rgb, sup_conf                             # noqa: E402
from ips_suite.config.experiments import make_conf                                   # noqa: E402
from ips_suite.evaluation.metrics import IPSLoss                                     # noqa: E402
from ips_suite.models.batching import _embed_from_store, _fill_store, _new_store     # noqa: E402
from ips_suite.models.factory import build_model                                     # noqa: E402
from ips_suite.training.schedule import adjust_learning_rate                          # noqa: E402

S = 512
TASKS = ('count', 'many', 'xor', 'quadrant', 'faint')


# ------------------------------------------------------------------ images
def task_image(rng, task):
    """(S, S) image, class, objects [(cy, cx, r, kind)] with kind 'spot' or 'ring'."""
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    low = rng.normal(0, 1, (8, 8)).astype(np.float32)
    bg = np.kron(low, np.ones((S // 8, S // 8), np.float32))
    k = np.ones(S // 8, np.float32) / (S // 8)
    bg = np.apply_along_axis(lambda r: np.convolve(r, k, 'same'), 0, bg)
    bg = np.apply_along_axis(lambda r: np.convolve(r, k, 'same'), 1, bg)
    img = 0.5 * bg + 0.3 * rng.normal(0, 1, (S, S)).astype(np.float32)
    centres, objs = [], []

    def place(box=(24, S - 24, 24, S - 24), sep=40):
        for _ in range(200):
            c = np.array([rng.integers(box[0], box[1]), rng.integers(box[2], box[3])])
            if all(np.abs(c - d).max() > sep for d in centres):
                break
        centres.append(c)
        return c

    def spot(c, amp=2.0):
        r = rng.uniform(3, 5)
        nonlocal img
        img = img + amp * np.exp(-((yy - c[0]) ** 2 + (xx - c[1]) ** 2) / (2 * r * r))
        objs.append((int(c[0]), int(c[1]), float(r), 'spot'))

    def ring(c):
        r = rng.uniform(3, 5)
        nonlocal img
        d = np.sqrt((yy - c[0]) ** 2 + (xx - c[1]) ** 2)
        img = img + 2.0 * np.exp(-((d - r) ** 2) / 2.0)
        objs.append((int(c[0]), int(c[1]), float(r), 'ring'))

    if task == 'count':
        y = int(rng.integers(0, 5))
        for _ in range(y):
            spot(place())
        for _ in range(int(rng.integers(0, 4))):
            ring(place())
    elif task == 'many':
        y = int(rng.integers(0, 5))
        for _ in range(4 * y):
            spot(place(sep=28))
    elif task == 'xor':
        a, b = bool(rng.integers(0, 2)), bool(rng.integers(0, 2))
        y = int(a != b)
        # 100 px apart: no window or patch of 64 px holds a spot and a ring
        if a:
            for _ in range(int(rng.integers(1, 3))):
                spot(place(sep=100))
        if b:
            for _ in range(int(rng.integers(1, 3))):
                ring(place(sep=100))
    elif task == 'quadrant':
        y = int(rng.integers(0, 5))
        h = S // 2
        quads = rng.permutation(4)[:y]
        for q in quads:
            r0, c0 = (q // 2) * h, (q % 2) * h
            for _ in range(int(rng.integers(1, 4))):
                spot(place((r0 + 24, r0 + h - 24, c0 + 24, c0 + h - 24), sep=30))
    elif task == 'faint':
        y = int(rng.integers(0, 5))
        for _ in range(8 * y):
            spot(place(sep=20), amp=0.5)
    else:
        raise ValueError(task)
    return torch.from_numpy(img.astype(np.float32)), y, objs


def n_class_of(task):
    return 2 if task == 'xor' else 5


# ------------------------------------------------------------------ models
SUP_VARIANTS = {'sup': dict(null_cell=True),            # null entry (§3a, §3d)
                'sup_floor': dict(floor=True)}            # floor (§3e)
# design v4 (CountNet): settings of probe-count-v2 with the head fitted after
# each epoch; one count per image or one per quadrant (regions = 2)
COUNT_VARIANTS = {'count': dict(logit_mult=100.0, cal_norm='sum', head_fit=True),
                  'count_r2': dict(logit_mult=100.0, cal_norm='sum', head_fit=True, regions=2),
                  # whole-number stop (design v4 §8b)
                  'count_int': dict(logit_mult=100.0, cal_norm='sum', head_fit=True, stop_rule='integer'),
                  'count_int_r2': dict(logit_mult=100.0, cal_norm='sum', head_fit=True, stop_rule='integer',
                                       regions=2),
                  # fast head: head learning rate x100 (hlr in probe_count, version 3)
                  'count_hlr': dict(logit_mult=100.0, cal_norm='sum', head_lr_mult=100.0),
                  # fast head + whole-number stop (hlr_int in probe_count, version 6)
                  'count_hlr_int': dict(logit_mult=100.0, cal_norm='sum', head_lr_mult=100.0,
                                        stop_rule='integer')}


def build(kind, n_class, variant='sup'):
    if kind == 'count':
        from probe_count import count_conf
        from ips_suite.models.count import CountNet
        c = count_conf(S, n_class=n_class, **COUNT_VARIANTS[variant])
        return c, CountNet(c, device)
    if kind == 'sup':
        c = sup_conf(S, **SUP_VARIANTS[variant])
    else:
        c = copy.deepcopy(make_conf('ddr_ips66_orig', 42))
        c.img_size, c.scales = S, [64]
    c.n_class = n_class
    c.pad_value = [0.0, 0.0, 0.0]
    return c, build_model(c, device)


def windows_of_model(net, kind, img, sel=None):
    """Top-left px and side of what the model looked at in this image
    (CountNet: sel, the record of its last step, if given)."""
    if kind == 'count':
        sel = sel if sel is not None else net.select(img)
        return sel.win_rc[:sel.n_order] * net.cell, net.k * net.cell, sel.n_order
    if kind == 'sup':
        sel = net.select(img)
        return sel.win_rc * net.cell, net.p, len(sel.win_rc)
    keep = net.ips(img)
    sizes = net.spec.sizes
    return keep[:, 1:].cpu().numpy(), sizes[0], int(keep.shape[0])


def ips_batch(net, imgs, lab, crit, train):
    """As the suite's run_epoch for IPS: select per image, then one batch."""
    st = _new_store(len(net.spec.sizes))
    for k in range(imgs.shape[0]):
        _fill_store(net, st, imgs[k], net.ips(imgs[k]), k)
    with (torch.enable_grad() if train else torch.no_grad()):
        logits = net.classify(_embed_from_store(net, st, imgs.shape[0]))
        loss = crit(logits, lab)
        if train:
            loss.backward()
    return logits.detach(), loss.detach()


def train_eval(kind, task, tr, te, epochs, seed=0, log=print, variant='sup'):
    set_seed(seed)
    nc = n_class_of(task)
    conf, net = build(kind, nc, variant)
    if kind in ('sup', 'count'):
        conf.n_epoch = epochs
    hm = float(getattr(conf, 'head_lr_mult', 1.0)) if kind == 'count' else 1.0
    if hm != 1.0:       # the head in its own group, lr x hm (as train_count in probe_count)
        head = set(map(id, net.head_parameters()))
        groups = [{'params': [p for p in net.parameters() if id(p) not in head], 'lr_mult': 1.0},
                  {'params': net.head_parameters(), 'lr_mult': hm, 'weight_decay': 0.0}]
    else:
        groups = [{'params': list(net.parameters()), 'lr_mult': 1.0}]
    opt = torch.optim.AdamW(groups, lr=1e-4, weight_decay=0.1)
    crit = IPSLoss()
    B, hist = 16, []
    n_step_epoch, it = -(-len(tr) // B), 0
    for ep in range(epochs):
        net.train()
        if kind in ('sup', 'count'):
            net.reseed(seed * 1000 + ep)
            net.set_epoch(ep)
        perm = np.random.default_rng(seed + ep).permutation(len(tr))
        tot, t0 = 0.0, time.perf_counter()
        for s in range(0, len(perm), B):
            idx = perm[s:s + B]
            imgs = torch.stack([rgb(tr[i][0]) for i in idx])
            lab = torch.tensor([tr[i][1] for i in idx], device=device)
            opt.zero_grad()
            it += 1
            # the suite's schedule (original IPS code): warm-up over 20 % of the
            # epochs (10 of 50 in the suite), then cosine to 0.1 % of the peak
            adjust_learning_rate(0.2 * epochs, epochs, 1e-4, opt, n_step_epoch, it)
            for gp in opt.param_groups:             # the schedule sets group 0 (multiplier 1)
                gp['lr'] = opt.param_groups[0]['lr'] * gp['lr_mult']
            if kind == 'count':
                _, loss = net.step(imgs, lab, train=True)
            elif kind == 'sup':
                _, loss = net.step(imgs, lab, crit, train=True)
            else:
                _, loss = ips_batch(net, imgs if net.loading == 'lazy' else imgs.to(device), lab, crit, True)
            opt.step()
            tot += float(loss) * len(idx)
        if kind in ('sup', 'count'):
            net.pop_log()
        if kind == 'count' and net.head_fit:
            net.fit_head()
        ev = evaluate(net, kind, te[:200], nc)
        hist.append({'epoch': ep + 1, 'loss': tot / len(perm), 's': time.perf_counter() - t0,
                     'val_accuracy': ev['accuracy'], 'val_kappa': ev['kappa'],
                     'val_windows_mean': ev['windows_mean']})
        log(f"  {kind} {task} ep {ep + 1}: {hist[-1]}")
    ev = evaluate(net, kind, te, nc)
    del net, opt
    reset()
    return ev, hist


@torch.no_grad()
def evaluate(net, kind, data, nc):
    net.eval()
    crit = IPSLoss()
    y, p, seen, nwin = [], [], {'spot': [], 'ring': []}, []
    for s in range(0, len(data), 16):
        chunk = data[s:s + 16]
        imgs = torch.stack([rgb(d[0]) for d in chunk])
        lab = torch.tensor([d[1] for d in chunk], device=device)
        if kind == 'count':
            logits, _ = net.step(imgs, lab, train=False)
        elif kind == 'sup':
            logits, _ = net.step(imgs, lab, crit, train=False)
        else:
            logits, _ = ips_batch(net, imgs if net.loading == 'lazy' else imgs.to(device), lab, crit, False)
        for j, (d, lg, x) in enumerate(zip(chunk, logits, imgs)):
            y.append(d[1])
            p.append(int(lg.argmax()))
            tl, side, n = windows_of_model(net, kind, x if kind in ('sup', 'count') or net.loading == 'lazy'
                                           else x.to(device), net.last[j] if kind == 'count' else None)
            nwin.append(n)
            for cy, cx, _, kd in d[2]:
                inside = bool(len(tl) and ((tl[:, 0] <= cy) & (cy < tl[:, 0] + side)
                                           & (tl[:, 1] <= cx) & (cx < tl[:, 1] + side)).any())
                seen[kd].append(float(inside))
    y, p = np.array(y), np.array(p)
    cm = np.zeros((nc, nc), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    return {'accuracy': float((y == p).mean()), 'kappa': qwk(y, p, nc),
            'confusion': cm.tolist(), 'majority_accuracy': float(np.bincount(y).max() / len(y)),
            'spots_looked_at': float(np.mean(seen['spot'])) if seen['spot'] else float('nan'),
            'rings_looked_at': float(np.mean(seen['ring'])) if seen['ring'] else float('nan'),
            'windows_mean': float(np.mean(nwin)), 'windows_max': int(np.max(nwin))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--tasks', default=','.join(TASKS))
    ap.add_argument('--models', default='sup,ips_orig',
                    help="among " + ', '.join(list(SUP_VARIANTS) + list(COUNT_VARIANTS) + ['ips_orig']))
    ap.add_argument('--smoke', action='store_true', help="CPU test: tiny sizes")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not CUDA and not a.smoke:
        sys.exit("probe_refute needs a GPU (or --smoke)")
    n_tr, n_te, epochs = (16, 16, 1) if a.smoke else (2000, 500, 12)
    res = {'gpu': torch.cuda.get_device_name(0) if CUDA else 'cpu', 'torch': torch.__version__,
           'smoke': a.smoke, 'n_train': n_tr, 'n_test': n_te, 'epochs': epochs, 'tasks': {}}
    for task in a.tasks.split(','):
        # data seeded by the task's place in TASKS: the same images whatever
        # subset of tasks or models is run
        rng = np.random.default_rng(100 + TASKS.index(task))
        data = [task_image(rng, task) for _ in range(n_tr + n_te)]
        tr, te = data[:n_tr], data[n_tr:]
        res['tasks'][task] = {}
        for kind in a.models.split(','):
            family = 'ips' if kind == 'ips_orig' else 'count' if kind in COUNT_VARIANTS else 'sup'
            ev, hist = train_eval(family, task, tr, te, epochs,
                                  variant=kind if kind != 'ips_orig' else 'sup')
            res['tasks'][task][kind] = {'test': ev, 'history': hist}
            print('R', task, kind, {k: v for k, v in ev.items() if k != 'confusion'}, flush=True)
            (out / 'summary.json').write_text(json.dumps(res, indent=1))
    (out / 'summary.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
