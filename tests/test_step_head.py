"""Tests of the step head (design 2026-12-22_step-head). CPU, random weights."""
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'analysis')]

import numpy as np                                                    # noqa: E402
from ips_suite.config.experiments import make_conf                    # noqa: E402
from ips_suite.models.batching import _embed_single                   # noqa: E402
from ips_suite.models.factory import build_model                      # noqa: E402
from ips_suite.models.severity import (StepHead, SeverityHead,        # noqa: E402
                                       STEP_T, optim_groups)

CPU = torch.device('cpu')
RUNS = {'ddr_idx66_c16_448_steps': 'ddr_idx66_c16_448', 'ddr_base448_steps': 'ddr_base448'}
F = torch.nn.functional


def model(name):
    torch.manual_seed(0)
    conf = make_conf(name, 42)
    conf.pretrained = False
    return conf, build_model(conf, CPU).eval()


def cumulative(logits):
    return torch.softmax(logits, -1).flip(-1).cumsum(-1).flip(-1)[..., 1:]


@pytest.mark.parametrize('new', RUNS)
def test_each_run_differs_from_its_base_by_the_head_only(new):
    a, b = vars(make_conf(new, 42)), vars(make_conf(RUNS[new], 42))
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {'head', 'name', 'run_name'}


@pytest.mark.parametrize('name', RUNS)
def test_the_model_carries_a_step_head(name):
    conf, net = model(name)
    assert isinstance(net.severity, StepHead) and net.severity.n_steps == conf.n_class - 1


def test_probabilities_are_a_distribution_and_a_chain_of_steps():
    torch.manual_seed(0)
    h = StepHead(8, 5)
    z = torch.randn(200, 4) * 5
    lp = h.log_probs(z)
    assert torch.allclose(lp.exp().sum(1), torch.ones(200), atol=1e-5)
    q = torch.sigmoid(z - h.t[None])
    assert torch.allclose(cumulative(lp), q.cumprod(1), atol=1e-5)
    c = cumulative(lp)
    assert (c[:, 1:] <= c[:, :-1] + 1e-6).all()                      # P(>= c) decreases with c


def test_more_evidence_of_any_type_in_any_region_never_lowers_a_cumulative_probability():
    torch.manual_seed(1)
    h = StepHead(16, 5).eval()
    h.u.data.normal_()
    for _ in range(50):
        x, gate = torch.randn(8, 10, 16), torch.randn(8, 10)
        lp, parts = h(x, gate)
        assert (parts >= 0).all() and (h.step_parts(x, gate) >= 0).all()
        e = h.evidence(x).detach()
        e2 = e.clone()
        i, k = int(torch.randint(0, 10, ())), int(torch.randint(0, e.shape[-1], ()))
        e2[:, i, k] += torch.rand(8) * 5                              # more of type k in region i
        h.evidence = lambda _x, _e=e2: _e
        lp2, _ = h(x, gate)
        del h.evidence
        assert (cumulative(lp2) - cumulative(lp)).min() > -1e-6


def test_step_scores_are_the_sum_of_the_region_shares():
    torch.manual_seed(2)
    h = StepHead(16, 5).eval()
    x, gate, mask = torch.randn(4, 10, 16), torch.randn(4, 10), (torch.rand(4, 10) > .3).float()
    r = h.step_parts(x, gate, mask)
    assert r.shape == (4, 10, 4)
    assert (r[mask == 0] == 0).all()
    lp, parts = h(x, gate, mask)
    assert torch.allclose(parts, r.sum(-1), atol=1e-6)
    assert torch.allclose(lp, h.log_probs(r.sum(1)), atol=1e-6)
    want = (F.softplus(h.value(x)) * torch.sigmoid(gate)[..., None] * mask[..., None]) @ F.softplus(h.u).t()
    assert torch.allclose(r, want, atol=1e-5)


def test_thresholds_are_fixed_and_the_weights_are_scaled_once_on_the_first_training_batch():
    torch.manual_seed(3)
    for L in (10, 196):                                  # 10 patches or 196 cells: same start
        h = StepHead(16, 5)
        assert not any(p is h.t for p in h.parameters()) and (h.t == STEP_T).all()
        x = torch.randn(64, L, 16)
        h.eval()
        h(x)
        assert not bool(h.w_ready)                       # evaluation does not initialise
        h.train()
        h(x)
        assert bool(h.w_ready)
        q = torch.sigmoid(h.step_parts(x).sum(1) - h.t[None])
        assert (q.median(0).values - .5).abs().max() < .02
        u0 = h.u.detach().clone()
        h(x * 3)
        assert torch.equal(h.u.detach(), u0)             # only once
        h2 = StepHead(16, 5)
        h2.load_state_dict(h.state_dict())
        assert bool(h2.w_ready) and torch.equal(h2.u, h.u)   # a checkpoint keeps it


def test_no_evidence_means_healthy():
    h = StepHead(16, 5)
    p = h.log_probs(torch.zeros(1, 4)).exp()[0]
    assert p[0] > .98


def test_evidence_starts_with_a_steep_slope():
    h = StepHead(16, 5)
    assert (h.value.bias == 0).all()                     # softplus slope 1/2 (severity head: 1/20)
    assert (SeverityHead(16, 5).value.bias < -2).all()


@pytest.mark.parametrize('name', ['ddr_idx66_c16_448_steps'])
def test_selection_model_parts_and_the_maps_probe(name):
    conf, net = model(name)
    S = conf.img_size
    img = torch.randn(3, S, S)
    keep = net.ips(img)
    emb = _embed_single(net, img, keep)
    lp = net.classify(emb)
    gate = net.transf.get_logits(emb)
    r = net.severity.step_parts(emb, gate)
    assert torch.allclose(net.last_parts, r.sum(-1), atol=1e-5)
    assert torch.allclose(lp, net.severity.log_probs(r.sum(1)), atol=1e-5)
    import probe_severity_maps as P
    one = P.patch_parts(net, img, keep[:, 1:].numpy())              # each patch alone = in the bag
    assert np.allclose(one, net.last_parts[0].numpy()[:len(keep)], atol=1e-4)


def test_full_image_parts_are_the_cells_of_layer4():
    conf, net = model('ddr_base448_steps')
    lp = net(torch.randn(2, 3, 896, 896))
    assert net.last_parts.shape == (2, 14, 14) and (net.last_parts >= 0).all()
    z = net.severity.last_step_parts.sum(1)
    assert torch.allclose(lp, net.severity.log_probs(z), atol=1e-5)
    assert torch.allclose(net.last_parts.flatten(1), net.severity.last_step_parts.sum(-1), atol=1e-5)


@pytest.mark.parametrize('name', list(RUNS))
def test_one_parameter_group_with_every_parameter(name):
    conf, net = model(name)
    g = net.optim_groups(conf)
    assert len(g) == 1 and len(g[0]['params']) == len(list(net.parameters()))


def test_base_models_are_unchanged():
    for name in RUNS.values():
        conf, net = model(name)
        assert getattr(net, 'severity', None) is None


def toy(head, steps=800, seed=0):
    """Bag of 10 patches with lesion types A, B, C; the grade follows type rules:
    1 = A only (1 to 10 patches), 2 = 1-3 B, 3 = 4 or more B, 4 = one C."""
    torch.manual_seed(seed)
    d = F.normalize(torch.randn(3, 16), dim=1) * 3
    holder = torch.nn.Module()
    holder.h = head
    opt = torch.optim.AdamW(optim_groups(holder, head, None), lr=3e-3)
    for g in opt.param_groups:
        g['lr'] *= min(g.get('lr_mult', 1.0), 10.0)

    def batch(n=128):
        y = torch.randint(0, 5, (n,))
        typ = torch.full((n, 10), -1)
        for i, g in enumerate(y.tolist()):
            if g == 1:
                typ[i, :int(torch.randint(1, 11, ()))] = 0
            elif g == 2:
                typ[i, :int(torch.randint(1, 4, ()))] = 1
            elif g == 3:
                typ[i, :int(torch.randint(4, 11, ()))] = 1
            elif g == 4:
                typ[i, 0] = 2
            typ[i] = typ[i, torch.randperm(10)]
        x = torch.randn(n, 10, 16)
        for t in range(3):
            x = x + (typ == t)[..., None] * d[t]
        return x, y, typ
    head.train()
    for _ in range(steps):
        x, y, _ = batch()
        lp, _ = head(x)
        loss = F.nll_loss(lp, y)
        opt.zero_grad(), loss.backward(), opt.step()
    head.eval()
    x, y, typ = batch(2000)
    with torch.no_grad():
        lp, parts = head(x)
    head.last_eval = (lp.argmax(1), y)
    return (lp.argmax(1) == y).float().mean().item(), parts, typ


def test_it_learns_type_rules_the_single_score_cannot_and_puts_evidence_on_lesions():
    """The reason for the head: on rules about lesion types the single severity
    score fails. Measured (800 steps): step head 0.61 / 0.68 / 0.69 (seeds 0-2),
    severity head 0.34, chance 0.20. Mean evidence per patch, healthy / A / B / C:
    1.8 / 2.5 / 3.2 / 5.0 (seed 0); with a learnt threshold instead of the fixed
    one, 9.0 / 9.1 / 10.6 / 14.1. The remaining errors are images with one
    lesion patch among nine healthy ones: a linear evidence on 16 noisy
    dimensions is a weak detector (start bias 0 to -3 changes little); on the
    real data the evidence reads ResNet features."""
    acc, parts, typ = toy(StepHead(16, 5))
    single, _, _ = toy(SeverityHead(16, 5))
    print('toy accuracy: step head', round(acc, 3), 'severity head', round(single, 3))
    assert acc > .55 and acc > single + .2
    healthy = parts[typ < 0].mean()
    assert parts[typ == 1].mean() > 1.5 * healthy and parts[typ == 2].mean() > 2.5 * healthy
    assert healthy < 3                                  # learnt threshold: 9


def test_training_loop_end_to_end_for_each_kind():
    from types import SimpleNamespace
    from ips_suite.evaluation.metrics import IPSLoss
    from ips_suite.training.epoch import run_epoch
    for name in RUNS:
        conf, net = model(name)
        conf.B = 2
        S = conf.img_size
        data = [(torch.randn(2, 3, S, S), torch.tensor([0, 3]), torch.tensor([2 * i, 2 * i + 1])) for i in range(2)]

        class L(list):
            dataset = SimpleNamespace(aug_on_device=False)
        opt = torch.optim.AdamW(net.optim_groups(conf), lr=0)
        net.train()
        if hasattr(net, 'set_epoch'):
            net.set_epoch(5)
        base = conf.model == 'baseline'
        run_epoch(net, L(data), conf, CPU, opt, 20, IPSLoss(), base)
        assert bool(net.severity.w_ready)
        out = run_epoch(net, L(data), conf, CPU, None, 0, IPSLoss(), base, collect=True)
        sev = out['severity']
        assert sev.shape == ((4, 196) if base else (4, conf.M)) and (sev >= 0).all()
        p = np.asarray(out['y_prob'])
        assert np.allclose(p.sum(1), 1, atol=1e-4)
