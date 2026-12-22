"""Tests of the severity head (design 2026-12-22_severity-head). CPU, random weights."""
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
from ips_suite.models.severity import SeverityHead, THRESHOLD_LR_MULT  # noqa: E402

CPU = torch.device('cpu')
RUNS = {'ddr_ips66_sev': 'ddr_ips66', 'ddr_idx66_c16_448_sev': 'ddr_idx66_c16_448',
        'ddr_base448_sev': 'ddr_base448'}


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


def test_probabilities_are_a_distribution_and_follow_the_thresholds():
    h = SeverityHead(8, 5)
    h.t_first.data.fill_(-1.0)
    h.t_steps.data.normal_()
    s = torch.linspace(-5, 20, 101)
    lp = h.log_probs(s)
    assert torch.allclose(lp.exp().sum(1), torch.ones(101), atol=1e-4)
    t = h.thresholds()
    assert (t[1:] > t[:-1]).all()
    assert torch.allclose(cumulative(lp), torch.sigmoid(s[:, None] - t[None]), atol=1e-4)
    g = torch.softmax(lp, -1) @ torch.arange(5.)
    assert (g[1:] >= g[:-1] - 1e-6).all()                         # more severity, higher grade


def test_more_evidence_in_any_region_never_lowers_a_cumulative_probability():
    torch.manual_seed(1)
    h = SeverityHead(16, 5)
    h.t_steps.data.normal_()
    for _ in range(50):
        x, gate = torch.randn(8, 10, 16), torch.randn(8, 10)
        lp, parts = h(x, gate)
        assert (parts >= 0).all()
        x2 = x.clone()
        x2[:, 3] += 5 * h.value.weight[0] / h.value.weight.norm()    # raises e of region 3
        lp2, _ = h(x2, gate)
        assert (cumulative(lp2) - cumulative(lp)).min() > -1e-6


@pytest.mark.parametrize('name', ['ddr_ips66_sev', 'ddr_idx66_c16_448_sev'])
def test_selection_models_parts_sum_to_the_severity_and_gate_is_the_ranking(name):
    conf, net = model(name)
    S = conf.img_size
    img = torch.randn(3, S, S)
    keep = net.ips(img)
    emb = _embed_single(net, img, keep)
    lp = net.classify(emb)
    parts = net.last_parts
    want = net.severity.evidence(emb) * torch.sigmoid(net.transf.get_logits(emb))
    assert torch.allclose(parts, want, atol=1e-5)
    assert torch.allclose(lp, net.severity.log_probs(parts.sum(1)), atol=1e-5)
    import probe_severity_maps as P
    one = P.patch_parts(net, img, keep[:, 1:].numpy())              # each patch alone = in the bag
    assert np.allclose(one, parts[0].numpy()[:len(keep)], atol=1e-4)


def test_full_image_parts_are_the_cells_of_layer4():
    conf, net = model('ddr_base448_sev')
    img = torch.randn(2, 3, 896, 896)
    lp = net(img)
    assert net.last_parts.shape == (2, 14, 14) and (net.last_parts >= 0).all()
    assert torch.allclose(lp, net.severity.log_probs(net.last_parts.flatten(1).sum(1)), atol=1e-5)
    assert not any(p.numel() for p in net.net.fc.parameters())


@pytest.mark.parametrize('name', list(RUNS))
def test_thresholds_learn_faster_and_without_decay(name):
    conf, net = model(name)
    g = net.optim_groups(conf)
    assert len(g) == 2 and g[1]['lr_mult'] == THRESHOLD_LR_MULT and g[1]['weight_decay'] == 0
    assert sum(p.numel() for x in g for p in x['params']) == sum(p.numel() for p in net.parameters())
    from ips_suite.training.schedule import adjust_learning_rate
    opt = torch.optim.AdamW(g, lr=0, weight_decay=0.1)
    adjust_learning_rate(1, 10, 1e-4, opt, 10, 50)
    assert opt.param_groups[1]['lr'] == pytest.approx(THRESHOLD_LR_MULT * opt.param_groups[0]['lr'])


def test_base_models_are_unchanged():
    for name in RUNS.values():
        conf, net = model(name)
        assert getattr(net, 'severity', None) is None


def test_it_learns_to_count_lesions_from_scratch():
    """Toy bag: the grade is the number of lesion patches (0..4); healthy patches
    must end with little evidence, lesion patches with much."""
    torch.manual_seed(0)
    h = SeverityHead(16, 5)
    d = torch.nn.functional.normalize(torch.randn(16), dim=0) * 3
    from ips_suite.models.severity import optim_groups
    holder = torch.nn.Module()
    holder.h = h
    opt = torch.optim.AdamW(optim_groups(holder, h, None), lr=3e-3)
    for g in opt.param_groups:
        g['lr'] *= min(g.get('lr_mult', 1.0), 10.0)
    for _ in range(600):
        y = torch.randint(0, 5, (64,))
        les = torch.arange(10)[None] < y[:, None]
        x = torch.randn(64, 10, 16) + les[..., None] * d
        lp, parts = h(x)
        loss = torch.nn.functional.nll_loss(lp, y)
        opt.zero_grad(), loss.backward(), opt.step()
    acc = (lp.argmax(1) == y).float().mean()
    # patches overlap (noise 1 per dimension, lesion shift 3): exact counting is
    # out of reach; chance is 0.2. Measured 0.67 with these settings.
    assert acc > .5 and parts[les].mean() > 5 * parts[~les].mean()
    t = h.thresholds().detach()
    gap = parts[les].mean().detach()                       # one lesion's worth of evidence
    assert ((t[1:] - t[:-1]) / gap - 1).abs().max() < .3    # one threshold per lesion


def test_training_loop_end_to_end_for_each_kind():
    from types import SimpleNamespace
    from ips_suite.evaluation.metrics import IPSLoss
    from ips_suite.training.epoch import run_epoch
    for name in ('ddr_idx66_c16_448_sev', 'ddr_base448_sev'):
        conf, net = model(name)
        conf.B = 2
        S = conf.img_size
        data = [(torch.randn(2, 3, S, S), torch.tensor([0, 3]), torch.tensor([2 * i, 2 * i + 1])) for i in range(2)]

        class L(list):
            dataset = SimpleNamespace(aug_on_device=False)
        opt = torch.optim.AdamW(net.optim_groups(conf), lr=0)
        before = net.severity.thresholds().detach().clone()
        net.train()
        if hasattr(net, 'set_epoch'):
            net.set_epoch(5)
        base = conf.model == 'baseline'
        run_epoch(net, L(data), conf, CPU, opt, 20, IPSLoss(), base)
        assert not torch.equal(net.severity.thresholds().detach(), before)
        out = run_epoch(net, L(data), conf, CPU, None, 0, IPSLoss(), base, collect=True)
        sev = out['severity']
        assert sev.shape == ((4, 196) if base else (4, conf.M)) and (sev >= 0).all()
        t = net.severity.thresholds().detach().numpy()
        cum = 1 / (1 + np.exp(-(sev.sum(1)[:, None] - t[None])))
        p = np.asarray(out['y_prob'])
        assert np.allclose(p[:, ::-1].cumsum(1)[:, ::-1][:, 1:], cum, atol=1e-4)
