"""Tests of the indexer summary (design 2026-12-22_indexer-summary). CPU, random weights."""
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
from ips_suite.models.batching import (_embed_single, _embed_from_store,  # noqa: E402
                                       _fill_store, _new_store)
from ips_suite.models.factory import build_model                      # noqa: E402

CPU = torch.device('cpu')
BASE = 'ddr_idx66_c16_448_sev'
RUNS = ['ddr_idx66_c16_448_sev_local', 'ddr_idx66_c16_448_sev_global']
F = torch.nn.functional


def model(name, seed=0):
    torch.manual_seed(seed)
    conf = make_conf(name, 42)
    conf.pretrained = False
    return conf, build_model(conf, CPU).eval()


def randomise_gain(net, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        net.summary_gain.weight.copy_(torch.randn(net.summary_gain.weight.shape, generator=g) * .3)


def bag(net, imgs):
    store = _new_store(len(net.spec.sizes))
    keeps = []
    for b, img in enumerate(imgs):
        keep = net.ips(img)
        keeps.append(keep)
        _fill_store(net, store, img, keep, b)
    return _embed_from_store(net, store, len(imgs)), keeps


@pytest.mark.parametrize('name', RUNS)
def test_each_run_differs_from_the_severity_run_by_the_summary_only(name):
    a, b = vars(make_conf(name, 42)), vars(make_conf(BASE, 42))
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {'summary', 'name', 'run_name'}


@pytest.mark.parametrize('name', RUNS)
def test_at_the_start_the_model_is_the_severity_model(name):
    _, base = model(BASE)
    conf, net = model(name)
    missing, unexpected = net.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and {k.split('.')[0] for k in missing} == {'summary_gain'}
    img = torch.randn(3, conf.img_size, conf.img_size)
    with torch.no_grad():
        a = base.classify(_embed_single(base, img, base.ips(img)))
        b = net.classify(_embed_single(net, img, net.ips(img)))
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize('name', RUNS)
def test_parts_are_evidence_times_gate_times_summary_and_sum_to_the_severity(name):
    conf, net = model(name)
    randomise_gain(net)
    S = conf.img_size
    imgs = [torch.randn(3, S, S), torch.randn(3, S, S)]
    with torch.no_grad():
        emb, keeps = bag(net, imgs)
        m = net._summary_scale.clone()
        lp = net.classify(emb)
    parts = net.last_parts
    want = net.severity.evidence(emb) * torch.sigmoid(net.transf.get_logits(emb)) * m
    want = want * (emb.abs().sum(-1) > 0)
    assert torch.allclose(parts, want, atol=1e-5) and (parts >= 0).all()
    assert torch.allclose(lp, net.severity.log_probs(parts.sum(1)), atol=1e-5)
    for b, img in enumerate(imgs):          # batch order = image order
        alone = net.summary_scale_at(img, keeps[b][:, 1:])
        assert torch.allclose(m[b, :len(alone)], alone, atol=1e-5)
    if name.endswith('global'):
        assert torch.allclose(m[0, :len(keeps[0])], m[0, 0].expand(len(keeps[0])))
        assert not torch.allclose(m[0, 0], m[1, 0])
    else:
        assert m[0, :len(keeps[0])].std() > 0


@pytest.mark.parametrize('name', RUNS)
def test_local_factor_reads_the_cell_under_the_patch_centre(name):
    conf, net = model(name)
    randomise_gain(net)
    img = torch.randn(3, conf.img_size, conf.img_size)
    rc = net.ips(img)[:, 1:]
    with torch.no_grad():
        f = net.summary_features(img[None])[0]
        cells = net.cells_of(rc, f.shape[1:])
        if name.endswith('local'):
            x = f[:, cells[:, 0], cells[:, 1]].t()
        else:
            x = torch.cat([f.mean((1, 2)), f.amax((1, 2))])[None].expand(len(rc), -1)
        want = F.softplus(net.summary_gain(x))[:, 0]
    assert torch.allclose(net.summary_scale_at(img, rc), want, atol=1e-5)


@pytest.mark.parametrize('name', RUNS)
def test_inference_reuses_the_selection_pass_and_gives_the_same_factor(name):
    conf, net = model(name)
    randomise_gain(net)
    img = torch.randn(3, conf.img_size, conf.img_size)
    calls = []
    h = net.indexer.body[0].register_forward_hook(lambda *a: calls.append(1))
    with torch.no_grad():
        keep = net.ips(img)
        n_sel = len(calls)
        net.classify(_embed_single(net, img, keep))
    h.remove()
    assert n_sel == 1 and len(calls) == 1                         # no second indexer pass
    m_cached = net.last_parts.clone()
    with torch.no_grad():
        net._summary_cache = None                             # force a fresh pass
        net.classify(_embed_single(net, img, keep))
    assert torch.allclose(net.last_parts, m_cached, atol=1e-5)


@pytest.mark.parametrize('name', RUNS)
def test_the_grade_trains_the_indexer(name):
    conf, net = model(name)
    randomise_gain(net)
    net.train()
    net.set_epoch(5)                                          # after the random warm-up
    S = conf.img_size
    emb, _ = bag(net, [torch.randn(3, S, S), torch.randn(3, S, S)])
    for p in net.indexer.parameters():
        p.grad = None
    lp = net.classify(emb)
    F.nll_loss(lp, torch.tensor([0, 3])).backward()
    g = net.indexer.body[0].weight.grad
    assert g is not None and g.abs().sum() > 0
    assert net.indexer.body[-1].weight.grad is None           # the score layer is not on this path
    assert net.summary_gain.weight.grad.abs().sum() > 0


@pytest.mark.parametrize('name', RUNS)
def test_maps_probe_matches_the_bag(name):
    conf, net = model(name)
    randomise_gain(net)
    img = torch.randn(3, conf.img_size, conf.img_size)
    with torch.no_grad():
        keep = net.ips(img)
        net.classify(_embed_single(net, img, keep))
    import probe_severity_maps as P
    one = P.patch_parts(net, img, keep[:, 1:].numpy())
    assert np.allclose(one, net.last_parts[0].numpy()[:len(keep)], atol=1e-4)


def test_base_model_is_unchanged():
    _, net = model(BASE)
    assert getattr(net, 'summary', None) is None and not hasattr(net, 'summary_gain')


def test_refuses_without_the_severity_head():
    conf = make_conf('ddr_idx66_c16_448', 42)
    conf.pretrained = False
    conf.summary = 'local'
    with pytest.raises(ValueError):
        build_model(conf, CPU)


def test_training_loop_end_to_end():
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
        opt = torch.optim.AdamW(net.optim_groups(conf), lr=1e-3)
        net.train()
        net.set_epoch(5)
        w0 = net.summary_gain.weight.detach().clone()
        run_epoch(net, L(data), conf, CPU, opt, 20, IPSLoss(), False)
        assert not torch.equal(net.summary_gain.weight.detach(), w0)
        out = run_epoch(net, L(data), conf, CPU, None, 0, IPSLoss(), False, collect=True)
        assert out['severity'].shape == (4, conf.M) and (out['severity'] >= 0).all()
        assert np.allclose(np.asarray(out['y_prob']).sum(1), 1, atol=1e-4)
