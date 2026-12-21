"""Tests of the evidence head and of the glance (design of 2026-12-21). CPU,
random weights."""
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path.insert(0, str(REPO / 'src'))

from ips_suite.config.experiments import make_conf                              # noqa: E402
from ips_suite.models.batching import _embed_from_store, _embed_single, _fill_store, _new_store  # noqa: E402
from ips_suite.models.evidence import EvidenceHead, quadrant, statistics        # noqa: E402
from ips_suite.models.factory import build_model                                # noqa: E402

DEV = torch.device('cpu')
RUNS = ['ddr_idx66_c16_ev', 'ddr_idx66_c16_glance', 'ddr_ips66_ev']
FAST = RUNS[:2]


def model(name):
    torch.manual_seed(0)
    conf = make_conf(name, 42)
    conf.pretrained = False
    return conf, build_model(conf, DEV)


def image(seed=0, S=896):
    return torch.randn(3, S, S, generator=torch.Generator().manual_seed(seed))


def wake(net):
    """Non-zero output weights, as after some training."""
    for lin in (net.evidence.out, getattr(net.evidence, 'out_glance', None)):
        if lin is not None:
            torch.nn.init.normal_(lin.weight)


def test_each_run_changes_only_its_part():
    for a, b, part in [('ddr_idx66_c16', 'ddr_idx66_c16_ev', {'evidence'}),
                       ('ddr_idx66_c16_ev', 'ddr_idx66_c16_glance', {'glance'}),
                       ('ddr_ips66', 'ddr_ips66_ev', {'evidence'})]:
        x, y = make_conf(a, 42), make_conf(b, 42)
        keys = (set(vars(x)) | set(vars(y))) - {'name', 'run_name'}
        assert {k for k in keys if x.get(k) != y.get(k)} == part


def test_statistics_by_hand():
    v = torch.tensor([[[1., 0.], [2., 3.], [4., 0.], [9., 9.]]])
    quad = torch.tensor([[0, 0, 3, -1]])                       # the last slot is empty
    f = statistics(v, quad)[0]
    e = lambda x: 1 - torch.exp(torch.tensor(-float(x)))
    want = torch.tensor([torch.log1p(torch.tensor(7.)), torch.log1p(torch.tensor(3.)),
                         torch.log1p(torch.tensor(4.)), torch.log1p(torch.tensor(3.)),
                         e(3) + e(4), e(3)])
    assert torch.allclose(f, want)


def test_quadrants():
    assert quadrant(torch.tensor([0, 0, 500, 500]), torch.tensor([0, 500, 0, 500]), 896).tolist() == [0, 1, 2, 3]


def test_head_counts_where_attention_cannot():
    """1 or 10 copies of a patch: same average, different evidence."""
    conf, net = model('ddr_idx66_c16_ev')
    net.eval()
    z = torch.randn(1, 1, conf.D)
    one, ten = z, z.expand(1, 10, conf.D)
    assert torch.allclose(net.transf(one), net.transf(ten), atol=1e-5)
    a = statistics(net.evidence.values(one), torch.zeros(1, 1, dtype=torch.long))
    b = statistics(net.evidence.values(ten), torch.zeros(1, 10, dtype=torch.long))
    assert (b[0, :8] > a[0, :8]).all()                         # amount
    assert torch.allclose(a[0, 8:16], b[0, 8:16])              # strength


def test_head_is_blind_to_flips_and_patch_order():
    v, S = torch.rand(1, 10, 8), 896
    r, c = torch.randint(0, S, (10,)), torch.randint(0, S, (10,))
    f = statistics(v, quadrant(r, c, S)[None])
    assert torch.allclose(f, statistics(v, quadrant(S - 1 - r, c, S)[None]))
    assert torch.allclose(f, statistics(v, quadrant(c, r, S)[None]))
    p = torch.randperm(10)
    assert torch.allclose(f, statistics(v[:, p], quadrant(r[p], c[p], S)[None]))


@pytest.mark.parametrize('name', FAST)
def test_starts_as_the_model_without_it(name):
    _, net = model(name)
    _, ref = model('ddr_idx66_c16')
    miss = net.load_state_dict(ref.state_dict(), strict=False)
    assert not miss.unexpected_keys and all('evidence' in k for k in miss.missing_keys)
    net.eval(); ref.eval()
    img = image()
    with torch.no_grad():
        a, b = net.ips(img), ref.ips(img)
        assert torch.equal(a, b)
        assert torch.allclose(net.classify(_embed_single(net, img, a)),
                              ref.classify(_embed_single(ref, img, b)), atol=1e-6)


@pytest.mark.parametrize('name', RUNS)
def test_reported_parts_sum_to_the_logits(name):
    conf, net = model(name)
    wake(net)
    net.eval()
    imgs, store = [image(1), image(2)], _new_store(1)
    with torch.no_grad():
        for b, img in enumerate(imgs):
            rc = net.ips(img) if name in FAST else net.spec.candidates[b * 7:b * 7 + 10]
            _fill_store(net, store, img, rc, b)
        emb = _embed_from_store(net, store, 2)
        z = net.classify(emb).numpy()
        parts = net.evidence_report(emb)
    s = parts['average'] + sum(v.sum((2, 3)) for k, v in parts.items() if k != 'average')
    assert set(parts) == {'average', 'judge'} | ({'glance'} if net.glance else set())
    assert abs(s - z).max() < 1e-4


def test_batch_context_belongs_to_each_image():
    """Batched and one-by-one give the same logits: no mix-up between images."""
    _, net = model('ddr_idx66_c16_glance')
    wake(net)
    net.eval()
    imgs = torch.stack([image(1), image(2) * 3, image(3) * .2])
    with torch.no_grad():
        store = _new_store(1)
        for b in range(3):
            _fill_store(net, store, imgs[b], net.ips(imgs[b]), b)
        z = net.classify(_embed_from_store(net, store, 3))
        for b in range(3):
            x = imgs[b].clone()
            assert torch.allclose(z[b], net.classify(_embed_single(net, x, net.ips(x)))[0], atol=1e-4)
        # a glance of another image is never used, with or without a fresh pass
        net.ips(imgs[0])
        rc = net.ips(imgs[1])
        fresh = net.classify(_embed_single(net, imgs[1], rc))
        net.ips(imgs[0])
        assert torch.allclose(net.classify(_embed_single(net, imgs[1], rc)), fresh, atol=1e-5)


def test_one_indexer_pass_at_inference():
    _, net = model('ddr_idx66_c16_glance')
    net.eval()
    n = []
    net.indexer.body[0].register_forward_hook(lambda *_: n.append(1))
    img = image()
    with torch.no_grad():
        net.classify(_embed_single(net, img, net.ips(img)))
    assert len(n) == 1


def test_no_context_is_an_error():
    conf, net = model('ddr_idx66_c16_ev')
    with pytest.raises(RuntimeError):
        net.classify(torch.randn(2, 10, conf.D))


def test_glance_statistics_measure_patches_worth():
    """Constant evidence 1 everywhere: the amount is the inside area in patches."""
    _, net = model('ddr_idx66_c16_glance')
    e = torch.ones(8, 56, 56)
    f = net.glance_statistics(e)
    n_in = int(net.inside(56, 56, 896, 896, DEV).sum())
    assert torch.allclose(torch.expm1(f[:8]), torch.full((8,), n_in * (16 / 66) ** 2), rtol=1e-4)
    # same cells as the selection may choose
    e2 = e.clone(); e2[:, 0, 0] = 1e6                          # patch would leave the image
    assert torch.equal(net.glance_statistics(e2), f)


def test_grade_loss_reaches_the_head_and_never_the_indexer():
    _, net = model('ddr_idx66_c16_glance')
    wake(net)
    net.train(); net.set_epoch(5)
    store = _new_store(1)
    for b in range(2):
        img = image(b)
        _fill_store(net, store, img, net.ips(img), b)
    net.zero_grad(set_to_none=True)
    net.classify(_embed_from_store(net, store, 2)).square().sum().backward()
    assert net.evidence.value.weight.grad.abs().sum() > 0
    assert net.evidence.out_glance.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in net.indexer.parameters())


def test_judge_teaches_the_glance_without_changing():
    _, net = model('ddr_idx66_c16_glance')
    net.train(); net.set_epoch(5)
    torch.nn.init.normal_(net.evidence.value.weight, std=.3)
    img = image()
    judge = {k: v.clone() for k, v in net.state_dict().items() if not k.startswith('indexer')}
    rc = net.select_rc(img)
    for _ in range(40):
        net.reseed(0)
        net.distill(img, rc)
    assert net._ev[-1] < .5 * net._ev[0] and net._kl[-1] < net._kl[0]
    after = net.state_dict()
    assert all(torch.equal(v, after[k]) for k, v in judge.items())
    log = net.pop_log()
    assert log['glance_loss'] > 0 and log['indexer_steps'] == 40


def test_warm_up_uses_the_right_image():
    _, net = model('ddr_idx66_c16_glance')
    net.train(); net.set_epoch(0)
    a, b = image(1), image(2) * 2
    net.ips(a)
    store = _new_store(1)
    _fill_store(net, store, b, net.random_positions(10, 896, 896, DEV).new_zeros(10, 3), 0)
    got = store['context'][0][1]
    net.index_scores(b)
    assert torch.allclose(got, net._glance[1])


@pytest.mark.parametrize('name', ['ddr_idx66_c16_glance', 'ddr_idx66_c16_glanceup'])
def test_training_and_evaluation_loop_end_to_end(name):
    """run_epoch, with collection of the exact parts, on 4 tiny batches."""
    import numpy as np
    from types import SimpleNamespace
    from ips_suite.evaluation.metrics import IPSLoss
    from ips_suite.training.epoch import run_epoch
    conf, net = model(name)
    conf.B = 2
    before = net.evidence.out_glance.weight.detach().clone()
    data = [(torch.stack([image(i), image(i + 9)]), torch.tensor([0, 3]), torch.tensor([2 * i, 2 * i + 1]))
            for i in range(2)]

    class L(list):
        dataset = SimpleNamespace(aug_on_device=False)
    opt = torch.optim.AdamW(net.parameters(), lr=0)
    net.train(); net.set_epoch(5)
    run_epoch(net, L(data), conf, DEV, opt, 20, IPSLoss(), False)
    assert not torch.equal(net.evidence.out_glance.weight, before)      # it has learned something
    out = run_epoch(net, L(data), conf, DEV, None, 0, IPSLoss(), False, collect=True)
    ev = out['evidence']
    z = ev['average'] + ev['judge'].sum((2, 3)) + ev['glance'].sum((2, 3))
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    assert ev['glance'].shape == (4, 5, 3, 8) and np.allclose(p, out['y_prob'], atol=1e-4)
