"""Tests of the grade-trained indexer, the GMIC-style control (design
2026-12-28_gmic-control). CPU, random weights."""
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'analysis')]

from ips_suite.config.experiments import make_conf                    # noqa: E402
from ips_suite.models.factory import build_model                      # noqa: E402

CPU = torch.device('cpu')
GMIC, PLAIN = 'ddr_idx66_c16_448_gmic', 'ddr_idx66_c16_448'


def model(name):
    conf = make_conf(name, 42)
    conf.pretrained = False
    return conf, build_model(conf, CPU)


def image(S=448, seed=1):
    return torch.randn(3, S, S, generator=torch.Generator().manual_seed(seed))


def test_run_differs_from_c16_by_the_training_signal_only():
    a, b = vars(make_conf(GMIC, 42)), vars(make_conf(PLAIN, 42))
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {'idx_train', 'name', 'run_name'}


def test_one_map_per_grade_step_and_score_is_the_sum_of_normalised_maps():
    conf, net = model(GMIC)
    assert net.indexer.body[-1].out_channels == conf.n_class - 1
    net.eval()
    x = image()
    with torch.no_grad():
        a = net.indexer.body(x[None])[0]
        s = net.index_scores(x)
    a = torch.sigmoid(a)
    lo, hi = a.amin((1, 2), keepdim=True), a.amax((1, 2), keepdim=True)
    assert torch.allclose(s, ((a - lo) / (hi - lo)).sum(0), atol=1e-5)
    assert float(s.max()) <= conf.n_class - 1 + 1e-5
    assert net.ips(x).shape == (conf.M, 3)


def test_plain_indexer_is_unchanged():
    _, net = model(PLAIN)
    assert net.indexer.body[-1].out_channels == 1 and not net.wants_label


@pytest.mark.parametrize('y', [0, 2, 4])
def test_grade_step_trains_the_indexer_only_and_needs_the_label(y):
    _, net = model(GMIC)
    net.train()
    net.set_epoch(5)
    assert net.wants_label
    with pytest.raises(RuntimeError):
        net.ips(image())
    ix0 = {k: v.clone() for k, v in net.indexer.state_dict().items()}
    enc0 = {k: v.clone() for k, v in net.encoder.state_dict().items()}
    net.label = torch.tensor(y)
    net.ips(image())
    assert net.label is None                       # used once
    log = net.pop_log()
    assert log['indexer_steps'] == 1 and log['indexer_kl'] > 0
    ix1, enc1 = net.indexer.state_dict(), net.encoder.state_dict()
    assert any(not torch.equal(ix1[k], ix0[k]) for k in ix1 if k.endswith('weight'))
    assert all(torch.equal(enc1[k], enc0[k]) for k in enc1 if not k.endswith('num_batches_tracked')
               and 'running' not in k)
    assert all(p.grad is None for p in net.indexer.parameters())


def test_grade_loss_matches_the_formula():
    """BCE of top-t pooled sigmoid maps against 'grade >= c'."""
    _, net = model(GMIC)
    net.train()
    net.set_epoch(5)
    x = image()
    net.indexer.train()
    with torch.no_grad():
        a = torch.sigmoid(net.indexer.body(x[None])[0]).flatten(1)
    k = max(1, round(0.02 * a.shape[1]))
    p = a.topk(k, 1).values.mean(1)
    t = torch.tensor([1., 1., 0., 0.])
    want = torch.nn.functional.binary_cross_entropy(p, t).item()
    net.label = torch.tensor(2)
    net.grade_step(x)
    assert abs(net.pop_log()['indexer_kl'] - want) < 1e-4


def test_learns_a_bright_spot_on_easy_data():
    """Sick images carry a bright square; after some steps the saliency sum is
    higher on the square than elsewhere, and the chosen patch covers it."""
    torch.manual_seed(0)
    _, net = model(GMIC)
    net.train()
    net.set_epoch(5)
    for g in net.idx_opt.param_groups:
        g['lr'] = 1e-2
    gen = torch.Generator().manual_seed(0)

    def sample(sick):
        x = 0.1 * torch.randn(3, 448, 448, generator=gen)
        if sick:
            r, c = torch.randint(40, 340, (2,), generator=gen).tolist()
            x[:, r:r + 48, c:c + 48] += 3.0
            return x, (r, c)
        return x, None
    for i in range(160):
        x, _ = sample(i % 2)
        net.label = torch.tensor(4 if i % 2 else 0)
        net.grade_step(x)
    net.eval()
    hits = 0
    for _ in range(6):
        x, (r, c) = sample(True)
        top = net.ips(x)[0, 1:].tolist()
        hits += abs(top[0] + 33 - (r + 24)) < 48 and abs(top[1] + 33 - (c + 24)) < 48
    assert hits >= 5


def test_epoch_loop_gives_the_label(monkeypatch):
    from ips_suite.training import epoch as ep
    conf, net = model(GMIC)
    conf.B = 2
    seen = []
    orig = net.grade_step

    def spy(img):
        seen.append(int(net.label))
        return orig(img)
    monkeypatch.setattr(net, 'grade_step', spy)
    net.set_epoch(5)
    class Loader(list):
        dataset = None
    data = Loader([(torch.stack([image(seed=1), image(seed=2)]), torch.tensor([3, 1]), torch.tensor([0, 1]))])
    opt = torch.optim.SGD(net.parameters(), lr=0.0)
    ep.run_epoch(net, data, conf, CPU, opt, 5, torch.nn.CrossEntropyLoss())
    assert seen == [3, 1]


def test_refuses_tiles_and_glance():
    for kw in (dict(idx_tile=256), dict(glance=True, evidence=8), dict(idx_train='nope')):
        conf = make_conf(GMIC, 42)
        conf.pretrained = False
        for k, v in kw.items():
            setattr(conf, k, v)
        with pytest.raises(ValueError):
            build_model(conf, CPU)
