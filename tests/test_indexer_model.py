"""Tests of IndexerNet and of the gated aggregator (design of 2026-12-12).

Each test checks one sentence of the design document; CPU, random weights.
"""
import copy
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path.insert(0, str(REPO / 'src'))

from ips_suite.config.experiments import make_conf          # noqa: E402
from ips_suite.models.batching import _embed_single         # noqa: E402
from ips_suite.models.factory import build_model            # noqa: E402
from ips_suite.models.indexer import STRIDE                 # noqa: E402

DEV = torch.device('cpu')


def model(name):
    torch.manual_seed(0)
    conf = make_conf(name, 42)
    conf.pretrained = False
    return conf, build_model(conf, DEV)


def image(seed=0, S=896):
    return torch.randn(3, S, S, generator=torch.Generator().manual_seed(seed))


def test_registry_chain_changes_one_part_at_a_time():
    keys = ('aggregator', 'model', 'positions', 'scales', 'M', 'img_size', 'B', 'lr', 'n_epoch')
    c0, c1, c2, c3 = (make_conf(n, 42) for n in ('ddr_ips66', 'ddr_ips66_gated', 'ddr_idx66_grid', 'ddr_idx66'))
    diff = lambda a, b: {k for k in keys if a.get(k) != b.get(k)}   # noqa: E731
    assert diff(c0, c1) == {'aggregator'}
    assert diff(c1, c2) == {'model', 'positions'}                  # positions is new: grid
    assert c2.positions == 'grid' and diff(c2, c3) == {'positions'}


def test_free_positions_inside_and_separated():
    conf, net = model('ddr_idx66')
    net.eval()
    for seed in range(3):
        rc = net.ips(image(seed))
        assert rc.shape == (10, 3) and (rc[:, 0] == 0).all()
        assert int(rc[:, 1:].min()) >= 0 and int(rc[:, 1:].max()) <= 896 - 66
        d = (rc[:, None, 1:] - rc[None, :, 1:]).abs().max(-1).values
        # local maxima of a 5 x 5 cell window are at least 3 cells apart
        assert int(d[~torch.eye(10, dtype=torch.bool)].min()) >= 3 * STRIDE


def test_grid_positions_are_ips_candidates():
    conf, net = model('ddr_idx66_grid')
    net.eval()
    rc = net.ips(image())
    cand = {tuple(x) for x in net.spec.candidates.tolist()}
    assert all(tuple(x) in cand for x in rc.tolist()) and len({tuple(x) for x in rc.tolist()}) == 10


@pytest.mark.parametrize('name', ['ddr_idx66', 'ddr_ips66_gated'])
def test_contributions_sum_exactly_to_the_logits(name):
    conf, net = model(name)
    net.eval()
    img = image()
    with torch.no_grad():
        emb = _embed_single(net, img, net.ips(img))              # (1, M, D)
        z = net.classify(emb)
        a = net.transf.get_scores(emb)                           # (1, M)
        e = net.head(emb)                                        # (1, M, C)
        contrib = a.unsqueeze(-1) * e
    assert torch.allclose(a.sum(-1), torch.ones(1))
    assert torch.allclose(contrib.sum(1), z, atol=1e-5)


def test_distillation_trains_only_the_indexer():
    conf, net = model('ddr_idx66')
    net.train()
    net.set_epoch(5)                                             # after warm-up
    others = {k: v.clone() for k, v in net.state_dict().items() if not k.startswith('indexer')}
    idx_before = {k: v.clone() for k, v in net.indexer.state_dict().items()}
    net.ips(image())
    after = net.state_dict()
    # encoder, projector, aggregator, head: unchanged, BatchNorm statistics included
    assert all(torch.equal(others[k], after[k]) for k in others)
    assert any(not torch.equal(idx_before[k], v) for k, v in net.indexer.state_dict().items()
               if v.dtype.is_floating_point)
    # no gradient left for the main optimiser
    assert all(p.grad is None for p in net.parameters())


def test_main_optimiser_does_not_move_the_indexer():
    conf, net = model('ddr_idx66')
    net.train()
    net.set_epoch(5)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=0.1)
    img = image()
    rc = net.ips(img)
    snap = {k: v.clone() for k, v in net.indexer.state_dict().items()}
    opt.zero_grad()
    net.classify(_embed_single(net, img, rc)).sum().backward()
    opt.step()
    assert all(torch.equal(snap[k], v) for k, v in net.indexer.state_dict().items())


def test_distillation_reduces_the_kl_on_a_fixed_image():
    conf, net = model('ddr_idx66')
    net.train()
    net.set_epoch(5)
    net.n_explore = 30
    img = image()
    rc = net.select_rc(img)
    kls = []
    for _ in range(40):
        net.reseed(0)                                            # same random positions
        net.distill(img, rc)
        kls.append(net._kl[-1])
    assert kls[-1] < 0.5 * kls[0]
    log = net.pop_log()
    assert log['indexer_steps'] == 40 and net.pop_log()['indexer_steps'] == 0


def test_warm_up_draws_random_positions_then_uses_the_indexer():
    conf, net = model('ddr_idx66')
    img = image()
    net.eval()
    chosen = net.ips(img)
    net.train()
    net.set_epoch(0)
    assert not torch.equal(net.ips(img), chosen)
    net.set_epoch(conf.idx_warmup_epochs)
    rc = net.select_rc(img)
    assert torch.equal(net.ips(img)[:, 1:], rc)


def test_weights_file_holds_the_indexer():
    conf, net = model('ddr_idx66')
    sd = net.state_dict()
    assert any(k.startswith('indexer.') for k in sd)
    conf2, net2 = model('ddr_idx66')
    for p in net2.indexer.parameters():
        torch.nn.init.zeros_(p)
    net2.load_state_dict(sd)
    net.eval(), net2.eval()
    img = image()
    assert torch.equal(net.ips(img), net2.ips(img))


def test_score_map_follows_the_candidates():
    conf, net = model('ddr_idx66')
    m = net.score_map(image())
    assert m.shape == (net.spec.N,)
