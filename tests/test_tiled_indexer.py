"""Tests of the tiled indexer (design 2026-12-28_tiled-indexer). CPU, random weights."""
import copy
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
from ips_suite.models.indexer import LAYOUTS, Indexer                 # noqa: E402

nn, F = torch.nn, torch.nn.functional
CPU = torch.device('cpu')
TILED, PLAIN = 'ddr_idx66_c16_448_t256', 'ddr_idx66_c16_448'


def indexer(cell=16, context=111, seed=0):
    torch.manual_seed(seed)
    ix = Indexer((16, 32, 64), 3, cell=cell, context=context)
    with torch.no_grad():                      # BatchNorm far from identity
        for m in ix.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.uniform_(-.5, .5)
                m.running_var.uniform_(.5, 2)
                m.weight.uniform_(.5, 1.5)
                m.bias.uniform_(-.3, .3)
    return ix


def image(H, W=None, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(3, H, W or H, generator=g)


@pytest.mark.parametrize('layout', sorted(LAYOUTS))
def test_geometry_matches_the_layout(layout):
    ix = indexer(*layout)
    s, P, R = ix.geometry(len(ix.body))
    assert (s, R) == (ix.cell, ix.context)


@pytest.mark.parametrize('layout', sorted(LAYOUTS))
@pytest.mark.parametrize('H,W,tile', [(448, 448, 64), (448, 448, 256), (500, 470, 96), (130, 300, 32)])
def test_tiled_score_map_is_the_full_one(layout, H, W, tile):
    ix = indexer(*layout).eval()
    if tile % ix.cell:
        tile = ix.cell * max(1, tile // ix.cell)
    x = image(H, W)
    with torch.no_grad():
        full = ix(x[None])[0]
    tiled = ix.tiled_scores(x, tile)
    assert tiled.shape == full.shape
    assert torch.allclose(tiled, full, atol=1e-5, rtol=1e-5), (tiled - full).abs().max()


def bn_inputs(ix, x):
    """Batch statistics of every BatchNorm in a training-mode pass on the whole image."""
    got = []
    hooks = [m.register_forward_hook(lambda m, i, o: got.append(i[0].detach()))
             for m in ix.body if isinstance(m, nn.BatchNorm2d)]
    ix.train()
    ix(x[None])
    for h in hooks:
        h.remove()
    return got


@pytest.mark.parametrize('tile', [64, 160])
def test_tiled_batch_statistics_are_those_of_the_whole_image(tile):
    ix = indexer()
    x = image(448)
    ref = bn_inputs(copy.deepcopy(ix), x)
    stats = ix.batch_stats(x, tile)
    assert len(stats) == len(ref)
    for (mean, var, n), r in zip(stats, ref):
        assert n == r.shape[2] * r.shape[3]
        assert torch.allclose(mean, r.mean((0, 2, 3)), atol=1e-5)
        assert torch.allclose(var, r.var((0, 2, 3), unbiased=False), atol=1e-4, rtol=1e-4)


def cells(ix, H, n=26, seed=3):
    h = ix.out_len(H, len(ix.body))
    g = torch.Generator().manual_seed(seed)
    c = torch.randint(0, h, (n, 2), generator=g)
    c[:4] = torch.tensor([[0, 0], [h - 1, h - 1], [0, h - 1], [h // 2, 0]])      # borders too
    return c


def test_window_scores_and_running_statistics_equal_the_training_pass():
    ix = indexer()
    x = image(448)
    c = cells(ix, 448)
    ref = copy.deepcopy(ix).train()
    s_full = ref(x[None])[0]
    stats = ix.batch_stats(x, 128)
    ix.train()
    s_win = ix.window_scores(x, c, stats)
    assert torch.allclose(s_win, s_full[c[:, 0], c[:, 1]], atol=1e-4, rtol=1e-4)
    ix.update_running_stats(stats)
    for a, b in zip(ix.modules(), ref.modules()):
        if isinstance(a, nn.BatchNorm2d):
            assert torch.allclose(a.running_mean, b.running_mean, atol=1e-5)
            assert torch.allclose(a.running_var, b.running_var, atol=1e-4, rtol=1e-4)
            assert int(a.num_batches_tracked) == int(b.num_batches_tracked)


def full_with_constant_stats(ix, x):
    """Whole-image pass whose BatchNorms use the batch statistics, detached."""
    h = x[None]
    for m in ix.body:
        if isinstance(m, nn.BatchNorm2d):
            mean, var = h.mean((0, 2, 3)).detach(), h.var((0, 2, 3), unbiased=False).detach()
            h = F.batch_norm(h, mean, var, m.weight, m.bias, False, 0.0, m.eps)
        else:
            h = m(h)
    return h[0, 0]


def grads(ix):
    return torch.cat([p.grad.flatten() for p in ix.parameters() if p.grad is not None])


def test_window_gradient_is_the_full_gradient_with_constant_statistics():
    x = image(448)
    a, b, c_ = indexer(), indexer(), indexer()
    c = cells(a, 448)
    target = torch.softmax(torch.randn(len(c), generator=torch.Generator().manual_seed(5)), 0)

    def loss(s):
        return F.kl_div(F.log_softmax(s, 0), target, reduction='sum')
    a.train()
    loss(a.window_scores(x, c, a.batch_stats(x, 128))).backward()
    loss(full_with_constant_stats(b, x)[c[:, 0], c[:, 1]]).backward()
    assert torch.allclose(grads(a), grads(b), atol=1e-5, rtol=1e-4)
    c_.train()
    loss(c_(x[None])[0][c[:, 0], c[:, 1]]).backward()                # true training-mode gradient
    g, t = grads(a), grads(c_)
    rel = float((g - t).norm() / t.norm())
    cos = float(F.cosine_similarity(g, t, 0))
    print(f'window gradient vs full training-mode gradient: relative difference {rel:.3f}, cosine {cos:.3f}')
    assert cos > 0.5


def model(name, seed=0):
    torch.manual_seed(seed)
    conf = make_conf(name, 42)
    conf.pretrained = False
    return conf, build_model(conf, CPU)


def test_run_differs_from_c16_by_the_tile_only():
    a, b = vars(make_conf(TILED, 42)), vars(make_conf(PLAIN, 42))
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {'idx_tile', 'name', 'run_name'}


def test_tiled_model_selects_the_same_patches():
    _, plain = model(PLAIN)
    _, tiled = model(TILED)
    tiled.load_state_dict(plain.state_dict())
    plain.eval(), tiled.eval()
    x = image(448)
    assert torch.equal(plain.ips(x), tiled.ips(x))


def test_tiled_distillation_step_matches_the_plain_scores_and_trains():
    conf, net = model(TILED)
    net.train()
    net.set_epoch(5)
    before = {k: v.clone() for k, v in net.indexer.state_dict().items()}
    net.ips(image(448))
    log = net.pop_log()
    assert log['indexer_steps'] == 1 and log['indexer_kl'] is not None
    after = net.indexer.state_dict()
    assert any(not torch.equal(after[k], before[k]) for k in after if k.endswith('weight'))
    assert any(not torch.equal(after[k], before[k]) for k in after if k.endswith('running_mean'))


def test_refuses_a_tile_off_the_cell_and_glance_or_summary():
    for kw in (dict(idx_tile=100), dict(idx_tile=256, head='severity', summary='local')):
        conf = make_conf(TILED, 42)
        conf.pretrained = False
        for k, v in kw.items():
            setattr(conf, k, v)
        with pytest.raises(ValueError):
            build_model(conf, CPU)
