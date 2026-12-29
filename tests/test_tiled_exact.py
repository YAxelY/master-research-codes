"""Exact backward of the tiled indexer (design 2026-12-29_tiled-exact): the
gradient of the window loss, completed through the whole-image BatchNorm
statistics, equals the gradient of one ordinary training pass. CPU."""
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'analysis')]

import torch.nn.functional as F                                          # noqa: E402
from ips_suite.config.experiments import make_conf                     # noqa: E402
from ips_suite.models.indexer import Indexer                           # noqa: E402

CELLS = torch.tensor([[0, 0], [2, 7], [5, 3], [9, 9], [4, 4], [7, 1]])


def setup(seed=0, S=160):
    torch.manual_seed(seed)
    net = Indexer((16, 32, 64), 3, cell=16, context=111).double()
    for m in net.modules():                    # non-trivial affine BatchNorm
        if isinstance(m, torch.nn.BatchNorm2d):
            m.weight.data.uniform_(0.5, 1.5)
            m.bias.data.uniform_(-0.3, 0.3)
    img = torch.randn(3, S, S, dtype=torch.float64)
    target = torch.softmax(torch.randn(len(CELLS), dtype=torch.float64), 0)
    return net, img, target


def kl(s, target):
    return F.kl_div(F.log_softmax(s, 0), target, reduction='sum')


def grads(net):
    return torch.cat([p.grad.flatten() for p in net.parameters()])


def full_gradient(net, img, target):
    net.train()
    net.zero_grad()
    s = net(img.unsqueeze(0))[0]
    kl(s[CELLS[:, 0], CELLS[:, 1]], target).backward()
    return grads(net)


def tiled_gradient(net, img, target, tile, exact):
    net.train()
    net.zero_grad()
    stats = net.batch_stats(img, tile)
    use = [(m.clone().requires_grad_(), v.clone().requires_grad_()) for m, v, _ in stats] if exact else stats
    kl(net.window_scores(img, CELLS, use), target).backward()
    if exact:
        net.stats_backward(img, tile, stats, [(m.grad, v.grad) for m, v in use])
    return grads(net)


@pytest.mark.parametrize('tile', [64, 96, 160])
def test_exact_gradient_equals_full_pass(tile):
    net, img, target = setup()
    g_full = full_gradient(net, img, target)
    g_exact = tiled_gradient(net, img, target, tile, exact=True)
    assert torch.allclose(g_exact, g_full, rtol=1e-6, atol=1e-9), (g_exact - g_full).abs().max()


def test_approximate_gradient_differs():
    net, img, target = setup(seed=1)
    g_full = full_gradient(net, img, target)
    g_apx = tiled_gradient(net, img, target, 64, exact=False)
    cos = F.cosine_similarity(g_apx, g_full, 0)
    assert cos < 0.999          # what the exact backward corrects


def test_config_and_refusal():
    c = make_conf('ddr_idx66_c16_448_t256x', 42)
    a, b = vars(c), vars(make_conf('ddr_idx66_c16_448_t256', 42))
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {'idx_tile_grad', 'name', 'run_name'}
    from ips_suite.models.factory import build_model
    c.pretrained = False
    c.idx_tile_grad = 'nope'
    with pytest.raises(ValueError):
        build_model(c, torch.device('cpu'))


def test_patch128_config():
    a, b = vars(make_conf('ddr_idx128_c16', 42)), vars(make_conf('ddr_idx66_c16', 42))
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {'scales', 'nms_px', 'name', 'run_name', 'note'} - {'note'}
    assert a['scales'] == [128] and a['nms_px'] == 48 and a['img_size'] == 896
