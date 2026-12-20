"""Tests of the indexer's second round (2026-12-20): centre size, context,
IPS aggregator, analytic patch descriptors. CPU, random weights.
"""
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path.insert(0, str(REPO / 'src'))

import torch.nn as nn                                         # noqa: E402

from ips_suite.config.experiments import make_conf          # noqa: E402
from ips_suite.models.descriptors import NAMES, N_DESC, patch_descriptors, IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from ips_suite.models.factory import build_model            # noqa: E402
from ips_suite.models.indexer import LAYOUTS, Indexer, layout_stride_rf  # noqa: E402

DEV = torch.device('cpu')
NEW = {'ddr_idx66_cross': {'aggregator'},
       'ddr_idx66_c4': {'idx_cell', 'nms_px'}, 'ddr_idx66_c16': {'idx_cell', 'nms_px'},
       'ddr_idx66_c32': {'idx_cell', 'nms_px'},
       'ddr_idx66_ctx15': {'idx_context'}, 'ddr_idx66_ctx47': {'idx_context'},
       'ddr_idx66_desc': {'patch_features'}}


def model(name):
    torch.manual_seed(0)
    conf = make_conf(name, 42)
    conf.pretrained = False
    return conf, build_model(conf, DEV)


def image(seed=0, S=896):
    return torch.randn(3, S, S, generator=torch.Generator().manual_seed(seed))


def test_each_run_differs_from_idx66_in_one_part():
    ref = make_conf('ddr_idx66', 42)
    keys = set(vars(ref)) | {k for n in NEW for k in vars(make_conf(n, 42))}
    keys -= {'name', 'run_name'}
    for n, part in NEW.items():
        c = make_conf(n, 42)
        diff = {k for k in keys if ref.get(k) != c.get(k)}
        assert diff == part, (n, diff)


def test_layouts_have_the_stated_cell_and_context():
    for (cell, ctx), lay in LAYOUTS.items():
        assert layout_stride_rf(lay) == (cell, ctx)
        out = Indexer(cell=cell, context=ctx)(torch.randn(1, 3, 128, 128))
        assert out.shape[-1] == 128 // cell


def test_default_layout_is_the_indexer_of_idx66():
    """Same layers and shapes as the indexer of ddr_idx66 (code 533ae75)."""
    def block(i, o, s=1, d=1):
        return [nn.Conv2d(i, o, 3, s, padding=d, dilation=d, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
    old = nn.Sequential(*block(3, 16, 2), *block(16, 32, 2), *block(32, 64, 2),
                        *block(64, 64, 1, 2), *block(64, 64, 1, 4), nn.Conv2d(64, 1, 1))
    new = Indexer().body
    so, sn = old.state_dict(), new.state_dict()
    assert list(so) == list(sn) and all(so[k].shape == sn[k].shape for k in so)
    for a, b in zip(old, new):
        if isinstance(a, nn.Conv2d):
            assert (a.stride, a.dilation, a.padding, a.kernel_size) == (b.stride, b.dilation, b.padding, b.kernel_size)
    _, net = model('ddr_idx66')
    assert net.nms_cells == 5 and net.stride == 8


@pytest.mark.parametrize('name', ['ddr_idx66_c4', 'ddr_idx66_c16', 'ddr_idx66_c32', 'ddr_idx66_ctx15'])
def test_centres_inside_and_at_least_24px_apart(name):
    conf, net = model(name)
    net.eval()
    for seed in range(2):
        rc = net.ips(image(seed))
        assert rc.shape == (10, 3)
        assert int(rc[:, 1:].min()) >= 0 and int(rc[:, 1:].max()) <= 896 - 66
        d = (rc[:, None, 1:] - rc[None, :, 1:]).abs().max(-1).values
        assert int(d[~torch.eye(10, dtype=torch.bool)].min()) >= 24


def test_nms_spacing_rule():
    for name, cells in (('ddr_idx66_c4', 11), ('ddr_idx66_c16', 3), ('ddr_idx66_c32', 1)):
        _, net = model(name)
        assert net.nms_cells == cells and (cells // 2 + 1) * net.stride >= 24


def _rgb_to_input(rgb):
    m = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (rgb - m) / s


def _fundus_patch(p=66, spot=None, level=1.0, depth=0.4):
    """Reddish background; optional dark (red lesion) or bright yellow spot."""
    rgb = torch.zeros(1, 3, p, p)
    rgb[:, 0], rgb[:, 1], rgb[:, 2] = 0.6, 0.3, 0.1
    if spot == 'dark':
        rgb[:, :, 30:35, 30:35] *= depth
    elif spot == 'bright':
        rgb[:, 0, 28:36, 28:36], rgb[:, 1, 28:36, 28:36], rgb[:, 2, 28:36, 28:36] = 0.9, 0.8, 0.2
    return _rgb_to_input(rgb * level)


def test_descriptors_see_spots_and_ignore_brightness():
    i = {n: k for k, n in enumerate(NAMES)}
    flat, dark, bright = (patch_descriptors(_fundus_patch(spot=s))[0] for s in (None, 'dark', 'bright'))
    assert flat.shape == (N_DESC,)
    assert dark[i['dark_10']] > flat[i['dark_10']] and dark[i['dog_small_min']] < flat[i['dog_small_min']] - 0.05
    assert bright[i['bright_10']] > flat[i['bright_10']] and bright[i['yellow_bright']] > 0.2
    assert bright[i['dog_small_max']] > flat[i['dog_small_max']] + 0.05
    dim = patch_descriptors(_fundus_patch(spot='dark', level=0.7))[0]
    for n in ('dark_10', 'dark_25', 'bright_10', 'dog_small_min', 'dog_large_min'):
        assert abs(float(dim[i[n]] - dark[i[n]])) < 0.02, n
    # a faint spot (20 % darker than its background) counts as dark at any
    # brightness of the photograph: contrast is relative to the background
    faint = [patch_descriptors(_fundus_patch(spot='dark', level=lv, depth=0.8))[0] for lv in (1.0, 0.4)]
    assert faint[0][i['dark_10']] > 0
    assert abs(float(faint[0][i['dark_10']] - faint[1][i['dark_10']])) < 1e-6


def test_descriptors_start_as_a_no_op_and_then_learn():
    _, plain = model('ddr_idx66')
    _, desc = model('ddr_idx66_desc')
    missing, unexpected = desc.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(('feat_norm', 'feat_proj')) for k in missing)
    plain.eval(); desc.eval()
    img = image(3)
    coords = torch.tensor([[0, 100, 100], [0, 400, 300], [0, 600, 700]])
    with torch.no_grad():
        assert torch.allclose(plain.embed_coords(img, coords), desc.embed_coords(img, coords), atol=1e-6)
    desc.train()
    out = desc.embed_coords(img, torch.tensor([[0, 100, 100], [0, 400, 300], [0, 600, 700], [0, 50, 500]]))
    out.square().sum().backward()
    assert desc.feat_proj.weight.grad is not None and float(desc.feat_proj.weight.grad.abs().sum()) > 0


def test_ips_aggregator_trains_the_indexer():
    conf, net = model('ddr_idx66_cross')
    assert type(net.transf).__name__ == 'Transformer'
    net.train()
    net.set_epoch(conf.idx_warmup_epochs)                   # after warm-up: indexer selects
    w0 = [p.detach().clone() for p in net.indexer.parameters()]
    net.ips(image(1))
    log = net.pop_log()
    assert log['indexer_steps'] == 1 and log['indexer_kl'] is not None and log['indexer_kl'] >= 0
    assert any(not torch.equal(a, b) for a, b in zip(w0, net.indexer.parameters()))
