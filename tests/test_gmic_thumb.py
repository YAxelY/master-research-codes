"""GMIC with its global network on a fixed thumbnail (design 2026-12-30_gmic-thumb). CPU, random weights."""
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
from ips_suite.models.factory import build_model, cost_report   # noqa: E402

CPU = torch.device('cpu')


def model(name):
    conf = make_conf(name, 42)
    conf.pretrained = False
    torch.manual_seed(0)
    return conf, build_model(conf, CPU).eval()


def test_config_differs_from_gmic_only_by_the_thumbnail():
    a, b = make_conf('ddr_gmic_448', 42), make_conf('ddr_gmic_448_g224', 42)
    da, db = vars(a), vars(b)
    diff = {k for k in set(da) | set(db) if da.get(k) != db.get(k)} - {'name', 'run_name', 'note'}
    assert diff == {'gmic_global_px'} and db['gmic_global_px'] == 224


def test_the_global_network_reads_the_thumbnail_and_crops_come_from_the_image():
    conf, net = model('ddr_gmic_448_g224')
    seen = []
    h = net.global_net.register_forward_hook(lambda m, i, o: seen.append((i[0].shape, o.shape)))
    img = torch.randn(2, 3, 448, 448)
    with torch.no_grad():
        z = net(img)
    h.remove()
    assert seen[0][0][-2:] == (224, 224) and seen[0][1][-2:] == (7, 7)
    assert z.shape == (2, 5) and torch.isfinite(z).all()
    rc = net.last_rc
    assert rc.shape == (2, 6, 2) and rc.min() >= 0 and rc.max() + 66 <= 448
    crops = net.crops(img, rc)
    r, c = rc[0, 0].tolist()
    assert torch.equal(crops[0], img[0, :, r:r + 66, c:c + 66])


def test_default_reads_the_whole_image():
    conf, net = model('ddr_gmic_448')
    img = torch.randn(1, 3, 448, 448)
    assert net.global_input(img) is img


def test_train_step_and_explain():
    conf, net = model('ddr_gmic_448_g224')
    net.train()
    img, y = torch.randn(2, 3, 448, 448), torch.tensor([0, 3])
    logits, loss = net.step(img, y, None, True)
    assert torch.isfinite(loss) and net.saliency.weight.grad is not None
    assert net.local_net.conv1.weight.grad is not None
    m, c = net.eval().explain(img[0])
    assert m.shape == (448, 448) and 0 <= m.min() and m.max() <= 1 + 1e-6 and 0 <= c < 5


def test_cost_counts_the_thumbnail():
    conf, net = model('ddr_gmic_448_g224')
    c = cost_report(conf, net)
    assert c['explore_px'] == 224 * 224 and c['exploit_px_max'] == 224 * 224 + 6 * 66 * 66
