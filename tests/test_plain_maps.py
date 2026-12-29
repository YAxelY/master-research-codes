"""Tests of analysis/probe_plain_maps.py (maps of models without a severity head). CPU, random weights."""
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
np = pytest.importorskip('numpy')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'analysis')]

from ips_suite.config.experiments import make_conf                    # noqa: E402
from ips_suite.models.factory import build_model                      # noqa: E402
import probe_plain_maps as pm                                         # noqa: E402

CPU = torch.device('cpu')


def model(name):
    conf = make_conf(name, 42)
    conf.pretrained = False
    return conf, build_model(conf, CPU).eval()


def test_cell_means():
    cam = np.zeros((448, 448))
    cam[32:64, 64:96] = 1.0
    m, rc, c = pm.cell_means(cam)
    assert c == 32 and m.shape == (14, 14) and rc.shape == (196, 2)
    assert m[1, 2] == 1.0 and m.sum() == 1.0
    assert tuple(rc[1 * 14 + 2]) == (32, 64)


@pytest.mark.parametrize('name,keys', [('ddr_base448', {'gradcam'}),
                                       ('ddr_idx66_c16_448', {'attn', 'kept', 'index'}),
                                       ('ddr_ips66_448', {'attn', 'kept'})])
def test_regions_of_each_model(name, keys):
    conf, net = model(name)
    S = conf.img_size                      # ddr_base448 reads 896 px images, resized inside
    img = torch.randn(3, S, S, generator=torch.Generator().manual_seed(0))
    reg, mass = pm.regions(net, conf, img)
    assert set(reg) == keys and np.isfinite(mass)
    for rc, val, size in reg.values():
        assert len(rc) == len(val) and np.all(np.isfinite(val))
        assert rc.min() >= 0 and rc.max() + size <= S + 14       # IPS pads its grid (462 px at 448)
    if 'kept' in reg:
        assert len(reg['kept'][0]) == conf.M and abs(reg['kept'][1].sum() - 1) < 1e-4


def test_attention_logit_of_a_patch_does_not_depend_on_the_others():
    conf, net = model('ddr_idx66_c16_448')
    img = torch.randn(3, 448, 448, generator=torch.Generator().manual_seed(1))
    rc = np.array([[0, 0], [100, 50], [300, 300]])
    a = pm.attn_logits(net, img, rc)
    b = pm.attn_logits(net, img, rc[1:])
    assert np.allclose(a[1:], b, atol=1e-5)


def test_study_gives_high_auc_when_the_map_is_the_mask():
    class Fake:
        pass
    conf = make_conf('ddr_base448', 42)
    m = np.zeros((448, 448), bool)
    m[100:140, 200:260] = True
    orig = pm.regions
    try:
        pm.regions = lambda net, conf, img: (lambda cm: ({'gradcam': (cm[1], cm[0].ravel(), cm[2])}, 1.0))(
            pm.cell_means(m.astype(float)))
        res, rows = pm.study(Fake(), conf, [(None, {'any': m}, 2)] * 3)
    finally:
        pm.regions = orig
    assert res['place_auc']['any']['gradcam']['mean'] > 0.99 and len(rows) == 3


def test_regions_of_gmic():
    """GMIC: its saliency map by cells, and its K crops with attention weights summing to 1."""
    conf, net = model('ddr_gmic_448')
    img = torch.randn(3, 448, 448, generator=torch.Generator().manual_seed(2))
    reg, mass = pm.regions(net, conf, img)
    assert set(reg) == {'saliency', 'kept'} and np.isfinite(mass)
    rc, val, size = reg['saliency']
    assert rc.shape == (196, 2) and size == 32 and 0 <= val.min() and val.max() <= 1
    rc, w, size = reg['kept']
    assert rc.shape == (conf.gmic_K, 2) and size == conf.gmic_crop and abs(w.sum() - 1) < 1e-4
    assert rc.min() >= 0 and rc.max() + size <= 448
