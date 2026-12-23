"""Frozen-feature extraction (analysis/extract_bag_features.py). CPU, random weights."""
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
from ips_suite.models.factory import build_model                      # noqa: E402


def test_bag_features_are_what_the_model_classifies():
    import extract_bag_features as X
    torch.manual_seed(0)
    conf = make_conf('ddr_idx66_c16_448', 42)
    conf.pretrained = False
    net = build_model(conf, torch.device('cpu')).eval()
    img = torch.randn(3, conf.img_size, conf.img_size)
    e, g, lo, rc = X.bag_features(net, img)
    assert e.shape == (net.M_bag, conf.D) and g.shape == (net.M_bag,) and lo.shape == (conf.n_class,)
    n = int((rc[:, 0] >= 0).sum())
    assert n == net.M and np.array_equal(rc[:n], net.ips(img)[:, 1:].numpy())
    with torch.no_grad():                         # the stored bag gives back the model's logits
        emb = torch.as_tensor(e)[None]
        assert np.allclose(net.classify(emb)[0].numpy(), lo, atol=1e-4)
        assert np.allclose(net.transf.get_logits(emb)[0].numpy(), g, atol=1e-4)
