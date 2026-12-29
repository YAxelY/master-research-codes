"""Tests of GMIC trained on DDR (design 2026-12-29_gmic-full). CPU, random weights."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'analysis')]

from ips_suite.config.experiments import make_conf                    # noqa: E402
from ips_suite.models.factory import build_model, cost_report         # noqa: E402
from ips_suite.models.gmic import retrieve, steps_to_logits, top_t_mean  # noqa: E402

CPU = torch.device('cpu')
NAME = 'ddr_gmic_448'


def model(S=128, crop=16):
    conf = make_conf(NAME, 42)
    conf.pretrained = False
    conf.img_size = S
    conf.gmic_crop = crop
    return conf, build_model(conf, CPU)


def images(B=2, S=128, seed=1):
    return torch.randn(B, 3, S, S, generator=torch.Generator().manual_seed(seed))


def test_config():
    c = make_conf(NAME, 42)
    assert (c.model, c.img_size, c.gmic_K, c.gmic_crop, c.gmic_top_t) == ('gmic', 448, 6, 66, 0.02)
    assert abs(c.gmic_beta - 10 ** -4.5) < 1e-12


def test_top_t_mean():
    A = torch.arange(100.).view(1, 1, 10, 10)
    assert float(top_t_mean(A, 0.02)) == pytest.approx(98.5)      # top 2 of 100
    assert float(top_t_mean(A, 0.0)) == pytest.approx(99.0)       # at least one cell


def test_retrieval_finds_the_bright_spots():
    A = torch.zeros(1, 4, 8, 8)
    A[0, :, 1, 1] = 1.0
    A[0, :, 6, 5] = 0.8
    rc = retrieve(A, 64, 8, 3)[0].tolist()
    centres = [(r + 4, c + 4) for r, c in rc]
    # the first two windows contain the two spots (cell size 8 px)
    assert any(abs(y - 12) <= 8 and abs(x - 12) <= 8 for y, x in centres[:1])
    assert any(abs(y - 52) <= 8 and abs(x - 44) <= 8 for y, x in centres[:2])
    # each step zeroes its window, so no window is taken twice (windows may
    # overlap partly, as in GMIC)
    assert len({tuple(x) for x in rc}) == 3


def test_steps_to_grade_probabilities():
    p = torch.tensor([[0.9, 0.95, 0.2, 0.1], [0.1, 0.05, 0.0, 0.0]])  # non-monotone first row
    P = torch.softmax(steps_to_logits(p), -1)
    assert torch.allclose(P.sum(-1), torch.ones(2), atol=1e-4)
    assert int(P[0].argmax()) == 2 and int(P[1].argmax()) == 0
    assert float(P[0, 1]) < 1e-3          # cumulative min: P(y = 1) = 0.9 - 0.9


def test_forward_step_and_loss_terms():
    conf, net = model()
    x, y = images(), torch.tensor([0, 3])
    net.train()
    logits, loss = net.step(x, y, None, True)
    assert logits.shape == (2, 5) and loss.ndim == 0
    g = {n: p.grad for n, p in net.named_parameters()}
    for part in ('global_net', 'saliency', 'local_net', 'attn_V', 'local_cls', 'fusion'):
        assert any(v is not None and v.abs().sum() > 0 for n, v in g.items() if n.startswith(part)), part
    out = net.parts(x)
    T = net._targets(y)
    assert T.tolist() == [[0, 0, 0, 0], [1, 1, 1, 0]]
    bce = sum(torch.nn.functional.binary_cross_entropy(out[k], T) for k in ('y_g', 'y_l', 'y_f'))
    assert float(net.loss(out, y).detach()) == pytest.approx(float(bce + net.beta * out['A'].sum((1, 2, 3)).mean()), rel=1e-5)
    rows, w = net.coords_rows()
    assert rows.shape == (2, 6, 3) and np.allclose(w.sum(1), 1, atol=1e-5)
    assert (rows[:, :, 1:] <= 128 - 16).all()


def test_explain_and_cost():
    conf, net = model()
    m, c = net.explain(images(1)[0])
    assert m.shape == (128, 128) and 0 <= m.min() and m.max() == pytest.approx(1.0) and 0 <= c < 5
    cost = cost_report(conf, net, verbose=False)
    assert cost['exploit_px_max'] == 128 * 128 + 6 * 16 * 16


def test_epoch_loop_collects_crops():
    from ips_suite.training import epoch as ep
    conf, net = model()

    class Loader(list):
        dataset = None
    data = Loader([(images(), torch.tensor([3, 1]), torch.tensor([0, 1]))])
    out = ep.run_epoch(net, data, conf, CPU, None, 0, None, True, collect=True)
    assert out['coords'].shape == (2, 6, 3) and out['attn'].shape == (2, 6)
    assert len(out['y_pred']) == 2
    opt = torch.optim.SGD(net.parameters(), lr=0.0)
    out = ep.run_epoch(net, data, conf, CPU, opt, 0, None, True)
    assert np.isfinite(out['loss'])


def test_learns_where_the_lesion_is():
    """Grade 4 images have a bright square: after training, the saliency maps
    put the first crop on it more often than chance (about 0.4 for a random
    32 px crop overlapping a 32 px square in a 128 px image)."""
    torch.manual_seed(0)
    conf, net = model(S=128, crop=32)
    conf.gmic_K = net.K = 1
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(3)

    def batch(n=8):
        x = torch.randn(n, 3, 128, 128, generator=g) * 0.3
        y = torch.randint(0, 2, (n,), generator=g) * 4
        pos = torch.randint(0, 96, (n, 2), generator=g)
        for i in range(n):
            if y[i] == 4:
                r, c = pos[i].tolist()
                x[i, :, r:r + 32, c:c + 32] += 3.0
        return x, y, pos
    net.train()
    for _ in range(60):
        x, y, _ = batch()
        opt.zero_grad()
        net.step(x, y, None, True)
        opt.step()
    net.eval()
    hits = n = 0
    for _ in range(4):
        x, y, pos = batch()
        with torch.no_grad():
            net.parts(x)
        for i in range(len(y)):
            if y[i] == 4:
                r, c = net.last_rc[i, 0].tolist()
                hits += int(abs(r - pos[i, 0]) < 32 and abs(c - pos[i, 1]) < 32)
                n += 1
    assert n > 0 and hits / n > 0.75
