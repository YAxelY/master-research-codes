"""Tests of analysis/probe_glance_maps.py and of the 448 px runs. CPU."""
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'analysis')]

import numpy as np                                             # noqa: E402
import probe_glance_maps as Q                                  # noqa: E402
from ips_suite.config.experiments import make_conf             # noqa: E402
from ips_suite.models.factory import build_model               # noqa: E402

CPU = torch.device('cpu')


def test_auc_and_r2_by_definition():
    v, pos = np.array([.1, .5, .5, .9, .2]), np.array([0, 1, 0, 1, 0], bool)
    want = np.mean([(a > b) + .5 * (a == b) for a in v[pos] for b in v[~pos]])
    assert abs(Q.auc(v, pos) - want) < 1e-12 and np.isnan(Q.auc(v, pos | True))
    t = np.random.default_rng(0).normal(size=(50, 2))
    assert np.allclose(Q.r2(t, t), 1) and np.allclose(Q.r2(np.tile(t.mean(0), (50, 1)), t), 0)


def test_positions_and_values_match_the_model():
    torch.manual_seed(0)
    net = build_model(make_conf('ddr_idx66_c16_glance', 42), CPU).eval()
    img = torch.randn(3, 896, 896)
    rc, g, j, s = Q.evidence_at(net, img, step=10)
    assert rc.min() >= 0 and rc.max() + 66 <= 896 and len(rc) == len(g) == len(j) == len(s)
    cells = net.cells_of(torch.tensor(rc[[0, 17]]), (56, 56))
    with torch.no_grad():
        ss, e = net.indexer.score_and_evidence(img[None])
        for n, i in enumerate((0, 17)):
            r, c = rc[i]
            y, x = cells[n].tolist()
            assert np.allclose(g[i], e[0, :, y, x].numpy(), atol=1e-6) and np.isclose(s[i], float(ss[0, y, x]))
            alone = net.evidence.values(net.embed_coords(img, torch.tensor([[0, r, c]])))
            assert np.allclose(j[i], alone[0].numpy(), atol=1e-4)


def test_a_true_map_and_a_false_map_are_told_apart(monkeypatch):
    g = np.random.default_rng(0)
    r = np.arange(0, 800, 32)
    rc = np.stack([x.ravel() for x in np.meshgrid(r, r, indexing='ij')], 1)

    class Net:
        p, glance = 66, True
    images = []
    for n in range(12):
        m = np.zeros((896, 896), bool)
        a = 40 + 25 * n
        m[100:100 + a, 200:200 + a] = True
        images.append((m, {'any': m}, 1 + n // 4))

    def fake(net, m):
        hit = (Q._box_sum(Q._integral(m), rc[:, 0], rc[:, 1], 66) > 0).astype(float)
        return rc, g.random((len(rc), 8)), hit[:, None] + .1 * g.random((len(rc), 8)), hit
    monkeypatch.setattr(Q, 'evidence_at', fake)
    monkeypatch.setattr(Q, 'selected_evidence', lambda net, m: (rc[:200], fake(net, m)[2][:200]))
    out, rows = Q.study(Net(), images)
    p = out['place_auc']['any']
    assert p['judge']['mean'] == 1 and out['judge_auc_among_selected']['mean'] == 1 and abs(p['glance']['mean'] - .5) < .1
    assert out['copy_r2_total'] < 0 and out['amount_vs_area']['judge']['rho'] > .95 and len(rows) == 12


@pytest.mark.parametrize('new,old', [('ddr_idx66_c16_448', 'ddr_idx66_c16'),
                                     ('ddr_idx66_c16_ev_448', 'ddr_idx66_c16_ev'),
                                     ('ddr_ips66_448', 'ddr_ips66')])
def test_448_runs_differ_by_the_image_size_only(new, old):
    a, b = vars(make_conf(new, 42)), vars(make_conf(old, 42))
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {'img_size', 'name', 'run_name'}
    net = build_model(make_conf(new, 42), CPU).eval()
    img = torch.randn(3, 448, 448)
    keep = net.ips(img)
    assert keep.shape == (10, 3) and keep[:, 1:].min() >= 0
    if not hasattr(net, 'indexer'):                    # IPS: padded grid of 7 x 7 tiles, as at 896 px
        assert keep[:, 1:].max() + 66 <= 7 * 66 and (keep[:, 1:] % 66 == 0).all()
        return
    assert keep[:, 1:].max() + 66 <= 448                # indexer: free positions inside the image
    net.train()
    net.set_epoch(5)                                   # after the random warm-up
    before = [q.detach().clone() for q in net.indexer.parameters()]
    keep = net.ips(img)
    assert keep.shape == (10, 3) and np.isfinite(net.pop_log()['indexer_kl'])
    assert any(not torch.equal(u, v) for u, v in zip(before, net.indexer.parameters()))


def test_a_model_without_glance_is_studied_too():
    net = build_model(make_conf('ddr_idx66_c16_evup', 42), CPU).eval()
    img = torch.randn(3, 896, 896)
    rc, g, j, s = Q.evidence_at(net, img, step=10)
    assert g is None and j.shape == (len(rc), 8)
    rs, js = Q.selected_evidence(net, img)
    assert np.array_equal(rs, net.ips(img)[:, 1:].numpy()) and js.shape == (10, 8)
