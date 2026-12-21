"""Tests of analysis/probe_lesions_only.py. CPU, synthetic masks and images."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'analysis')]

import numpy as np                              # noqa: E402
import probe_lesions_only as L                  # noqa: E402


def test_numbers_by_hand():
    m = np.zeros((100, 100), bool)
    m[10:12, 10:12] = True; m[12, 12] = True             # one piece, 5 px (touching by a corner)
    m[80:83, 80:81] = True                               # a second, 3 px, opposite quadrant
    v = L.lesion_numbers({'HE': m}, 100)
    assert v.shape == (20,)
    assert np.allclose(v[5:10], [np.log1p(2), np.log1p(8), np.log1p(5), 2, np.hypot(30, 30) / 50])
    assert np.allclose(np.delete(v, range(5, 10)), [0, 0, 0, 0, 1] * 3)


def test_kappa_is_the_usual_one():
    from sklearn.metrics import cohen_kappa_score
    rng = np.random.default_rng(0)
    y, p = rng.integers(1, 5, 200), rng.integers(1, 5, 200)
    assert np.isclose(L.kappa(y, p), cohen_kappa_score(y, p, weights='quadratic'))


def test_grade_zero_is_never_answered():
    assert L.among_grades([[.9, .02, .05, .02, .01], [0, .1, .1, .1, .7]]).tolist() == [2, 4]


def test_whole_run_finds_the_grade_only_when_it_is_in_the_masks(tmp_path, monkeypatch):
    """Grade = number of haemorrhages, or a grade with no link to the masks."""
    import ips_suite.evaluation.localisation as loc
    monkeypatch.setattr(L, 'candidates', lambda: {k: v for k, v in CAND().items() if 'None' in k and '10' in k})
    monkeypatch.setattr(L, 'imagenet_features', lambda it: np.random.default_rng(0).normal(size=(len(list(it)), 8)))
    N = {'train': 120, 'val': 40, 'test': 60}
    monkeypatch.setattr(loc, '_ddr_lesion_index', lambda c: {})
    for linked in (True, False):
        rng = np.random.default_rng(3)

        def ds(conf, split):
            items = [(Path(f'{split}{i}.jpg'), int(rng.integers(0, 5))) for i in range(N[split])]

            class D(SimpleNamespace):
                def __getitem__(self, i):
                    return torch.zeros(3, 8, 8), 0, i
            return D(items=items)

        def masks(d, conf, i, index):
            g = d.items[i][1] if linked else int(np.random.default_rng(i).integers(1, 5))
            m = np.zeros((conf.img_size, conf.img_size), bool)
            for j in range(max(g, 1)):
                m[100 + 50 * j, 100:110] = True
            return {'HE': m, 'any': m}
        monkeypatch.setattr(L, 'dataset', ds)
        monkeypatch.setattr(loc, '_lesion_masks', masks)
        truth = {}
        monkeypatch.setattr(L, 'saved_predictions', lambda r, run, s, split: __import__('collections').defaultdict(
            lambda: np.array([0, 0, 1., 0, 0])))
        monkeypatch.setattr(sys, 'argv', ['x', '--results', '.', '--out', str(tmp_path), '--runs', 'full'])
        L.main()
        s = json.loads((tmp_path / 'summary.json').read_text())
        k = s['test']['masks']['kappa']
        assert (k > .95 and s['test']['masks']['minus_ci'][0] > 0) if linked else abs(k) < .35
        assert s['images']['test']['left_out_grade_0'] > 0 and '0' not in s['test']['masks']['recall']
        assert s['test']['full']['kappa'] == 0 and s['test']['full']['minus_full'] == 0


CAND = L.candidates
