"""Tests of the DDR study (2026-12-15): run groups, confusion matrices, the
plot of the share seen, and the lesion patches. CPU, no real data."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(REPO / 'analysis'))

from ips_suite.config.experiments import REGISTRY, seen_fraction       # noqa: E402
import confusion                                                       # noqa: E402
import plot_seen                                                       # noqa: E402


def test_groups_cover_the_study():
    seeds = {n for n, (_, g, _) in REGISTRY.items() if 'seeds64' in g}
    assert seeds == {'ddr_ips64', 'ddr_ms64_32', 'ddr_h64_32', 'ddr_base896'}
    seen = {n: d for n, (d, g, _) in REGISTRY.items() if 'seen' in g}
    assert len(seen) == 13
    for d in seen.values():
        assert d['model'] == 'selector' and len(d['scales']) == 1 and d['img_size'] == 896
    by = {}
    for d in seen.values():
        by.setdefault(d['scales'][0], []).append(round(100 * seen_fraction(d), 1))
    # every patch size reaches about 5 (4 for 128 px), 10, 20 and 41 % of the image
    for p, fr in by.items():
        assert {10.2, 20.4, 40.8} <= set(fr), (p, fr)
    assert seen_fraction(REGISTRY['ddr_ips64'][0]) == pytest.approx(10 * 64 ** 2 / 896 ** 2)
    # 64 px tiles 896 exactly: no padded candidates
    assert 896 % 64 == 0 and REGISTRY['ddr_ips32_m320'][0]['M'] == 320


def test_confusion_counts_recall_and_sd(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / 'results'
    y = rng.integers(0, 5, 200)
    truth = {}
    for seed in (42, 43, 44):
        p = np.where(rng.random(200) < 0.7, y, rng.integers(0, 5, 200))
        prob = np.eye(5)[p] * 0.9 + 0.02
        d = root / 'ddr_ips64' / 'predictions'
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f'ddr_ips64_s{seed}_test.npz', y_true=y, y_prob=prob)
        truth[seed] = p
    out = tmp_path / 'out'
    subprocess.run([sys.executable, str(REPO / 'analysis' / 'confusion.py'), str(root), '--out', str(out),
                    '--configs', 'ddr_ips64', '--splits', 'test'], check=True, capture_output=True)
    import pandas as pd
    c = pd.read_csv(out / 'confusion_test.csv')
    assert c['count'].sum() == 3 * 200
    for seed, p in truth.items():
        m = c[c.seed == seed].pivot(index='true', columns='pred', values='count').to_numpy()
        assert (m == confusion.confusion(y, p)).all()
    g = pd.read_csv(out / 'per_grade_test.csv')
    rec = np.array([[np.mean(truth[s][y == k] == k) for k in range(5)] for s in (42, 43, 44)])
    assert np.allclose(g.recall, rec.mean(0)) and np.allclose(g.recall_sd, rec.std(0, ddof=1))
    assert (g.n_images.to_numpy() == np.bincount(y, minlength=5)).all()
    assert (out / 'confusion_test.md').exists()


def test_plot_seen_table(tmp_path):
    import pandas as pd
    names = [n for n, (_, g, _) in REGISTRY.items() if 'seen' in g]
    pd.DataFrame({'config': names, 'n_seeds': 1, 'test': 0.7, 'test_sd': np.nan,
                  'val': 0.8, 'val_sd': np.nan}).to_csv(tmp_path / 'configs.csv', index=False)
    t = plot_seen.table(tmp_path / 'configs.csv')
    assert len(t) == 13 and set(t.patch) == {32, 64, 128}
    assert t.set_index('config').loc['ddr_ips128_m20', 'seen'] == pytest.approx(20 * 128 ** 2 / 896 ** 2)


def test_lesion_patches_labels_and_grid(tmp_path):
    """Patches and labels from a synthetic image and mask: a lesion pixel
    makes exactly the patch that holds it positive, for its type only."""
    from PIL import Image
    import lesion_patches as lp
    root = tmp_path / 'ddr' / 'lesion_segmentation' / 'valid'
    (root / 'image').mkdir(parents=True)
    img = np.full((448, 448, 3), 120, np.uint8)
    img[:, :40] = 0                                          # a black border
    Image.fromarray(img).save(root / 'image' / 'a.jpg')
    for t in ('EX', 'MA'):
        (root / 'segmentation label' / t).mkdir(parents=True)
    m = np.zeros((448, 448), np.uint8)
    m[100:104, 300:304] = 255                                 # one small MA
    Image.fromarray(m).save(root / 'segmentation label' / 'MA' / 'a.tif')
    Image.fromarray(np.zeros((448, 448), np.uint8)).save(root / 'segmentation label' / 'EX' / 'a.tif')
    items = lp.lesion_items(tmp_path / 'ddr', 'valid')
    assert len(items) == 1 and set(items[0][1]) == {'EX', 'MA'}

    class C(dict):
        __getattr__ = dict.get
    reader = lp.framer(C(img_size=224, ddr_geometry='stretch'))
    X, Y, R, I = lp.patches_of(reader, items, 32)
    assert X.shape == (49, 3, 32, 32) and Y.shape == (49, 4)
    ma = lp.TYPES.index('MA')
    hit = np.nonzero(Y[:, ma])[0]
    # 448 -> 224: the MA at rows 100-104, cols 300-304 lands at 50-52, 150-152: patch (1, 4)
    assert list(hit) == [1 * 7 + 4]
    assert Y[:, lp.TYPES.index('EX')].sum() == 0
    assert R[0] < 0.5 and R[3] == 1.0                         # the border column is not retina
    s = lp.scores(np.random.default_rng(0).random((49, 4)), Y, np.ones(49, bool))
    assert s['MA']['n_pos'] == 1 and s['SE']['n_pos'] == 0 and np.isnan(s['SE']['auroc'])
    assert s['any']['n_pos'] == 1


def test_registry_entries_exist():
    r = json.loads((REPO / 'analysis' / 'registry.json').read_text())
    for name in ('lesion-patches', 'confusion', 'plot-seen'):
        assert name in r
    assert r['lesion-patches']['datasets'] and r['lesion-patches']['needs'] == []
