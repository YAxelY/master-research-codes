"""Tests of analysis/probe_figure.py (qualitative figure). CPU, random weights, synthetic images."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
np = pytest.importorskip('numpy')
pytest.importorskip('matplotlib')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'analysis')]

import probe_figure as PF                 # noqa: E402
import probe_hiding as H                  # noqa: E402


def test_pick_takes_one_per_grade_first_then_the_order():
    items = [(Path(f'{k}.jpg'), g) for k, g in enumerate([0, 3, 2, 2, 4, 1, 3])]
    ds = SimpleNamespace(items=items)
    les = {str(k): {} for k in range(7) if k != 4}          # image 4 not annotated
    assert PF.pick(ds, les, 4) == ['2', '1', '3', '6']


@pytest.mark.parametrize('name', ['ddr_idx66_c16_448', 'ddr_gmic_448', 'ddr_ips66_448'])
def test_maps_and_regions_of_each_model(name, tmp_path):
    torch.manual_seed(0)
    mod = H.Trained(name, 42, tmp_path)
    img = torch.randn(3, 448, 448, generator=torch.Generator().manual_seed(0))
    m = PF.model_map(mod, img)
    if name == 'ddr_ips66_448':
        assert m is None
    else:
        assert m.shape == (448, 448) and m.min() >= -1e-6 and m.max() <= 1 + 1e-6
    rc, pr = mod.explain(img)
    assert len(rc) == 10 and abs(pr.sum() - 1) < 1e-4


def test_draw_writes_the_figure(tmp_path):
    S = 64
    e = {'rgb': np.zeros((S, S, 3)), 'mask': np.eye(S, dtype=bool), 'grade': 3,
         'models': {'a': dict(regions=[[0, 0], [10, 20]], size=8, map=np.random.rand(S, S), pred=2,
                              crops=[[5, 5]], crop=8),
                    'b': dict(regions=[[1, 1]], size=8, map=None, pred=0, crops=None, crop=8)}}
    PF.draw({'x': e, 'y': e}, ['a', 'b'], {'a': 'A', 'b': 'B'}, tmp_path / 'figure')
    assert (tmp_path / 'figure.png').stat().st_size > 1000 and (tmp_path / 'figure.pdf').exists()


def test_resize_takes_maps_and_colour_images():
    assert PF.resize(np.ones((896, 896)), 448).shape == (448, 448)
    rgb = np.random.rand(896, 896, 3)
    out = PF.resize(rgb.transpose(2, 0, 1), 448).transpose(1, 2, 0)
    assert out.shape == (448, 448, 3) and np.allclose(out.mean((0, 1)), rgb.mean((0, 1)), atol=1e-3)


def test_full_image_model_reading_896_is_drawn_at_448(tmp_path, monkeypatch):
    """ddr_base448 reads 896 px images: its image, mask and regions are scaled to the display size."""
    torch.manual_seed(0)
    mod = H.Trained('ddr_base448', 42, tmp_path)
    S = mod.conf.img_size
    img = torch.randn(3, S, S, generator=torch.Generator().manual_seed(0))
    ds = SimpleNamespace(items=[(Path('a.jpg'), 3)], __getitem__=None)

    class DS:
        items = [(Path('a.jpg'), 3)]

        def __getitem__(self, i):
            return img, 3
    monkeypatch.setattr(PF, 'dataset', lambda conf, split: DS())
    monkeypatch.setattr(PF, '_ddr_lesion_index', lambda conf: {'a': {}})
    monkeypatch.setattr(PF, '_lesion_masks', lambda ds, conf, i, les: {'any': np.eye(S, dtype=bool)})
    res = PF.study([mod], ['a'], 448)
    e = res['a']
    assert e['rgb'].shape == (448, 448, 3) and e['mask'].shape == (448, 448)
    m = e['models']['ddr_base448']
    assert m['map'].shape == (448, 448) and m['size'] == round(66 * 448 / S)
    assert max(max(r) for r in m['regions']) + m['size'] <= 448
