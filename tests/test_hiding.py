"""Tests of the hiding test (analysis/probe_hiding.py). CPU, toy and random models."""
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'analysis')]

import numpy as np                       # noqa: E402
import probe_hiding as H                 # noqa: E402

S = 896


def retina(seed=0):
    """Normalised image: a noisy grey disc on black."""
    y, x = np.mgrid[:S, :S] - S / 2
    disc = torch.tensor((x ** 2 + y ** 2 < 440 ** 2).astype(np.float32))
    g = torch.Generator().manual_seed(seed)
    rgb = (0.4 + 0.02 * torch.randn(3, S, S, generator=g)).clamp(0.2, .6) * disc
    return (rgb - H.MEAN) / H.STD, disc.bool().numpy()


def test_hidden_content_is_gone_and_the_rest_is_untouched():
    img, disc = retina()
    m = H.region_mask([(300, 300), (330, 340), (0, 0), (850, 440)], S)
    out = H.hide(img, m)
    keep = torch.tensor(~(m & disc))
    assert torch.equal(out[:, keep], img[:, keep])
    other = img.clone()
    hole = torch.tensor(m & disc)
    other[:, hole] = (torch.tensor([.9, .1, .5]).view(3, 1) - H.MEAN[:, 0]) / H.STD[:, 0]
    assert torch.allclose(H.hide(other, m), out, atol=1e-5)          # what was hidden leaves no trace
    rgb = out * H.STD + H.MEAN
    assert abs(rgb[:, hole] - .4).max() < .02                        # looks like the retina around


def test_box_sums_by_definition():
    x = torch.rand(2, 9, 11)
    for k in (3, 21):
        h = k // 2
        want = torch.stack([torch.stack([x[:, max(0, r - h):r + h + 1, max(0, c - h):c + h + 1].sum((1, 2))
                                         for c in range(11)], -1) for r in range(9)], 1)
        assert torch.allclose(H._box_sums(x, k).float(), want, atol=1e-5)


def test_a_large_hole_is_filled():
    img, disc = retina()
    m = np.zeros((S, S), bool); m[200:700, 200:700] = True
    rgb = H.hide(img, m) * H.STD + H.MEAN
    assert torch.isfinite(rgb).all() and abs(rgb[:, torch.tensor(m & disc)] - .4).max() < .05


def test_controls_have_the_same_area_and_are_other_masks():
    m = H.region_mask([(100, 250), (400, 90), (858, 500)], S)
    sym = H.symmetries(m)
    assert len(sym) == 7 and all(x.sum() == m.sum() for x in sym)
    assert len({x.tobytes() for x in [m] + sym}) == 8


def test_top_squares_finds_the_mass_without_overlap():
    cam = np.zeros((S, S)); cam[500:540, 600:640] = 1; cam[100:120, 100:120] = .5
    rc = H.top_squares(cam)
    assert rc[0][0] <= 500 and rc[0][0] + 66 >= 540 and rc[0][1] <= 600 and rc[0][1] + 66 >= 640
    assert rc[1][0] <= 100 and rc[1][0] + 66 >= 120
    assert H.region_mask(rc, S).sum() == 10 * 66 * 66 and rc.max() + 66 <= S


class Toy:
    """Grade = number of dark spots left. Its map is true, or points elsewhere."""

    def __init__(self, name, honest):
        self.name, self.honest = name, honest

    def _dark(self, img):
        x = (img * H.STD + H.MEAN)[1]
        return ((x < .1) & (x > .055)).numpy()

    def probs(self, img):
        n = int(round(self._dark(img).sum() / 400))
        return np.eye(5)[min(n, 4)]

    def explain(self, img):
        d = self._dark(img)
        cam = d if self.honest else np.roll(d, (S // 3, S // 5), (0, 1))
        return H.top_squares(cam.astype(float)), self.probs(img)


def cases(n=24):
    rng = np.random.default_rng(1)
    for i in range(n):
        img, _ = retina(i)
        rgb = img * H.STD + H.MEAN
        spots = set()
        while len(spots) < i % 5:
            spots.add((int(rng.integers(3, 9)) * 66 + 20, int(rng.integers(3, 9)) * 66 + 20))
        les = np.zeros((S, S), bool)
        for r, c in spots:
            rgb[:, r:r + 20, c:c + 20] = .08
            les[r:r + 20, c:c + 20] = True
        MASKS[i] = {'any': les} if spots else {}
        yield (rgb - H.MEAN) / H.STD, i % 5, i


MASKS = {}


def test_the_test_tells_a_true_map_from_a_false_one():
    res = H.evaluate([Toy('true', True), Toy('false', False)], cases(), lambda i: MASKS[i])
    t, f = (H.summarise(res[k], n_boot=200) for k in ('true', 'false'))
    assert t['kappa_intact'] == f['kappa_intact'] == 1
    assert t['kappa_hidden'] < .2 and t['used'] > .6 and t['used_ci'][0] > .3
    assert abs(f['used']) < .25 and f['used_ci'][0] < t['used_ci'][0]
    assert t['lesion_any']['cover'] == 1 and f['lesion_any']['cover'] < .5
    assert t['prob_used'] > .5 and t['changed_hidden'] == 1


def test_kappa_is_the_usual_one():
    from sklearn.metrics import cohen_kappa_score
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 5, 300), rng.integers(0, 5, 300)
    C = np.bincount(y * 5 + p, minlength=25).reshape(5, 5).astype(float)
    assert np.isclose(H.qwk_counts(C), cohen_kappa_score(y, p, weights='quadratic'))


@pytest.mark.parametrize('name', ['ddr_base896', 'ddr_ips66', 'ddr_idx66_c16', 'ddr_idx66_c16_glance'])
def test_every_kind_of_model_runs(name, tmp_path):
    torch.manual_seed(0)
    mod = H.Trained(name, 42, tmp_path)
    img, _ = retina(3)
    o = H.evaluate([mod], [(img, 2, 0)])[name]
    pr = np.asarray(o['probs'])
    assert pr.shape == (1, 5, 5) and np.allclose(pr.sum(-1), 1, atol=1e-4)
    assert 0 < o['area'][0] <= 10 * 66 * 66 / S ** 2 + 1e-9


def test_gmic_runs_and_its_regions_follow_its_saliency(tmp_path):
    """GMIC is read as the full image: ten squares on its own saliency map,
    and the whole model (retrieval included) runs again on the hidden image."""
    torch.manual_seed(0)
    mod = H.Trained('ddr_gmic_448', 42, tmp_path)
    assert mod.full and mod.gmic
    img = torch.nn.functional.interpolate(retina(3)[0][None], size=(448, 448), mode='bilinear', align_corners=False)[0]
    rc, pr = mod.explain(img)
    assert rc.shape == (10, 2) and np.allclose(pr.sum(), 1, atol=1e-4)
    cam = mod.net.explain(img)[0]
    assert np.array_equal(rc, H.top_squares(cam))
    o = H.evaluate([mod], [(img, 2, 0)])['ddr_gmic_448']
    assert np.asarray(o['probs']).shape == (1, 5, 5)
    assert 0 < o['area'][0] <= 10 * 66 * 66 / 448 ** 2 + 1e-9
