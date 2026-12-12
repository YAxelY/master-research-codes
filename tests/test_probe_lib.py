"""Tests of analysis/probe_lib.py: every number of the design probes rests on it."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('probe_lib', REPO / 'analysis' / 'probe_lib.py')
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)


def test_box_sums_equal_brute_force_including_overflow():
    rng = np.random.default_rng(1)
    m = rng.random((50, 50)) > 0.7
    ii = L.integral(m)
    for r, c, p in [(0, 0, 10), (45, 45, 10), (13, 7, 5), (49, 0, 3)]:
        assert L.box_sums(ii, [r], [c], p)[0] == m[r:r + p, c:c + p].sum()


def test_grid_positions_match_tiling_of_the_package():
    g = L.grid_positions(896, 66)
    assert len(g) == 196 and g.max() == 858 and (g[1] - g[0]).tolist() == [0, 66]


def test_dense_positions_stay_inside():
    d = L.dense_positions(896, 66, 16)
    assert d.min() == 0 and d.max() <= 896 - 66 and len(d) == 52 * 52


def test_greedy_separated_respects_distance_and_order():
    pos = np.array([[0, 0], [0, 10], [0, 40], [50, 50]])
    sc = np.array([1.0, 5.0, 3.0, 2.0])
    keep = L.greedy_separated(pos, sc, 3, sep=33)
    assert keep.tolist() == [1, 3]          # 0 and 2 are within 33 of 1
    d = np.abs(pos[keep][:, None] - pos[keep][None]).max(-1)
    assert (d[~np.eye(len(keep), dtype=bool)] >= 33).all()


def test_oracle_finds_the_planted_lesions():
    m = np.zeros((200, 200), bool)
    m[10:14, 10:14] = True                  # 16 px
    m[150:160, 100:110] = True              # 100 px
    pos = L.dense_positions(200, 20, 2)
    idx, s = L.oracle_positions(m, pos, 20, 5, sep=20)
    assert s[0] == 100 and s[1] == 16
    first = pos[idx[0]]
    assert first[0] <= 150 and first[0] + 20 >= 160      # whole lesion inside
    assert (s > 0).all()


def test_oracle_returns_nothing_without_lesion():
    idx, s = L.oracle_positions(np.zeros((50, 50), bool), L.grid_positions(50, 10), 10, 3)
    assert len(idx) == 0


def test_fill_to_k():
    out = L.fill_to_k(np.array([[0, 0]]), np.array([[0, 0], [5, 5], [9, 9]]), 2)
    assert out.tolist() == [[0, 0], [5, 5]]


def test_recall_at_k():
    ref = np.array([[0, 0], [100, 100]])
    assert L.recall_at_k(ref, np.array([[10, 5]]), 33) == 0.5
    assert L.recall_at_k(ref, np.array([[10, 5], [120, 90]]), 33) == 1.0
    assert L.recall_at_k(ref, np.zeros((0, 2)), 33) == 0.0


def test_lesion_hits():
    m = np.zeros((100, 100), bool)
    m[0:10, 0:10] = True
    hit, cover = L.lesion_hits(m, np.array([[0, 0], [50, 50]]), 5)
    assert hit == 0.5 and cover == pytest.approx(0.25)


def test_qwk_and_paired_bootstrap():
    y = np.array([0, 1, 2, 3, 4] * 20)
    assert L.qwk(y, y) == pytest.approx(1.0)
    d, lo, hi = L.paired_bootstrap(y, y, y, L.qwk, n=200)
    assert d == 0 and lo == 0 and hi == 0
    noisy = np.clip(y + np.random.default_rng(0).integers(-1, 2, len(y)), 0, 4)
    d, lo, hi = L.paired_bootstrap(y, y, noisy, L.qwk, n=200)
    assert d > 0 and lo <= d <= hi
