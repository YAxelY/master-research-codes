"""Property-based tests (fuzzing) of the pieces of SupportNet that the
example tests check on chosen inputs (design v3, §4; verification protocol,
own-work/designs/verification-protocol.md, step 3). Hypothesis draws many
inputs, including edge cases (ties, single cells, constant maps), and shrinks
any failure to a minimal counterexample.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')
hyp = pytest.importorskip('hypothesis')
from hypothesis import given, settings, strategies as st              # noqa: E402
from hypothesis.extra.numpy import arrays                             # noqa: E402

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path.insert(0, str(REPO / 'src'))

from ips_suite.models.support import (components, sparsemax_tau,       # noqa: E402
                                      sparsemax_tau_streamed, windows_of)

FIN = dict(allow_nan=False, allow_infinity=False)
scores = arrays(np.float64, st.integers(1, 300),
                elements=st.floats(-1e3, 1e3, **FIN))
# score sets with many ties: values from a small set, scaled
tied = arrays(np.float64, st.integers(1, 200),
              elements=st.sampled_from([-2.0, -0.5, 0.0, 0.25, 0.5, 3.0]))


def project_simplex(z):
    """Euclidean projection on the simplex, by a different algorithm
    (bisection on the threshold, to machine precision)."""
    lo, hi = z.max() - 1.0, z.max()
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.maximum(z - mid, 0).sum() >= 1.0:
            lo = mid
        else:
            hi = mid
    return np.maximum(z - 0.5 * (lo + hi), 0)


@settings(max_examples=300, deadline=None)
@given(st.one_of(scores, tied))
def test_F1_sparsemax_is_the_projection_on_the_simplex(z):
    tau = sparsemax_tau(torch.as_tensor(z))
    a = np.maximum(z - tau, 0)
    assert abs(a.sum() - 1) < 1e-9 * max(1.0, np.abs(z).max())
    assert np.allclose(a, project_simplex(z), atol=1e-7 * max(1.0, np.abs(z).max()))
    assert (a > 0).sum() >= 1                                    # never empty


@settings(max_examples=150, deadline=None)
@given(st.one_of(scores, tied), st.integers(1, 64))
def test_F2_streamed_threshold_equals_the_sorted_one(z, chunk):
    t = torch.as_tensor(z)
    ref = sparsemax_tau(t)
    got, _ = sparsemax_tau_streamed(lambda: (t[i:i + chunk] for i in range(0, len(t), chunk)))
    assert abs(got - ref) < 1e-9 * max(1.0, np.abs(z).max())


@settings(max_examples=200, deadline=None)
@given(arrays(bool, st.tuples(st.integers(1, 24), st.integers(1, 24))))
def test_F3_components_match_scipy(mask):
    ndi = pytest.importorskip('scipy.ndimage')
    lab, n = components(mask)
    ref, nr = ndi.label(mask, structure=np.ones((3, 3)))
    assert n == nr
    # same partition, up to the names of the parts
    pairs = set(zip(lab[mask].tolist(), ref[mask].tolist()))
    assert len(pairs) == n
    assert ((lab > 0) == mask).all()


@settings(max_examples=200, deadline=None)
@given(arrays(bool, st.tuples(st.integers(1, 30), st.integers(1, 30))), st.integers(1, 6))
def test_F4_windows_partition_the_support(mask, k):
    lab, n = components(mask)
    rc = np.stack(np.nonzero(mask), 1)
    if len(rc) == 0:
        return
    region = lab[mask]
    win_rc, win_region, cell_win = windows_of(rc, region, k)
    # every cell in exactly one window, inside it, of its own region
    r0, c0 = win_rc[cell_win, 0], win_rc[cell_win, 1]
    assert ((rc[:, 0] >= r0) & (rc[:, 0] < r0 + k) & (rc[:, 1] >= c0) & (rc[:, 1] < c0 + k)).all()
    assert (win_region[cell_win] == region).all()
    assert (win_rc >= 0).all()
    # no window is empty, and windows of one region do not overlap
    assert set(cell_win.tolist()) == set(range(len(win_rc)))
    for g in np.unique(win_region):
        w = win_rc[win_region == g]
        for i in range(len(w)):
            for j in range(i + 1, len(w)):
                assert (np.abs(w[i] - w[j]) >= k).any()
    # no more windows than a tiling of each region's bounding box needs
    for g in np.unique(region):
        m = region == g
        size = rc[m].max(0) - rc[m].min(0) + 1
        assert (win_region == g).sum() <= int(np.prod(-(-size // k)))


@settings(max_examples=300, deadline=None)
@given(st.integers(0, 10_000), st.integers(2, 6), st.integers(1, 8),
       st.floats(0.0, 1.0), st.floats(0.01, 5.0))
def test_F5_stopping_bound_is_sound(seed, C, D, rem, scale):
    """When _decided says yes, no evidence W t with t in [-1, 1]^D, weighted
    by rem, changes the argmax; checked at the worst t for every class and
    at random t (the rule must hold for all of them)."""
    from types import SimpleNamespace
    from ips_suite.models.support import SupportNet
    g = torch.Generator().manual_seed(seed)
    Wm = scale * torch.randn(C, D, generator=g, dtype=torch.float64)
    part = torch.randn(C, generator=g, dtype=torch.float64)
    fake = SimpleNamespace(W=SimpleNamespace(weight=Wm))
    if not SupportNet._decided(fake, part, rem):
        return
    c = int(part.argmax())
    worst = [torch.sign(Wm[c2] - Wm[c]) for c2 in range(C)]
    rnd = [2 * torch.rand(D, generator=g, dtype=torch.float64) - 1 for _ in range(20)]
    for t in worst + rnd:
        assert int((part + rem * (Wm @ t)).argmax()) == c
