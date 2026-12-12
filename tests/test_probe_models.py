"""Tests of the torch parts of the design probes (indexer, candidate design)."""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path.insert(0, str(REPO / 'analysis'))
sys.path.insert(0, str(REPO / 'src'))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / 'analysis' / f'{name}.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_indexer_receptive_field_covers_a_patch_and_stride_is_8():
    I = _load('probe_indexer')
    net = I.Indexer(8, 16, 32)
    assert I.receptive_field(net) == 111
    assert net(torch.zeros(1, 3, 896, 896)).shape == (1, 112, 112)


def test_centre_cells_hold_the_patch_centre():
    I = _load('probe_indexer')
    L = _load('probe_lib')
    pos = L.dense_positions(896, 66, 16)
    cells = I.centre_cells(pos, 66)
    centres = pos + 33
    assert ((cells * 8 <= centres) & (centres < cells * 8 + 8)).all()
    assert cells.max() < 112


def test_gated_attention_contributions_sum_to_the_logits():
    C = _load('probe_costs')
    head = C.GatedAttentionHead(512, 128, 5).eval()
    h = torch.randn(2, 10, 512)
    z, a, e = head(h)
    assert torch.allclose(a.sum(1), torch.ones(2))
    assert torch.allclose((a.unsqueeze(-1) * e).sum(1), z, atol=1e-6)


def test_design_selects_k_patches_inside_and_separated():
    C = _load('probe_costs')
    for seed in range(5):
        torch.manual_seed(seed)
        model = C.IndexerDesign((8, 16, 32)).eval()
        rc = model.select(torch.randn(3, 896, 896))
        assert rc.shape == (10, 2) and int(rc.min()) >= 0 and int(rc.max()) <= 896 - 66
        d = (rc[:, None] - rc[None]).abs().max(-1).values
        # local maxima of a 5 x 5 window are at least 3 cells (24 px) apart
        assert int(d[~torch.eye(10, dtype=torch.bool)].min()) >= 24


def test_cost_helpers_call_cuda_once_and_do_not_recurse(monkeypatch):
    """The CUDA paths cannot run on a laptop: run them against stubs."""
    C = _load('probe_costs')
    calls = []
    monkeypatch.setattr(C, 'CUDA', True)
    monkeypatch.setattr(C.torch.cuda, 'synchronize', lambda: calls.append('sync'))
    monkeypatch.setattr(C.torch.cuda, 'reset_peak_memory_stats', lambda: calls.append('reset'))
    monkeypatch.setattr(C.torch.cuda, 'max_memory_allocated', lambda: 5e6)
    monkeypatch.setattr(C.torch.cuda, 'empty_cache', lambda: calls.append('empty'))
    monkeypatch.setattr(C.torch.cuda, 'memory_allocated', lambda: 2e6)
    C.reset()
    assert C.maxmem() == 5.0 and C.alloc() == 2.0
    C.empty()
    assert calls == ['sync', 'reset', 'sync', 'empty']
