"""Tests of the corrected evidence head (evidence_up): evidence only raises the grade. CPU."""
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path.insert(0, str(REPO / 'src'))

from ips_suite.config.experiments import make_conf             # noqa: E402
from ips_suite.models.evidence import EvidenceHead, RaisingLinear, statistics   # noqa: E402
from ips_suite.models.factory import build_model               # noqa: E402

RUNS = {'ddr_idx66_c16_evup': 'ddr_idx66_c16_ev', 'ddr_idx66_c16_glanceup': 'ddr_idx66_c16_glance'}


def cumulative(logits):
    """P(grade >= c) for c = 1..4."""
    return torch.softmax(logits, -1).flip(-1).cumsum(-1).flip(-1)[..., 1:]


@pytest.mark.parametrize('new', RUNS)
def test_runs_differ_from_the_first_head_by_the_constraint_only(new):
    a, b = vars(make_conf(new, 42)), vars(make_conf(RUNS[new], 42))
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {'evidence_up', 'name', 'run_name'}
    net = build_model(make_conf(new, 42), torch.device('cpu'))
    old = build_model(make_conf(RUNS[new], 42), torch.device('cpu'))
    assert isinstance(net.evidence.out, RaisingLinear) and isinstance(old.evidence.out, torch.nn.Linear)
    assert 'evidence.out.weight' in old.state_dict()                # first runs still load
    assert ('evidence.out_glance.step' in net.state_dict()) == net.glance


def test_more_evidence_never_lowers_any_cumulative_probability():
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        lin = RaisingLinear(24, 5).double()
        lin.step.data = 2 * torch.randn(4, 24, generator=g, dtype=torch.float64)      # any sign
        base = 3 * torch.randn(16, 5, generator=g, dtype=torch.float64)               # any average part
        x = torch.rand(16, 24, generator=g, dtype=torch.float64)
        more = x + torch.rand(16, 24, generator=g, dtype=torch.float64) * (torch.rand(16, 24, generator=g) < .3)
        assert (cumulative(base + lin(more)) - cumulative(base + lin(x))).min() > -1e-12


def test_patch_evidence_is_monotone_through_the_statistics():
    v = torch.rand(8, 10, 8, dtype=torch.float64)
    q = torch.randint(0, 4, (8, 10))
    more = v.clone()
    more[:, 3] += torch.rand(8, 8, dtype=torch.float64)
    assert (statistics(more, q) - statistics(v, q)).min() >= 0


def test_a_free_head_does_not_have_the_guarantee():
    lin = torch.nn.Linear(24, 5, bias=False).double()
    x = torch.zeros(1, 24, dtype=torch.float64)
    drop = min(float((cumulative(lin(x + e)) - cumulative(lin(x))).min()) for e in torch.eye(24, dtype=torch.float64))
    assert drop < -1e-4


def test_starts_almost_without_effect_and_grade_0_gets_nothing():
    h = EvidenceHead(512, 8, 5, glance=True, up=True)
    z = h.parts(torch.randn(4, 10, 512), torch.zeros(4, 10, dtype=torch.long), torch.rand(4, 24))
    assert all(v[:, 0].abs().max() == 0 and v.abs().max() < .3 for v in z.values())


def test_reported_parts_sum_to_the_logits():
    h = EvidenceHead(32, 8, 5, glance=True, up=True)
    h.out.step.data.normal_(), h.out_glance.step.data.normal_()
    a = (torch.randn(4, 10, 32), torch.randint(0, 4, (4, 10)), torch.rand(4, 24))
    c = h.contributions(*a)
    for k, v in h.parts(*a).items():
        assert torch.allclose(c[k].sum((2, 3)), v, atol=1e-5)


def test_it_learns_lesion_evidence_and_not_its_absence():
    """Toy: some patches carry a lesion direction, the grade is their number,
    no average part. Both the steps and the values must move."""
    torch.manual_seed(0)
    h = EvidenceHead(16, 4, 5, up=True)
    bias = torch.nn.Parameter(torch.zeros(5))
    d = torch.nn.functional.normalize(torch.randn(16), dim=0) * 4
    opt = torch.optim.AdamW([*h.parameters(), bias], lr=1e-2)
    for _ in range(400):
        y = torch.randint(0, 5, (64,))
        les = torch.arange(10)[None] < 2 * y[:, None]
        x = torch.randn(64, 10, 16) + les[..., None] * d
        loss = torch.nn.functional.cross_entropy(bias + h.parts(x, torch.zeros(64, 10, dtype=torch.long))['judge'], y)
        opt.zero_grad(), loss.backward(), opt.step()
    v = h.values(x).sum(-1).detach()
    assert loss < 1.0 and v[les].mean() > 2 * v[~les].mean()
