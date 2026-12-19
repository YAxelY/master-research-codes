"""Tests of CountNet (design v4, own-work/designs/2026-12-16_lesion-count §6)."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path.insert(0, str(REPO / 'src'))

from ips_suite.config.experiments import make_conf                  # noqa: E402
from ips_suite.models.count import CountNet, bennett_dev, integer_cap, integer_tail   # noqa: E402


def small(seed=0, **kw):
    """128 px images, cells of 8 (G = 16), windows of 4 cells, halo 2."""
    torch.manual_seed(seed)
    conf = make_conf('ddr_sup64', 42)
    conf.pretrained = False
    settings = dict(img_size=128, win_cells=4, scorer_depth=2, scorer_width=8, enc_chunk=3,
                    tile_cells=5, max_windows=None, alpha=0.01, rho=0.0, seed=seed)
    settings.update(kw)
    for k, v in settings.items():
        setattr(conf, k, v)
    net = CountNet(conf, torch.device('cpu')).double()
    return conf, net


def image(seed=0, S=128):
    return torch.randn(3, S, S, generator=torch.Generator().manual_seed(seed)).double()


def set_prior_bias(net, b):
    with torch.no_grad():
        net.scanner.out.bias.fill_(b)


def _grads(net):
    return {n: (p.grad.clone() if p.grad is not None else torch.zeros_like(p))
            for n, p in net.named_parameters()}


# ---------------------------------------------------------------- Q1
@pytest.mark.parametrize('tile', [3, 5, 16])
def test_Q1_tiled_prior_equals_whole(tile):
    _, net = small(tile_cells=tile)
    net.eval()
    x = image()
    whole = net.prior_tile(x, 0, net.G, 0, net.G)
    assert torch.allclose(net.prior(x), whole, atol=1e-12)


# ---------------------------------------------------------------- Q2
@pytest.mark.parametrize('bias', [-6.0, -2.0, 0.0])
@pytest.mark.parametrize('train', [False, True])
def test_Q2_count_is_read_posteriors_plus_unread_priors(bias, train):
    _, net = small(rho=0.3 if train else 0.0)
    set_prior_bias(net, bias)
    net.train(train)
    x = image(1)
    s = net.select(x)
    with torch.no_grad():
        N, _ = net.counts_graph(x, s)
    assert np.allclose(s.N, N.numpy(), atol=1e-10)
    # and from its definition, with the arrays of the record
    ref = np.where(s.read[None], s.q, s.p).reshape(net.T, -1).sum(1)
    assert np.allclose(s.N, ref, atol=1e-12)
    assert s.read.sum() == sum(len(c) for c in s.cells)


# ---------------------------------------------------------------- Q3
def test_Q3_head_is_monotone():
    for seed in range(5):
        _, net = small(seed=seed, n_types=2)
        with torch.no_grad():
            net.phi_raw.normal_(0, 1.5)
            net.phi_rate.normal_(0, 1.5)
            net.theta0.normal_(0, 2)
            net.dtheta.normal_(0, 1.5)
        h = torch.linspace(-5, 30, 2001, dtype=torch.float64)
        lp = net.log_probs(h)
        cum_ge = torch.flip(torch.cumsum(torch.flip(lp.exp(), [-1]), -1), [-1])   # P(grade >= g)
        assert (cum_ge[1:] - cum_ge[:-1] >= -1e-12).all()
        g = [net.grade_of(float(v)) for v in h[::20]]
        assert all(a <= b for a, b in zip(g, g[1:]))
        N = torch.rand(200, 2, dtype=torch.float64) * 20
        for t in range(2):
            N2 = N.clone()
            N2[:, t] += 0.5
            assert (net.severity(N2) >= net.severity(N) - 1e-12).all()


# ---------------------------------------------------------------- Q4
def test_Q4_empty_prior_reads_nothing_and_gives_the_lowest_grade():
    _, net = small()
    set_prior_bias(net, -30.0)
    net.eval()
    g, s = net.predict(image(2))
    assert s.n_order == 0 and len(s.win_rc) == 0 and not s.read.any()
    assert g == 0 and s.N.sum() < 1e-9


# ---------------------------------------------------------------- Q5
def test_Q5_read_order_follows_the_value_of_information():
    _, net = small(n_types=2)
    with torch.no_grad():
        net.phi_raw.normal_(0, 1)
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, (2, net.G, net.G)) ** 3
    win, cells = net.plan(p)
    w = net.slopes(p.reshape(2, -1).sum(1))
    voi = (w[:, None, None] * p * (1 - p)).sum(0)
    cov = np.zeros_like(voi, bool)
    k, G = net.k, net.G
    for (r0, c0), ce in zip(win, cells):
        v = np.where(cov, -1.0, voi)
        i = int(np.argmax(v))
        r, c = divmod(i, G)
        assert (r0, c0) == (min(max(r - k // 2, 0), G - k), min(max(c - k // 2, 0), G - k))
        new = ~cov[r0:r0 + k, c0:c0 + k]
        assert len(ce) == int(new.sum())
        cov[r0:r0 + k, c0:c0 + k] = True
    assert cov.all() or np.where(cov, -1.0, voi).max() <= 0


# ---------------------------------------------------------------- Q6
def test_Q6a_bennett_deviation_solves_the_bound():
    for V in (1e-4, 0.01, 0.5, 3.0, 40.0):
        for d in (0.1, 0.0025):
            t = bennett_dev(V, d)
            hv = V * ((1 + t / V) * math.log1p(t / V) - t / V)
            assert abs(hv - math.log(1 / d)) < 1e-6 * max(1.0, math.log(1 / d))
    assert bennett_dev(0.0, 0.01) == 0.0


def test_Q6b_stop_errs_less_often_than_alpha():
    """Simulated unread cells X ~ Bernoulli(p): whenever stop_ok says the
    grade is fixed, the grade of the realised count differs from the grade
    of the expected count in at most alpha of the draws (Monte Carlo)."""
    _, net = small(alpha=0.05)
    with torch.no_grad():
        net.theta0.fill_(1.0)
        net.dtheta.fill_(0.0)
    rng = np.random.default_rng(1)
    worst, n_ok = 0.0, 0
    for case in range(300):
        n = int(rng.integers(5, 400))
        p = rng.uniform(0, 1, n) ** rng.uniform(1, 8)
        known = float(rng.uniform(0, 6))
        N = np.array([known + p.sum()])
        V = np.array([(p * (1 - p)).sum()])
        if not net.stop_ok(N, V, np.array([p.sum()])):
            continue
        n_ok += 1
        g0 = net.grade_of(float(net.severity(torch.tensor(N))))
        X = (rng.uniform(size=(2000, n)) < p).sum(1) + known
        hs = net.severity(torch.as_tensor(X, dtype=torch.float64).view(-1, 1))
        lp = net.log_probs(hs)
        err = float((lp.argmax(-1) != g0).double().mean())
        worst = max(worst, err)
    assert n_ok > 30
    assert worst <= net.alpha + 0.02, worst


# ---------------------------------------------------------------- Q7
@pytest.mark.parametrize('bias', [-4.0, -1.0])
def test_Q7_two_pass_gradient_equals_whole_graph(bias):
    conf, net = small(rho=0.4, enc_chunk=2, max_windows=5)
    set_prior_bias(net, bias)
    net.train()
    imgs = torch.stack([image(i) for i in range(3)])
    lab = torch.tensor([0, 2, 4])
    net.reseed(7)
    sels = [net.select(x) for x in imgs]
    assert sum(len(s.win_rc) for s in sels) > 0 and sum(s.n_cal for s in sels) > 0
    net.zero_grad(set_to_none=True)
    ref_loss = net.loss_reference(imgs, lab, sels)
    ref_loss.backward()
    ref = _grads(net)
    net.zero_grad(set_to_none=True)
    net.reseed(7)
    _, loss = net.step(imgs, lab, train=True)
    got = _grads(net)
    assert abs(float(loss) - float(ref_loss)) < 1e-9
    for n in ref:
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n
    assert float(ref['scanner.out.weight'].abs().sum()) > 0
    assert float(ref['verifier.out.weight'].abs().sum()) > 0


def test_Q7b_unread_cells_give_the_scanner_gradient():
    """With nothing read, the scanner still learns (through the priors in N)."""
    _, net = small()
    set_prior_bias(net, -30.0)
    with torch.no_grad():
        net.scanner.out.bias.fill_(-8.0)
    net.train()
    net.alpha = 1.0                                 # stop at once
    x = image(3).unsqueeze(0)
    net.zero_grad(set_to_none=True)
    net.step(x, torch.tensor([3]), train=True)
    assert net.last[0].n_order == 0
    assert float(net.scanner.out.bias.grad.abs().sum()) > 0


# ---------------------------------------------------------------- Q8
def test_Q8_calibration_weights_are_unbiased():
    """E[sum_i wcal_i b_i] * G^2 = sum over every cell of b_i."""
    _, net = small(rho=0.25, max_windows=2)
    set_prior_bias(net, -2.0)
    net.train()
    net.alpha = 1e-9                                 # the order reads its 2 windows, the rest by chance
    x = image(4)
    b = np.random.default_rng(2).uniform(0, 1, (net.G, net.G))
    tot, ncal = [], 0
    for s in range(400):
        net.reseed(s)
        sel = net.select(x)
        assert sel.n_order == 2
        ncal += sel.n_cal
        tot.append(float((sel.wcal * b).sum()) * net.G ** 2)
    assert ncal > 400                                # calibration reads happen
    assert abs(np.mean(tot) - b.sum()) < 0.06 * b.sum()


# ---------------------------------------------------------------- Q9
def test_Q9_verifier_cells_line_up_with_the_image_cells():
    """The pixels that move the posterior of a window cell most lie in that
    cell (block of 8 px with the largest mean gradient)."""
    _, net = small()
    net.eval()
    x = image(5).requires_grad_(True)
    r, c = 4, 6
    q = net.verify(x, np.array([[r, c]]))
    for i, j in ((0, 0), (1, 2), (3, 3)):
        g, = torch.autograd.grad(q[0, 0, i, j], x, retain_graph=True)
        m = g.abs().sum(0).view(net.G, 8, net.G, 8).mean((1, 3))
        assert divmod(int(m.argmax()), net.G) == (r + i, c + j)


# ---------------------------------------------------------------- others
def test_Q10_stop_prefix_and_time_guard():
    _, net = small(max_windows=3)
    set_prior_bias(net, 0.0)                         # every cell uncertain
    net.eval()
    net.alpha = 1e-9
    with torch.no_grad():                            # a grade boundary at the expected count
        N0 = net.prior(image(6)).flatten(1).sum(1)
        net.theta0.fill_(float(net.severity(N0)))
    s = net.select(image(6))
    assert s.n_order == 3 and s.capped
    g_all, s_all = net.predict(image(6), read_all=True)
    assert s_all.read.all()


def _stop_rule(net, N, V, mu):
    """The stop rule written out (specification)."""
    if net.stop_rule == 'integer':
        return _stop_rule_int(net, N, mu)
    K = net.K                                        # one count per type and region
    d = net.alpha / (2 * K)
    lo = [max(N[t] - bennett_dev(V[t], d), N[t] - mu[t]) for t in range(K)]
    hi = [N[t] + bennett_dev(V[t], d) for t in range(K)]
    g = [net.grade_of(float(net.severity(torch.tensor(v, dtype=torch.float64)))) for v in (lo, hi)]
    return g[0] == g[1]


def test_Q6c_stop_rule_matches_its_specification():
    _, net = small(n_types=2, alpha=0.03)
    rng = np.random.default_rng(3)
    agree = 0
    for _ in range(300):
        N = rng.uniform(0, 8, 2)
        V = rng.uniform(0, 3, 2)
        mu = V + rng.uniform(0, 2, 2)
        a, b = net.stop_ok(N, V, mu), _stop_rule(net, N, V, mu)
        assert a == b
        agree += int(a)
    assert 0 < agree < 300                           # both outcomes reached


def _by_region(net, a):
    """(T, G, G) or (T, n) over the unread mask -> (K,), from the definition."""
    G, n = net.G, net.n_reg
    h = G // n
    return np.array([a[t, (r // n) * h:(r // n + 1) * h, (r % n) * h:(r % n + 1) * h].sum()
                     for t in range(net.T) for r in range(net.R)])


@pytest.mark.parametrize('rule', ['bennett', 'integer'])
@pytest.mark.parametrize('regions', [1, 2])
@pytest.mark.parametrize('seed', [0, 1, 2])
def test_Q11_stop_is_the_first_prefix_where_the_rule_holds(seed, regions, rule):
    """Counts recomputed from the record for every prefix of the read order:
    the rule fails before the stop and holds at it."""
    _, net = small(seed=seed, enc_chunk=2, regions=regions, stop_rule=rule)
    set_prior_bias(net, -3.0)
    net.eval()
    x = image(10 + seed)
    with torch.no_grad():                            # a grade boundary near the expected count
        N0 = torch.as_tensor(net.region_sum(net.prior(x).numpy()))
        net.theta0.fill_(float(net.severity(N0 + 0.3)))
    s = net.select(x)
    assert not s.capped and s.n_order > 0
    p, q = s.p, s.q
    read = np.zeros((net.G, net.G), bool)
    for j in range(s.n_order + 1):
        N = _by_region(net, np.where(read[None], q, p))
        un = (~read)[None]
        V = _by_region(net, p * (1 - p) * un)
        mu = _by_region(net, p * un)
        assert _stop_rule(net, N, V, mu) == (j == s.n_order), j
        if j < s.n_order:
            ce = s.cells[j]
            read[ce[:, 0], ce[:, 1]] = True


def test_Q12_head_accepts_inputs_on_another_device_and_dtype():
    """The stop builds its counts on the CPU in float64 while the parameters
    may be on the GPU (probe-count failed on Kaggle on 2026-12-16): the head
    moves its parameters to the input, so float32 parameters with float64
    inputs give float64 results equal to the float64 model's."""
    _, net = small()
    net32 = CountNet(net.conf, torch.device('cpu'))               # float32 parameters
    net32.load_state_dict({k: v.float() for k, v in net.state_dict().items()})
    N = torch.tensor([0.3], dtype=torch.float64)
    h = net32.severity(N)
    assert h.dtype == torch.float64
    assert torch.allclose(h, net.severity(N), atol=1e-6)
    assert net32.log_probs(h).dtype == torch.float64
    assert net32.grade_of(float(h)) == net.grade_of(float(h))


@pytest.mark.parametrize('mult,norm', [(10.0, 'sum'), (30.0, 'mean')])
def test_Q13_options_keep_the_two_pass_gradient_exact_and_the_prior(mult, norm):
    """logit_mult and cal_norm: the untrained prior is still 1 / (G^2 - 1)
    odds per cell, and the two-pass gradient equals the whole graph."""
    conf, net = small(rho=0.4, enc_chunk=2, max_windows=5, logit_mult=mult, cal_norm=norm)
    net.eval()
    _, ref1 = small(rho=0.4, enc_chunk=2, max_windows=5)          # multiplier 1, same seed
    ref1.eval()
    assert torch.allclose(net.prior(image(0)), ref1.prior(image(0)), rtol=1e-6, atol=1e-12)
    with torch.no_grad():
        net.scanner.out.bias.fill_(-1.0 / mult)
    net.train()
    imgs = torch.stack([image(i) for i in range(3)])
    lab = torch.tensor([0, 2, 4])
    net.reseed(7)
    sels = [net.select(x) for x in imgs]
    net.zero_grad(set_to_none=True)
    net.loss_reference(imgs, lab, sels).backward()
    ref = _grads(net)
    net.zero_grad(set_to_none=True)
    net.reseed(7)
    net.step(imgs, lab, train=True)
    got = _grads(net)
    for n in ref:
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n
    w = sels[0].wcal[sels[0].read]
    assert (w.min() >= (1.0 if norm == 'sum' else 1.0 / net.G ** 2) - 1e-12)


# ---------------------------------------------------------------- Q14 regions
@pytest.mark.parametrize('train', [False, True])
def test_Q14a_region_counts_follow_their_definition(train):
    """regions = 2, T = 2: N[t R + r] = sum over the cells of region r of q
    (read) or p (unread), for type t; the graph's N agrees; summed over the
    regions it is the per-type count."""
    _, net = small(n_types=2, regions=2, rho=0.3 if train else 0.0, max_windows=6)
    set_prior_bias(net, -2.0)
    net.train(train)
    x = image(2)
    s = net.select(x)
    assert net.K == 8 and s.N.shape == (8,)
    G, h = net.G, net.G // 2
    v = np.where(s.read[None], s.q, s.p)
    ref = np.array([v[t, (r // 2) * h:(r // 2 + 1) * h, (r % 2) * h:(r % 2 + 1) * h].sum()
                    for t in range(2) for r in range(4)])
    assert np.allclose(s.N, ref, atol=1e-10)
    with torch.no_grad():
        N, _ = net.counts_graph(x, s)
    assert np.allclose(s.N, N.numpy(), atol=1e-10)
    assert np.allclose(s.N.reshape(2, 4).sum(1), v.reshape(2, -1).sum(1), atol=1e-10)


@pytest.mark.parametrize('bias', [-4.0, -1.0])
def test_Q14b_two_pass_gradient_with_regions(bias):
    _, net = small(n_types=2, regions=2, rho=0.4, enc_chunk=2, max_windows=5)
    set_prior_bias(net, bias)
    with torch.no_grad():
        net.phi_raw.normal_()                       # types and terms with different weights
    net.train()
    imgs = torch.stack([image(i) for i in range(3)])
    lab = torch.tensor([0, 2, 4])
    net.reseed(7)
    sels = [net.select(x) for x in imgs]
    net.zero_grad(set_to_none=True)
    ref_loss = net.loss_reference(imgs, lab, sels)
    ref_loss.backward()
    ref = _grads(net)
    net.zero_grad(set_to_none=True)
    net.reseed(7)
    _, loss = net.step(imgs, lab, train=True)
    got = _grads(net)
    assert abs(float(loss) - float(ref_loss)) < 1e-9
    for n in ref:
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n


def test_Q14c_stop_with_regions_errs_less_often_than_alpha():
    """As Q6b with K = 4 counts (regions = 2): the unread cells of each region
    are independent Bernoulli(p); the grade rarely differs where stop_ok holds."""
    _, net = small(alpha=0.05, regions=2)
    with torch.no_grad():
        net.theta0.fill_(1.0)
        net.dtheta.fill_(0.0)
    rng = np.random.default_rng(2)
    worst, n_ok = 0.0, 0
    for case in range(300):
        ps = [rng.uniform(0, 1, int(rng.integers(5, 100))) ** rng.uniform(1, 8) for _ in range(4)]
        known = rng.uniform(0, 2, 4) * (rng.uniform(size=4) < 0.5)
        N = known + np.array([p.sum() for p in ps])
        V = np.array([(p * (1 - p)).sum() for p in ps])
        if not net.stop_ok(N, V, np.array([p.sum() for p in ps])):
            continue
        n_ok += 1
        g0 = net.grade_of(float(net.severity(torch.as_tensor(N))))
        X = np.stack([(rng.uniform(size=(2000, len(p))) < p).sum(1) for p in ps], 1) + known
        lp = net.log_probs(net.severity(torch.as_tensor(X, dtype=torch.float64)))
        worst = max(worst, float((lp.argmax(-1) != g0).double().mean()))
    assert n_ok > 30
    assert worst <= net.alpha + 0.02, worst


def test_Q14f_severity_is_the_sum_of_each_types_phi_over_its_regions():
    _, net = small(n_types=2, regions=2)
    with torch.no_grad():
        net.phi_raw.copy_(torch.tensor([[2.0, -3.0, 0.5], [-1.0, 1.5, -2.0]]))
        net.phi_rate.copy_(torch.tensor([1.7, -0.4]))
    N = torch.rand(5, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(0)) * 3
    uvr = torch.nn.functional.softplus(net.phi_raw).double()
    rate = torch.nn.functional.softplus(net.phi_rate).double()
    ref = 0.0
    for t in range(2):
        for r in range(4):
            n = N[:, t * 4 + r]
            ref = ref + uvr[t, 0] * n + uvr[t, 1] * torch.log1p(n) + uvr[t, 2] * (1 - torch.exp(-rate[t] * n))
    assert torch.allclose(net.severity(N), ref, atol=1e-12)
    # slopes: the derivative of each count's term
    Nr = N[0].clone().requires_grad_(True)
    net.severity(Nr).backward()
    assert np.allclose(net.slopes(N[0].numpy()), Nr.grad.numpy(), atol=1e-10)


def test_Q14d_spread_lesions_weigh_more_with_a_concave_head():
    """With phi concave (u = 0), 4 lesions in 4 regions give a larger severity
    than 4 lesions in one region; with phi linear (v = r = 0) they are equal."""
    _, net = small(regions=2)
    big = 20.0
    with torch.no_grad():
        net.phi_raw.copy_(torch.tensor([[-big, 0.0, 0.0]]))
    spread = net.severity(torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float64))
    one = net.severity(torch.tensor([4.0, 0.0, 0.0, 0.0], dtype=torch.float64))
    assert float(spread) > float(one) + 0.5
    with torch.no_grad():
        net.phi_raw.copy_(torch.tensor([[0.0, -big, -big]]))
    spread = net.severity(torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float64))
    one = net.severity(torch.tensor([4.0, 0.0, 0.0, 0.0], dtype=torch.float64))
    assert abs(float(spread) - float(one)) < 1e-6


def test_Q14e_region_count_must_divide_the_grid():
    with pytest.raises(ValueError):
        small(regions=3)                            # G = 16


# ---------------------------------------------------------------- Q15 head fit
def test_Q15_fit_head_recovers_a_grading_rule_and_leaves_the_networks():
    """Counts N, grade = number of thresholds 0.3, 0.9, 1.5, 2.1 below N
    (counts at 0.6 per lesion, as in probe-count-v2): after fit_head
    (thresholds only) the head grades at least 95 % right, the thresholds are
    increasing, and phi and the networks do not change."""
    _, net = small(head_fit=True)
    rng = np.random.default_rng(0)
    n = rng.integers(0, 5, 2000)
    N = np.clip(0.6 * n + rng.normal(0, 0.08, len(n)), 0, None)
    net._fit = [(np.array([v]), int(y)) for v, y in zip(N, n)]
    before = {k: v.clone() for k, v in net.state_dict().items()
              if not k.startswith(('theta0', 'dtheta'))}
    Nt = torch.as_tensor(N, dtype=torch.float64).view(-1, 1)
    acc0 = float((net.log_probs(net.severity(Nt)).argmax(-1).numpy() == n).mean())
    net.fit_head()
    acc = float((net.log_probs(net.severity(Nt)).argmax(-1).numpy() == n).mean())
    assert acc >= 0.95 and acc > acc0, (acc0, acc)
    assert (np.diff(net.thetas().detach().numpy()) > 0).all()
    for k, v in net.state_dict().items():
        if k in before:
            assert torch.equal(v, before[k]), k
    assert net._fit == [] and net.fit_head() is None


def test_Q15b_step_records_counts_only_when_head_fit_is_on():
    for on in (False, True):
        _, net = small(head_fit=on, max_windows=2)
        net.train()
        net.step(torch.stack([image(0), image(1)]), torch.tensor([0, 1]), train=True)
        assert len(net._fit) == (2 if on else 0)


def test_Q14g_a_fast_saturating_head_counts_occupied_regions():
    """With only the saturating term and a large rate, the severity of region
    counts at 0.6 per lesion grades the number of occupied regions: 3 lesions
    in each of 2 regions < 1 lesion in each of 3 regions (the quadrant task)."""
    _, net = small(regions=2)
    with torch.no_grad():
        net.phi_raw.copy_(torch.tensor([[-30.0, -30.0, 0.0]]))
        net.phi_rate.fill_(8.0)
    two = net.severity(torch.tensor([1.8, 1.8, 0.0, 0.0], dtype=torch.float64))
    three = net.severity(torch.tensor([0.6, 0.6, 0.6, 0.0], dtype=torch.float64))
    assert float(three) > float(two) + 0.5 * float(net.phi_params()[0, 2])


# ---------------------------------------------------------------- Q16 whole-number stop
def _exact_tail(p, m):
    """P(sum of Bernoulli(p) >= m), exact (dynamic programming)."""
    dist = np.zeros(len(p) + 1)
    dist[0] = 1.0
    for pi in p:
        dist[1:] = dist[1:] * (1 - pi) + dist[:-1] * pi
        dist[0] *= (1 - pi)
    return dist[m:].sum()


def _stop_rule_int(net, N, mu):
    """Whole-number stop written out: the grade is the same at the read
    part alone (X = 0) and at the read part plus the cap c (and at N)."""
    K = len(N)
    caps = []
    for m in mu:
        c = 0
        while integer_tail(m, c + 1) > net.alpha / K:
            c += 1
        caps.append(c)
    known = np.asarray(N) - np.asarray(mu)
    hi = np.maximum(known + np.array(caps), N)
    g = [net.grade_of(float(net.severity(torch.tensor(v, dtype=torch.float64)))) for v in (known, hi)]
    return g[0] == g[1]


def test_Q16a_integer_tail_bounds_the_exact_tail():
    rng = np.random.default_rng(4)
    for _ in range(200):
        n = int(rng.integers(1, 300))
        p = rng.uniform(0, 1, n) ** rng.uniform(1, 10)
        for m in range(0, 6):
            assert _exact_tail(p, m) <= integer_tail(p.sum(), m) + 1e-12
    assert integer_tail(0.0, 1) == 0.0 and integer_tail(0.3, 0) == 1.0
    assert integer_cap(0.002, 0.01) == 0 and integer_cap(0.5, 0.01) >= 2


def test_Q16b_integer_stop_errs_less_often_than_alpha():
    """As Q14c with the whole-number rule, K = 4 counts."""
    _, net = small(alpha=0.05, regions=2, stop_rule='integer')
    with torch.no_grad():
        net.theta0.fill_(1.0)
        net.dtheta.fill_(0.0)
    rng = np.random.default_rng(5)
    worst, n_ok = 0.0, 0
    for case in range(400):
        ps = [rng.uniform(0, 1, int(rng.integers(5, 100))) ** rng.uniform(1, 12) for _ in range(4)]
        known = rng.uniform(0, 2, 4) * (rng.uniform(size=4) < 0.5)
        mu = np.array([p.sum() for p in ps])
        N = known + mu
        V = np.array([(p * (1 - p)).sum() for p in ps])
        if not net.stop_ok(N, V, mu):
            continue
        n_ok += 1
        g0 = net.grade_of(float(net.severity(torch.as_tensor(N))))
        X = np.stack([(rng.uniform(size=(4000, len(p))) < p).sum(1) for p in ps], 1) + known
        lp = net.log_probs(net.severity(torch.as_tensor(X, dtype=torch.float64)))
        worst = max(worst, float((lp.argmax(-1) != g0).double().mean()))
    assert n_ok > 30
    assert worst <= net.alpha + 0.015, worst


def test_Q16c_integer_stop_matches_its_specification():
    _, net = small(n_types=2, alpha=0.03, stop_rule='integer')
    rng = np.random.default_rng(6)
    agree = 0
    for _ in range(300):
        N = rng.uniform(0, 8, 2)
        mu = rng.uniform(0, 1, 2) ** 3
        a, b = net.stop_ok(N, mu, mu), _stop_rule_int(net, N, mu)
        assert a == b
        agree += int(a)
    assert 0 < agree < 300


def test_Q16d_small_unread_mass_stops_at_once_with_the_integer_rule_only():
    """An empty image whose unread prior mass is 0.002 (probe-count-v2) and a
    0/1 boundary at a count of 0.3: the whole-number rule stops before any
    read; Bennett's continuous bound cannot (its margin is above 0.3)."""
    for rule, expect in (('integer', True), ('bennett', False)):
        _, net = small(stop_rule=rule, alpha=0.01)
        with torch.no_grad():
            net.theta0.fill_(float(net.severity(torch.tensor([0.3], dtype=torch.float64))))
        mu = np.array([0.002])
        assert net.stop_ok(mu, mu * (1 - 1e-3), mu) == expect, rule


def test_Q16e_unknown_stop_rule_is_refused():
    with pytest.raises(ValueError):
        small(stop_rule='other')


def test_Q16f_integer_stop_checks_the_reported_count():
    """Cap 0 (unread mass 0.004 < alpha): X = 0 is the bound's whole range,
    but the reported grade uses N = read part + 0.004. With a grade boundary
    between the two, the rule must not stop."""
    _, net = small(stop_rule='integer', alpha=0.01)
    known = 1.0
    h = lambda n: float(net.severity(torch.tensor([n], dtype=torch.float64)))      # noqa: E731
    lo, hi = -20.0, 20.0                    # theta_0 such that the grade changes at count known + 0.002
    with torch.no_grad():
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            net.theta0.fill_(mid)
            if net.grade_of(h(known + 0.002)) == 0:
                hi = mid
            else:
                lo = mid
        net.theta0.fill_(0.5 * (lo + hi))
    assert net.grade_of(h(known)) != net.grade_of(h(known + 0.004))
    mu = np.array([0.004])
    assert integer_cap(0.004, 0.01) == 0
    assert not net.stop_ok(known + mu, mu, mu)
    with torch.no_grad():
        net.theta0.fill_(net.theta0 + 3.0)      # boundary far above: stop
    assert net.stop_ok(known + mu, mu, mu)


# ---------------------------------------------------------------- Q17 start prior, gate
@pytest.mark.parametrize('mass', [1.0, 0.01])
def test_Q17a_start_prior_has_the_set_mass(mass):
    """With zero output weights, every cell's prior (and posterior) is
    mass / G^2, so the expected count of any image is the set mass."""
    _, net = small(prior_mass=mass, logit_mult=100.0)
    with torch.no_grad():
        net.scanner.out.weight.zero_()
        net.verifier.out.weight.zero_()
    x = image(0)
    # the bias is set in float32 before the test model is made double
    assert abs(float(net.prior(x).sum()) - mass) < 1e-6 * mass
    q = net.verify(x, np.array([[0, 0]]))
    assert np.allclose(q.detach().numpy(), mass / net.G ** 2, rtol=1e-6)


@pytest.mark.parametrize('bias', [-4.0, -1.0])
def test_Q17b_two_pass_gradient_with_the_gate(bias):
    _, net = small(gate=True, regions=2, rho=0.4, enc_chunk=2, max_windows=5, prior_mass=0.1)
    set_prior_bias(net, bias)
    net.train()
    imgs = torch.stack([image(i) for i in range(3)])
    lab = torch.tensor([0, 2, 4])
    net.reseed(7)
    sels = [net.select(x) for x in imgs]
    net.zero_grad(set_to_none=True)
    ref_loss = net.loss_reference(imgs, lab, sels)
    ref_loss.backward()
    ref = _grads(net)
    net.zero_grad(set_to_none=True)
    net.reseed(7)
    _, loss = net.step(imgs, lab, train=True)
    got = _grads(net)
    assert abs(float(loss) - float(ref_loss)) < 1e-9
    for n in ref:
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n
    assert float(ref['gate_b'].abs()) > 0
    assert float(ref['scanner.out.weight'][net.T:].abs().sum()) > 0     # the gate channel learns


def test_Q17c_gate_stops_and_grades_lowest_only_at_inference():
    _, net = small(gate=True, max_windows=4)
    set_prior_bias(net, -3.0)
    x = image(5)
    with torch.no_grad():                           # a grade boundary near the expected count: the stop alone reads
        N0 = net.prior(x).flatten(1).sum(1)
        net.theta0.fill_(float(net.severity(N0 + 0.3)))
    for gb, expect in ((-60.0, True), (60.0, False)):
        with torch.no_grad():
            net.gate_b.fill_(gb)
        net.eval()
        g, s = net.predict(x)
        assert s.gated == expect
        if expect:
            assert g == 0 and s.n_order == 0
            lp, _ = net.step(x.unsqueeze(0), torch.tensor([0]), train=False)
            assert int(lp[0].argmax()) == 0
        else:
            assert s.n_order > 0
        net.train()                                 # never gated in training
        assert not net.select(x).gated
        net.eval()
        assert not net.select(x, read_all=True).gated


def test_Q17d_gate_probability_is_the_lse_of_z():
    _, net = small(gate=True)
    net.eval()
    x = image(6)
    z = net.scan_tile(x, 0, net.G, 0, net.G)[net.T]
    s = net.select(x)
    assert abs(s.gate_lse - float(torch.logsumexp(z.flatten(), 0))) < 1e-9
    assert abs(s.gate_e - float(torch.sigmoid(torch.logsumexp(z.flatten(), 0) + net.gate_b))) < 1e-9


# ---------------------------------------------------------------- Q18
# 'complete' stop target (full-read mode): stop only when, with probability
# >= 1 - alpha, no lesion is left in the unread cells; inference only.

def test_Q18a_complete_target_matches_its_specification():
    _, net = small(regions=2, stop_rule='integer', stop_target='complete', alpha=0.02)
    net.eval()
    rng = np.random.default_rng(8)
    agree = 0
    for _ in range(300):
        mu = rng.uniform(0, 0.02, 4) ** rng.uniform(0.5, 2)
        N = mu + rng.uniform(0, 5, 4)
        expect = integer_tail(float(mu.sum()), 1) <= net.alpha
        assert net.stop_ok(N, mu, mu) == expect
        agree += int(expect)
    assert 0 < agree < 300


def test_Q18b_complete_target_misses_a_lesion_less_often_than_alpha():
    """Monte Carlo: when the rule stops, the unread cells hold no lesion with
    probability >= 1 - alpha."""
    _, net = small(stop_rule='integer', stop_target='complete', alpha=0.05)
    net.eval()
    rng = np.random.default_rng(9)
    worst, n_ok = 0.0, 0
    for _ in range(400):
        p = rng.uniform(0, 1, int(rng.integers(5, 200))) ** rng.uniform(10, 120)
        mu = np.array([p.sum()])
        if not net.stop_ok(mu, mu, mu):
            continue
        n_ok += 1
        X = (rng.uniform(size=(4000, len(p))) < p).sum(1)
        worst = max(worst, float((X >= 1).mean()))
    assert n_ok > 30
    assert worst <= net.alpha + 0.01, worst


def test_Q18c_complete_target_acts_at_inference_only():
    """A grade far above the count (theta0 = 50): the grade target stops at
    once, the complete target keeps reading while the unread mass (0.6) is
    above alpha. In training the target is ignored: both read the same.
    (The complete target does not always read more: near a grade boundary
    the grade target can need more windows.)"""
    x = image(11)
    _, g = small(seed=0, stop_rule='integer', alpha=0.05)
    _, c = small(seed=0, stop_rule='integer', alpha=0.05, stop_target='complete')
    c.load_state_dict(g.state_dict())
    for n in (g, c):
        set_prior_bias(n, -6.0)
        with torch.no_grad():
            n.theta0.fill_(50.0)
    g.eval(), c.eval()
    sg, sc = g.select(x), c.select(x)
    assert sg.n_order == 0 and sc.n_order > 0
    unread = np.where(sc.read[None], 0.0, sc.p).sum()
    assert integer_tail(float(unread), 1) <= c.alpha
    g.train(), c.train()
    g.reseed(0), c.reseed(0)
    assert g.select(x).n_order == c.select(x).n_order == 0


def test_Q18d_unknown_stop_target_is_refused():
    with pytest.raises(ValueError):
        small(stop_target='other')


# ---------------------------------------------------------------- Q19
# CountNet inside the training suite (ddr_count64): optimiser groups and
# schedule, one training epoch and one evaluation through run_epoch.

def test_Q19a_schedule_sets_every_group_with_its_multiplier():
    from ips_suite.training.schedule import adjust_learning_rate
    _, net = small(head_lr_mult=100.0)
    conf = make_conf('ddr_count64', 42)
    opt = torch.optim.AdamW(net.optim_groups(conf), lr=0, weight_decay=0.1)
    assert len(opt.param_groups) == 2 and opt.param_groups[1]['weight_decay'] == 0.0
    head = set(map(id, net.head_parameters()))
    assert {id(p) for p in opt.param_groups[1]['params']} == head
    assert sum(len(g['params']) for g in opt.param_groups) == len(list(net.parameters()))
    for step in (1, 40, 400):
        lr = adjust_learning_rate(10, 50, 1e-4, opt, 20, step)
        assert opt.param_groups[0]['lr'] == lr
        assert opt.param_groups[1]['lr'] == pytest.approx(100.0 * lr)
    one = torch.optim.AdamW(net.parameters(), lr=0)       # other models: one group, unchanged
    assert adjust_learning_rate(10, 50, 1e-4, one, 20, 40) == one.param_groups[0]['lr']


def test_Q19b_suite_config_matches_ips66_training_and_the_chosen_design():
    a = make_conf('ddr_ips66', 42)
    for name, empty in (('ddr_count64', False), ('ddr_count64e', True)):
        b = make_conf(name, 42)
        for k in ('n_epoch', 'n_epoch_warmup', 'lr', 'wd', 'B', 'img_size', 'n_class',
                  'task_type', 'pretrained', 'dataset', 'eps'):
            assert a.get(k) == b.get(k), k
        assert (b.head_lr_mult, b.stop_rule, b.regions, b.get('gate', False)) == (100.0, 'integer', 1, False)
        assert bool(b.get('empty_loss', False)) == empty


def test_Q19c_one_epoch_and_evaluation_through_the_suite(tmp_path):
    from ips_suite.training.epoch import IMAGE_MODELS, run_epoch
    from ips_suite.training.schedule import adjust_learning_rate        # noqa: F401
    from ips_suite.evaluation.metrics import IPSLoss, compute_metrics
    assert 'count' in IMAGE_MODELS
    conf, net = small(head_lr_mult=100.0, stop_rule='integer', max_windows=6)
    conf.n_epoch, conf.n_epoch_warmup, conf.lr = 2, 1, 1e-3
    X = torch.stack([image(s) for s in range(6)]).float()
    y = torch.tensor([0, 1, 2, 3, 4, 0])
    net = net.float()
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X, y, torch.arange(6)), batch_size=3)
    opt = torch.optim.AdamW(net.optim_groups(conf), lr=0, weight_decay=conf.wd)
    before = {n: p.detach().clone() for n, p in net.named_parameters()}
    tr = run_epoch(net, loader, conf, torch.device('cpu'), opt, 0, IPSLoss(conf.eps), True)
    moved = [n for n, p in net.named_parameters() if not torch.equal(p, before[n])]
    assert any(n.startswith('verifier') for n in moved) and any(n.startswith('scanner') for n in moved)
    assert 'theta0' in moved
    assert opt.param_groups[1]['lr'] == pytest.approx(100 * opt.param_groups[0]['lr'])
    ev = run_epoch(net, loader, conf, torch.device('cpu'), None, 0, IPSLoss(conf.eps), True, collect=True)
    assert len(ev['y_true']) == 6 and np.allclose(np.asarray(ev['y_prob']).sum(1), 1, atol=1e-5)
    M = net.max_windows
    assert ev['coords'].shape == (6, M, 3) and ev['attn'].shape == (6, M)
    assert ev['maps'].shape == (6, net.G * net.G)
    for r, c in zip(ev['support'], ev['coords']):
        assert (c[:, 0] >= 0).sum() == r['windows'] <= M
    m = compute_metrics(ev['y_true'], ev['y_pred'], ev['y_prob'], 'ordinal')
    assert 'kappa' in m


def test_Q19d_record_and_explanation_follow_the_selection():
    _, net = small(stop_rule='integer')
    net.eval()
    x = image(3)
    s = net.select(x)
    r = net.record_row(s)
    w = (r['coords'][:, 0] >= 0).sum()
    assert w == s.n_order
    for j in range(w):
        ce = s.cells[j]
        assert r['weights'][j] == pytest.approx(float(s.q[:, ce[:, 0], ce[:, 1]].sum()), rel=1e-5)
    assert np.allclose(r['map'].reshape(net.G, net.G), np.where(s.read[None], s.q, s.p).sum(0), atol=1e-6)
    m, g = net.explain(x)
    assert m.shape == (net.S, net.S) and 0 <= m.min() and m.max() <= 1
    assert g == net.predict(x)[0]
    lp = net(x.unsqueeze(0))
    assert int(lp.argmax()) == g


# ---------------------------------------------------------------- Q20
# Empty-image loss: a grade-0 image adds -log P(X = 0) = N (Poisson count).

@pytest.mark.parametrize('regions', [1, 2])
def test_Q20a_two_pass_gradient_with_the_empty_loss_equals_whole_graph(regions):
    conf, net = small(rho=0.4, enc_chunk=2, max_windows=5, empty_loss=True, regions=regions)
    set_prior_bias(net, -2.0)
    net.train()
    imgs = torch.stack([image(i) for i in range(4)])
    lab = torch.tensor([0, 2, 0, 4])
    net.reseed(7)
    sels = [net.select(x) for x in imgs]
    net.zero_grad(set_to_none=True)
    ref_loss = net.loss_reference(imgs, lab, sels)
    ref_loss.backward()
    ref = _grads(net)
    net.zero_grad(set_to_none=True)
    net.reseed(7)
    _, loss = net.step(imgs, lab, train=True)
    got = _grads(net)
    assert abs(float(loss) - float(ref_loss)) < 1e-9
    for n in ref:
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n


def test_Q20b_empty_loss_adds_the_count_of_grade0_images_only():
    imgs = torch.stack([image(i) for i in range(4)])
    lab = torch.tensor([0, 2, 0, 4])
    out = {}
    for on in (False, True):
        _, net = small(seed=1, rho=0.0, max_windows=5, empty_loss=on)
        set_prior_bias(net, -2.0)
        net.train()
        net.reseed(3)
        sels = [net.select(x) for x in imgs]
        net.reseed(3)
        _, loss = net.step(imgs, lab, train=True)
        out[on] = (float(loss), [float(np.sum(s.N)) for s in sels])
    N = out[True][1]
    assert out[True][0] - out[False][0] == pytest.approx((N[0] + N[2]) / 4, rel=1e-9)


def test_Q20c_empty_loss_lowers_the_count_of_an_empty_image():
    """One gradient step on a grade-0 image lowers its count more with the
    loss than without."""
    x = image(5).unsqueeze(0)
    lab = torch.tensor([0])
    drop = {}
    for on in (False, True):
        _, net = small(seed=2, rho=0.0, max_windows=3, empty_loss=on)
        set_prior_bias(net, -1.0)
        net.train()
        n0 = float(np.sum(net.select(x[0]).N))
        opt = torch.optim.SGD(net.parameters(), lr=1e-2)
        opt.zero_grad()
        net.step(x, lab, train=True)
        opt.step()
        drop[on] = n0 - float(np.sum(net.select(x[0]).N))
    assert drop[True] > drop[False] and drop[True] > 0


# ---------------------------------------------------------------- Q21
# Training read floor and the delayed empty-image loss.

def test_Q21a_training_reads_at_least_the_floor_and_evaluation_is_unchanged():
    """A grade far above the count (the stop holds before any read): in
    training the floor's windows are read, then the stop ends at once; in
    evaluation nothing is read, as without the floor."""
    x = image(4)
    _, net = small(stop_rule='integer', train_min_windows=3, rho=0.0)
    _, ref = small(stop_rule='integer', rho=0.0)
    ref.load_state_dict(net.state_dict())
    for n in (net, ref):
        set_prior_bias(n, -6.0)
        with torch.no_grad():
            n.theta0.fill_(50.0)
    net.train(), ref.train()
    net.reseed(0), ref.reseed(0)
    assert net.select(x).n_order == 3 and ref.select(x).n_order == 0
    net.eval(), ref.eval()
    assert net.select(x).n_order == ref.select(x).n_order == 0


@pytest.mark.parametrize('seed', [0, 1])
def test_Q21b_after_the_floor_the_stop_is_the_first_prefix_where_the_rule_holds(seed):
    _, net = small(seed=seed, enc_chunk=2, stop_rule='integer', train_min_windows=2, rho=0.0)
    set_prior_bias(net, -3.0)
    x = image(20 + seed)
    with torch.no_grad():
        N0 = torch.as_tensor(net.region_sum(net.prior(x).numpy()))
        net.theta0.fill_(float(net.severity(N0 + 0.3)))
    net.train()
    net.reseed(0)
    s = net.select(x)
    assert s.n_order >= 2 and not s.capped
    p, q = s.p, s.q
    read = np.zeros((net.G, net.G), bool)
    for j in range(s.n_order + 1):
        if j >= 2:
            N = _by_region(net, np.where(read[None], q, p))
            mu = _by_region(net, p * (~read)[None])
            assert _stop_rule_int(net, N, mu) == (j == s.n_order), j
        if j < s.n_order:
            ce = s.cells[j]
            read[ce[:, 0], ce[:, 1]] = True


def test_Q21c_two_pass_gradient_with_the_floor_equals_whole_graph():
    conf, net = small(rho=0.4, enc_chunk=2, max_windows=6, empty_loss=True,
                      stop_rule='integer', train_min_windows=3)
    set_prior_bias(net, -6.0)
    net.train()
    imgs = torch.stack([image(i) for i in range(3)])
    lab = torch.tensor([0, 2, 4])
    net.reseed(7)
    sels = [net.select(x) for x in imgs]
    assert all(s.n_order >= 3 for s in sels)
    net.zero_grad(set_to_none=True)
    ref_loss = net.loss_reference(imgs, lab, sels)
    ref_loss.backward()
    ref = _grads(net)
    net.zero_grad(set_to_none=True)
    net.reseed(7)
    _, loss = net.step(imgs, lab, train=True)
    got = _grads(net)
    assert abs(float(loss) - float(ref_loss)) < 1e-9
    for n in ref:
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n


def test_Q21d_empty_loss_starts_at_its_epoch():
    imgs = torch.stack([image(i) for i in range(2)])
    lab = torch.tensor([0, 3])
    losses = {}
    for ep in (0, 1, 2):
        _, net = small(seed=1, rho=0.0, max_windows=4, empty_loss=True, empty_from_epoch=2)
        _, off = small(seed=1, rho=0.0, max_windows=4)
        off.load_state_dict(net.state_dict())
        vals = []
        for n in (net, off):
            set_prior_bias(n, -2.0)
            n.train()
            n.set_epoch(ep)
            n.reseed(3)
            vals.append(float(n.step(imgs, lab, train=True)[1]))
        losses[ep] = vals[0] - vals[1]
    assert losses[0] == losses[1] == 0.0 and losses[2] > 0


def test_Q19e_count_trains_with_batches_of_B_like_the_other_image_models():
    """ddr_count64 and ddr_count64e ran with batches of B_seq = 4 (the loader
    did not list 'count'); every image model must get B = 16."""
    from ips_suite.data.datasets import build_loader
    from ips_suite.training.epoch import IMAGE_MODELS
    ds = torch.utils.data.TensorDataset(torch.zeros(40, 1))
    for name in ('ddr_count64e', 'ddr_sup64'):
        conf = make_conf(name, 42)
        assert conf.model in IMAGE_MODELS
        assert build_loader(conf, ds, train=True).batch_size == conf.B == 16
