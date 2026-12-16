"""Tests of SupportNet (design v3, own-work/designs/2026-12-12_sparse-support).

Each test checks one property of the design document (§4, P1 to P12);
CPU, random weights, small images, float64 where a test compares two
computations that should be equal.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')
F = torch.nn.functional
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path.insert(0, str(REPO / 'src'))

from ips_suite.config.experiments import make_conf                  # noqa: E402
from ips_suite.evaluation.metrics import IPSLoss                    # noqa: E402
from ips_suite.models.factory import build_model                    # noqa: E402
from ips_suite.models.support import (components, sparsemax, sparsemax_tau,  # noqa: E402
                                      sparsemax_tau_streamed, windows_of)

DEV = torch.device('cpu')


def small(seed=0, double=True, **kw):
    """ddr_sup64 shrunk: 128 px images, windows of 2 cells (16 px)."""
    torch.manual_seed(seed)
    conf = make_conf('ddr_sup64', 42)
    conf.pretrained = False
    settings = dict(img_size=128, win_cells=2, scorer_depth=2, scorer_width=8,
                    D=16, max_windows=None, enc_chunk=3, tile_cells=5)
    settings.update(kw)
    for k, v in settings.items():
        setattr(conf, k, v)
    net = build_model(conf, DEV)
    if double:
        net = net.double()
    return conf, net


def image(seed=0, S=128, double=True):
    x = torch.randn(3, S, S, generator=torch.Generator().manual_seed(seed))
    return x.double() if double else x


# ---------------------------------------------------------------- P1, P2
def test_P1_tiled_scores_equal_whole_image():
    _, net = small()
    x = image()
    whole = net.score_grid(x, tile=net.G)
    for t in (1, 3, 5, 7):
        assert torch.allclose(net.score_grid(x, tile=t), whole, atol=1e-12)


def test_P2_cell_score_depends_only_on_its_window():
    _, net = small()
    x = image()
    z = net.score_grid(x)
    rf, cs, h = net.scorer.receptive_field, net.cell, net.scorer.halo_px
    assert rf == cs * (1 + 2 * net.scorer.depth)
    r, c = 8, 8                                   # cell (8, 8): pixels [64 - h, 72 + h)
    y = x.clone()
    y[:, r * cs - h - 1, :] += 10.0               # one row just outside the window
    y[:, :, c * cs + cs + h] += 10.0              # one column just outside
    assert torch.equal(net.score_grid(y)[r, c], z[r, c])
    y = x.clone()
    y[:, r * cs - h, c * cs - h] += 10.0          # its top-left corner pixel
    assert not torch.equal(net.score_grid(y)[r, c], z[r, c])


# ------------------------------------------------------------ P3, P4: sparsemax
def _project_simplex(z):
    """Euclidean projection on the simplex by bisection, independent of the
    sort formula (the definition of sparsemax, Martins & Astudillo 2016)."""
    lo, hi = float(z.min()) - 1, float(z.max())
    for _ in range(200):
        mid = (lo + hi) / 2
        if float((z - mid).clamp(min=0).sum()) > 1:
            lo = mid
        else:
            hi = mid
    return (z - (lo + hi) / 2).clamp(min=0)


def test_P3_sparsemax_threshold_matches_definition_and_streams():
    g = torch.Generator().manual_seed(1)
    for n, scale in ((1, 1.0), (5, 0.1), (500, 1.0), (500, 30.0), (4000, 3.0)):
        z = torch.randn(n, generator=g, dtype=torch.float64) * scale
        tau = sparsemax_tau(z)
        a = (z - tau).clamp(min=0)
        assert abs(float(a.sum()) - 1) < 1e-9 and bool((a >= 0).all())
        assert torch.allclose(a, _project_simplex(z), atol=1e-8)
        chunks = lambda: torch.split(z, 37)                          # noqa: E731
        tau_s, n_pass = sparsemax_tau_streamed(chunks)
        assert abs(tau_s - tau) < 1e-9, (n, scale, tau, tau_s)
        assert n_pass < 80
    z = torch.tensor([2.0, 2.0, 2.0, -1.0], dtype=torch.float64)        # ties
    assert abs(sparsemax_tau_streamed(lambda: [z])[0] - sparsemax_tau(z)) < 1e-12


def test_P3b_support_size_is_set_by_the_scores():
    g = torch.Generator().manual_seed(2)
    z = torch.randn(1000, generator=g, dtype=torch.float64)
    sizes = [int(((z * s) > sparsemax_tau(z * s)).sum()) for s in (0.01, 0.3, 3.0, 30.0)]
    assert sizes == sorted(sizes, reverse=True) and sizes[0] > 10 * sizes[-1] >= 10


def test_P4_sparsemax_gradient_is_the_analytic_jacobian():
    g = torch.Generator().manual_seed(3)
    z = (torch.randn(50, generator=g, dtype=torch.float64) * 2).requires_grad_(True)
    J = torch.autograd.functional.jacobian(sparsemax, z)
    s = (sparsemax(z) > 0).double()
    Jt = torch.diag(s) - torch.outer(s, s) / s.sum()                  # Martins & Astudillo, Eq. 12
    assert torch.allclose(J, Jt, atol=1e-12)


# ---------------------------------------------------------- P5: regions, windows
def test_P5_components_match_scipy_8_neighbourhood():
    ndi = pytest.importorskip('scipy.ndimage')
    rng = np.random.default_rng(4)
    for p in (0.05, 0.2, 0.5):
        m = rng.random((40, 37)) < p
        lab, n = components(m)
        ref, nr = ndi.label(m, structure=np.ones((3, 3)))
        assert n == nr
        # same partition up to renaming
        pairs = set(zip(lab[m].tolist(), ref[m].tolist()))
        assert len(pairs) == n


def test_P5b_windows_partition_the_support():
    rng = np.random.default_rng(5)
    m = rng.random((30, 30)) < 0.15
    lab, _ = components(m)
    rc = np.stack(np.nonzero(m), 1)
    for k in (1, 2, 3, 8):
        win_rc, win_reg, cell_win = windows_of(rc, lab[m], k)
        d = rc - win_rc[cell_win]
        assert bool(((d >= 0) & (d < k)).all())                     # the window holds its cell
        assert bool((win_reg[cell_win] == lab[m]).all())            # one region per window
        assert bool((win_rc >= 0).all())
        assert len(np.unique(cell_win)) == len(win_rc)              # no empty window
    # a lone cell sits in the middle of its window
    win_rc, _, _ = windows_of(np.array([[10, 10]]), np.array([1]), 8)
    assert win_rc.tolist() == [[7, 7]]


# --------------------------------------------------------- P6: weights, decision
def test_P6_weights_recomputed_on_windows_equal_selection():
    _, net = small()
    x = image(1)
    sel = net.select(x)
    z = net.score_grid(x)
    A, _ = net.weights(x, sel)
    assert torch.allclose(A, torch.as_tensor(sel.A), atol=1e-10)
    assert abs(float(A.detach().sum()) - 1) < 1e-10 and bool((A > 0).all())
    a = z[sel.rc[:, 0], sel.rc[:, 1]] - sel.tau
    assert torch.allclose(a, torch.as_tensor(sel.a), atol=1e-10)


def test_P7_logits_are_the_sum_of_the_displayed_shares():
    conf, net = small()
    net.eval()
    imgs = torch.stack([image(i) for i in range(2)])
    logits, _ = net.step(imgs, torch.tensor([0, 3]), IPSLoss(conf.eps), train=False)
    for rec, lg in zip(net.last, logits):
        assert torch.allclose(net.b.detach() + rec.contrib.sum(0), lg, atol=1e-12)
        # per-region shares add up the same way
        reg = {}
        for w, g in enumerate(rec.sel.win_region):
            reg[g] = reg.get(g, 0) + rec.contrib[w]
        assert torch.allclose(net.b.detach() + sum(reg.values()), lg, atol=1e-12)
    with torch.no_grad():
        ref = net(imgs)
    assert torch.allclose(ref, logits, atol=1e-12)


def test_P7b_explanation_shares_sum_to_the_logit_difference():
    _, net = small()
    net.eval()
    x = image(2)
    sel = net.select(x)
    with torch.no_grad():
        f = net.evidence_all(x, sel)
        lg = net.forward_one(x, sel)
    c = int(lg.argmax())
    share = sel.a * (f[:, c] - f.mean(1)).numpy()[sel.cell_win]
    target = float((lg[c] - lg.mean()) - (net.b[c] - net.b.mean()))
    assert abs(share.sum() - target) < 1e-10
    m, c2 = net.explain(x)
    assert c2 == c and m.shape == (128, 128) and 0 <= m.min() and m.max() <= 1


# ------------------------------------------------------- P8: exact training step
def _grads(net):
    return {n: (p.grad.clone() if p.grad is not None else torch.zeros_like(p))
            for n, p in net.named_parameters()}


@pytest.mark.parametrize('chunk', [1, 2, 64])
def test_P8_chunked_two_pass_gradient_equals_whole_graph(chunk):
    conf, net = small(enc_chunk=chunk)
    net.train()
    crit = IPSLoss(conf.eps)
    imgs = torch.stack([image(i) for i in range(3)])
    lab = torch.tensor([0, 2, 4])
    # reference: one graph, plain autograd
    net.zero_grad(set_to_none=True)
    sels = [net.select(x) for x in imgs]
    logits = torch.stack([net.forward_one(x, s) for x, s in zip(imgs, sels)])
    crit(logits, lab).backward()
    ref = _grads(net)
    # the model's own step
    net.zero_grad(set_to_none=True)
    lg2, _ = net.step(imgs, lab, crit, train=True)
    got = _grads(net)
    assert torch.allclose(lg2, logits.detach(), atol=1e-12)
    for n in ref:
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n
    # the scorer and the temperature are trained (by the loss, nothing else)
    assert float(ref['scorer.out.weight'].abs().sum()) > 0
    assert float(ref['log_beta'].abs()) > 0


def test_P8b_encoder_never_sees_more_than_one_chunk():
    conf, net = small(enc_chunk=2)
    net.train()
    sizes = []
    h = net.encoder.register_forward_hook(lambda m, i, o: sizes.append(i[0].shape[0]))
    net.step(torch.stack([image(0), image(1)]), torch.tensor([0, 1]), IPSLoss(conf.eps), True)
    h.remove()
    assert sizes and max(sizes) <= 2


def test_P8c_encoder_batchnorm_frozen_and_no_dropout():
    _, net = small()
    net.train()
    bns = [m for m in net.encoder.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert bns and not any(m.training for m in bns)
    assert not any(isinstance(m, torch.nn.Dropout) for m in net.modules())
    assert net.scorer.training


# ---------------------------------------------------------- P9: exact stopping
def test_P9_stopping_rule_never_changes_the_prediction():
    n_less = 0
    for seed in range(12):
        _, net = small(seed=seed, enc_chunk=1)
        net.eval()
        with torch.no_grad():
            net.W.weight.mul_(0.2 + seed)                       # from weak to strong evidence
            net.b.normal_(0, 0.5)
        x = image(seed)
        sel = net.select(x)
        with torch.no_grad():
            full = net.forward_one(x, sel)
            f = net.evidence_all(x, sel)
        cls, used = net.predict_fast(x)
        assert cls == int(full.argmax())
        need = net.needed_windows(torch.as_tensor(sel.A), f)
        assert used == need <= len(sel.A)
        n_less += need < len(sel.A)
        if need > 0:                                            # minimal: one fewer is not decided
            part = net.b.detach() + (torch.as_tensor(sel.A[:need - 1]).unsqueeze(1) * f[:need - 1]).sum(0)
            assert not net._decided(part, 1 - float(sel.A[:need - 1].sum()))
    assert n_less > 0                                           # the rule does stop early


# ------------------------------------------------------------ P10: time guard
def test_P10_cap_keeps_a_valid_sparsemax():
    _, net = small(max_windows=3, beta_init=1.0)
    net.train()
    sel = net.select(image(3))
    assert sel.capped and len(sel.win_rc) == 3
    assert abs(sel.A.sum() - 1) < 1e-10 and (sel.a > 0).all()
    A, _ = net.weights(image(3), sel)
    assert torch.allclose(A, torch.as_tensor(sel.A), atol=1e-10)
    assert net.pop_log()['capped_images'] == 1


# ---------------------------------------------------------- P11: fair settings
def test_P11_same_training_settings_as_the_ips_reference():
    a, b = make_conf('ddr_ips66', 42), make_conf('ddr_sup64', 42)
    for k in ('dataset', 'img_size', 'B', 'lr', 'wd', 'n_epoch', 'n_epoch_warmup',
              'eps', 'n_res_blocks', 'pretrained', 'D', 'seed', 'train_frac', 'n_class'):
        assert a.get(k) == b.get(k), k
    assert b.cell * b.win_cells == 64


def test_P12_evaluation_records_have_fixed_shapes():
    conf, net = small()
    net.eval()
    net.step(torch.stack([image(0), image(1)]), torch.tensor([0, 1]), IPSLoss(conf.eps), False)
    for rec in net.last:
        c = net.coords_row(rec)
        assert c.shape == (net.M, 3) and (c[:len(rec.sel.A), 0] == 0).all()
        assert net.weight_row(rec).shape == (net.M,)
        wm = net.weight_map(rec)
        assert wm.shape == (net.G ** 2,) and abs(wm.sum() - 1) < 1e-5


def test_P8d_window_recomputation_equals_sparsemax_over_the_whole_map():
    """The scorer gradient computed on window crops only (weights) equals the
    gradient of sparsemax over EVERY cell of the whole-image score map."""
    _, net = small()
    net.train()
    x = image(4)
    sel = net.select(x)
    v = torch.randn(len(sel.A), dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    net.zero_grad(set_to_none=True)
    (net.weights(x, sel)[0] * v).sum().backward()
    got = _grads(net)
    net.zero_grad(set_to_none=True)
    z = net.scores(x, 0, net.G, 0, net.G)                            # whole map, with gradient
    a = sparsemax(z.flatten()).view(net.G, net.G)
    A = torch.zeros(len(sel.A), dtype=a.dtype).index_add(
        0, torch.as_tensor(sel.cell_win), a[sel.rc[:, 0], sel.rc[:, 1]])
    assert abs(float(a.detach().sum()) - 1) < 1e-10                 # no weight outside the windows
    (A * v).sum().backward()
    ref = _grads(net)
    for n in ('scorer.stem.weight', 'scorer.out.weight', 'scorer.out.bias', 'log_beta'):
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n


def test_P9b_stopping_bound_is_sound_and_tight_against_an_adversary():
    """When the rule says 'decided', no remaining evidence the model can
    produce (tanh in [-1, 1]^D) changes the class; when it says 'not yet',
    some such evidence does (or ties). Worst case against class c':
    tanh = sign(W_c' - W_c), lowering the margin by rem * ||W_c - W_c'||_1."""
    _, net = small()
    g = torch.Generator().manual_seed(7)
    n_dec = n_open = 0
    for _ in range(400):
        with torch.no_grad():
            net.W.weight.copy_(torch.randn(net.W.weight.shape, generator=g, dtype=torch.float64))
        Wm = net.W.weight.detach()
        part = torch.randn(net.n_class, generator=g, dtype=torch.float64) * 8
        rem = float(torch.rand(1, generator=g))
        c = int(part.argmax())
        flips = []
        for c2 in range(net.n_class):
            if c2 == c:
                continue
            t = torch.sign(Wm[c2] - Wm[c])
            final = part + rem * (Wm @ t)
            flips.append(final[c2] >= final[c])
        if net._decided(part, rem):
            n_dec += 1
            assert not any(flips)
        else:
            n_open += 1
            assert any(flips)
    assert n_dec > 50 and n_open > 50



# ------------------------------------------- amendment 2026-12-14: crops, null
def test_P13_crop_equals_slicing_a_padded_image():
    _, net = small()
    x = image(5)
    C, H, W = x.shape
    big = net.pad_val.double().view(C, 1, 1).expand(C, H + 200, W + 200).clone()
    big[:, 100:100 + H, 100:100 + W] = x
    for y0, x0, h, w in ((-30, -7, 50, 61), (100, 90, 60, 60), (0, 0, H, W), (-100, 120, 40, 40)):
        ref = big[:, y0 + 100:y0 + 100 + h, x0 + 100:x0 + 100 + w]
        assert torch.equal(net.crop(x, y0, x0, h, w), ref)


def _null_net(seed=0, **kw):
    conf, net = small(seed=seed, null_cell=True, **kw)
    net.train()
    for i in range(16):                                   # data-dependent start of nu
        net.select(image(seed + 50 + i))
    return conf, net


def test_P14_null_starts_inside_the_support():
    _, net = _null_net()
    assert bool(net.nu_ready)
    assert len(net._nu_init) == 16
    sels = [net.select(image(i)) for i in range(50, 66)]
    assert sum(0 < s.a_null < 1 for s in sels) >= 4         # inside, but not everything
    sel = next(s for s in sels if 0 < s.a_null < 1)
    assert abs(sel.A.sum() + sel.a_null - 1) < 1e-9


def test_P15_null_cannot_absorb_everything():
    """Amendment §3d: however large nu is, the null scores no higher than
    the top cell, so the top cell keeps weight, the scorer and nu still get
    gradient, and a_null <= a_top (before the cap, probe-hier collapsed to
    a_null = 1 with no gradient left)."""
    conf, net = _null_net()
    with torch.no_grad():
        net.nu.fill_(1e6)
        net.u_null.normal_()
    x = image(1)
    sel = net.select(x)
    assert len(sel.win_rc) >= 1 and 0 < sel.a_null < 1
    assert sel.a_null <= sel.a.max() + 1e-12
    net.zero_grad(set_to_none=True)
    net.step(torch.stack([x, image(2)]), torch.tensor([0, 1]), IPSLoss(conf.eps), True)
    assert float(net.scorer.out.weight.grad.abs().sum()) > 0
    # with nu far above, the cap is active: nu itself gets no gradient,
    # the top cell's score takes its place
    assert net.nu.grad is None or float(net.nu.grad.abs()) == 0


def test_P15b_stopping_can_still_encode_nothing():
    """The null's share is free in the stopping rule: with evidence that
    cannot move the decision, inference encodes no window."""
    conf, net = _null_net()
    net.eval()
    with torch.no_grad():
        net.nu.fill_(1e6)
        net.W.weight.mul_(1e-6)
        net.b.copy_(torch.tensor([0., 0., 5., 0., 0.], dtype=net.b.dtype))
    c, n = net.predict_fast(image(1))
    assert c == 2 and n == 0


@pytest.mark.parametrize('chunk', [1, 64])
def test_P16_gradient_with_null_equals_whole_graph(chunk):
    conf, net = _null_net(enc_chunk=chunk)
    with torch.no_grad():               # u_null starts at 0 (f_null = 0, so nu gets no
        net.u_null.normal_()            # gradient before the first step); move it here
    crit = IPSLoss(conf.eps)
    # images whose support holds both the null entry and windows
    pool = [image(i) for i in range(40)]
    both = [x for x in pool if 0 < net.select(x).a_null < 1][:3]
    assert len(both) == 3
    imgs = torch.stack(both)
    lab = torch.tensor([0, 2, 4])
    sels = [net.select(x) for x in imgs]
    net.zero_grad(set_to_none=True)
    logits = torch.stack([net.forward_one(x, s) for x, s in zip(imgs, sels)])
    crit(logits, lab).backward()
    ref = _grads(net)
    net.zero_grad(set_to_none=True)
    lg2, _ = net.step(imgs, lab, crit, train=True)
    got = _grads(net)
    assert torch.allclose(lg2, logits.detach(), atol=1e-12)
    for n in ref:
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n
    assert float(ref['nu'].abs()) > 0 and float(ref['u_null'].abs().sum()) > 0


def test_P17_null_weights_match_sparsemax_over_cells_and_null():
    _, net = _null_net()
    x = image(6)
    sel = net.select(x)
    z = net.score_grid(x).flatten()
    full = sparsemax(torch.cat([z, torch.minimum(net.nu.detach(), z.max()).view(1)]))
    assert abs(float(full[-1]) - sel.a_null) < 1e-10
    A, a_null = net.weights(x, sel)
    assert abs(float(a_null) - sel.a_null) < 1e-10
    assert torch.allclose(A.detach(), torch.as_tensor(sel.A), atol=1e-10)
    # stopping with the null entry never changes the prediction
    net.eval()
    with torch.no_grad():
        lg = net.forward_one(x, sel)
    assert net.predict_fast(x)[0] == int(lg.argmax())


def test_P17b_null_gradient_equals_sparsemax_over_the_whole_map():
    """As P8d, with the null entry: gradients of (A, a_null) from window crops
    equal those of sparsemax over every cell and nu."""
    _, net = _null_net()
    # an image where nu is below the top cell (cap inactive: nu gets gradient)
    x = next(x for x in (image(i) for i in range(80)) if 0 < net.select(x).a_null < 1
             and float(net.nu) < float(net.score_grid(x).max()))
    sel = net.select(x)
    v = torch.randn(len(sel.A) + 1, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    net.zero_grad(set_to_none=True)
    A, an = net.weights(x, sel)
    ((A * v[:-1]).sum() + an * v[-1]).backward()
    got = _grads(net)
    net.zero_grad(set_to_none=True)
    z = net.scores(x, 0, net.G, 0, net.G)
    a = sparsemax(torch.cat([z.flatten(), torch.minimum(net.nu, z.max()).view(1)]))
    ac = a[:-1].view(net.G, net.G)
    Ar = torch.zeros(len(sel.A), dtype=a.dtype).index_add(
        0, torch.as_tensor(sel.cell_win), ac[sel.rc[:, 0], sel.rc[:, 1]])
    ((Ar * v[:-1]).sum() + a[-1] * v[-1]).backward()
    ref = _grads(net)
    for n in ('scorer.stem.weight', 'scorer.out.bias', 'log_beta', 'nu'):
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n
    assert float(ref['nu'].abs()) > 0


def test_P17c_stopping_with_null_is_minimal():
    for seed in range(6):
        _, net = _null_net(seed=seed)
        net.eval()
        with torch.no_grad():
            net.W.weight.mul_(0.2 + 2 * seed)
            net.u_null.normal_()
        for x in (image(i) for i in range(10)):
            sel = net.select(x)
            if not 0 < sel.a_null < 1:
                continue
            with torch.no_grad():
                f = net.evidence_all(x, sel)
            nl = net._null_part(sel, torch.float64)
            need = net.needed_windows(torch.as_tensor(sel.A), f, nl, sel.a_null)
            if need > 0:
                part = net.b.detach() + nl + (torch.as_tensor(sel.A[:need - 1]).unsqueeze(1)
                                              * f[:need - 1]).sum(0)
                assert not net._decided(part, 1 - sel.a_null - float(sel.A[:need - 1].sum()))
            if need < len(sel.A):
                part = net.b.detach() + nl + (torch.as_tensor(sel.A[:need]).unsqueeze(1) * f[:need]).sum(0)
                assert net._decided(part, 1 - sel.a_null - float(sel.A[:need].sum()))


# ---------------------------------------------------------------- P18: exploration
def _pert_net(seed=0, eps=0.5, null=False, **kw):
    conf, net = small(seed=seed, perturb=eps, perturb_until=0.8, null_cell=null, **kw)
    conf.n_epoch = 10
    net.train()
    return conf, net


def test_P18_no_noise_in_evaluation_or_when_off():
    """perturb changes nothing at inference, and perturb = 0 is the plain model."""
    _, a = small(seed=3)
    _, b = _pert_net(seed=3)
    x = image(2)
    a.eval(), b.eval()
    sa, sb = a.select(x), b.select(x)
    assert np.array_equal(sa.rc, sb.rc) and np.allclose(sa.A, sb.A)
    assert b.perturb_eps() == 0.0
    a.train()
    assert a.perturb_eps() == 0.0


def test_P18b_schedule_decreases_linearly_to_zero():
    _, net = _pert_net(eps=0.6)
    got = []
    for ep in range(10):
        net.set_epoch(ep)
        got.append(net.perturb_eps())
    assert got[0] == pytest.approx(0.6) and got[4] == pytest.approx(0.6 * (1 - 4 / 8))
    assert all(g == 0.0 for g in got[8:])
    assert all(x >= y for x, y in zip(got, got[1:]))


def test_P18c_noise_is_one_draw_per_block_and_reproducible():
    _, net = _pert_net(perturb_block=4)
    net.reseed(11)
    m1 = net.noise_map(net.G, 1.0)
    net.reseed(11)
    m2 = net.noise_map(net.G, 1.0)
    assert torch.equal(m1, m2)
    # constant on blocks of 4 x 4 cells of a shifted grid: at most 2 distinct
    # values along any 4 consecutive cells, and few distinct values overall
    nb = -(-net.G // 4) + 1
    assert len(torch.unique(m1)) <= nb * nb
    for r in range(net.G):
        assert len(torch.unique(m1[r])) <= nb
    x = image(1)
    net.reseed(3)
    s1 = net.select(x)
    net.reseed(3)
    s2 = net.select(x)
    assert np.array_equal(s1.rc, s2.rc) and np.allclose(s1.A, s2.A)


def test_P18d_weights_equal_sparsemax_over_the_whole_noisy_map():
    """With the noise drawn, the window weights and their gradient equal those
    of sparsemax over every cell of z + noise (pathwise derivative)."""
    _, net = _pert_net(eps=0.1, perturb_block=1)   # one draw per cell: the noise
    for i in range(100):                            # cannot cancel out of the sparsemax
        x = image(i)
        net.reseed(5)
        sel = net.select(x)
        if len(sel.cell_noise) > 1 and np.ptp(sel.cell_noise) > 0:
            break
    else:
        pytest.fail('no suitable image')
    v = torch.randn(len(sel.A), dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    net.zero_grad(set_to_none=True)
    A, _ = net.weights(x, sel)
    assert torch.allclose(A.detach(), torch.as_tensor(sel.A), atol=1e-10)
    (A * v).sum().backward()
    got = _grads(net)
    net.zero_grad(set_to_none=True)
    z = net.scores(x, 0, net.G, 0, net.G) + sel.noise
    a = sparsemax(z.flatten()).view(net.G, net.G)
    Ar = torch.zeros(len(sel.A), dtype=a.dtype).index_add(
        0, torch.as_tensor(sel.cell_win), a[sel.rc[:, 0], sel.rc[:, 1]])
    assert abs(float(a.detach().sum()) - 1) < 1e-10
    (Ar * v).sum().backward()
    ref = _grads(net)
    for n in ('scorer.stem.weight', 'scorer.out.weight', 'scorer.out.bias', 'log_beta'):
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n


@pytest.mark.parametrize('null', [False, True])
def test_P18e_two_pass_gradient_with_noise_equals_whole_graph(null):
    conf, net = _pert_net(eps=0.1, null=null, enc_chunk=2, perturb_block=1)
    if null:
        with torch.no_grad():
            net.u_null.normal_()
        for i in range(20):                       # let nu take its start value
            net.select(image(100 + i))
    crit = IPSLoss(conf.eps)
    imgs = torch.stack([image(i) for i in range(3)])
    lab = torch.tensor([0, 2, 4])
    # a draw where the noise varies over the support (and, with the null
    # entry, the null shares the weight with windows in some image)
    for seed in range(200):
        net.reseed(seed)
        sels = [net.select(x) for x in imgs]
        if all(len(s.cell_noise) > 1 and np.ptp(s.cell_noise) > 0 for s in sels) and \
                (not null or any(0 < s.a_null < 1 for s in sels)):
            break
    else:
        pytest.fail('no suitable draw')
    net.reseed(seed)
    sels = [net.select(x) for x in imgs]
    net.zero_grad(set_to_none=True)
    logits = torch.stack([net.forward_one(x, s) for x, s in zip(imgs, sels)])
    crit(logits, lab).backward()
    ref = _grads(net)
    net.reseed(seed)
    net.zero_grad(set_to_none=True)
    lg2, _ = net.step(imgs, lab, crit, train=True)
    got = _grads(net)
    assert torch.allclose(lg2, logits.detach(), atol=1e-12)
    for n in ref:
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n


def test_P18f_noise_brings_in_cells_outside_the_clean_support():
    """The point of the option: in training, cells the clean scores leave out
    enter the support (and so receive gradient); the share is logged."""
    _, net = _pert_net(eps=1.0)
    net.reseed(0)
    for i in range(8):
        net.select(image(i))
    log = net.pop_log()
    assert log['explored_share_mean'] > 0 and log['perturb_eps'] == pytest.approx(1.0)
    net.set_epoch(9)                              # past perturb_until: no noise
    for i in range(4):
        net.select(image(i))
    log = net.pop_log()
    assert log['explored_share_mean'] == 0 and log['perturb_eps'] == 0


# ---------------------------------------------------------------- P19: coarse-to-fine
def _hier_net(seed=0, bound=1.0, **kw):
    conf, net = small(seed=seed, hier_block=4, hier_bound=bound, tile_cells=4, **kw)
    conf.n_epoch = 10
    # random images averaged over 4 x 4 px are nearly flat, so an untrained
    # coarse scorer scores every block alike; spread its scores (real images
    # have structure at that scale)
    with torch.no_grad():
        net.coarse.out.weight.mul_(30.0)
    if getattr(net, 'floor', False):
        net.floor_ready.fill_(True)
    return conf, net


def _full_selection(net, x, zn=None, noise=None):
    """Reference: sparsemax over the WHOLE fine map (every cell scored)."""
    z = net.score_grid(x).double()
    if noise is not None:
        z = z + noise
    v = z.flatten() if zn is None else torch.cat([z.flatten(), torch.tensor([zn], dtype=torch.float64)])
    tau = sparsemax_tau(v)
    return z, tau


@pytest.mark.parametrize('bound', [0.02, 0.3, 3.0])
def test_P19_pruned_search_gives_the_support_of_the_whole_map(bound):
    """Exact pruning: support, threshold and weights equal those of sparsemax
    over every fine cell, while fewer blocks are scored."""
    scored = []
    for seed in range(3):
        _, net = _hier_net(seed=seed, bound=bound)
        net.eval()
        for i in range(6):
            x = image(i)
            sel = net.select(x)
            z, tau = _full_selection(net, x)
            assert abs(sel.tau - tau) < 1e-9
            sup = np.stack(np.nonzero((z > tau).numpy()), 1)
            assert np.array_equal(sel.rc, sup)
            assert np.allclose(np.sort(sel.a), np.sort((z - tau).numpy()[sup[:, 0], sup[:, 1]]), atol=1e-9)
            net.train()
            net.select(x)
            scored.append(net.pop_log()['fine_scored_share_mean'])
            net.eval()
    if bound <= 0.3:
        assert min(scored) < 1.0          # the pruning skips blocks


def test_P19b_pruning_exact_with_null_and_noise():
    _, net = _hier_net(seed=1, bound=0.2, null_cell=True, perturb=0.5, perturb_block=1)
    net.train()
    for i in range(16):                   # nu starts (whole map while it does)
        net.select(image(60 + i))
    for i in range(6):
        net.reseed(i)
        sel = net.select(image(i))
        assert sel.noise is not None
        z, tau = _full_selection(net, image(i), zn=float(net.nu) + sel.null_noise, noise=sel.noise)
        assert abs(sel.tau - tau) < 1e-9
        assert np.array_equal(sel.rc, np.stack(np.nonzero((z > tau).numpy()), 1))
        assert abs(sel.a_null - max(float(net.nu) + sel.null_noise - tau, 0.0)) < 1e-9


def test_P19c_fine_term_is_bounded():
    _, net = _hier_net(bound=0.5)
    x = image(3)
    with torch.no_grad():
        z = net.score_grid(x)
        c = net.coarse_grid(x)
    beta = float(net.log_beta.exp())
    ce = c.repeat_interleave(4, 0).repeat_interleave(4, 1)
    assert float((z - beta * ce).abs().max()) <= beta * 0.5 + 1e-9
    # crops give the same coarse scores as the tiled grid
    blocks = [(0, 0), (1, 3), (3, 2)]
    with torch.no_grad():
        got = net.coarse_at(x, blocks)
    assert torch.allclose(got, torch.stack([c[r, cc] for r, cc in blocks]), atol=1e-10)


def test_P19d_weights_and_gradient_equal_sparsemax_over_the_whole_map():
    _, net = _hier_net(bound=0.3)
    net.train()
    # support over at least two blocks: a coarse score common to the whole
    # support is a common shift, to which sparsemax is blind (zero gradient)
    x = next(x for x in (image(i) for i in range(60))
             if len(np.unique(net.select(x).rc // 4, axis=0)) > 1)
    net.pop_log()
    sel = net.select(x)
    v = torch.randn(len(sel.A), dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    net.zero_grad(set_to_none=True)
    A, _ = net.weights(x, sel)
    assert torch.allclose(A.detach(), torch.as_tensor(sel.A), atol=1e-10)
    (A * v).sum().backward()
    got = _grads(net)
    net.zero_grad(set_to_none=True)
    z = net.scores(x, 0, net.G, 0, net.G)
    a = sparsemax(z.flatten()).view(net.G, net.G)
    Ar = torch.zeros(len(sel.A), dtype=a.dtype).index_add(
        0, torch.as_tensor(sel.cell_win), a[sel.rc[:, 0], sel.rc[:, 1]])
    (Ar * v).sum().backward()
    ref = _grads(net)
    for n in ('scorer.stem.weight', 'scorer.out.bias', 'coarse.stem.weight', 'coarse.out.bias', 'log_beta'):
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n
    assert float(ref['coarse.out.bias'].abs()) > 0 or float(ref['coarse.stem.weight'].abs().sum()) > 0


def test_P19e_two_pass_gradient_equals_whole_graph():
    conf, net = _hier_net(bound=0.3, enc_chunk=2)
    net.train()
    crit = IPSLoss(conf.eps)
    imgs = torch.stack([image(i) for i in range(3)])
    lab = torch.tensor([0, 2, 4])
    sels = [net.select(x) for x in imgs]
    net.zero_grad(set_to_none=True)
    logits = torch.stack([net.forward_one(x, s) for x, s in zip(imgs, sels)])
    crit(logits, lab).backward()
    ref = _grads(net)
    net.zero_grad(set_to_none=True)
    lg2, _ = net.step(imgs, lab, crit, train=True)
    got = _grads(net)
    assert torch.allclose(lg2, logits.detach(), atol=1e-12)
    for n in ref:
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n


@pytest.mark.parametrize('sign', [1.0, -1.0])
def test_P19f_pruning_exact_when_cells_reach_the_bound(sign):
    """Adversary: fine term at its maximum (tanh = 1) in every cell, or a mix
    of maximum and minimum, so cells sit exactly at their block's bound; a
    bound used for pruning that is any smaller misses support cells."""
    n_blocks = []
    for seed in range(4):
        _, net = _hier_net(seed=seed, bound=0.5)
        with torch.no_grad():
            net.coarse.out.weight.zero_()         # every block alike: the support
            # spans many blocks, so the bound decides where the search stops
            net.scorer.out.weight.mul_(0.0 if sign > 0 else 200.0)
            net.scorer.out.bias.fill_(50.0 if sign > 0 else 0.0)
        net.eval()
        for i in range(4):
            x = image(i)
            sel = net.select(x)
            n_blocks.append(len(np.unique(sel.rc // 4, axis=0)))
            z, tau = _full_selection(net, x)
            assert abs(sel.tau - tau) < 1e-9
            assert np.array_equal(sel.rc, np.stack(np.nonzero((z > tau).numpy()), 1))
    assert max(n_blocks) > 1


class _ReadScores(torch.nn.Module):
    """Stub fine scorer: the raw score of a cell is the mean of channel 0
    over the cell (the halo is cropped away), so a test writes the scores
    it wants into the image."""
    def __init__(self, halo, cell):
        super().__init__()
        self.halo_px, self.cell = halo, cell

    def forward(self, x):
        h = self.halo_px
        return F.avg_pool2d(x[:, :1, h:x.shape[2] - h, h:x.shape[3] - h], self.cell)[:, 0]


@pytest.mark.parametrize('z_b', [3.0, 0.01])
def test_P19g_search_against_cells_at_their_bounds(z_b):
    """Block A: 16 cells at their LOWER bound (they set tau of the lower
    bounds); block b: one cell at its UPPER bound, just inside the support
    (z_b = 3: alone in it; z_b = 0.01: barely in). A lower bound taken too
    high, or an upper bound too low, prunes block b (mutation checks)."""
    _, net = _hier_net(bound=1.0)
    net.eval()
    beta, Bd, G, q, cs = float(net.log_beta.exp()), 1.0, net.G, 4, net.cell
    net.scorer = _ReadScores(net.scorer.halo_px, cs)
    c = torch.full((4, 4), -10.0, dtype=torch.float64)
    raw = torch.full((G, G), -50.0, dtype=torch.float64)      # tanh = -1: cells at lb
    c[0, 0] = Bd                                              # block A: z = 0
    c[0, 1] = z_b / beta - Bd                                 # block b: ub = z_b
    raw[1, 5] = 50.0                                          # its cell at ub
    x = raw.repeat_interleave(cs, 0).repeat_interleave(cs, 1).expand(3, -1, -1).clone()
    z, share = net.search(x, c, None, None)
    ce = c.repeat_interleave(q, 0).repeat_interleave(q, 1)
    zt = beta * (ce + Bd * torch.tanh(raw))
    tau = sparsemax_tau(zt.flatten())
    assert float(zt[1, 5]) > tau                              # the cell of b is in the support
    got = z.double()
    sup_got = torch.isfinite(got) & (got > sparsemax_tau(got[torch.isfinite(got)]))
    assert torch.equal(sup_got, zt > tau)
    assert share < 1.0                                        # and other blocks were skipped


# ------------------------------------------- P20: floor (amendment §3e)
def _project_subsimplex(z):
    """Euclidean projection on {a >= 0, sum a <= 1}, by its definition: the
    positive part if it sums to at most 1, else the simplex projection."""
    p = z.clamp(min=0)
    return p if float(p.sum()) <= 1 else _project_simplex(z)


def _floor_net(seed=0, top=None, x=None, **kw):
    """A small model with the floor. top: move every score (scorer bias) so
    that the top cell of image x scores `top` (-1: nothing above the floor;
    0.3: a few cells above it, total below 1; 5: total above 1)."""
    conf, net = small(seed=seed, floor=True, **kw)
    conf.n_epoch = 10
    net.floor_ready.fill_(True)                  # no data-dependent start (P20k)
    if top is not None:
        with torch.no_grad():
            zmax = float(net.score_grid(x).max())
            net.scorer.out.bias.add_((top - zmax) / float(net.log_beta.exp()))
    return conf, net


def _whole_floor(net, x):
    z = net.score_grid(x).double()
    return z, max(sparsemax_tau(z.flatten()), 0.0)


def test_P20_floor_rejects_the_null_entry():
    with pytest.raises(ValueError):
        small(floor=True, null_cell=True)


@pytest.mark.parametrize('top', [-1.0, 0.05, 0.3, 0.9, 5.0])
def test_P20a_weights_are_the_projection_on_the_sub_simplex(top):
    """Selection weights = projection of the whole map on {a >= 0, sum <= 1},
    whichever side of the floor the scores fall."""
    for seed in range(3):
        x = image(seed)
        _, net = _floor_net(seed=seed, top=top, x=x)
        net.eval()
        sel = net.select(x)
        if top < 0:
            assert len(sel.rc) == 0
        elif top <= 0.3:
            assert sel.tau_const and len(sel.rc) and sel.mass < 1
        z, tau = _whole_floor(net, x)
        ref = _project_subsimplex(z.flatten()).view(net.G, net.G)
        got = torch.zeros_like(ref)
        got[sel.rc[:, 0], sel.rc[:, 1]] = torch.as_tensor(sel.a)
        assert torch.allclose(got, ref, atol=1e-10)
        assert float(ref.sum()) <= 1 + 1e-10
        A, _ = net.weights(x, sel)
        assert torch.allclose(A.detach(), torch.as_tensor(sel.A), atol=1e-10)


def test_P20b_nothing_above_the_floor_encodes_nothing():
    """All scores below 0: no window, logits = b, stopping encodes none."""
    x = image(1)
    _, net = _floor_net(top=-1.0, x=x)
    net.eval()
    with torch.no_grad():
        net.b.copy_(torch.arange(5, dtype=torch.float64))
    sel = net.select(x)
    assert len(sel.win_rc) == 0 and sel.mass == 0.0
    assert torch.equal(net.forward_one(x, sel).detach(), net.b.detach())
    c, done = net.predict_fast(x)
    assert (c, done) == (4, 0)


def test_P20c_floor_changes_nothing_when_scores_are_high():
    """Scores whose positive part sums above 1: same as plain sparsemax."""
    x = image(2)
    _, b = _floor_net(seed=2, top=5.0, x=x)
    _, a = small(seed=2)
    a.load_state_dict(b.state_dict(), strict=False)
    a.eval(), b.eval()
    sa, sb = a.select(x), b.select(x)
    assert np.array_equal(sa.rc, sb.rc) and abs(sa.tau - sb.tau) < 1e-12
    assert not sb.tau_const and abs(sb.mass - 1) < 1e-10


def test_P20d_probe_window_in_training():
    """Training, all scores below 0: one window, weight 0, the logits are b,
    and the scorer still gets a gradient through it."""
    x = image(3)
    conf, net = _floor_net(top=-1.0, x=x)
    net.train()
    crit = IPSLoss(conf.eps)
    sel = net.select(x)
    assert sel.probe and len(sel.win_rc) == 1 and len(sel.rc) == 1
    z = net.score_grid(x)
    assert tuple(sel.rc[0]) == tuple(np.unravel_index(int(z.flatten().argmax()), z.shape))
    assert abs(float(sel.A.sum())) < 1e-12
    net.zero_grad(set_to_none=True)
    out = net.forward_one(x, sel)
    assert torch.allclose(out.detach(), net.b.detach(), atol=1e-10)
    crit(out.unsqueeze(0), torch.tensor([3])).backward()
    assert float(net.scorer.out.weight.grad.abs().sum()) > 0
    net.eval()
    assert len(net.select(x).win_rc) == 0                # none in evaluation


@pytest.mark.parametrize('top', [-1.0, 0.3, 5.0])
def test_P20e_two_pass_gradient_equals_whole_graph(top):
    imgs = torch.stack([image(i) for i in range(3)])
    conf, net = _floor_net(top=top, x=imgs[0], enc_chunk=2)
    net.train()
    crit = IPSLoss(conf.eps)
    lab = torch.tensor([0, 2, 4])
    net.zero_grad(set_to_none=True)
    sels = [net.select(x) for x in imgs]
    logits = torch.stack([net.forward_one(x, s) for x, s in zip(imgs, sels)])
    crit(logits, lab).backward()
    ref = _grads(net)
    net.zero_grad(set_to_none=True)
    lg2, _ = net.step(imgs, lab, crit, train=True)
    got = _grads(net)
    assert torch.allclose(lg2, logits.detach(), atol=1e-12)
    for n in ref:
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n
    assert float(ref['scorer.out.weight'].abs().sum()) > 0


@pytest.mark.parametrize('top', [0.05, 0.4])
def test_P20f_gradient_equals_the_projection_over_the_whole_map(top):
    """Below the floor's switch (tau = 0) the Jacobian is the identity on the
    support: the window-crop gradient equals autograd through the projection
    of the whole map (tau held at 0)."""
    x = image(4)
    _, net = _floor_net(top=top, x=x)
    net.train()
    sel = net.select(x)
    assert sel.tau_const and not sel.probe and len(sel.rc)
    v = torch.randn(len(sel.A), dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    net.zero_grad(set_to_none=True)
    (net.weights(x, sel)[0] * v).sum().backward()
    got = _grads(net)
    net.zero_grad(set_to_none=True)
    z = net.scores(x, 0, net.G, 0, net.G)
    a = z.clamp(min=0)
    A = torch.zeros(len(sel.A), dtype=a.dtype).index_add(
        0, torch.as_tensor(sel.cell_win), a[sel.rc[:, 0], sel.rc[:, 1]])
    (A * v).sum().backward()
    ref = _grads(net)
    for n in ('scorer.stem.weight', 'scorer.out.weight', 'scorer.out.bias', 'log_beta'):
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n


def test_P20g_stopping_with_floor_never_changes_the_prediction():
    """The bound uses the remaining mass (< 1 under the floor)."""
    for top in (0.1, 0.5, 2.0):
        for seed in range(3):
            for i in range(3):
                x = image(10 * seed + i)
                _, net = _floor_net(seed=seed, top=top, x=x)
                net.eval()
                full = int(net.forward_one(x).argmax())
                c, done = net.predict_fast(x)
                assert c == full


def _hier_full(net, x):
    """Every fine cell's hier score (reference, no pruning)."""
    c = net.coarse_grid(x).double().repeat_interleave(4, 0).repeat_interleave(4, 1)
    raw = torch.cat([torch.cat([net.fine_raw_blocks(x, [(r, cc)])[0] for cc in range(net.Gc)], 1)
                     for r in range(net.Gc)], 0).double().detach()
    return float(net.log_beta.exp()) * (c + net.hier_bound * torch.tanh(raw))


@pytest.mark.parametrize('top', [-1.0, 0.1, 0.5, 5.0])
def test_P20h_pruned_search_with_floor_is_exact(top):
    """hier + floor: support and threshold equal the projection over every
    fine cell; blocks bounded at or below 0 are skipped."""
    shares = []
    for seed in range(2):
        for i in range(3):
            x = image(i)
            conf, net = _hier_net(seed=seed, bound=0.3, floor=True)
            with torch.no_grad():
                zmax = float(_hier_full(net, x).max())
                net.coarse.out.bias.add_((top - zmax) / float(net.log_beta.exp()))
            net.eval()
            sel = net.select(x)
            zt = _hier_full(net, x)
            assert abs(float(zt.max()) - top) < 1e-6
            tau = max(sparsemax_tau(zt.flatten()), 0.0)
            sup = np.stack(np.nonzero((zt > tau).numpy()), 1)
            assert np.array_equal(sel.rc.reshape(-1, 2), sup)
            if len(sup):
                assert abs(sel.tau - tau) < 1e-9
            net.train()
            net.select(x)
            shares.append(net.pop_log()['fine_scored_share_mean'])
    if top <= 0.5:
        assert max(shares) < 1.0              # the floor prunes blocks


def test_P20i_hier_probe_in_training_when_everything_is_pruned():
    conf, net = _hier_net(bound=0.3, floor=True)
    with torch.no_grad():
        net.coarse.out.bias.add_(-1e4)
    net.train()
    sel = net.select(image(0))
    assert sel.probe and len(sel.win_rc) == 1
    assert net.pop_log()['fine_scored_share_mean'] < 1.0


@pytest.mark.parametrize('z_b', [1e-3, 0.05, 0.6])
def test_P20j_floor_search_against_a_cell_just_above_zero(z_b):
    """One cell at its block's UPPER bound z_b > 0, every other cell far
    below 0: the floor puts tau at 0, the cell is in the support, and the
    search must score its block (a floor above 0 in the pruning, or an upper
    bound too low, prunes it: mutation check)."""
    _, net = _hier_net(bound=1.0, floor=True)
    net.eval()
    beta, Bd, G, q, cs = float(net.log_beta.exp()), 1.0, net.G, 4, net.cell
    net.scorer = _ReadScores(net.scorer.halo_px, cs)
    c = torch.full((4, 4), -10.0, dtype=torch.float64)
    raw = torch.full((G, G), -50.0, dtype=torch.float64)
    c[2, 1] = z_b / beta - Bd                                 # block b: ub = z_b
    raw[9, 6] = 50.0                                          # its cell at ub
    x = raw.repeat_interleave(cs, 0).repeat_interleave(cs, 1).expand(3, -1, -1).clone()
    z, share = net.search(x, c, None, None)
    assert torch.isfinite(z[9, 6]) and abs(float(z[9, 6]) - z_b) < 1e-9
    assert share < 1.0
    zt = beta * (c.repeat_interleave(q, 0).repeat_interleave(q, 1) + Bd * torch.tanh(raw))
    assert max(sparsemax_tau(zt.flatten()), 0.0) == 0.0 and float(zt.max()) == pytest.approx(z_b)


@pytest.mark.parametrize('hier', [0, 4])
def test_P20k_floor_starts_at_the_sparsemax_threshold(hier):
    """The first training images shift the scores so that 0 is their median
    sparsemax threshold: on one image seen NU_INIT times, the floor model
    then has exactly the support of plain sparsemax."""
    from ips_suite.models.support import NU_INIT
    kw = dict(hier_block=4, hier_bound=1.0, tile_cells=4) if hier else {}
    _, net = small(floor=True, floor_from=0.0, **kw)
    x = image(5)
    net.train()
    for _ in range(NU_INIT):
        net.select(x)
    assert bool(net.floor_ready)
    z = net.score_grid(x).double()
    assert abs(sparsemax_tau(z.flatten())) < 1e-9
    net.eval()
    sel = net.select(x)
    assert np.array_equal(sel.rc, np.stack(np.nonzero((z > 0).numpy()), 1))
    assert abs(sel.mass - 1) < 1e-9
    b0 = (net.coarse if hier else net.scorer).out.bias.clone()
    net.train()
    net.select(x)                                 # the start is over: nothing moves
    assert torch.equal((net.coarse if hier else net.scorer).out.bias, b0)


def test_P20l_plain_sparsemax_until_floor_from():
    """Before floor_from x n_epoch the floor model is plain sparsemax (same
    support, nothing shifted); the start begins at that epoch."""
    conf, net = small(floor=True, floor_from=0.5)
    conf.n_epoch = 10
    _, ref = small()
    ref.load_state_dict(net.state_dict(), strict=False)
    x = image(6)
    net.train(), ref.train()
    b0 = net.scorer.out.bias.clone()
    for ep in (0, 4):
        net.set_epoch(ep)
        s, r = net.select(x), ref.select(x)
        assert np.array_equal(s.rc, r.rc) and abs(s.tau - r.tau) < 1e-12
        assert not s.tau_const and not s.probe
    assert torch.equal(net.scorer.out.bias, b0) and not bool(net.floor_ready)
    net.set_epoch(5)
    net.select(x)
    assert not torch.equal(net.scorer.out.bias, b0)          # the start has begun


# ---------------------------------------------------------------- P21: cost (§3f)
def test_P21_cost_needs_the_floor():
    with pytest.raises(ValueError):
        small(cost=0.1)


def _cost_reference(net, imgs, lab, crit, lam):
    """Whole graph: classification loss + lam/B * sum of max(z, 0) over the
    support cells of each image."""
    sels = [net.select(x) for x in imgs]
    terms = []
    for x, s in zip(imgs, sels):
        lg = net.forward_one(x, s)
        terms.append((lg, net._zs.clamp(min=0).sum()))
    logits = torch.stack([t[0] for t in terms])
    loss = crit(logits, lab) + lam / len(imgs) * sum(t[1] for t in terms)
    return logits, loss


@pytest.mark.parametrize('top', [0.05, 0.4, 5.0])
def test_P21a_two_pass_gradient_with_cost_equals_whole_graph(top):
    lam = 0.3
    imgs = torch.stack([image(i) for i in range(3)])
    conf, net = _floor_net(top=top, x=imgs[0], enc_chunk=2, cost=lam)
    net.train()
    crit = IPSLoss(conf.eps)
    lab = torch.tensor([0, 2, 4])
    net.zero_grad(set_to_none=True)
    logits, loss = _cost_reference(net, imgs, lab, crit, lam)
    loss.backward()
    ref = _grads(net)
    net.zero_grad(set_to_none=True)
    lg2, _ = net.step(imgs, lab, crit, train=True)
    got = _grads(net)
    assert torch.allclose(lg2, logits.detach(), atol=1e-12)
    for n in ref:
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n
    assert net.pop_log()['cost_scores_mean'] > 0
    # and the cost changes the scorer's gradient (it is not a no-op)
    _, net0 = _floor_net(top=top, x=imgs[0], enc_chunk=2)
    net0.train()
    net0.zero_grad(set_to_none=True)
    net0.step(imgs, lab, crit, train=True)
    assert not torch.allclose(_grads(net0)['scorer.out.bias'], got['scorer.out.bias'])


def test_P21b_no_cost_before_the_floor_starts():
    """Before the floor's start (floor_ready False, epoch before floor_from)
    the cost model trains exactly like the floor model without cost."""
    imgs = torch.stack([image(i) for i in range(2)])
    lab = torch.tensor([1, 3])
    grads = []
    for kw in (dict(), dict(cost=0.5)):
        conf, net = small(floor=True, floor_from=0.5, enc_chunk=2, **kw)
        conf.n_epoch = 10
        with torch.no_grad():                      # scores above 0, so a cost would bite
            zmax = float(net.score_grid(imgs[0]).max())
            net.scorer.out.bias.add_((5.0 - zmax) / float(net.log_beta.exp()))
        net.train(); net.set_epoch(0)
        net.zero_grad(set_to_none=True)
        net.step(imgs, lab, IPSLoss(conf.eps), train=True)
        grads.append(_grads(net))
    for n in grads[0]:
        assert torch.equal(grads[0][n], grads[1][n]), n
    assert not bool(net.floor_ready)



# ---------------------------------------------------------------- P22: gate (§3g)
def test_P22_gate_settings_are_checked():
    with pytest.raises(ValueError):
        small(gate='softmax', floor=True)
    with pytest.raises(ValueError):
        small(gate='relu')                                   # needs the floor
    with pytest.raises(ValueError):
        small(gate='relu_bg', floor=True, hier_block=4)


def _gate_net(gate, seed=0, x=None, q=0.9, **kw):
    """Floor model with a gate, started. relu: scorer bias moved so that the
    threshold 0 sits at quantile q of image x's scores; relu_bg: m set so."""
    conf, net = small(seed=seed, floor=True, gate=gate, **kw)
    conf.n_epoch = 10
    net.floor_ready.fill_(True)
    if x is not None:
        with torch.no_grad():
            z = net.score_grid(x).double().flatten()
            t = float(torch.quantile(z, q)) if q <= 1 else float(z.max()) + 1.0
            beta = float(net.log_beta.exp())
            if gate == 'relu':
                net.scorer.out.bias.sub_(t / beta)
            else:
                net.m.fill_((t - float(z.median())) / beta)
    return conf, net


def _gate_ref(net, x):
    """Weights over the whole map, from the definition."""
    z = net.scores(x, 0, net.G, 0, net.G)
    if net.gate == 'relu':
        return z, z.clamp(min=0)
    t = z.detach().flatten().median() + net.log_beta.exp() * net.m
    return z, (z - t).clamp(min=0)


@pytest.mark.parametrize('gate', ['relu', 'relu_bg'])
@pytest.mark.parametrize('q', [0.5, 0.9, 0.99])
def test_P22a_weights_follow_the_gate_and_are_not_limited_to_one(gate, q):
    x = image(3)
    _, net = _gate_net(gate, x=x, q=q)
    net.eval()
    sel = net.select(x)
    _, a = _gate_ref(net, x)
    a = a.detach()
    sup = np.stack(np.nonzero((a > 0).numpy()), 1)
    assert np.array_equal(sel.rc, sup)
    assert np.allclose(sel.a, a[sel.rc[:, 0], sel.rc[:, 1]].numpy(), atol=1e-9)
    assert abs(sel.mass - float(a.sum())) < 1e-6 * max(1.0, float(a.sum()))
    if q == 0.5:
        assert sel.mass > 1.0                                # no total limit


def test_P22b_relu_bg_reads_the_same_cells_when_every_score_shifts():
    """A shift of every score (the scorer's bias): relu_bg keeps the same
    support and weights; relu does not."""
    x = image(4)
    for gate, same in (('relu_bg', True), ('relu', False)):
        _, net = _gate_net(gate, x=x, q=0.9)
        net.eval()
        s0 = net.select(x)
        with torch.no_grad():
            net.scorer.out.bias.add_(0.5 / float(net.log_beta.exp()) * 40)
        s1 = net.select(x)
        eq = np.array_equal(s0.rc, s1.rc) and np.allclose(s0.a, s1.a, atol=1e-6)
        assert eq == same, gate


@pytest.mark.parametrize('gate', ['relu', 'relu_bg'])
def test_P22c_gradient_equals_autograd_through_the_whole_map(gate):
    x = image(5)
    _, net = _gate_net(gate, x=x, q=0.9)
    net.train()
    sel = net.select(x)
    assert not sel.probe and len(sel.rc)
    v = torch.randn(len(sel.A), dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    net.zero_grad(set_to_none=True)
    (net.weights(x, sel)[0] * v).sum().backward()
    got = _grads(net)
    net.zero_grad(set_to_none=True)
    _, a = _gate_ref(net, x)
    A = torch.zeros(len(sel.A), dtype=a.dtype).index_add(
        0, torch.as_tensor(sel.cell_win), a[sel.rc[:, 0], sel.rc[:, 1]])
    (A * v).sum().backward()
    ref = _grads(net)
    names = ['scorer.stem.weight', 'scorer.out.weight', 'scorer.out.bias', 'log_beta'] + (['m'] if gate == 'relu_bg' else [])
    for n in names:
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n
    if gate == 'relu_bg':
        assert float(ref['m'].abs()) > 0


@pytest.mark.parametrize('gate', ['relu', 'relu_bg'])
def test_P22d_two_pass_gradient_equals_whole_graph(gate):
    imgs = torch.stack([image(i) for i in range(3)])
    conf, net = _gate_net(gate, x=imgs[0], q=0.8, enc_chunk=2)
    net.train()
    crit = IPSLoss(conf.eps)
    lab = torch.tensor([0, 2, 4])
    net.zero_grad(set_to_none=True)
    sels = [net.select(x) for x in imgs]
    logits = torch.stack([net.forward_one(x, s) for x, s in zip(imgs, sels)])
    crit(logits, lab).backward()
    ref = _grads(net)
    net.zero_grad(set_to_none=True)
    lg2, _ = net.step(imgs, lab, crit, train=True)
    got = _grads(net)
    assert torch.allclose(lg2, logits.detach(), atol=1e-12)
    for n in ref:
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n


@pytest.mark.parametrize('gate', ['relu', 'relu_bg'])
def test_P22e_nothing_above_the_threshold_reads_nothing_and_probes_in_training(gate):
    x = image(6)
    _, net = _gate_net(gate, x=x, q=2.0)                      # threshold above the top cell
    net.eval()
    with torch.no_grad():
        net.b.copy_(torch.arange(5, dtype=torch.float64))
    sel = net.select(x)
    assert len(sel.win_rc) == 0 and sel.mass == 0.0
    assert torch.equal(net.forward_one(x, sel).detach(), net.b.detach())
    assert net.predict_fast(x) == (4, 0)
    net.train()
    sel = net.select(x)
    assert sel.probe and len(sel.win_rc) == 1 and sel.mass == 0.0


@pytest.mark.parametrize('gate', ['relu', 'relu_bg'])
def test_P22f_stopping_never_changes_the_prediction(gate):
    for q in (0.5, 0.9, 0.99):
        for i in range(4):
            x = image(20 + i)
            _, net = _gate_net(gate, seed=i, x=x, q=q)
            net.eval()
            assert net.predict_fast(x)[0] == int(net.forward_one(x).argmax())


def test_P22g_relu_bg_start_sets_the_margin_not_the_bias():
    conf, net = small(floor=True, gate='relu_bg', floor_from=0.0)
    conf.n_epoch = 10
    net.train()
    b0 = net.scorer.out.bias.clone()
    taus = []
    for i in range(16):
        x = image(40 + i)
        z = net.score_grid(x).double().flatten()
        taus.append(sparsemax_tau(z) - float(z.median()))
        net.select(x)
    assert bool(net.floor_ready) and torch.equal(net.scorer.out.bias, b0)
    assert abs(float(net.log_beta.exp() * net.m) - float(np.median(taus))) < 1e-6


@pytest.mark.parametrize('gate', ['relu', 'relu_bg'])
def test_P22h_time_guard_keeps_the_threshold(gate):
    """max_windows hit: the heaviest windows kept, their cells' weights
    unchanged (no total to restore, unlike sparsemax)."""
    x = image(7)
    _, full = _gate_net(gate, x=x, q=0.5)
    full.eval()
    sf = full.select(x)
    assert len(sf.win_rc) > 3
    _, net = _gate_net(gate, x=x, q=0.5, max_windows=3)
    net.eval()
    s = net.select(x)
    assert s.capped and len(s.win_rc) == 3 and abs(s.tau - sf.tau) < 1e-12
    assert np.allclose(s.A, sf.A[:3], atol=1e-9)


# ---------------------------------------------------------------- P23: gate max (§3h)
def _max_net(seed=0, top=None, x=None, ready=True, **kw):
    conf, net = small(seed=seed, floor=True, gate='max', **kw)
    conf.n_epoch = 10
    if ready:
        net.floor_ready.fill_(True)
    if top is not None:
        with torch.no_grad():
            zmax = float(net.score_grid(x).max())
            net.scorer.out.bias.add_((top - zmax) / float(net.log_beta.exp()))
    return conf, net


@pytest.mark.parametrize('top', [0.05, 0.4, 5.0])
def test_P23a_votes_are_the_floor_weights_divided_by_the_largest(top):
    """Same support as the floor model; each window weight divided by the
    largest: the heaviest votes 1, all in (0, 1]."""
    x = image(3)
    _, net = _max_net(top=top, x=x)
    _, ref = _floor_net(top=top, x=x)
    ref.load_state_dict(net.state_dict(), strict=False)
    net.eval(), ref.eval()
    s, r = net.select(x), ref.select(x)
    assert np.array_equal(s.rc, r.rc) and abs(s.tau - r.tau) < 1e-12
    assert np.allclose(s.A, r.A / r.A.max(), atol=1e-12)
    assert abs(s.A[0] - 1.0) < 1e-12 and (s.A > 0).all() and (s.A <= 1 + 1e-12).all()
    assert abs(s.mass_raw - r.mass) < 1e-9


def test_P23b_k_equal_windows_vote_k():
    """Counting: the vote total equals the number of windows of equal weight
    (sparsemax alone would give 1)."""
    x = image(0)
    _, net = _max_net(top=5.0, x=x)
    net.eval()
    sel = net.select(x)
    A, _ = net.weights(x, sel)
    assert abs(float(A.sum()) - float(np.sum(sel.A))) < 1e-9
    # synthetic check of the rule itself
    for k in (1, 2, 4, 7):
        v = torch.full((k,), 1.0 / k, dtype=torch.float64)
        assert abs(float((v / v.max()).sum()) - k) < 1e-12


@pytest.mark.parametrize('top', [0.05, 0.4, 5.0])
def test_P23c_two_pass_gradient_equals_whole_graph(top):
    imgs = torch.stack([image(i) for i in range(3)])
    conf, net = _max_net(top=top, x=imgs[0], enc_chunk=2)
    net.train()
    crit = IPSLoss(conf.eps)
    lab = torch.tensor([0, 2, 4])
    net.zero_grad(set_to_none=True)
    sels = [net.select(x) for x in imgs]
    logits = torch.stack([net.forward_one(x, s) for x, s in zip(imgs, sels)])
    crit(logits, lab).backward()
    ref = _grads(net)
    net.zero_grad(set_to_none=True)
    lg2, _ = net.step(imgs, lab, crit, train=True)
    got = _grads(net)
    assert torch.allclose(lg2, logits.detach(), atol=1e-12)
    for n in ref:
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n
    assert float(ref['scorer.out.weight'].abs().sum()) > 0


@pytest.mark.parametrize('top', [0.05, 0.4, 5.0])
def test_P23d_gradient_equals_autograd_through_the_whole_map(top):
    """Window weights from the whole map by definition (projection with the
    floor, then divided by the largest window weight), autograd."""
    x = image(5)
    _, net = _max_net(top=top, x=x)
    net.train()
    sel = net.select(x)
    assert not sel.probe and len(sel.rc)
    v = torch.randn(len(sel.A), dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    net.zero_grad(set_to_none=True)
    (net.weights(x, sel)[0] * v).sum().backward()
    got = _grads(net)
    net.zero_grad(set_to_none=True)
    z = net.scores(x, 0, net.G, 0, net.G)
    zs = z[sel.rc[:, 0], sel.rc[:, 1]]
    tau = zs.new_tensor(sel.tau) if sel.tau_const else (zs.sum() - 1) / zs.numel()
    A = torch.zeros(len(sel.A), dtype=z.dtype).index_add(0, torch.as_tensor(sel.cell_win), zs - tau)
    ((A / A.max()) * v).sum().backward()
    ref = _grads(net)
    for n in ('scorer.stem.weight', 'scorer.out.weight', 'scorer.out.bias', 'log_beta'):
        assert torch.allclose(got[n], ref[n], atol=1e-10, rtol=1e-7), n


def test_P23e_nothing_above_the_floor_reads_nothing_and_probes():
    x = image(1)
    _, net = _max_net(top=-1.0, x=x)
    net.eval()
    with torch.no_grad():
        net.b.copy_(torch.arange(5, dtype=torch.float64))
    sel = net.select(x)
    assert len(sel.win_rc) == 0
    assert torch.equal(net.forward_one(x, sel).detach(), net.b.detach())
    assert net.predict_fast(x) == (4, 0)
    net.train()
    sel = net.select(x)
    assert sel.probe and len(sel.win_rc) == 1 and float(sel.A.sum()) == 0.0
    A, _ = net.weights(x, sel)
    assert float(A.sum()) == 0.0 and torch.isfinite(A).all()


def test_P23f_stopping_never_changes_the_prediction():
    for top in (0.1, 0.5, 5.0):
        for i in range(4):
            x = image(30 + i)
            _, net = _max_net(seed=i, top=top, x=x)
            net.eval()
            assert net.predict_fast(x)[0] == int(net.forward_one(x).argmax())


def test_P23g_applied_before_the_floor_starts():
    """During the warm-up (plain sparsemax) the votes are already divided by
    the largest: no jump of the logit scale at the start."""
    x = image(2)
    _, net = _max_net(top=5.0, x=x, ready=False, floor_from=0.5)
    net.train(); net.set_epoch(0)
    sel = net.select(x)
    assert not sel.tau_const and abs(sel.A[0] - 1.0) < 1e-12
