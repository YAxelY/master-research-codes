"""Tests of the warm start (design 2026-12-23_warm-start). CPU, random weights."""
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

from ips_suite.config.experiments import make_conf                    # noqa: E402
from ips_suite.evaluation.metrics import IPSLoss                      # noqa: E402
from ips_suite.models.factory import build_model                      # noqa: E402
from ips_suite.models.severity import StepHead                        # noqa: E402
from ips_suite.training.epoch import run_epoch                        # noqa: E402
from ips_suite.training.schedule import adjust_learning_rate          # noqa: E402
from ips_suite.training.warmstart import (head_module, load_init,     # noqa: E402
                                          optim_groups, set_body_frozen, source_files)

CPU = torch.device('cpu')
WS, FT, SRC = 'ddr_idx66_c16_448_steps_ws', 'ddr_idx66_c16_448_ft', 'ddr_idx66_c16_448'


def model(name, seed=0):
    torch.manual_seed(seed)
    conf = make_conf(name, 42)
    conf.pretrained = False
    return conf, build_model(conf, CPU).eval()


def save_source(seed=1):
    conf, net = model(SRC, seed)
    path = source_files(make_conf(WS, 42)).weights
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), path)
    return net, path


def loader(conf, n=2):
    S = conf.img_size
    data = [(torch.randn(2, 3, S, S), torch.tensor([0, 3]), torch.tensor([2 * i, 2 * i + 1])) for i in range(n)]

    class L(list):
        dataset = SimpleNamespace(aug_on_device=False)
    return L(data)


def snapshot(net):
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def test_runs_differ_from_their_references_by_the_recipe_only():
    ws, st, ft = (vars(make_conf(n, 42)) for n in (WS, 'ddr_idx66_c16_448_steps', FT))
    recipe = {'init_from', 'head_epochs', 'head_lr_mult', 'n_epoch', 'n_epoch_warmup', 'lr', 'idx_warmup_epochs'}
    assert {k for k in ws.keys() | st.keys() if ws.get(k) != st.get(k)} == recipe | {'name', 'run_name'}
    assert {k for k in ws.keys() | ft.keys() if ws.get(k) != ft.get(k)} == {'head', 'name', 'run_name'}
    assert ws['init_from'] == SRC and ws['head_epochs'] < ws['n_epoch']


def test_load_init_copies_every_shared_tensor_and_leaves_only_the_head_new():
    src, _ = save_source()
    conf, net = model(WS)
    fresh = snapshot(net)
    missing = load_init(net, conf, CPU)
    assert missing and all(k.startswith('severity.') for k in missing)
    s, t = src.state_dict(), net.state_dict()
    for k, v in t.items():
        if k.startswith('severity.'):
            assert torch.equal(v, fresh[k])                     # the new head as built
        else:
            assert torch.equal(v, s[k]), k
    assert not bool(net.severity.w_ready)                       # its scaling still to come


def test_load_init_refuses_weights_that_do_not_match_beyond_the_head():
    _, path = save_source()
    state = torch.load(path, weights_only=True)
    state['extra.weight'] = torch.zeros(1)
    torch.save(state, path)
    conf, net = model(WS)
    with pytest.raises(RuntimeError):
        load_init(net, conf, CPU)
    state.pop('extra.weight')
    state.pop(next(k for k in state if k.startswith('encoder.')))
    torch.save(state, path)
    with pytest.raises(RuntimeError):
        load_init(net, conf, CPU)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        load_init(net, conf, CPU)


def test_control_loads_everything_including_its_head():
    src, _ = save_source()
    conf, net = model(FT)
    assert load_init(net, conf, CPU) == []
    assert all(torch.equal(v, src.state_dict()[k]) for k, v in net.state_dict().items())


@pytest.mark.parametrize('name', [WS, FT])
def test_head_has_its_own_learning_rate_and_every_parameter_one_group(name):
    conf, net = model(name)
    groups = net.optim_groups(conf)
    ids = [id(p) for g in groups for p in g['params']]
    assert len(ids) == len(set(ids)) == len(list(net.parameters()))
    opt = torch.optim.AdamW(groups, lr=0)
    lr = adjust_learning_rate(conf.n_epoch_warmup, conf.n_epoch, conf.lr, opt, 10, 15)
    head = {id(p) for p in head_module(net).parameters()}
    for g in opt.param_groups:
        want = lr * conf.head_lr_mult if id(g['params'][0]) in head else lr
        assert g['lr'] == pytest.approx(want)
    assert isinstance(head_module(net), StepHead if name == WS else torch.nn.Linear)


@pytest.mark.parametrize('name', [WS, FT])
def test_frozen_body_only_the_head_learns_and_the_indexer_does_not_distil(name):
    conf, net = model(name)
    conf.B = 2
    set_body_frozen(net, True)
    net.train()
    head = head_module(net)
    assert head.training and all(not m.training for m in net.children() if m is not head)
    assert all(p.requires_grad == any(p is q for q in head.parameters()) for p in net.parameters())
    before = snapshot(net)
    opt = torch.optim.AdamW(net.optim_groups(conf), lr=0)
    net.set_epoch(1)
    run_epoch(net, loader(conf), conf, CPU, opt, 1, IPSLoss(), False)
    after = net.state_dict()
    prefix = 'severity.' if name == WS else 'head.'
    changed = {k for k in after if not torch.equal(after[k], before[k])}
    assert changed and all(k.startswith(prefix) for k in changed), sorted(changed)[:5]
    assert net.pop_log()['indexer_steps'] == 0
    assert net.training and head.training                       # still frozen after the epoch


def test_freed_body_learns_again_with_the_indexer():
    conf, net = model(WS)
    conf.B = 2
    set_body_frozen(net, True)
    set_body_frozen(net, False)
    net.train()
    assert all(m.training for m in net.children()) and all(p.requires_grad for p in net.parameters())
    before = snapshot(net)
    opt = torch.optim.AdamW(net.optim_groups(conf), lr=0)
    net.set_epoch(5)
    run_epoch(net, loader(conf), conf, CPU, opt, 5, IPSLoss(), False)
    after = net.state_dict()
    for part in ('encoder.', 'transf.', 'indexer.', 'severity.'):
        assert any(not torch.equal(after[k], before[k]) for k in after if k.startswith(part)), part
    assert net.pop_log()['indexer_steps'] > 0


def test_evaluation_after_freezing_is_the_plain_eval_mode():
    conf, net = model(WS)
    set_body_frozen(net, True)
    net.eval()
    assert not any(m.training for m in net.modules())


def test_models_without_warm_start_are_unchanged():
    for name in (SRC, 'ddr_idx66_c16_448_steps'):
        conf, net = model(name)
        assert not conf.get('init_from') and net.body_frozen is False
        net.train()
        assert all(m.training for m in net.modules())
