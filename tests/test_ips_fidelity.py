"""Our IPS against the ORIGINAL IPS code (Bergner et al., ICLR 2023), same weights.

The original repository is cloned in the topic folder
(papers/bergner2023iterative/code-clone-a); the test is skipped without it.
With projector='none' (run ddr_ips66_orig) our SelectorNet must select the same
patches and give the same class probabilities as the original IPSNet, in
evaluation mode, without shuffling. With the suite's default projector it is a
different model (checked too, so the difference stays visible).
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
REPO = Path(__file__).resolve().parents[1]
ORIG = REPO.parents[2] / 'papers' / 'bergner2023iterative' / 'code-clone-a'
os.environ.setdefault('IPS_PRETRAINED', '0')
os.environ.setdefault('IPS_WORK', str(Path(os.environ.get('TMPDIR', '/tmp')) / 'ips-test-work'))
sys.path.insert(0, str(REPO / 'src'))

from ips_suite.config.experiments import make_conf          # noqa: E402
from ips_suite.models.batching import _embed_single         # noqa: E402
from ips_suite.models.factory import build_model            # noqa: E402

pytestmark = pytest.mark.skipif(not (ORIG / 'architecture' / 'ips_net.py').exists(),
                                reason="original IPS code not cloned")
DEV = torch.device('cpu')


def original_net(conf, N):
    sys.path.insert(0, str(ORIG))
    try:
        from architecture.ips_net import IPSNet
    finally:
        sys.path.remove(str(ORIG))
    oc = SimpleNamespace(
        n_class=conf.n_class, M=conf.M, I=conf.I, D=conf.D, use_pos=False, N=N,
        tasks={'task0': {'id': 0, 'name': 'grade', 'act_fn': 'softmax', 'metric': 'accuracy'}},
        shuffle=False, shuffle_style='batch', is_image=True, enc_type='resnet18',
        pretrained=False, n_chan_in=3, n_res_blocks=4, n_token=conf.n_token, H=conf.H,
        D_k=conf.D_k, D_v=conf.D_v, D_inner=conf.D_inner, attn_dropout=conf.attn_dropout,
        dropout=conf.dropout)
    return IPSNet(DEV, oc)


def copy_weights(ours, orig):
    """Encoder layers in the same order; transformer with the same names; head."""
    o_sd = orig.state_dict()
    enc_o = [k for k in o_sd if k.startswith('encoder.')]
    enc_u = [k for k in ours.state_dict() if k.startswith('encoder.')]
    assert len(enc_o) == len(enc_u)
    new = {}
    for ko, ku in zip(enc_o, enc_u):
        assert o_sd[ko].shape == ours.state_dict()[ku].shape, (ko, ku)
        new[ko] = ours.state_dict()[ku].clone()
    for k, v in ours.state_dict().items():
        if k.startswith('transf.'):
            new[k] = v.clone()
    new['output_layers.grade.0.weight'] = ours.head.weight.detach().clone()
    new['output_layers.grade.0.bias'] = ours.head.bias.detach().clone()
    missing = set(o_sd) - set(new)
    assert not missing, missing
    orig.load_state_dict(new)


def setup(projector):
    torch.manual_seed(0)
    conf = make_conf('ddr_ips66_orig', 42)
    conf.pretrained, conf.shuffle, conf.projector = False, False, projector
    conf.img_size = 330                                 # 5 x 5 = 25 candidates of 66 px
    ours = build_model(conf, DEV).eval()
    # random BatchNorm statistics, so that eval mode is a real test
    for m in ours.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.normal_(0, 0.1)
            m.running_var.uniform_(0.5, 1.5)
    N = int(ours.spec.N)
    orig = original_net(conf, N).eval()
    copy_weights(ours, orig)
    img = torch.randn(3, conf.img_size, conf.img_size, generator=torch.Generator().manual_seed(1))
    cand = ours.spec.candidates
    patches = ours.patches(img, cand[:, 1:], 0).unsqueeze(0)      # (1, N, 3, 66, 66), grid order
    return conf, ours, orig, img, cand, patches


@pytest.mark.parametrize('I', [4, 7, 32])
def test_faithful_ips_selects_and_predicts_like_the_original(I):
    conf, ours, orig, img, cand, patches = setup('none')
    ours.I, orig.I = I, I
    with torch.no_grad():
        sel = ours.ips(img)                                         # (M, 3) coordinates
        mem_patch, _ = orig.ips(patches)                            # (1, M, 3, 66, 66)
        # which candidates the original kept: match its patches to the grid
        flat = patches[0].flatten(1)
        o_idx = [int((flat - p.flatten()).abs().sum(1).argmin()) for p in mem_patch[0]]
        u_idx = [int(((cand == c).all(1)).nonzero()) for c in sel]
        assert sorted(o_idx) == sorted(u_idx)
        p_orig = orig(mem_patch)['grade'][0]
        p_ours = torch.softmax(ours.classify(_embed_single(ours, img, sel)), -1)[0]
    assert torch.allclose(p_orig, p_ours, atol=1e-5)


def test_suite_projector_makes_a_different_model():
    _, ours, _, _, _, _ = setup('mlp')
    assert isinstance(ours.projector, torch.nn.Sequential)          # LayerNorm, Linear, BN, ReLU
    _, faithful, _, _, _, _ = setup('none')
    assert isinstance(faithful.projector, torch.nn.Identity)
