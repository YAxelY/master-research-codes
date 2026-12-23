"""Warm start of a new head on a trained model (design 2026-12-23_warm-start).

The frozen-feature check of 2026-12-23 fitted heads on the fixed bags of the
trained ddr_idx66_c16_448: the step head reaches test kappa 0.760 there, but
0.689 when trained from scratch. The loss is in training, not in what the head
can express. The recipe here is linear probing then fine-tuning (LP-FT, Kumar
et al., ICLR 2022, arXiv:2202.10054): a new head on a trained body first learns
alone, then everything is fine-tuned, so the random head does not send large
gradients into good features.

Config keys:
    init_from     registry name of the trained model (same seed); its weights of
                  the best epoch start every part the two models share. Only
                  the head may be missing from them.
    head_epochs   first epochs where only the head learns: the body (encoder,
                  projector, aggregator, indexer) is frozen and in eval mode,
                  and the indexer does no distillation step.
    head_lr_mult  learning rate of the head = lr x this, in every epoch.
"""

import torch

from ips_suite.training.hub import HUB, RunFiles


def head_module(net):
    """The part that turns the bag into the grade."""
    return net.severity if getattr(net, 'severity', None) is not None else net.head


def head_parameters(net):
    return list(head_module(net).parameters())


def source_files(conf):
    src = conf.init_from
    return RunFiles(src, f"{src}_s{conf.seed}")


def load_init(net, conf, device):
    """Weights of the trained model into `net`; only the head may be missing."""
    files = source_files(conf)
    HUB.pull([files.weights])
    if not files.weights.exists():
        raise FileNotFoundError(f"warm start: no weights of {conf.init_from} at {files.weights}")
    state = torch.load(files.weights, map_location=device, weights_only=True)
    prefix = 'severity.' if getattr(net, 'severity', None) is not None else 'head.'
    missing, unexpected = net.load_state_dict(state, strict=False)
    wrong = [k for k in missing if not k.startswith(prefix)]
    if wrong or unexpected:
        raise RuntimeError(f"warm start: {conf.init_from} does not match beyond the head "
                           f"(missing {wrong[:5]}, unexpected {list(unexpected)[:5]})")
    print(f"  [warm start] {files.weights.name}: {len(state) - len(unexpected)} tensors loaded, "
          f"new: {len(missing)} ({', '.join(missing) or 'none'})")
    return missing


def set_body_frozen(net, frozen):
    """Freeze or free every parameter outside the head (see the module doc)."""
    keep = {id(p) for p in head_parameters(net)}
    for p in net.parameters():
        p.requires_grad_(id(p) in keep or not frozen)
    net.body_frozen = bool(frozen)
    net.train(net.training)              # apply the eval mode of the body now


def optim_groups(net, conf):
    """Body at lr, head at lr x head_lr_mult; thresholds of a severity head keep
    their own group (lr x 100, no decay)."""
    from ips_suite.models.severity import THRESHOLD_LR_MULT
    mult = float(conf.get('head_lr_mult', 1.0))
    head = head_module(net)
    t = {id(p) for p in head.threshold_parameters()} if hasattr(head, 'threshold_parameters') else set()
    h = {id(p) for p in head.parameters()}
    groups = [{'params': [p for p in net.parameters() if id(p) not in h]},
              {'params': [p for p in head.parameters() if id(p) not in t], 'lr_mult': mult}]
    if t:
        groups.append({'params': [p for p in head.parameters() if id(p) in t],
                       'lr_mult': THRESHOLD_LR_MULT * mult, 'weight_decay': 0.0})
    return [g for g in groups if g['params']]
