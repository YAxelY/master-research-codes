"""Severity head: the grade is the sum of non-negative evidence of regions.

Design of 2026-12-22 (topic: own-work/designs/2026-12-22_severity-head).
For regions i (kept patches, or cells of a feature map):

    e_i = softplus(v . h_i + b) >= 0,   g_i = sigmoid(l_i) (1 if no gate)
    s   = sum_i g_i e_i
    P(grade >= c) = sigmoid(s - t_c),   t_1 < ... < t_{C-1}

The output is log P(grade = c), so the suite's loss (softmax, NLL) and every
analysis that takes a softmax work unchanged: softmax(log p) = p. The grade
depends on s alone and s is a sum of non-negative parts g_i e_i, the exact
share of each region. A healthy image needs s < t_1, so none of its regions may
carry much evidence.

One score with ordered thresholds is the proportional odds model (McCullagh,
1980; CORAL, arXiv:1901.07884); a decision summed over local evidence is BagNet
(arXiv:1904.00760) and Additive MIL (arXiv:2206.01794).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

THRESHOLD_LR_MULT = 100.0          # 4 numbers: at lr 1e-4 they would hardly move
P_MIN = 1e-6


class SeverityHead(nn.Module):

    def __init__(self, D, n_class):
        super().__init__()
        if n_class < 2:
            raise ValueError("severity head: at least two grades")
        self.value = nn.Linear(D, 1)
        nn.init.constant_(self.value.bias, -3.0)            # little evidence at the start
        self.t_first = nn.Parameter(torch.tensor(0.5))
        self.t_steps = nn.Parameter(torch.full((n_class - 2,), 0.5))   # gaps softplus(.) ~ 1

    def thresholds(self):
        gaps = F.softplus(self.t_steps)
        return torch.cat([self.t_first.view(1), self.t_first + gaps.cumsum(0)])

    def threshold_parameters(self):
        return [self.t_first, self.t_steps]

    def evidence(self, h):
        """(..., D) -> (...) >= 0."""
        return F.softplus(self.value(h)[..., 0])

    def parts(self, h, gate_logits=None, mask=None):
        """Share g_i e_i of every region, (B, L) >= 0."""
        p = self.evidence(h)
        if gate_logits is not None:
            p = p * torch.sigmoid(gate_logits)
        if mask is not None:
            p = p * mask
        return p

    def log_probs(self, s):
        """Severity (B,) -> log P(grade = c), (B, C)."""
        cum = torch.sigmoid(s.float()[:, None] - self.thresholds()[None])        # P(>= c), c >= 1
        one = torch.ones_like(cum[:, :1])
        upper = torch.cat([one, cum], 1)
        lower = torch.cat([cum, torch.zeros_like(one)], 1)
        return torch.log((upper - lower).clamp_min(P_MIN))

    def forward(self, h, gate_logits=None, mask=None):
        parts = self.parts(h, gate_logits, mask)
        return self.log_probs(parts.sum(1)), parts


def optim_groups(net, head, conf):
    """Every parameter as usual, the thresholds with lr x 100 and no decay."""
    t = {id(p) for p in head.threshold_parameters()}
    return [{'params': [p for p in net.parameters() if id(p) not in t]},
            {'params': head.threshold_parameters(), 'lr_mult': THRESHOLD_LR_MULT, 'weight_decay': 0.0}]
