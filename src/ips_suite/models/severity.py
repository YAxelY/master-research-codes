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

    def parts(self, h, gate_logits=None, mask=None, scale=None):
        """Share g_i m_i e_i of every region, (B, L) >= 0. `scale` m_i >= 0: the
        indexer summary (design 2026-12-22_indexer-summary), 1 without it."""
        p = self.evidence(h)
        if gate_logits is not None:
            p = p * torch.sigmoid(gate_logits)
        if scale is not None:
            p = p * scale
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

    def forward(self, h, gate_logits=None, mask=None, scale=None):
        parts = self.parts(h, gate_logits, mask, scale)
        return self.log_probs(parts.sum(1)), parts


def optim_groups(net, head, conf):
    """Every parameter as usual, the thresholds with lr x 100 and no decay."""
    t = {id(p) for p in head.threshold_parameters()}
    if not t:
        return [{'params': list(net.parameters())}]
    return [{'params': [p for p in net.parameters() if id(p) not in t]},
            {'params': head.threshold_parameters(), 'lr_mult': THRESHOLD_LR_MULT, 'weight_decay': 0.0}]


# ---------------------------------------------------------------- step head
STEP_TYPES = 4
STEP_T = 4.0          # fixed threshold: no evidence gives P(grade 0) = sigmoid(4) = 0.98


class StepHead(nn.Module):
    """Step head: one question per grade step, several evidence types per region.

    Design of 2026-12-22 (topic: own-work/designs/2026-12-22_step-head). The
    severity head failed on the indexer (train kappa 0.73): one number per
    66 px patch has to rank lesion types by size alone, while the DR grade steps
    are rules on types (microaneurysms only, more, many haemorrhages, new
    vessels). Here, for regions i, types k and steps c = 1 .. C-1:

        e_ik = softplus(V h_i + b)_k >= 0,     p_ik = g_i e_ik
        r_ic = sum_k w_ck p_ik,  w_ck = softplus(u_ck) >= 0
        z_c  = sum_i r_ic
        q_c  = sigmoid(z_c - T) = P(grade >= c | grade >= c-1),  T = 4 fixed
        P(grade >= c) = q_1 ... q_c

    More evidence never lowers any q_c, the grade has no other path, and r_ic
    is the exact share of region i in step c. `parts` returns sum_c r_ic.

    The threshold is fixed, not learnt: a learnt threshold absorbs a constant
    evidence that every region carries (the number of regions is fixed), and
    then healthy regions carry as much evidence as lesions (toy of the tests:
    9.0 against 9.1-14.1). With T fixed, a healthy image needs z_c << T, so
    every region of it must carry little evidence. The spacing of the grades
    lives in w and e.

    Start: the evidence starts at softplus(0) (slope 1/2), and w is scaled once,
    on the first training batch, so that the median of every z_c is T: every
    step starts at q_c ~ 1/2 whatever the number of regions (data-dependent
    initialisation, as ActNorm in Glow, arXiv:1807.03039).

    Steps of conditional probabilities: the continuation-ratio model (Fienberg
    1980; Agresti, Categorical Data Analysis) and CORN (arXiv:2111.08851).
    """

    def __init__(self, D, n_class, n_types=STEP_TYPES):
        super().__init__()
        if n_class < 2:
            raise ValueError("step head: at least two grades")
        self.n_steps = n_class - 1
        self.value = nn.Linear(D, n_types)
        nn.init.zeros_(self.value.bias)
        self.u = nn.Parameter(torch.zeros(self.n_steps, n_types))   # w = softplus(0) ~ 0.69
        self.register_buffer('t', torch.full((self.n_steps,), STEP_T))
        self.register_buffer('w_ready', torch.tensor(False))

    def weights(self):
        return F.softplus(self.u)

    def threshold_parameters(self):
        return []

    def evidence(self, h):
        """(..., D) -> (..., K) >= 0."""
        return F.softplus(self.value(h))

    def step_parts(self, h, gate_logits=None, mask=None, scale=None):
        """r_ic, the share of every region in every step, (B, L, C-1) >= 0."""
        p = self.evidence(h).float()
        if gate_logits is not None:
            p = p * torch.sigmoid(gate_logits.float())[..., None]
        if scale is not None:
            p = p * scale.float()[..., None]
        if mask is not None:
            p = p * mask.float()[..., None]
        return p @ self.weights().t()

    def parts(self, h, gate_logits=None, mask=None, scale=None):
        """Share of every region in the sum of the step scores, (B, L) >= 0."""
        return self.step_parts(h, gate_logits, mask, scale).sum(-1)

    def log_probs(self, z):
        """Step scores (B, C-1) -> log P(grade = c), (B, C)."""
        a = z.float() - self.t[None]
        up = F.logsigmoid(a).cumsum(1)                       # log P(>= c), c >= 1
        zero = torch.zeros_like(up[:, :1])
        log_ge = torch.cat([zero, up], 1)                    # log P(>= c), c >= 0
        stop = torch.cat([F.logsigmoid(-a), zero], 1)        # log P(not >= c+1 | >= c)
        return log_ge + stop

    @torch.no_grad()
    def _scale_weights(self, z):
        med = z.median(0).values.clamp_min(1e-3)                         # (C-1,)
        w = self.weights() * (self.t / med)[:, None]
        self.u.copy_(torch.where(w > 20, w, torch.log(torch.expm1(w.clamp_min(1e-6)))))
        self.w_ready.fill_(True)

    def forward(self, h, gate_logits=None, mask=None, scale=None):
        r = self.step_parts(h, gate_logits, mask, scale)
        if self.training and not bool(self.w_ready):
            self._scale_weights(r.sum(1))
            r = self.step_parts(h, gate_logits, mask, scale)
        self.last_step_parts = r.detach()
        return self.log_probs(r.sum(1)), r.sum(-1)
