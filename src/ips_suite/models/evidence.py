"""Evidence head: how much, how strong and how spread, beside the average.

Design of 2026-12-21 (topic: own-work/designs/2026-12-21_glance-judge).
Attention pooling is an average whose weights sum to 1: ten patches with the
same finding give the same bag feature as one, and the place of a patch never
reaches the head. This head reads K non-negative evidence values per patch
(softplus of a linear map of the patch feature) and gives the classifier

  amount    log(1 + sum over the patches)
  strength  log(1 + maximum over the patches)
  spread    sum over the four quadrants of 1 - exp(-amount in the quadrant),
            a soft number (0 to 4) of quadrants that contain it

    logits = head(average feature) + W [amount, strength, spread]

W has no bias and starts at zero: at the start the model is the model without
this head. It is linear in the 3K numbers, so the part of each evidence type in
each logit is exact; the part of the average feature is not explained this way
and is reported beside it.

Raising evidence (`evidence_up`, 2026-12-21). In the first runs the evidence was
higher on patches WITHOUT lesions (experiments/2026-12-21_glance-judge, map
check): the values are >= 0 but W could take any sign. With evidence_up, each
row of W is the row of the grade below plus a non-negative step, and the row of
grade 0 is zero. The logits then gain a non-decreasing function of the grade,
so for a fixed average feature P(grade >= c) can only rise with any of the 3K
numbers, for every c: evidence argues for disease or for nothing. The average
part keeps its own sign and can still lower the grade.

With the glance, the same three numbers are also read from K evidence maps the
indexer predicts over the whole image (see models/indexer.py). A map value at a
cell stands for the 66 px patch centred there, so neighbouring cells see the
same lesion: sums over cells are multiplied by (cell / patch)^2, the number of
patches' worth of image one cell stands for.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

STATS = ('amount', 'strength', 'spread')


def quadrant(r, c, S):
    """Quadrant 0..3 of the points (r, c) of a square image of side S."""
    return (2 * r >= S).long() * 2 + (2 * c >= S).long()


def statistics(v, quad, weight=1.0):
    """v (B, n, K) >= 0, quad (B, n) in 0..3 or -1 (no patch) -> (B, 3K):
    amount, strength, spread of each evidence type."""
    v = v * (quad >= 0).unsqueeze(-1)
    per_q = torch.stack([(v * (quad == q).unsqueeze(-1)).sum(1) for q in range(4)], 1) * weight
    amount = torch.log1p(per_q.sum(1))
    strength = torch.log1p(v.amax(1))
    spread = (1 - torch.exp(-per_q)).sum(1)
    return torch.cat([amount, strength, spread], 1)


class RaisingLinear(nn.Module):
    """Linear map without bias whose weights never decrease with the grade:
    weight[0] = 0, weight[c] = weight[c - 1] + |step[c - 1]|.
    |.| and not softplus or a clamp: it moves at the speed of a plain weight and
    has no region without gradient. The steps start at 1e-3, almost no effect."""

    def __init__(self, n_in, n_class, start=1e-3):
        super().__init__()
        self.step = nn.Parameter(torch.full((n_class - 1, n_in), float(start)))

    @property
    def weight(self):
        w = self.step.abs().cumsum(0)
        return torch.cat([torch.zeros_like(w[:1]), w])

    def forward(self, x):
        return F.linear(x, self.weight)


class EvidenceHead(nn.Module):

    def __init__(self, D, K, n_class, glance=False, up=False):
        super().__init__()
        self.K, self.glance = int(K), bool(glance)
        self.value = nn.Linear(D, self.K)
        nn.init.constant_(self.value.bias, -2.0)         # little evidence at the start
        self.out = self._linear(n_class, up)
        if self.glance:
            self.out_glance = self._linear(n_class, up)

    def _linear(self, n_class, up):
        if up:
            return RaisingLinear(3 * self.K, n_class)
        lin = nn.Linear(3 * self.K, n_class, bias=False)
        nn.init.zeros_(lin.weight)
        return lin

    def values(self, emb):
        """Evidence of each patch, (..., D) -> (..., K), >= 0."""
        return F.softplus(self.value(emb))

    def parts(self, emb, quad, glance=None):
        """Logits of each source: {'judge': (B, C), 'glance': (B, C)}."""
        out = {'judge': self.out(statistics(self.values(emb), quad))}
        if self.glance:
            if glance is None:
                raise RuntimeError("the evidence head expects the glance statistics")
            out['glance'] = self.out_glance(glance)
        return out

    @torch.no_grad()
    def contributions(self, emb, quad, glance=None):
        """Exact part of each evidence type and statistic in each logit:
        {source: (B, C, 3, K)}; summed over the last two axes = parts()."""
        src = {'judge': (self.out, statistics(self.values(emb), quad))}
        if self.glance:
            src['glance'] = (self.out_glance, glance)
        return {k: (lin.weight[None] * x[:, None]).unflatten(-1, (3, self.K))
                for k, (lin, x) in src.items()}
