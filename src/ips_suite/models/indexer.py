"""IndexerNet: a tiny indexer chooses where, the encoder looks only there.

Design of 2026-12-12 (topic: own-work/designs/2026-12-12_indexer-selection).
Same encoder, projector, aggregator interface and training loop as IPS
(SelectorNet); only the selection differs:

  IPS          every candidate patch goes through the encoder (no gradient),
               the M best by attention are kept
  IndexerNet   a tiny fully convolutional network (the indexer) scores the
               image on a grid of 8 px cells; the M best positions are kept,
               either among the IPS grid ('grid') or anywhere ('free': local
               maxima of the score map, patch centred on the cell)

The indexer is trained apart, by distillation: for each training image the
target is the distribution of the encoder's attention logits over the M
selected positions and n_explore random ones (no gradient), and the indexer's
own distribution over the same positions follows it (KL divergence), with its
own optimiser. It is never trained by the classification loss, and the
classification never receives its gradients. Idea of the training: the
lightning indexer of DeepSeek-V3.2 (arXiv:2512.02556), trained by KL
divergence to match the main attention; the random positions are added so that
the indexer also learns where nothing is.

During the first `idx_warmup_epochs` training epochs the M positions are drawn
at random (the indexer still learns from them); evaluation always uses the
indexer.

Glance (`glance`, design of 2026-12-21, own-work/designs/2026-12-21_glance-judge):
the indexer also predicts, at every cell, the evidence values the evidence head
gives to the 66 px patch centred there. Teacher: the same M + n_explore patches
the distillation already encodes, so no extra encoder pass. The classifier reads
the maps' amount, strength and spread over the whole image, detached.

Indexer summary (`summary`, design of 2026-12-22, own-work/designs/2026-12-22_indexer-summary):
the 64 features per cell the indexer computes before its score are given to
the severity head as a factor m_i >= 0 of each patch's evidence:
'local' the features of the cell under the patch centre (each cell sees 111 px),
'global' the mean and max of the features over the whole image. The grade's
gradient reaches the indexer through this path (the main optimiser updates it
beside the distillation). The factor starts at 1, so the model starts as the
severity head alone.

Tiles (`idx_tile`, px, design of 2026-12-28, own-work/designs/2026-12-28_tiled-indexer):
the selection pass reads the image tile by tile (same score map), and the
distillation computes the indexer only on windows around its M + n_explore
cells, BatchNorm normalised with the whole image's statistics (from a tiled
pass without gradient). Same scores and running statistics as the full pass;
the gradient does not go through the batch statistics. The image may stay on
the CPU (loading 'lazy'): only tiles, windows and patches reach the device.

Grade-trained indexer (`idx_train='grade'`, design of 2026-12-28,
own-work/designs/2026-12-28_gmic-control): the control for the distillation,
after GMIC (Shen et al., arXiv:2002.07613): the indexer outputs one saliency map
per grade step (grade >= c, c = 1..C-1, sigmoid), pooled over the image by the
mean of its top `idx_top_t` share of cells, and is trained by the binary
cross-entropy of these against the label; patches are chosen on the sum of the
maps, each min-max normalised (GMIC's retrieval). Not taken from GMIC:
the L1 term on the maps, the fusion module, its local network. Same network body, optimiser, learning rate, per-image steps, warm-up and
selection as the distillation: only the training signal differs.

Not in this version (see the design document): augmentation of patches only.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ips_suite.models.selector import SelectorNet

SUMMARY_BIAS0 = math.log(math.e - 1)      # softplus(b) = 1: the summary starts neutral
STRIDE = 8                      # default output stride of the indexer, px (one cell)

# Layouts of the indexer: (cell px, receptive field px) -> layers (stride,
# dilation, kernel). The cell is the CENTRE (where a score is placed, how finely
# a patch can be centred); the receptive field is the CONTEXT (which pixels the
# score depends on). (8, 111) is the indexer of ddr_idx66, layer for layer.
# Design of the sweep: own-work/designs/2026-12-20_indexer-v1b (2026-12-20).
LAYOUTS = {
    (4, 111):  [(2, 1, 3), (2, 1, 3), (1, 1, 3), (1, 2, 3), (1, 4, 3), (1, 6, 3)],
    (8, 111):  [(2, 1, 3), (2, 1, 3), (2, 1, 3), (1, 2, 3), (1, 4, 3)],
    (16, 111): [(2, 1, 3), (2, 1, 3), (2, 1, 3), (1, 2, 3), (1, 3, 3), (2, 1, 3)],
    (32, 111): [(2, 1, 3), (2, 1, 3), (2, 1, 3), (1, 1, 3), (1, 2, 3), (2, 1, 3), (2, 1, 3)],
    (8, 15):   [(2, 1, 3), (2, 1, 3), (2, 1, 3), (1, 1, 1), (1, 1, 1)],
    (8, 47):   [(2, 1, 3), (2, 1, 3), (2, 1, 3), (1, 2, 3), (1, 1, 1)],
}


def layout_stride_rf(layout):
    """Output stride and receptive field (px) of a layout."""
    jump, rf = 1, 1
    for st, d, k in layout:
        rf += (k - 1) * d * jump
        jump *= st
    return jump, rf


class Indexer(nn.Module):
    """A few convolutions, one score per cell. Default (cell 8, context 111):
    3 strided convolutions (stride 8) and 2 dilated ones (dilation 2 and 4)."""

    def __init__(self, widths=(16, 32, 64), n_in=3, cell=STRIDE, context=111, n_evidence=0, n_out=1):
        super().__init__()
        if (cell, context) not in LAYOUTS:
            raise ValueError(f"indexer layout (cell {cell}, context {context}) not in {sorted(LAYOUTS)}")
        layout = LAYOUTS[(cell, context)]
        self.cell, self.context = layout_stride_rf(layout)
        layers, i_ch = [], n_in
        for j, (st, d, k) in enumerate(layout):
            o = widths[min(j, len(widths) - 1)]
            layers += [nn.Conv2d(i_ch, o, k, st, padding=(d if k == 3 else 0), dilation=d, bias=False),
                       nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
            i_ch = o
        self.n_out = int(n_out)
        self.body = nn.Sequential(*layers, nn.Conv2d(i_ch, self.n_out, 1))
        self.evidence = None
        if n_evidence:
            self.evidence = nn.Conv2d(i_ch, n_evidence, 1)
            nn.init.constant_(self.evidence.bias, -2.0)      # as the evidence head

    def forward(self, x):                       # (B, C, H, W) -> (B, H/cell, W/cell)
        if self.n_out > 1:                      # grade-trained: as GMIC's retrieval (Alg. 1),
            a = torch.sigmoid(self.body(x))     # each map min-max normalised, then summed
            lo = a.amin((2, 3), keepdim=True)
            hi = a.amax((2, 3), keepdim=True)
            return ((a - lo) / (hi - lo).clamp_min(1e-12)).sum(1)
        return self.body(x)[:, 0]

    def score_and_evidence(self, x):
        """Scores (B, h, w) and evidence maps (B, K, h, w) >= 0, one pass."""
        t = self.body[:-1](x)
        return self.body[-1](t)[:, 0], F.softplus(self.evidence(t))

    # ------------------------------------------------------------ tiles
    # Design of 2026-12-28 (topic: own-work/designs/2026-12-28_tiled-indexer).
    # An output of the convolutions depends on a fixed span of input pixels;
    # a crop that holds that span, and starts on a multiple of the cell (so
    # that every layer's grid lines up), gives the same output. Hence:
    #   tiled_scores   the score map, tile by tile, with the same values
    #   batch_stats    the BatchNorm statistics of the whole image, tile by tile
    #   window_scores  scores at a few cells from windows only, BatchNorm
    #                  normalised with the whole image's statistics
    # Only one tile or window is on the device at a time: the image may stay
    # on the CPU, and the memory does not grow with the image.
    def geometry(self, upto):
        """(stride, offset, span) in px of the output of body[:upto]: output
        index j depends on input pixels j*stride - offset .. + span - 1."""
        s, P, R = 1, 0, 1
        for m in self.body[:upto]:
            if isinstance(m, nn.Conv2d):
                st, d, k, pad = m.stride[0], m.dilation[0], m.kernel_size[0], m.padding[0]
                P += pad * s
                R += (k - 1) * d * s
                s *= st
        return s, P, R

    def out_len(self, n, upto):
        for m in self.body[:upto]:
            if isinstance(m, nn.Conv2d):
                st, d, k, pad = m.stride[0], m.dilation[0], m.kernel_size[0], m.padding[0]
                n = (n + 2 * pad - d * (k - 1) - 1) // st + 1
        return n

    def run(self, x, upto=None, stats=None):
        """body[:upto] on x (B, C, h, w); with `stats` [(mean, var), ...] every
        BatchNorm normalises with these (constants) instead of its own mode."""
        layers = self.body if upto is None else self.body[:upto]
        i = 0
        for m in layers:
            if isinstance(m, nn.BatchNorm2d):
                if stats is not None:
                    mean, var = stats[i][0], stats[i][1]
                    if mean.requires_grad or var.requires_grad:   # exact backward: stats are leaves
                        v = lambda t: t.view(1, -1, 1, 1)
                        x = (x - v(mean)) * torch.rsqrt(v(var) + m.eps) * v(m.weight) + v(m.bias)
                    else:
                        x = F.batch_norm(x, mean, var, m.weight, m.bias, False, 0.0, m.eps)
                else:
                    x = m(x)
                i += 1
            else:
                x = m(x)
        return x

    def _span(self, j0, j1, n, upto):
        """Crop [c0, c1) of an axis of n px that gives outputs j0 .. j1 - 1."""
        s, P, R = self.geometry(upto)
        c0 = max(0, j0 * s - P) // self.cell * self.cell
        c1 = min(n, (j1 - 1) * s - P + R)
        return c0, c1, c0 // s

    def tiles(self, img, tile, upto=None, stats=None, device=None):
        """Output blocks of body[:upto] on one image (C, H, W), any device:
        yields (block (C', bh, bw), row0, col0) in output indices."""
        upto = len(self.body) if upto is None else upto
        H, W = img.shape[-2:]
        s = self.geometry(upto)[0]
        bt = max(1, int(tile) // s)
        h, w = self.out_len(H, upto), self.out_len(W, upto)
        device = device or next(self.parameters()).device
        for r0 in range(0, h, bt):
            r1 = min(h, r0 + bt)
            a0, a1, ro = self._span(r0, r1, H, upto)
            for q0 in range(0, w, bt):
                q1 = min(w, q0 + bt)
                b0, b1, co = self._span(q0, q1, W, upto)
                crop = img[:, a0:a1, b0:b1].unsqueeze(0).to(device)
                out = self.run(crop, upto, stats)[0]
                yield out[:, r0 - ro:r1 - ro, q0 - co:q1 - co], r0, q0

    @torch.no_grad()
    def tiled_scores(self, img, tile):
        """Score map (h, w) of one image, tile by tile (the module's own mode)."""
        H, W = img.shape[-2:]
        dev = next(self.parameters()).device
        L = len(self.body)
        out = torch.empty(self.out_len(H, L), self.out_len(W, L), device=dev)
        for b, r0, q0 in self.tiles(img, tile):
            out[r0:r0 + b.shape[1], q0:q0 + b.shape[2]] = b[0]
        return out

    @torch.no_grad()
    def batch_stats(self, img, tile):
        """Per BatchNorm, (mean, biased var, n) over the whole image, as a
        training-mode pass would compute them, tile by tile."""
        stats = []
        for u, m in enumerate(self.body):
            if not isinstance(m, nn.BatchNorm2d):
                continue
            tot = sq = 0.0
            n = 0
            dt = torch.float32
            for b, _, _ in self.tiles(img, tile, upto=u, stats=stats):
                dt = b.dtype
                b = b.double()
                tot = tot + b.sum((1, 2))
                sq = sq + (b * b).sum((1, 2))
                n += b.shape[1] * b.shape[2]
            mean = tot / n
            stats.append((mean.to(dt), (sq / n - mean * mean).clamp_min(0).to(dt), n))
        return stats

    def window_scores(self, img, cells, stats):
        """Scores at cells (n, 2) of the score map from windows around them,
        BatchNorm with `stats` as constants. With gradient if enabled."""
        H, W = img.shape[-2:]
        dev = next(self.parameters()).device
        L = len(self.body)
        out = torch.empty(cells.shape[0], device=dev)
        spans = [(self._span(int(r), int(r) + 1, H, L), self._span(int(c), int(c) + 1, W, L))
                 for r, c in cells.tolist()]
        groups = {}
        for i, ((a0, a1, _), (b0, b1, _)) in enumerate(spans):
            groups.setdefault((a1 - a0, b1 - b0), []).append(i)
        parts = []
        for idx in groups.values():
            crops = torch.stack([img[:, spans[i][0][0]:spans[i][0][1], spans[i][1][0]:spans[i][1][1]]
                                 for i in idx]).to(dev)
            o = self.run(crops, None, stats)[:, 0]
            rr = torch.tensor([int(cells[i, 0]) - spans[i][0][2] for i in idx], device=dev)
            cc = torch.tensor([int(cells[i, 1]) - spans[i][1][2] for i in idx], device=dev)
            parts.append((idx, o[torch.arange(len(idx), device=dev), rr, cc]))
        order = torch.tensor([i for idx, _ in parts for i in idx], device=dev)
        vals = torch.cat([v for _, v in parts])
        return vals[torch.argsort(order)]

    def stats_backward(self, img, tile, stats, grads):
        """Exact backward through the whole-image BatchNorm statistics
        (design 2026-12-29_tiled-exact). `grads` [(dL/dmean, dL/dvar), ...] are
        the gradients of the window loss with the statistics held constant.
        From the last BatchNorm to the first, a tiled pass up to that layer
        backpropagates the tile's share of its statistics,
            mean = sum x / n,  var = sum x^2 / n - mean^2,
        into the parameters (accumulated in .grad) and into the statistics of
        the earlier layers, whose gradients are completed before their turn.
        Peak memory: one tile, as the forward passes."""
        bn_u = [u for u, m in enumerate(self.body) if isinstance(m, nn.BatchNorm2d)]
        g = [[gm.detach().clone(), gv.detach().clone()] for gm, gv in grads]
        with torch.enable_grad():
            for l in reversed(range(len(bn_u))):
                gm, gv = g[l]
                mean, _, n = stats[l]
                a = ((gm - 2 * mean * gv) / n).view(-1, 1, 1)
                b = (gv / n).view(-1, 1, 1)
                leaves = [(stats[k][0].detach().clone().requires_grad_(),
                           stats[k][1].detach().clone().requires_grad_()) for k in range(l)]
                for blk, _, _ in self.tiles(img, tile, upto=bn_u[l], stats=leaves):
                    (a * blk + b * blk * blk).sum().backward()
                for k, (lm, lv) in enumerate(leaves):
                    if lm.grad is not None:
                        g[k][0] += lm.grad
                    if lv.grad is not None:
                        g[k][1] += lv.grad

    @torch.no_grad()
    def update_running_stats(self, stats):
        """The running statistics as one training-mode pass on the image would leave them."""
        i = 0
        for m in self.body:
            if isinstance(m, nn.BatchNorm2d):
                mean, var, n = stats[i]
                mom = m.momentum
                m.running_mean.mul_(1 - mom).add_(mom * mean)
                m.running_var.mul_(1 - mom).add_(mom * var * n / max(n - 1, 1))
                m.num_batches_tracked += 1
                i += 1


class IndexerNet(SelectorNet):

    def __init__(self, conf, device):
        if len(conf.scales) != 1:
            raise ValueError("IndexerNet: one patch size")
        super().__init__(conf, device)
        self.indexer = Indexer(tuple(conf.get('indexer_widths', (16, 32, 64))), conf.n_chan_in,
                               cell=int(conf.get('idx_cell', STRIDE)),
                               context=int(conf.get('idx_context', 111)),
                               n_evidence=self.n_evidence if self.glance else 0,
                               n_out=1 if conf.get('idx_train', 'distill') == 'distill' else conf.n_class - 1)
        self.idx_train = conf.get('idx_train', 'distill')
        if self.idx_train not in ('distill', 'grade'):
            raise ValueError(f"idx_train: {self.idx_train}")
        self.top_t = float(conf.get('idx_top_t', 0.02))
        self.label = None                                    # set by the epoch loop (wants_label)
        self._glance = None                                  # (image, statistics), used once
        self.tile = conf.get('idx_tile')
        if self.tile is not None:
            self.tile = int(self.tile)
            if self.tile % self.indexer.cell:
                raise ValueError(f"idx_tile {self.tile}: a multiple of the cell ({self.indexer.cell} px)")
            if self.glance or conf.get('summary') is not None or self.idx_train != 'distill':
                raise ValueError("idx_tile: not with glance, summary or the grade-trained indexer")
        self.tile_grad = conf.get('idx_tile_grad', 'approx')
        if self.tile_grad not in ('approx', 'exact'):
            raise ValueError(f"idx_tile_grad: {self.tile_grad}")
        if self.idx_train == 'grade' and (self.glance or conf.get('summary') is not None):
            raise ValueError("idx_train 'grade': not with glance or summary")
        self.summary = conf.get('summary')
        self._summary_scale, self._summary_cache = None, None
        if self.summary is not None:
            if self.summary not in ('local', 'global'):
                raise ValueError(f"summary: {self.summary}")
            if self.severity is None:
                raise ValueError("summary: needs the severity or step head")
            C = self.indexer.body[-1].in_channels
            self.summary_gain = nn.Linear(C if self.summary == 'local' else 2 * C, 1)
            nn.init.zeros_(self.summary_gain.weight)
            nn.init.constant_(self.summary_gain.bias, SUMMARY_BIAS0)     # softplus = 1
        self.stride = self.indexer.cell
        self.positions = conf.get('positions', 'free')               # 'free' | 'grid'
        if self.positions not in ('free', 'grid'):
            raise ValueError(f"positions: {self.positions}")
        if conf.get('nms_px') is not None:
            # minimum spacing between two centres, px: a window of n cells
            # keeps maxima (n // 2 + 1) cells apart; 24 px = the 5 cells of 8 px
            # of ddr_idx66
            self.nms_cells = 2 * math.ceil(float(conf.nms_px) / self.stride) - 1
        else:
            self.nms_cells = int(conf.get('nms_cells', 5))           # odd window of local maxima
        self.n_explore = int(conf.get('n_explore', 16))
        self.warmup_epochs = int(conf.get('idx_warmup_epochs', 2))
        self.epoch = 0
        self.idx_opt = torch.optim.AdamW(self.indexer.parameters(),
                                         lr=float(conf.get('idx_lr', 1e-3)), weight_decay=1e-4)
        self._kl, self._ev = [], []

    # ------------------------------------------------------------ helpers
    @property
    def p(self):
        return self.spec.sizes[0]

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def pop_log(self):
        """Mean distillation KL since the last call (None if none)."""
        out = {'indexer_kl': (sum(self._kl) / len(self._kl)) if self._kl else None,
               'indexer_steps': len(self._kl)}
        if self.glance:
            out['glance_loss'] = (sum(self._ev) / len(self._ev)) if self._ev else None
        self._kl, self._ev = [], []
        return out

    def cells_of(self, rc, shape):
        """Cell holding the centre of each patch (top-left rc (n, 2))."""
        c = torch.div(rc + self.p // 2, self.stride, rounding_mode='floor')
        return torch.stack([c[:, 0].clamp(0, shape[0] - 1), c[:, 1].clamp(0, shape[1] - 1)], 1)

    def _with_sid(self, rc):
        return torch.cat([torch.zeros(rc.shape[0], 1, dtype=torch.long, device=rc.device), rc], 1)

    def free_top(self, s, H, W, k):
        """k local maxima of the score map s (h, w) among the cells whose patch,
        centred on the cell centre, lies inside the image. Top-left corners."""
        p, h = self.p, self.p // 2
        cy = torch.arange(s.shape[0], device=s.device) * self.stride + self.stride // 2
        cx = torch.arange(s.shape[1], device=s.device) * self.stride + self.stride // 2
        inside = (((cy >= h) & (cy - h + p <= H))[:, None]
                  & ((cx >= h) & (cx - h + p <= W))[None, :])
        n = self.nms_cells
        loc = (s == F.max_pool2d(s[None, None], n, 1, n // 2)[0, 0]) & inside
        flat = torch.where(loc, s, torch.full_like(s, -float('inf'))).flatten()
        k = min(k, int(loc.sum()))
        top = flat.topk(k).indices
        w = s.shape[1]
        return torch.stack([top // w * self.stride + self.stride // 2 - h,
                            top % w * self.stride + self.stride // 2 - h], 1)

    def random_positions(self, n, H, W, device):
        """n random positions: grid candidates ('grid') or free inside the image."""
        if self.positions == 'grid':
            pool = self.spec.candidates
            idx = torch.randperm(int(pool.shape[0]), generator=self._gen)[:n]
            return pool[idx.to(pool.device)][:, 1:].to(device)
        r = torch.randint(0, H - self.p + 1, (n,), generator=self._gen)
        c = torch.randint(0, W - self.p + 1, (n,), generator=self._gen)
        return torch.stack([r, c], 1).to(device)

    # ---------------------------------------------------------- selection
    @torch.no_grad()
    def index_scores(self, img):
        was = self.indexer.training
        self.indexer.eval()
        x = None if self.tile else img.unsqueeze(0).to(self.device)
        if self.glance:
            s, e = self.indexer.score_and_evidence(x)
            s = s[0]
            self._glance = (img, self.glance_statistics(e[0]))
        elif self.summary:                  # keep the features: inference reuses them
            f = self.indexer.body[:-1](x)
            s = self.indexer.body[-1](f)[0, 0]
            self._summary_cache = (img, f[0])
        elif self.tile:
            s = self.indexer.tiled_scores(img, self.tile)
        else:
            s = self.indexer(x)[0]
        self.indexer.train(was)
        return s

    # ------------------------------------------------------------ summary
    def summary_features(self, imgs):
        """Indexer features (B, C, h, w) before the score; BatchNorm with its
        running statistics, as in the selection pass. With gradient if enabled."""
        was = self.indexer.training
        self.indexer.eval()
        try:
            return self.indexer.body[:-1](imgs)
        finally:
            self.indexer.train(was)

    def summary_scale_from(self, f, rc):
        """Features of one image (C, h, w), top-left corners (n, 2) -> m (n,) >= 0."""
        if self.summary == 'global':
            g = torch.cat([f.mean((1, 2)), f.amax((1, 2))])
            return F.softplus(self.summary_gain(g.float()))[0].expand(rc.shape[0])
        cells = self.cells_of(rc.to(f.device), f.shape[1:])
        return F.softplus(self.summary_gain(f[:, cells[:, 0], cells[:, 1]].t().float()))[:, 0]

    def set_summary(self, entries):
        """entries: (image, top-left corners) per image of the batch, in order."""
        feats = None
        if not (torch.is_grad_enabled() and self.training):
            g = self._summary_cache
            if (len(entries) == 1 and g is not None and g[0].data_ptr() == entries[0][0].data_ptr()
                    and g[0].shape == entries[0][0].shape):
                feats = [g[1]]                       # the selection pass already read it
        self._summary_cache = None
        if feats is None:
            f = self.summary_features(torch.stack([img for img, _ in entries]).to(self.device))
            feats = list(f)
        m = torch.zeros(len(entries), self.M_bag, device=self.device)
        for b, ((_, rc), f) in enumerate(zip(entries, feats)):
            m[b, :rc.shape[0]] = self.summary_scale_from(f, rc)
        self._summary_scale = m

    @torch.no_grad()
    def summary_scale_at(self, img, rc):
        """m (n,) of patches at top-left corners rc of one image (probes)."""
        f = self.summary_features(img.unsqueeze(0).to(self.device))[0]
        return self.summary_scale_from(f, torch.as_tensor(rc, device=self.device))

    def inside(self, h, w, H, W, device):
        """Cells whose patch, centred on the cell centre, lies in the image."""
        cy = torch.arange(h, device=device) * self.stride + self.stride // 2 - self.p // 2
        cx = torch.arange(w, device=device) * self.stride + self.stride // 2 - self.p // 2
        return ((cy >= 0) & (cy + self.p <= H))[:, None] & ((cx >= 0) & (cx + self.p <= W))[None, :]

    @torch.no_grad()
    def glance_statistics(self, e):
        """Evidence maps (K, h, w) -> (3K,): amount, strength, spread over the
        whole image, in patches' worth of evidence."""
        from ips_suite.models.evidence import quadrant, statistics
        _, h, w = e.shape
        S = self.spec.img_size
        r = torch.arange(h, device=e.device) * self.stride + self.stride // 2
        c = torch.arange(w, device=e.device) * self.stride + self.stride // 2
        quad = quadrant(r[:, None].expand(h, w), c[None].expand(h, w), S)
        quad = torch.where(self.inside(h, w, S, S, e.device), quad, torch.full_like(quad, -1))
        return statistics(e.flatten(1).t()[None], quad.flatten()[None],
                          weight=(self.stride / self.p) ** 2)[0]

    def image_context(self, img, coords):
        quad, _ = super().image_context(img, coords)
        if not self.glance:
            return quad, None
        # the pass that chose the patches already read the image; the reference
        # held in _glance keeps its memory alive, so equal pointers = same image
        g, self._glance = self._glance, None
        if g is None or g[0].data_ptr() != img.data_ptr() or g[0].shape != img.shape:
            self.index_scores(img)                       # warm-up, random selections
            g, self._glance = self._glance, None
        return quad, g[1]

    @torch.no_grad()
    def select_rc(self, img):
        """Top-left corners (M, 2) chosen by the indexer."""
        s = self.index_scores(img)
        H, W = img.shape[1:]
        if self.positions == 'grid':
            cand = self.spec.candidates[:, 1:].to(s.device)
            cells = self.cells_of(cand, s.shape)
            sc = s[cells[:, 0], cells[:, 1]]
            return cand[sc.topk(min(self.M, int(cand.shape[0]))).indices]
        return self.free_top(s, H, W, self.M)

    def ips(self, img, return_stages=False):
        """Selection for one image (C, H, W); in training mode also one
        distillation step of the indexer."""
        H, W = img.shape[1:]
        if self.training and self.epoch < self.warmup_epochs:
            rc = self.random_positions(self.M, H, W, self.device)
        elif self.selection == 'random':
            rc = self.random_positions(self.M, H, W, self.device)
        else:
            rc = self.select_rc(img)
        if self.training and not self.body_frozen:      # frozen: the indexer stays as loaded
            if self.idx_train == 'grade':
                self.grade_step(img)
            else:
                self.distill(img, rc)
        keep = self._with_sid(rc.to(self.device))
        return (keep, [keep]) if return_stages else keep

    def distill(self, img, rc):
        """One KL step: indexer distribution -> encoder attention distribution
        over the selected and n_explore random positions."""
        H, W = img.shape[1:]
        allrc = torch.cat([rc.to(self.device),
                           self.random_positions(self.n_explore, H, W, self.device)], 0)
        mods = [self.encoder, self.projector, self.transf]
        was = [m.training for m in mods]
        for m in mods:
            m.eval()
        with torch.no_grad():
            emb = self.embed_coords(img, self._with_sid(allrc))
            target = self.transf.get_logits(emb.unsqueeze(0))[0]
            ev_target = self.evidence.values(emb).float() if self.glance else None
        for m, w in zip(mods, was):
            m.train(w)
        with torch.enable_grad():
            self.indexer.train()
            if self.tile:                        # windows only, whole-image statistics
                L = len(self.indexer.body)
                shape = (self.indexer.out_len(H, L), self.indexer.out_len(W, L))
                cells = self.cells_of(allrc, shape)
                stats = self.indexer.batch_stats(img, self.tile)
                if self.tile_grad == 'exact':    # statistics as leaves, then their backward
                    use = [(m.clone().requires_grad_(), v.clone().requires_grad_()) for m, v, _ in stats]
                else:
                    use = stats
                q = F.log_softmax(self.indexer.window_scores(img, cells, use).float(), 0)
                self.indexer.update_running_stats(stats)
                loss = F.kl_div(q, F.softmax(target.float(), 0), reduction='sum')
                self._kl.append(float(loss.detach()))
                self.idx_opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.tile_grad == 'exact':
                    self.indexer.stats_backward(img, self.tile, stats,
                                                [(m.grad if m.grad is not None else torch.zeros_like(m),
                                                  v.grad if v.grad is not None else torch.zeros_like(v))
                                                 for m, v in use])
                self.idx_opt.step()
                self.idx_opt.zero_grad(set_to_none=True)
                return
            x = img.unsqueeze(0).to(self.device)
            if self.glance:
                s, e = self.indexer.score_and_evidence(x)
                s, e = s[0], e[0]
            else:
                s = self.indexer(x)[0]
            cells = self.cells_of(allrc, s.shape)
            q = F.log_softmax(s[cells[:, 0], cells[:, 1]].float(), 0)
            loss = F.kl_div(q, F.softmax(target.float(), 0), reduction='sum')
            self._kl.append(float(loss.detach()))
            if self.glance:                      # what is there, on the same patches
                ev = F.mse_loss(torch.log1p(e[:, cells[:, 0], cells[:, 1]].t().float()),
                                torch.log1p(ev_target))
                self._ev.append(float(ev.detach()))
                loss = loss + ev
            self.idx_opt.zero_grad(set_to_none=True)
            loss.backward()
            self.idx_opt.step()
            self.idx_opt.zero_grad(set_to_none=True)   # the main optimiser never sees them

    @property
    def wants_label(self):
        return self.idx_train == 'grade'

    def grade_step(self, img):
        """One step of the grade-trained indexer (GMIC's global module): BCE of
        the top-t pooled saliency of each step 'grade >= c' against the label."""
        if self.label is None:
            raise RuntimeError("grade-trained indexer: no label (epoch loop must set net.label)")
        y = int(self.label)
        self.label = None
        with torch.enable_grad():
            self.indexer.train()
            a = self.indexer.body(img.unsqueeze(0).to(self.device))[0].float()      # (C-1, h, w)
            sal = torch.sigmoid(a).flatten(1)
            k = max(1, int(round(self.top_t * sal.shape[1])))
            pooled = sal.topk(k, dim=1).values.mean(1).clamp(1e-6, 1 - 1e-6)       # (C-1,)
            target = (torch.arange(1, a.shape[0] + 1, device=a.device) <= y).float()
            loss = F.binary_cross_entropy(pooled, target)
            self._kl.append(float(loss.detach()))
            self.idx_opt.zero_grad(set_to_none=True)
            loss.backward()
            self.idx_opt.step()
            self.idx_opt.zero_grad(set_to_none=True)

    @torch.no_grad()
    def score_map(self, img):
        """Indexer score at the centre of every grid candidate (for heatmaps),
        in the order of spec.candidates."""
        s = self.index_scores(img)
        cells = self.cells_of(self.spec.candidates[:, 1:].to(s.device), s.shape)
        return s[cells[:, 0], cells[:, 1]].float().cpu().numpy()

    # ------------------------------------------------------------- costs
    @property
    def explore_encoded_pixels(self):
        """No candidate patch enters the encoder during the selection."""
        return 0
