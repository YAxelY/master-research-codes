"""SupportNet: the model chooses, image by image, how much of the image matters.

Design v3 of 2026-12-12 (topic: own-work/designs/2026-12-12_sparse-support).

  1. scorer     a small fully convolutional network gives one score z_p per
                cell of `cell` x `cell` px. Valid convolutions on an image
                padded once, so the score of a cell depends only on a fixed
                window of pixels: computing the map tile by tile gives the
                same numbers as computing it whole (test).
  2. support    sparsemax over ALL cells of the image (Martins & Astudillo,
                ICML 2016): a_p = max(z_p - tau, 0), tau such that the a_p sum
                to 1. The cells with a_p > 0 are the support; how many there
                are depends on the scores, not on a number we choose.
  3. regions    connected parts of the support (8-neighbourhood; DBSCAN with
                eps = 1 cell, minPts = 1).
  4. windows    each region is cut into blocks of `win_cells` x `win_cells`
                cells; a block holding support cells of the region is a
                window. Window weight A_w = sum of a_p of its cells, so the
                A_w sum to 1. Each window is encoded at full resolution by the
                ResNet-18 of every other model.
  5. decision   logits = b + sum_w A_w f_w,  f_w = W tanh(U LN(e_w)).
                Each window's (and region's, and cell's) share of the logits
                is exact, and |f_w,c - f_w,c'| <= ||W_c - W_c'||_1, which gives
                an exact stopping rule (needed_windows).

Training (step): the logits are a sum over windows, so their gradient is a
sum too. Pass 1 computes every logit without gradient; the loss gives
g = dL/dlogits; pass 2 recomputes the windows chunk by chunk with gradient and
back-propagates g into each chunk. The gradient equals that of the whole
graph (test) while memory holds one chunk. For this to be exact the encoder's
BatchNorm layers use their running statistics (frozen), and there is no
dropout. The scorer is trained only by the classification loss, through the
sparsemax weights: on its support the sparsemax Jacobian is that of
a = z_S - (sum z_S - 1)/|S|, which pass 2 differentiates directly.

Option null_cell (design v3, amendment of 2026-12-14): one more entry in the
sparsemax, "nothing here", with a learned score nu and a bounded evidence
W tanh(u_null). An image with nothing standing out can put its weight there
and encode no window. nu starts at the median, over the first 16 training
images, of the point halfway between each image's threshold and its top
score, so that it is in the support (sparsemax gives no gradient outside it).

Option perturb (design v3, §8b S1, 2026-12-14): exploration. Sparsemax gives
no gradient to a cell outside the support, so a lesion the scorer never
ranks high is never looked at and never learned. In training, Gaussian noise
is added to the scores before the support is chosen (perturbed optimisers,
Berthet et al., NeurIPS 2020): z~ = z + sigma xi, one draw xi ~ N(0, 1) per
block of `perturb_block` cells (default: one window), on a block grid shifted
at random for each image, so that the cells the noise brings in come as
windows and not as scattered single cells. sigma = eps * std(z) of the image
(held constant in the gradient), so that the noise cannot be escaped by
scaling the scores up. eps decreases linearly from `perturb` at the first
epoch to 0 at `perturb_until` x n_epoch, and the last epochs train exactly
the model used at inference (no noise in evaluation). With the noise drawn,
the loss is a continuous, piecewise smooth function of the scores, and the
two passes differentiate it exactly (pathwise gradient, test): the same
draw is used by both passes. The null entry gets its own draw.

Option hier_block = q (design v3, §3c, 2026-12-14): coarse-to-fine selection
with exact pruning. A second scorer reads the image averaged over q x q
pixels and gives one score c_b per block of q x q cells; the score of a cell
is z_p = beta (c_b + B tanh(r_p)), r_p from the fine scorer, B = hier_bound.
The fine term is bounded, so no cell of block b can score above
beta (c_b + B) (plus the largest noise in the block). Blocks are refined in
decreasing order of that bound; the sparsemax threshold over the cells
refined so far (and the null entry) only rises as cells are added, and once
the next bound is at or below it, no remaining cell can enter the support:
the support, threshold and weights are those of sparsemax over the whole
fine map (test), while the fine scorer runs only on the blocks refined.
(Implemented in one shot, see search: the threshold over every cell's lower
bound is itself a lower bound of the true threshold; the fine scorer runs
on the tiles holding a block whose upper bound exceeds it.)
The noise level of the option perturb is then set from the coarse scores.

Null cap (amendment §3d, 2026-12-14): the null entry's score is
min(nu, top cell score). Without the cap the null took all the weight in
the first epoch of probe-hier, after which sparsemax gives nothing any
gradient (an absorbing state). With it, a_null <= a_top: the top cell always
keeps weight; an image with nothing to find encodes at least one window in
training, while the exact stopping rule can still decide with none.

Option floor (amendment §3e, 2026-12-15): the weights are the Euclidean
projection of the scores on {a >= 0, sum a <= 1} instead of the simplex
(the positive part of the projection on the l1 ball, Duchi et al., ICML
2008): tau = max(tau_sparsemax, 0). When the cells above 0 hold less than a
total of 1, tau = 0 and a_p = z_p on them; when no cell scores above 0, no
window is encoded and the logits are b. Why: sparsemax always hands out a
total weight of 1, so the flatter the scores (an image where nothing stands
out) the MORE cells share it, and the more windows are encoded (probes of
2026-12-14/15: images with no spot encoded about 60 windows, those with 4
spots about 11). With the floor, the score has an absolute meaning (above 0:
worth reading), and an image with nothing to find costs the scorer only.
In training an image with no cell above 0 keeps its top cell as a window of
weight exactly 0 (a probe): the logits are unchanged, but the scorer gets
the gradient g . f_w through it, so a missed lesion can still be learned
(without it, an image below the floor gives no gradient: an absorbing state
like that of the null entry, §3d). Replaces the null entry (not combined).
Until floor_from x n_epoch (default 0.2, the warm-up) the model is plain
sparsemax; then the first NU_INIT training images shift the scores so that
0 is their median sparsemax threshold, and the floor applies from then on.
Why: at the start the window evidence is noise, so the loss prefers no
evidence (logits = b) and, scores being scaled by beta, a few steps put
every cell below 0; the probe window has weight 0, so the encoder then gets
no gradient and never learns (CPU smoke run of 2026-12-15: 25 windows in
epoch 1, only the probe from epoch 2).
With hier_block, the pruning uses max(tau_lb, 0): every block whose bound is
at or below 0 is skipped, still exactly.

Option cost (amendment §3f, 2026-12-16; needs the floor): in training the
loss gains cost/B * sum over the support cells of max(z, 0), z the scores in
sparsemax units, from the floor's start on. Why: probe-floor showed that the
classification loss alone never puts an image below the floor (images with
nothing to find kept the most windows). The term is a compute cost (as the
ponder cost of Graves, arXiv:1603.08983, 2016, but on the scores of the
selected cells): while tau > 0 a shift of every score leaves the weights
unchanged (sparsemax is shift invariant), so the cost only lowers the
threshold, at no price in the prediction, until the floor binds; from then
on a cell keeps weight only if its evidence pays for it. One hand-set
weight, reported with its curve (accuracy against windows), not tuned on
the test.

Option gate (amendment §3g, 2026-12-16): how the weights follow from the
scores once the floor has started. 'sparsemax' (default): the floor above.
'relu': a = max(z, 0), no limit on the total. 'relu_bg': a = max(z - t, 0)
with t = median(z) + beta m, the median over the image's cells held constant
in the gradient and m learned (in raw score units, as the scorer's bias).
Why: probe-floor and probe-cost (2026-12-16) showed that weights summing to
at most 1 cannot count (n spots get about 1/n each), so the model reads the
count from the weight given to the background and images with nothing to
find read the most windows. Without the limit each window adds its own vote
and an image with nothing above t reads nothing. 'relu' is absolute (a shift
of every score changes how much is read); 'relu_bg' measures each score
against the image's own median, as a detector with a threshold relative to
the noise level (CFAR, from memory, to check), so a shift of every score
reads the same cells. Uses the floor's machinery (warm-up as plain
sparsemax, data-dependent start, probe window); the start sets m (relu_bg)
or the scorer's bias (relu) so that the threshold is the median sparsemax
threshold of the first training images. Not with hier_block or the null
entry. The stopping rule is unchanged (it uses the remaining weight, now not
bounded by 1).

Gate 'max' (amendment §3h, 2026-12-16): the weights are those of sparsemax
with the floor, then each divided by the largest window weight of the image:
the heaviest window votes 1, the others between 0 and 1. Why: probe-gate
showed that without a bound the weights run away (the cross-entropy falls
when the logits are scaled), while a total of 1 cannot count. Dividing by
the largest weight bounds each vote by 1 (no runaway) and lets k equal
windows vote k (counting). The selection is unchanged (same support), so
the floor's robustness to a shift of every score is kept. Applied from the
first epoch (not only after the floor's start), so the scale of the logits
does not jump. The gradient goes through the maximum (to the heaviest
window). Not with hier_block.

Crops: the scorer and the encoder read only crops of the image, each padded
on its own, so the image can stay on the CPU and is never copied whole.

Not in this version: the streamed threshold is implemented and tested
(sparsemax_tau_streamed) but the model keeps the score map (G x G floats,
64 times smaller than the image) and sorts it.
"""

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ips_suite.data.tiling import extract_patches
from ips_suite.models.encoder import PatchEncoder


NU_INIT = 16                    # training images that set the start of nu


# ------------------------------------------------------------------ sparsemax
def sparsemax_tau(z):
    """Threshold of sparsemax for a 1-D tensor z (Martins & Astudillo 2016,
    Eq. 4): tau = (sum of the k largest - 1) / k, k the largest index with
    1 + k z_(k) > sum of the k largest."""
    zs = z.double().sort(descending=True).values
    cs = zs.cumsum(0)
    k = torch.arange(1, zs.numel() + 1, device=z.device, dtype=zs.dtype)
    kz = int((1 + k * zs > cs).nonzero().max()) + 1
    return float((cs[kz - 1] - 1) / kz)


def sparsemax(z):
    """Reference sparsemax of a 1-D tensor, differentiable (autograd through
    the formula with the support held fixed, which is the exact Jacobian)."""
    tau = sparsemax_tau(z.detach())
    s = z.detach() > tau
    zs = z[s]
    out = torch.zeros_like(z)
    out[s] = zs - (zs.sum() - 1) / zs.numel()
    return out


def sparsemax_tau_streamed(chunks, max_iter=200):
    """The same threshold from passes over chunks of scores, never holding them
    all: `chunks()` returns an iterable of 1-D tensors (it can recompute them).
    Bisection on f(t) = sum max(z - t, 0), which is decreasing, with
    f(max - 1) >= 1 >= f(max). When no score lies strictly between the bounds
    lo < hi, the support is {z > lo} and tau follows exactly from it.
    Returns (tau, number of passes)."""
    zmax = max(float(c.max()) for c in chunks())
    lo, hi, n_pass = zmax - 1.0, zmax, 1
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f, between = 0.0, 0
        for c in chunks():
            c = c.double()
            f += float((c - mid).clamp(min=0).sum())
            between += int(((c > lo) & (c < hi)).sum())
        n_pass += 1
        if between == 0:
            break
        if f >= 1.0:
            lo = mid
        else:
            hi = mid
    s, k = 0.0, 0
    for c in chunks():
        c = c.double()
        m = c > lo
        s += float(c[m].sum())
        k += int(m.sum())
    return (s - 1.0) / k, n_pass + 1


# ------------------------------------------------------------------ regions
def components(mask):
    """Connected parts (8-neighbourhood) of a boolean (h, w) array.
    Returns labels (h, w) int, 0 = outside, 1..n, and n. Plain BFS: the
    support holds tens to hundreds of cells."""
    mask = np.asarray(mask, bool)
    lab = np.zeros(mask.shape, np.int64)
    h, w = mask.shape
    n = 0
    for r0, c0 in zip(*np.nonzero(mask)):
        if lab[r0, c0]:
            continue
        n += 1
        lab[r0, c0] = n
        stack = [(r0, c0)]
        while stack:
            r, c = stack.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < h and 0 <= cc < w and mask[rr, cc] and not lab[rr, cc]:
                        lab[rr, cc] = n
                        stack.append((rr, cc))
    return lab, n


def windows_of(rc, region, k):
    """Cut each region into blocks of k x k cells. The blocks tile the
    region's bounding box and are centred on it (a region smaller than a block
    sits in the middle of its window), without going above or left of the
    image. rc (n, 2) support cells, region (n,) their region.
    Returns win_rc (W, 2) top-left cell of each window, win_region (W,),
    cell_win (n,) the window of each cell. Every cell is in exactly one
    window, and a window holds cells of one region only."""
    rc = np.asarray(rc, np.int64).reshape(-1, 2)
    region = np.asarray(region, np.int64)
    keys, win_rc, win_region = {}, [], []
    cell_win = np.empty(len(rc), np.int64)
    origin = {}
    for g in np.unique(region):
        m = region == g
        lo, hi = rc[m].min(0), rc[m].max(0)
        size = hi - lo + 1
        nb = -(-size // k)
        origin[int(g)] = np.maximum(lo - (nb * k - size) // 2, 0)
    for i, ((r, c), g) in enumerate(zip(rc, region)):
        o = origin[int(g)]
        br, bc = (r - o[0]) // k, (c - o[1]) // k
        key = (int(g), int(br), int(bc))
        if key not in keys:
            keys[key] = len(win_rc)
            win_rc.append((o[0] + br * k, o[1] + bc * k))
            win_region.append(int(g))
        cell_win[i] = keys[key]
    return (np.asarray(win_rc, np.int64).reshape(-1, 2),
            np.asarray(win_region, np.int64), cell_win)


# ------------------------------------------------------------------ modules
class Scorer(nn.Module):
    """Patchify (conv cell x cell, stride cell), then `depth` valid 3 x 3
    convolutions at cell level, then 1 x 1 to one score. No normalisation
    layer, so a cell's score depends only on its window of pixels:
    receptive field cell * (1 + 2 depth) px. Input: the image padded by
    `halo_px` on every side."""

    def __init__(self, n_in=3, width=32, depth=6, cell=8):
        super().__init__()
        self.cell, self.depth = cell, depth
        self.stem = nn.Conv2d(n_in, width, cell, cell)
        layers = []
        for _ in range(depth):
            layers += [nn.Conv2d(width, width, 3), nn.ReLU(inplace=True)]
        self.body = nn.Sequential(*layers)
        self.out = nn.Conv2d(width, 1, 1)

    @property
    def halo_px(self):
        return self.depth * self.cell

    @property
    def receptive_field(self):
        return self.cell * (1 + 2 * self.depth)

    def forward(self, x):               # (B, C, h*cell + 2 halo, w*cell + 2 halo) -> (B, h, w)
        return self.out(self.body(F.relu(self.stem(x))))[:, 0]


class SupportNet(nn.Module):

    is_mil = False
    log_key = 'support'

    def __init__(self, conf, device):
        super().__init__()
        self.device = device
        self.conf = conf
        self.n_class = conf.n_class
        self.cell = int(conf.get('cell', 8))
        self.k = int(conf.get('win_cells', 8))
        self.p = self.cell * self.k                    # window side, px
        S = int(conf.img_size)
        if S % self.cell:
            raise ValueError("img_size must be a multiple of cell")
        self.S, self.G = S, S // self.cell
        self.max_windows = conf.get('max_windows', None)
        self.max_windows = int(self.max_windows) if self.max_windows else None
        self.enc_chunk = int(conf.get('enc_chunk', 16))
        self.tile_cells = int(conf.get('tile_cells', 32))
        self.loading = 'eager'
        pv = conf.get('pad_value', None) or [0.0] * conf.n_chan_in
        self.register_buffer('pad_val', torch.tensor(pv, dtype=torch.float32), persistent=False)

        self.scorer = Scorer(conf.n_chan_in, int(conf.get('scorer_width', 32)),
                             int(conf.get('scorer_depth', 6)), self.cell)
        # scale of the scores: sets how many cells sparsemax keeps at the start
        self.log_beta = nn.Parameter(torch.tensor(float(np.log(conf.get('beta_init', 1.0)))))
        self.encoder = PatchEncoder(n_chan_in=conf.n_chan_in, pretrained=conf.pretrained,
                                    n_res_blocks=conf.n_res_blocks)
        D = int(conf.D)
        self.norm = nn.LayerNorm(self.encoder.out_dim, elementwise_affine=False)
        self.U = nn.Linear(self.encoder.out_dim, D)
        self.W = nn.Linear(D, self.n_class, bias=False)
        self.b = nn.Parameter(torch.zeros(self.n_class))
        # optional "nothing here" entry of the sparsemax: score nu (learned,
        # initialised from the first training image), evidence W tanh(u_null)
        self.null_cell = bool(conf.get('null_cell', False))
        if self.null_cell:
            self.nu = nn.Parameter(torch.zeros(()))
            self.u_null = nn.Parameter(torch.zeros(D))
            self.register_buffer('nu_ready', torch.zeros((), dtype=torch.bool))
            self._nu_init = []
            self.null_cap = bool(conf.get('null_cap', True))     # amendment §3d
        # exploration noise (option perturb, see the module text)
        self.perturb = float(conf.get('perturb', 0.0) or 0.0)
        self.perturb_until = float(conf.get('perturb_until', 0.8))
        self.perturb_block = int(conf.get('perturb_block', 0) or self.k)
        self._epoch = 0
        self._gen = torch.Generator().manual_seed(int(conf.get('seed', 0) or 0))
        # coarse-to-fine selection with exact pruning (option hier_block)
        self.hier = int(conf.get('hier_block', 0) or 0)
        if self.hier:
            if self.G % self.hier:
                raise ValueError("img_size / cell must be a multiple of hier_block")
            self.Gc = self.G // self.hier
            self.hier_bound = float(conf.get('hier_bound', 1.0))
            self.coarse = Scorer(conf.n_chan_in, int(conf.get('scorer_width', 32)),
                                 int(conf.get('scorer_depth', 6)), self.cell)

        # weights projected on {a >= 0, sum a <= 1} (option floor, §3e)
        self.floor = bool(conf.get('floor', False))
        if self.floor and self.null_cell:
            raise ValueError("floor replaces the null entry: set one of the two")
        if self.floor:
            # data-dependent start: the scores are shifted so that 0 is the
            # median sparsemax threshold of the first training images
            self.register_buffer('floor_ready', torch.zeros((), dtype=torch.bool))
            self._fl_tau, self._fl_shift = [], 0.0
            # plain sparsemax until this share of the epochs (the warm-up):
            # the window evidence is learned first (see the module text)
            self.floor_from = float(conf.get('floor_from', 0.2))
        self.gate = str(conf.get('gate', 'sparsemax') or 'sparsemax')
        if self.gate not in ('sparsemax', 'relu', 'relu_bg', 'max'):
            raise ValueError(f"unknown gate {self.gate}")
        if self.gate != 'sparsemax':
            if not self.floor or self.hier:
                raise ValueError("gate relu/relu_bg/max needs the floor and no hier_block (§3g, §3h)")
            if self.gate == 'relu_bg':
                self.m = nn.Parameter(torch.zeros(()))      # raw score units
        self.cost = float(conf.get('cost', 0.0) or 0.0)
        if self.cost and not self.floor:
            raise ValueError("cost needs the floor (§3f)")

        # what the evaluation code expects of a patch model
        self.M = self.max_windows or 64                # windows kept in the saved predictions
        self.M_bag = self.M
        k = -(-S // self.p)
        r, c = np.divmod(np.arange(k * k), k)
        cand = np.stack([np.zeros(k * k, np.int64), r * self.p, c * self.p], 1)
        self.spec = SimpleNamespace(sizes=[self.p], candidates=torch.as_tensor(cand))
        self._log = []
        self._cost_log = []
        self.last = []

    # -------------------------------------------------------------- plumbing
    def train(self, mode=True):
        super().train(mode)
        for m in self.encoder.modules():            # running statistics, always
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        return self

    def reseed(self, seed):                         # only the exploration noise is random
        self._gen.manual_seed(int(seed))

    def set_epoch(self, ep):
        self._epoch = int(ep)

    @property
    def floor_on(self):
        """The floor applies once its start is done (§3e)."""
        return self.floor and bool(self.floor_ready)

    def perturb_eps(self):
        """eps of the exploration noise at the current epoch (0 in evaluation)."""
        if not self.training or self.perturb <= 0:
            return 0.0
        end = self.perturb_until * float(self.conf.n_epoch)
        return self.perturb * max(0.0, 1.0 - self._epoch / end) if end > 0 else 0.0

    def noise_map(self, G, sigma):
        """(G, G) noise, one N(0, sigma^2) draw per block of perturb_block
        cells, block grid shifted at random; float64, CPU."""
        b = self.perturb_block
        off = torch.randint(0, b, (2,), generator=self._gen)
        nb = -(-(G + b) // b)
        xi = torch.randn(nb, nb, generator=self._gen, dtype=torch.float64)
        xi = xi.repeat_interleave(b, 0).repeat_interleave(b, 1)
        return sigma * xi[int(off[0]):int(off[0]) + G, int(off[1]):int(off[1]) + G]

    def pop_log(self):
        L, self._log = self._log, []
        C, self._cost_log = self._cost_log, []
        if not L:
            return {}
        a = {k: np.array([d[k] for d in L], float) for k in L[0]}
        return {'support_cells_mean': float(a['cells'].mean()),
                'regions_mean': float(a['regions'].mean()),
                'windows_mean': float(a['windows'].mean()),
                'windows_max': int(a['windows'].max()),
                'capped_images': int(a['capped'].sum()),
                'null_weight_mean': float(a['null'].mean()),
                'no_window_images': int((a['windows'] == 0).sum()),
                'explored_share_mean': float(a['explored'].mean()),
                'perturb_eps': float(a['eps'].mean()),
                'fine_scored_share_mean': float(a['blocks'].mean()),
                'probe_images': int(a['probe'].sum()),
                'mass_mean': float(a['mass'].mean()),
                'vote_total_mean': float(a['votes'].mean()),
                'cost_scores_mean': float(np.mean(C)) if C else 0.0,
                'n_images': len(L),
                'beta': float(self.log_beta.exp())}

    def crop(self, img, y0, x0, h, w):
        """Pixels [y0, y0 + h) x [x0, x0 + w) of img (C, H, W), on the model
        device; outside the image: pad_value. Only the crop is copied, so the
        whole image never has to be on the device."""
        C, H, W = img.shape
        out = self.pad_val.to(self.device, img.dtype).view(C, 1, 1).expand(C, h, w).clone()
        ya, yb, xa, xb = max(y0, 0), min(y0 + h, H), max(x0, 0), min(x0 + w, W)
        if ya < yb and xa < xb:
            out[:, ya - y0:yb - y0, xa - x0:xb - x0] = img[:, ya:yb, xa:xb].to(self.device)
        return out

    # ------------------------------------------------------------- scoring
    def scores(self, img, r0, r1, c0, c1):
        """Scores of the cells [r0, r1) x [c0, c1), from their pixels and the halo."""
        cs, h = self.cell, self.scorer.halo_px
        x = self.crop(img, r0 * cs - h, c0 * cs - h, (r1 - r0) * cs + 2 * h, (c1 - c0) * cs + 2 * h)
        raw = self.scorer(x.unsqueeze(0))[0]
        if not self.hier:
            return self.log_beta.exp() * raw
        q = self.hier
        br0, bc0 = r0 // q, c0 // q
        cg = self.coarse_scores(img, br0, -(-r1 // q), bc0, -(-c1 // q))
        ce = cg.repeat_interleave(q, 0).repeat_interleave(q, 1)
        ce = ce[r0 - br0 * q:r1 - br0 * q, c0 - bc0 * q:c1 - bc0 * q]
        return self.log_beta.exp() * (ce + self.hier_bound * torch.tanh(raw))

    # ----------------------------------------------- coarse-to-fine (hier_block)
    def _coarse_halo(self):
        return self.coarse.halo_px * self.hier            # in image px

    def coarse_scores(self, img, br0, br1, bc0, bc1):
        """Raw coarse scores c_b of the blocks [br0, br1) x [bc0, bc1), from
        the image averaged over hier x hier px (and the coarse halo)."""
        bp, h = self.hier * self.cell, self._coarse_halo()
        x = self.crop(img, br0 * bp - h, bc0 * bp - h, (br1 - br0) * bp + 2 * h, (bc1 - bc0) * bp + 2 * h)
        return self.coarse(F.avg_pool2d(x.unsqueeze(0), self.hier))[0]

    def coarse_at(self, img, blocks):
        """c_b (n,) of the blocks given as (row, col), one crop each."""
        bp, h = self.hier * self.cell, self._coarse_halo()
        x = torch.stack([self.crop(img, r * bp - h, c * bp - h, bp + 2 * h, bp + 2 * h) for r, c in blocks])
        return self.coarse(F.avg_pool2d(x, self.hier))[:, 0, 0]

    @torch.no_grad()
    def coarse_grid(self, img):
        t, Gc = int(self.tile_cells), self.Gc
        out = torch.empty(Gc, Gc, device=self.device, dtype=img.dtype)
        for r0 in range(0, Gc, t):
            for c0 in range(0, Gc, t):
                r1, c1 = min(r0 + t, Gc), min(c0 + t, Gc)
                out[r0:r1, c0:c1] = self.coarse_scores(img, r0, r1, c0, c1)
        return out

    def fine_raw_blocks(self, img, blocks):
        """Raw fine scores r (n, q, q) of the cells of the blocks given."""
        q, cs, h = self.hier, self.cell, self.scorer.halo_px
        x = torch.stack([self.crop(img, r * q * cs - h, c * q * cs - h, q * cs + 2 * h, q * cs + 2 * h)
                         for r, c in blocks])
        return self.scorer(x)

    @torch.no_grad()
    def search(self, img, c, zn, noise):
        """Fine scores of the tiles that can hold support cells. Every cell
        lies in [lb, ub] = beta (c_b -+ B) (+ its noise). The sparsemax
        threshold only rises when a score rises, so tau over the lb of every
        cell (and the null entry) is at most the true tau: a block whose
        largest ub is at or below it holds no support cell. The fine scorer
        then runs tile by tile (as score_grid), on the tiles holding a block
        that can. Returns z (G, G), -inf where not scored, and the share of
        cells scored."""
        q, G, Gc, t = self.hier, self.G, self.Gc, int(self.tile_cells)
        beta = float(self.log_beta.exp())
        ce = c.double().cpu().repeat_interleave(q, 0).repeat_interleave(q, 1)
        lb, ub = beta * (ce - self.hier_bound), beta * (ce + self.hier_bound)
        if noise is not None:
            lb, ub = lb + noise, ub + noise
        v = lb.flatten() if zn is None else torch.cat([lb.flatten(), torch.tensor([float(zn)], dtype=torch.float64)])
        tau_lb = sparsemax_tau(v)
        if self.floor_on:
            tau_lb = max(tau_lb, 0.0)               # the true tau is >= 0 too
        cand = (ub > tau_lb)                        # cells that may enter (by block bound)
        cand = cand.view(Gc, q, Gc, q).any(3).any(1)
        if self.floor_on and self.training and not bool(cand.any()):
            # the probe window needs the top cell: score the block of largest bound
            bub = ub.view(Gc, q, Gc, q).amax(dim=(1, 3))
            cand.view(-1)[int(bub.flatten().argmax())] = True
        cand = cand.repeat_interleave(q, 0).repeat_interleave(q, 1)
        z = torch.full((G, G), float('-inf'), dtype=torch.float64)
        n = 0
        cs, h = self.cell, self.scorer.halo_px
        for r0 in range(0, G, t):
            for c0 in range(0, G, t):
                r1, c1 = min(r0 + t, G), min(c0 + t, G)
                if not bool(cand[r0:r1, c0:c1].any()):
                    continue
                x = self.crop(img, r0 * cs - h, c0 * cs - h, (r1 - r0) * cs + 2 * h, (c1 - c0) * cs + 2 * h)
                raw = self.scorer(x.unsqueeze(0))[0].double().cpu()
                zt = beta * (ce[r0:r1, c0:c1] + self.hier_bound * torch.tanh(raw))
                if noise is not None:
                    zt = zt + noise[r0:r1, c0:c1]
                z[r0:r1, c0:c1] = zt
                n += (r1 - r0) * (c1 - c0)
        return z.to(self.device, img.dtype), n / float(G * G)

    @torch.no_grad()
    def score_grid(self, img, tile=None):
        """(G, G) scores, computed tile by tile (tile cells per side)."""
        t, G = int(tile or self.tile_cells), self.G
        out = torch.empty(G, G, device=self.device, dtype=img.dtype)
        for r0 in range(0, G, t):
            for c0 in range(0, G, t):
                r1, c1 = min(r0 + t, G), min(c0 + t, G)
                out[r0:r1, c0:c1] = self.scores(img, r0, r1, c0, c1)
        return out

    def f_null(self):
        """Evidence of the "nothing here" entry, bounded like a window's."""
        return self.W(torch.tanh(self.u_null))

    # ------------------------------------------------------------ selection
    @torch.no_grad()
    def select(self, img):
        """Support, regions and windows of one image (no gradient)."""
        nu_init = self.null_cell and self.training and not bool(self.nu_ready)
        fl_init = (self.floor and self.training and not bool(self.floor_ready)
                   and self._epoch >= self.floor_from * float(self.conf.n_epoch))
        # whole fine map: always without hier; with hier only while nu or the floor starts
        z = self.score_grid(img) if (not self.hier or nu_init or fl_init) else None
        if fl_init:
            self._floor_start(z)
            z = self.score_grid(img)
        c = self.coarse_grid(img) if self.hier else None
        zn = None
        if self.null_cell:
            if nu_init:
                # data-dependent start: the median, over the first NU_INIT
                # training images, of the point halfway between each image's
                # threshold and its top score (inside the support of most)
                t0 = sparsemax_tau(z.flatten())
                self._nu_init.append(0.5 * (t0 + float(z.max())))
                self.nu.data.fill_(float(np.median(self._nu_init)))
                if len(self._nu_init) >= NU_INIT:
                    self.nu_ready.fill_(True)
            zn = float(self.nu)
        eps = self.perturb_eps()
        noise, n_null, clean = None, 0.0, None
        if eps > 0:
            spread = z if not self.hier else self.log_beta.exp() * c
            sigma = eps * float(spread.double().std())
            noise = self.noise_map(self.G, sigma)
            n_null = sigma * float(torch.randn((), generator=self._gen, dtype=torch.float64))
            if not self.hier:
                zc0 = z.flatten() if zn is None else torch.cat([z.flatten(), z.new_tensor([zn])])
                clean = (z > sparsemax_tau(zc0)).cpu().numpy()
                z = z + noise.to(z.device, z.dtype)
        zn_clean = zn
        if zn is not None:
            zn = zn + n_null
        blocks = 1.0
        if self.hier:
            z, blocks = self.search(img, c, zn, noise)
            if noise is not None:
                # for the log only: clean support among the cells scored
                zcl = z.double().cpu() - noise
                fin = torch.isfinite(zcl)
                v = zcl[fin] if zn_clean is None else torch.cat([zcl[fin], torch.tensor([zn_clean], dtype=torch.float64)])
                clean = ((zcl > sparsemax_tau(v)) & fin).numpy()
        zf = z[torch.isfinite(z)]
        zn_raw = zn
        if zn is not None and self.null_cap:
            # the null never scores above the top cell (amendment §3d): the
            # top cell then always keeps weight, so the null cannot absorb
            # every image (an absorbing state, probe-hier 2026-12-14)
            zn = min(zn, float(zf.max()))
        zall = zf if zn is None else torch.cat([zf, zf.new_tensor([zn])])
        tau = sparsemax_tau(zall) if zall.numel() else 0.0
        tau_const = False               # True: tau held constant in the gradient (floor, probe)
        bg, tau_m = 0.0, False
        if self.floor_on and self.gate == 'relu':
            tau, tau_const = 0.0, True
        elif self.floor_on and self.gate == 'relu_bg':
            bg = float(zf.median()) if zf.numel() else 0.0
            tau, tau_m = bg + float(self.log_beta.detach().exp() * self.m.detach()), True
        elif self.floor_on and tau <= 0.0:
            tau, tau_const = 0.0, True
        sup = (z > tau).cpu().numpy()
        probe = False
        if self.floor_on and self.training and not sup.any() and zf.numel():
            # no cell above 0: the top cell becomes a window of weight 0 (§3e)
            zz = torch.where(torch.isfinite(z), z, torch.full_like(z, float('-inf')))
            i = int(zz.flatten().argmax())
            sup.flat[i] = True
            tau, tau_const, probe, tau_m = float(zz.flatten()[i]), True, True, False
        lab, n_reg = components(sup)
        rc = np.stack(np.nonzero(sup), 1)
        region = lab[sup]
        win_rc, win_region, cell_win = windows_of(rc, region, self.k)
        zc = z[torch.as_tensor(rc[:, 0]), torch.as_tensor(rc[:, 1])].double().cpu().numpy()
        capped = False
        if self.max_windows and len(win_rc) > self.max_windows:
            # keep the heaviest windows; sparsemax restricted to their cells
            # (all their weights stay positive and sum to 1, see the design)
            A = np.bincount(cell_win, weights=zc - tau, minlength=len(win_rc))
            keep = np.sort(np.argsort(-A, kind='stable')[:self.max_windows])
            new = -np.ones(len(win_rc), np.int64)
            new[keep] = np.arange(len(keep))
            m = new[cell_win] >= 0
            rc, region, zc, cell_win = rc[m], region[m], zc[m], new[cell_win[m]]
            win_rc, win_region = win_rc[keep], win_region[keep]
            if self.floor_on and self.gate in ('relu', 'relu_bg'):
                pass                            # threshold unchanged: no total to restore
            else:
                if zn is not None and self.null_cap:
                    zn = min(zn_raw, float(zc.max()))   # cap by the top kept cell
                rest = torch.as_tensor(zc if zn is None else np.append(zc, zn))
                tau = sparsemax_tau(rest)       # sparsemax over the kept cells (and the null)
                if self.floor_on and not probe:
                    tau_const = tau <= 0.0
                    tau = max(tau, 0.0)
            capped = True
        a = zc - tau
        a_null = max(zn - tau, 0.0) if zn is not None else 0.0
        cell_noise = (noise[torch.as_tensor(rc[:, 0]), torch.as_tensor(rc[:, 1])].numpy()
                      if noise is not None else np.zeros(len(rc)))
        A = np.bincount(cell_win, weights=a, minlength=len(win_rc)).astype(np.float64)
        mass_raw = float(A.sum())
        if self.gate == 'max' and len(A) and A.max() > 0:
            # each vote divided by the heaviest (§3h)
            amax = float(A.max())
            A, a = A / amax, a / amax
        order = np.argsort(-A, kind='stable')           # heaviest window first
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        sel = SimpleNamespace(tau=float(tau), rc=rc, region=region, cell_win=inv[cell_win],
                              a=a, win_rc=win_rc[order], win_region=win_region[order],
                              A=A[order], n_regions=int(len(np.unique(region))),
                              n_regions_before_cap=int(n_reg), capped=capped,
                              a_null=float(a_null), cell_noise=cell_noise,
                              null_noise=float(n_null), noise=noise, fine_share=blocks,
                              tau_const=bool(tau_const), probe=probe, mass=float(A.sum()),
                              bg=float(bg), tau_m=bool(tau_m), mass_raw=mass_raw)
        if self.training:
            explored = float((~clean[rc[:, 0], rc[:, 1]]).mean()) if clean is not None and len(rc) else 0.0
            self._log.append({'cells': len(rc), 'regions': sel.n_regions,
                              'windows': len(sel.win_rc), 'capped': float(capped),
                              'null': float(a_null), 'explored': explored, 'eps': eps,
                              'blocks': blocks, 'probe': float(probe), 'mass': float(sel.mass_raw),
                              'votes': float(A.sum())})
        return sel

    @torch.no_grad()
    def _floor_start(self, z):
        """Shift every score (the output bias of the scorer, or of the coarse
        scorer with hier) so that 0 is the median, over the first NU_INIT
        training images, of the sparsemax threshold: the model starts with
        the support plain sparsemax would give (§3e)."""
        if self.gate == 'relu_bg':
            # m such that median(z) + beta m is the median sparsemax threshold
            self._fl_tau.append(sparsemax_tau(z.flatten()) - float(z.flatten().median()))
            self.m.fill_(float(np.median(self._fl_tau)) / float(self.log_beta.exp()))
            if len(self._fl_tau) >= NU_INIT:
                self.floor_ready.fill_(True)
            return
        self._fl_tau.append(sparsemax_tau(z.flatten()) - self._fl_shift)   # in unshifted units
        total = -float(np.median(self._fl_tau))
        delta = total - self._fl_shift
        out = self.coarse.out if self.hier else self.scorer.out
        out.bias.add_(delta / float(self.log_beta.exp()))
        self._fl_shift = total
        if len(self._fl_tau) >= NU_INIT:
            self.floor_ready.fill_(True)

    def weights(self, img, sel):
        """Window weights A_w (W,) and the null weight (scalar), differentiable
        in the scorer and nu when grad is on: scores recomputed on the windows
        only (one crop per window: its cells and the halo), then sparsemax on
        the support with the support held fixed."""
        cs, h, k = self.cell, self.scorer.halo_px, self.k
        null_in = self.null_cell and sel.a_null > 0
        dt = img.dtype
        if len(sel.win_rc):
            crops = torch.stack([self.crop(img, r * cs - h, c * cs - h, k * cs + 2 * h, k * cs + 2 * h)
                                 for r, c in sel.win_rc])
            zw = self.scorer(crops)                                  # (W, k, k), raw
            wi = torch.as_tensor(sel.cell_win, device=zw.device)
            dr = torch.as_tensor(sel.rc[:, 0] - sel.win_rc[sel.cell_win, 0], device=zw.device)
            dc = torch.as_tensor(sel.rc[:, 1] - sel.win_rc[sel.cell_win, 1], device=zw.device)
            zs = zw[wi, dr, dc]
            if self.hier:
                ublk, inv = np.unique(sel.rc // self.hier, axis=0, return_inverse=True)
                cb = self.coarse_at(img, ublk)[torch.as_tensor(inv.reshape(-1), device=zw.device)]
                zs = self.log_beta.exp() * (cb + self.hier_bound * torch.tanh(zs))
            else:
                zs = self.log_beta.exp() * zs
            zs = zs + torch.as_tensor(sel.cell_noise, device=zw.device, dtype=zw.dtype)
        else:
            zs = torch.zeros(0, device=self.device, dtype=dt)
            wi = torch.zeros(0, dtype=torch.long, device=self.device)
        self._zs = zs                                  # for the cost (§3f)
        zsum, n = zs.sum(), zs.numel()
        if null_in:
            # null score capped by the top support cell (as in select)
            nu = self.nu.to(dt) + sel.null_noise
            if self.null_cap:
                nu = torch.minimum(nu, zs.max())
            zsum, n = zsum + nu, n + 1
        if getattr(sel, 'tau_m', False):
            # relu_bg (§3g): median held constant, the margin m learned
            tau = zs.new_tensor(sel.bg) + self.log_beta.exp().to(zs.dtype) * self.m.to(zs.dtype)
        elif getattr(sel, 'tau_const', False):
            tau = zs.new_tensor(sel.tau)                # floor or probe (§3e): a constant
        else:
            tau = (zsum - 1) / n
        a = zs - tau
        A = torch.zeros(len(sel.win_rc), device=self.device, dtype=a.dtype).index_add(0, wi, a)
        if self.gate == 'max' and len(A) and float(A.detach().max()) > 0:
            A = A / A.max()                             # §3h, gradient through the max
        a_null = (nu - tau) if null_in else torch.zeros((), device=self.device, dtype=dt)
        return A, a_null

    # ------------------------------------------------------------- evidence
    def evidence(self, img, win_rc):
        """f_w (n, n_class) for windows given by their top-left cells."""
        rc = torch.as_tensor(np.asarray(win_rc).reshape(-1, 2) * self.cell, device=img.device)
        x = extract_patches(img, rc, self.p, self.pad_val)
        if x.device != self.device:
            x = x.to(self.device)
        return self.W(torch.tanh(self.U(self.norm(self.encoder(x)))))

    def evidence_all(self, img, sel):
        out = [self.evidence(img, sel.win_rc[s:s + self.enc_chunk])
               for s in range(0, len(sel.win_rc), self.enc_chunk)]
        if not out:
            return torch.zeros(0, self.n_class, device=self.device, dtype=self.W.weight.dtype)
        return torch.cat(out, 0)

    def _null_part(self, sel, dtype):
        """a_null * f_null (C,), zeros without the null entry."""
        if not self.null_cell:
            return torch.zeros(self.n_class, device=self.device, dtype=dtype)
        return sel.a_null * self.f_null().to(dtype)

    # ------------------------------------------------------------- forward
    def forward_one(self, img, sel=None):
        """Logits of one image, one graph (the reference for the tests)."""
        sel = sel or self.select(img)
        A, a_null = self.weights(img, sel)
        out = self.b + 0
        if len(sel.win_rc):
            f = self.evidence_all(img, sel)
            out = out + (A.unsqueeze(1).to(f.dtype) * f).sum(0)
        if self.null_cell:
            out = out + a_null * self.f_null()
        return out

    def forward(self, imgs):
        return torch.stack([self.forward_one(x) for x in imgs])

    def step(self, imgs, labels, criterion, train):
        """One batch. Pass 1 without gradient; in training, pass 2 chunk by
        chunk with dL/dlogits from pass 1 (exact, see the module text).
        Returns (logits, loss), both detached."""
        sels = [self.select(x) for x in imgs]
        with torch.no_grad():
            F1 = [self.evidence_all(x, s) for x, s in zip(imgs, sels)]
            A1 = [torch.as_tensor(s.A, device=self.device, dtype=f.dtype) for s, f in zip(sels, F1)]
            N1 = [self._null_part(s, f.dtype) for s, f in zip(sels, F1)]
            logits = torch.stack([self.b + (a.unsqueeze(1) * f).sum(0) + nl
                                  for a, f, nl in zip(A1, F1, N1)])
        self.last = [self._record(s, a, f, lg, nl) for s, a, f, lg, nl in zip(sels, A1, F1, logits, N1)]
        if not train:
            with torch.no_grad():
                return logits, criterion(logits, labels)
        L = logits.detach().requires_grad_(True)
        loss = criterion(L, labels)
        g, = torch.autograd.grad(loss, L)
        (self.b * g.sum(0)).sum().backward()
        for x, s, f, gb in zip(imgs, sels, F1, g):
            A, a_null = self.weights(x, s)
            sur = (A * (f @ gb).to(A.dtype)).sum()
            if self.null_cell:
                fn = self.f_null()
                sur = sur + a_null * (fn.detach() @ gb).to(a_null.dtype) \
                    + float(s.a_null) * (fn @ gb)
            if self.cost and self.floor_on and self._zs.numel():
                cz = self._zs.clamp(min=0).sum()
                sur = sur + (self.cost / len(imgs)) * cz
                self._cost_log.append(float(cz))
            if sur.requires_grad:
                sur.backward()
            Ad = A.detach().to(f.dtype)
            for c in range(0, len(s.win_rc), self.enc_chunk):
                fc = self.evidence(x, s.win_rc[c:c + self.enc_chunk])
                ((fc @ gb) * Ad[c:c + self.enc_chunk]).sum().backward()
        return logits.detach(), loss.detach()

    # -------------------------------------------------- stopping, explanation
    def _decided(self, part, rem):
        """True when no remaining weight rem can change argmax(part):
        for every other class c', margin > rem * ||W_c - W_c'||_1."""
        Wm = self.W.weight.detach().double().cpu()
        part = part.double().cpu()
        c = int(part.argmax())
        margin = part[c] - part
        margin[c] = float('inf')
        return bool((margin > max(float(rem), 0.0) * (Wm[c] - Wm).abs().sum(-1)).all())

    def needed_windows(self, A, f, null_part=None, a_null=0.0):
        """Smallest j such that, after the j heaviest windows, the remaining
        ones cannot change the predicted class. A (W,) sorted decreasing,
        f (W, C); the null entry (free, no encoding) counts from the start.
        Exact: |f_w,c - f_w,c'| <= ||W_c - W_c'||_1."""
        A, f = A.double().cpu(), f.double().cpu()
        part = self.b.detach().double().cpu().clone()
        if null_part is not None:
            part += null_part.detach().double().cpu()
        for j in range(len(A)):
            if self._decided(part, float(A[j:].sum())):
                return j
            part += A[j] * f[j]
        return len(A)

    @torch.no_grad()
    def predict_fast(self, img):
        """Prediction with the exact stopping rule: windows encoded in order of
        weight, chunk by chunk, until the rest cannot change the class.
        Returns (class, windows encoded)."""
        sel = self.select(img)
        A = torch.as_tensor(sel.A, dtype=torch.float64)
        part = self.b.detach().double().cpu().clone() + self._null_part(sel, torch.float64).cpu()
        done = 0
        while done < len(A) and not self._decided(part, float(A[done:].sum())):
            f = self.evidence(img, sel.win_rc[done:done + self.enc_chunk])
            n = f.shape[0]
            part += (A[done:done + n].unsqueeze(1) * f.double().cpu()).sum(0)
            done += n
        return int(part.argmax()), done

    def _record(self, sel, A, f, logits, null_part):
        """What the evaluation saves for one image."""
        c = int(logits.argmax()) if self.n_class > 2 else 1
        contrib = (A.unsqueeze(1) * f).cpu()                         # (W, C) exact shares
        need = self.needed_windows(A, f, null_part, sel.a_null)
        return SimpleNamespace(sel=sel, contrib=contrib, null_contrib=null_part.cpu(),
                               target=c, needed=need)

    def coords_row(self, rec):
        """(M, 3) windows (scale 0, top-left px), heaviest first, padded with -1."""
        out = -np.ones((self.M, 3), np.int64)
        w = rec.sel.win_rc[:self.M] * self.cell
        out[:len(w), 0] = 0
        out[:len(w), 1:] = w
        return out

    def weight_row(self, rec):
        out = np.zeros(self.M, np.float32)
        A = rec.sel.A[:self.M]
        out[:len(A)] = A
        return out

    def weight_map(self, rec):
        """(G*G,) sparsemax weight of every cell (0 outside the support)."""
        m = np.zeros((self.G, self.G), np.float32)
        m[rec.sel.rc[:, 0], rec.sel.rc[:, 1]] = rec.sel.a
        return m.ravel()

    @torch.no_grad()
    def explain(self, img):
        """(S, S) map of each cell's exact share of the explained class's logit,
        relative to the mean over classes (softmax ignores a common shift),
        positive part, normalised to [0, 1]; and the class explained.
        The shares of all cells sum to the logit difference (test)."""
        sel = self.select(img)
        f = self.evidence_all(img, sel)
        A = torch.as_tensor(sel.A, device=self.device, dtype=f.dtype)
        logits = self.b + (A.unsqueeze(1) * f).sum(0) + self._null_part(sel, f.dtype)
        c = int(logits.argmax()) if self.n_class > 2 else 1
        rel = (f[:, c] - f.mean(1)).cpu().numpy()                    # per window
        share = sel.a * rel[sel.cell_win]                            # per cell
        m = np.zeros((self.G, self.G), np.float32)
        m[sel.rc[:, 0], sel.rc[:, 1]] = np.maximum(share, 0)
        canvas = np.kron(m, np.ones((self.cell, self.cell), np.float32))[:self.S, :self.S]
        top = canvas.max()
        return (canvas / top if top > 0 else canvas), c

    # ---------------------------------------------------- what IPS code calls
    @torch.no_grad()
    def ips(self, img, return_stages=False):
        sel = self.select(img)
        keep = torch.zeros(len(sel.win_rc), 3, dtype=torch.long)
        keep[:, 1:] = torch.as_tensor(sel.win_rc * self.cell)
        return (keep, [keep]) if return_stages else keep
