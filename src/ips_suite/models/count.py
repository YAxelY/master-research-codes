"""CountNet: design v4 of 2026-12-16 (topic repository:
own-work/designs/2026-12-16_lesion-count/design.md).

Premises: the grade is a monotone function of lesion counts (P1); whether a
cell holds a lesion centre is local and absolute (P2); a window is read only
if it could change the grade (P3).

1. Scanner (small CNN, tiled, every pixel once): prior p_it = sigmoid(s_it),
   the probability that cell i holds the centre of a lesion of type t.
2. Read order: windows centred on the cell with the largest value of
   information sum_t phi_t'(N_t) p (1 - p) among the cells not yet covered
   (the variance that reading removes, weighted by how much one more lesion
   moves the severity).
3. Verifier (ResNet-18 up to layer2, stride 8, then 1x1 to T) on the window
   (k x k cells) with a halo: posterior q_it for every cell of the window.
4. Count N_tr = sum_read q + sum_unread p over the cells of region r (the
   image cut into n x n regions, option `regions`, default 1: one count per
   type); severity h = sum_t sum_r phi_t(N_tr), the same phi_t in every
   region (concave phi: lesions spread over regions weigh more than the same
   number in one region, as in the 4-2-1 rule of the ICDR scale),
   phi_t(N) = u N + v log(1 + N) + r (1 - exp(-s N)), u, v, r, s >= 0; grade by
   the cumulative link P(grade <= g) = sigmoid(theta_g - h), theta increasing.
5. Stop: under the scanner, the unread cells add independent Bernoulli(p)
   terms. Bennett's inequality (|X - p| <= 1) bounds each type's deviation
   with probability 1 - alpha / (2K) per tail (K = T x regions counts);
   since h is increasing in every count, the grade is fixed when it is the same at both ends of the h range.
   Reading stops at the first window after which this holds (or at the time
   guard max_windows, logged). Option stop_rule = 'integer': the unread part
   X_k of each count is a whole number >= 0 under the same model, so the grade
   is fixed when it is the same from X = 0 to a cap c_k with P(X_k >= c_k + 1)
   <= alpha / K (Markov and Chernoff bounds); an image whose unread prior mass
   is below alpha / K needs no read at all.

Training: loss = ordinal NLL of the grade given N (mean over the batch)
+ calibration (binary cross-entropy of p against the verifier's q, held
constant, averaged over the cells of the image by a Horvitz-Thompson
estimate: the windows read by the order count with weight 1, extra random
windows, each aligned block drawn with probability rho, with weight 1/rho).
Exact two-pass training: pass 1 without gradient gives N and dL/dN; pass 2
back-propagates them tile by tile through the scanner and chunk by chunk
through the verifier. Memory does not depend on the image size.
"""

import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class Scanner(nn.Module):
    """Stride-`cell` stem then `depth` 3x3 layers on the cell grid; T outputs.
    Same layout as the v3 scorer: receptive field cell * (1 + 2 depth) px."""

    def __init__(self, n_in=3, width=32, depth=6, cell=8, T=1):
        super().__init__()
        self.cell, self.depth = cell, depth
        self.stem = nn.Conv2d(n_in, width, cell, cell)
        layers = []
        for _ in range(depth):
            layers += [nn.Conv2d(width, width, 3), nn.ReLU(inplace=True)]
        self.body = nn.Sequential(*layers)
        self.out = nn.Conv2d(width, T, 1)

    @property
    def halo_px(self):
        return self.depth * self.cell

    def forward(self, x):                       # (B, C, h*cell + 2 halo, ...) -> (B, T, h, w)
        return self.out(self.body(F.relu(self.stem(x))))


class Verifier(nn.Module):
    """ResNet-18 up to layer2 (stride 8): one output per 8 px cell, T logits."""

    def __init__(self, n_in=3, pretrained=True, T=1):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        if n_in != 3:
            old = net.conv1
            net.conv1 = nn.Conv2d(n_in, 64, 7, 2, 3, bias=False)
            if pretrained:
                with torch.no_grad():
                    net.conv1.weight.copy_(old.weight.mean(1, keepdim=True).repeat(1, n_in, 1, 1))
        self.trunk = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2)
        self.out = nn.Conv2d(128, T, 1)

    def forward(self, x):                       # (n, C, 8m, 8m) -> (n, T, m, m)
        return self.out(self.trunk(x))


def bennett_dev(V, delta):
    """Smallest t with exp(-V h(t / V)) <= delta, h(u) = (1 + u) log(1 + u) - u
    (Bennett's inequality for a sum of independent centred terms bounded by
    1 with total variance V)."""
    if V <= 0.0:
        return 0.0
    L = math.log(1.0 / delta)
    hfun = lambda u: (1 + u) * math.log1p(u) - u          # noqa: E731
    lo, hi = 0.0, 1.0
    while V * hfun(hi / V) < L:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if V * hfun(mid / V) < L:
            lo = mid
        else:
            hi = mid
    return hi


def integer_tail(mu, m):
    """Upper bound on P(X >= m) for X a sum of independent Bernoulli terms
    with mean mu, m an integer: min of Markov (mu / m) and the Chernoff bound
    exp(-mu) (e mu / m)^m (valid for m > mu)."""
    if m <= 0:
        return 1.0
    if mu <= 0.0:
        return 0.0
    b = mu / m
    if m > mu:
        b = min(b, math.exp(-mu + m * (1.0 + math.log(mu / m))))
    return min(1.0, b)


def integer_cap(mu, delta):
    """Smallest integer c >= 0 with P(X >= c + 1) <= delta (integer_tail)."""
    c = 0
    while integer_tail(mu, c + 1) > delta:
        c += 1
    return c


class CountNet(nn.Module):

    is_mil = False
    log_key = 'count'

    def __init__(self, conf, device):
        super().__init__()
        self.device, self.conf = device, conf
        self.n_class = int(conf.n_class)
        self.cell = int(conf.get('cell', 8))
        self.k = int(conf.get('win_cells', 8))
        self.halo_cells = int(conf.get('ver_halo_cells', 2))
        S = int(conf.img_size)
        if S % self.cell:
            raise ValueError("img_size must be a multiple of cell")
        self.S, self.G = S, S // self.cell
        if self.G < self.k:
            raise ValueError("image smaller than one window")
        self.T = int(conf.get('n_types', 1))
        self.n_reg = int(conf.get('regions', 1))         # regions per side
        if self.n_reg < 1 or self.G % self.n_reg:
            raise ValueError("regions must divide the cell grid")
        self.R = self.n_reg * self.n_reg
        self.K = self.T * self.R                         # counts, index t * R + r
        ii = np.arange(self.G) * self.n_reg // self.G
        self.reg = (ii[:, None] * self.n_reg + ii[None, :]).astype(np.int64)    # (G, G) region of each cell
        self.register_buffer('reg_onehot', F.one_hot(torch.as_tensor(self.reg.ravel()), self.R).double(),
                             persistent=False)               # (G*G, R)
        self._oh_np = self.reg_onehot.numpy()
        # thresholds fitted by maximum likelihood after each epoch (fit_head),
        # on top of their gradient steps: they move by about lr per Adam step,
        # too slowly to follow the counts (probe-count-v2, 2026-12-17)
        self.head_fit = bool(conf.get('head_fit', False))
        self.alpha = float(conf.get('alpha', 0.01))
        # 'bennett' (continuous deviation of the unread count, both tails) or
        # 'integer': the unread count X is a whole number >= 0, so the grade
        # is fixed if it is the same from X = 0 up to a cap c with
        # P(X >= c + 1) <= alpha / K (design v4 §8b)
        self.stop_rule = str(conf.get('stop_rule', 'bennett'))
        if self.stop_rule not in ('bennett', 'integer'):
            raise ValueError("stop_rule must be 'bennett' or 'integer'")
        # what the stop proves, at inference only (training always uses
        # 'grade'): 'grade', the grade cannot change; 'complete', with
        # probability >= 1 - alpha no lesion is left in the unread cells
        # (the unread count X is a whole number: P(X >= 1) <= integer_tail)
        # empty-image loss (2026-12-18, ddr_count64 diverged: the count had no
        # anchor on real images and grew to thousands): a grade-0 image has no
        # lesion, so its total count X is 0. Under the Poisson model of the
        # count with mean N, -log P(X = 0) = N: the loss adds N (summed over
        # the K counts) for every grade-0 image, with weight 1, nothing to tune.
        self.empty_loss = bool(conf.get('empty_loss', False))
        # the empty-image loss counts from this epoch on (0: from the start)
        self.empty_from_epoch = int(conf.get('empty_from_epoch', 0))
        # training only: read at least this many windows per image before the
        # stop may end the reading (the verifier always gets examples; the
        # stop at inference is unchanged). 0: off. (2026-12-18: on DDR the
        # stop ended reading before any window and the model never recovered)
        self.train_min_windows = int(conf.get('train_min_windows', 0))
        self.stop_target = str(conf.get('stop_target', 'grade'))
        if self.stop_target not in ('grade', 'complete'):
            raise ValueError("stop_target must be 'grade' or 'complete'")
        self.rho = float(conf.get('rho', 0.05))
        self.max_windows = int(conf.get('max_windows', 64) or 0) or None
        # logits = logit_mult x the output layers' raw output (as beta in v3):
        # with Adam each parameter moves by about lr per step, so a logit that
        # starts at log(1 / G^2) (about -8 at 512 px) needs a multiplier to
        # reach a spot's value within a probe's 1500 steps (probe-count, 2026-12-16)
        self.logit_mult = float(conf.get('logit_mult', 1.0))
        # calibration term: 'sum' over the cells (a log-likelihood, design §4)
        # or 'mean' per cell of the image (first probe)
        self.cal_norm = str(conf.get('cal_norm', 'mean'))
        self.enc_chunk = int(conf.get('enc_chunk', 16))
        self.tile_cells = int(conf.get('tile_cells', 32))
        pv = conf.get('pad_value', None) or [0.0] * conf.n_chan_in
        self.register_buffer('pad_val', torch.tensor(pv, dtype=torch.float32), persistent=False)

        # expected number of lesions per image at the start (scanner and
        # verifier): 1 by default; lower values start the background lower, so
        # that empty images can stop early (design v4 §8c)
        self.prior_mass = float(conf.get('prior_mass', 1.0))
        if not 0.0 < self.prior_mass < self.G * self.G:
            raise ValueError("prior_mass must be in (0, cells)")
        b0 = -math.log(self.G * self.G / self.prior_mass - 1.0) / self.logit_mult
        # emptiness gate (design v4 §8c): one more scanner channel z, pooled
        # over the image by log-sum-exp; P(image holds a lesion) =
        # sigmoid(LSE(z) + gate_b); at inference an image with P <= alpha is
        # graded lowest without reading
        self.gate = bool(conf.get('gate', False))
        self.scanner = Scanner(conf.n_chan_in, int(conf.get('scorer_width', 32)),
                               int(conf.get('scorer_depth', 6)), self.cell, self.T + int(self.gate))
        with torch.no_grad():
            self.scanner.out.bias[:self.T].fill_(b0)
            if self.gate:
                self.scanner.out.bias[self.T:].fill_(0.0)
            self.scanner.out.weight.div_(self.logit_mult)   # same function at start for any multiplier
        if self.gate:
            self.gate_b = nn.Parameter(torch.tensor(-math.log(self.G * self.G)))
        self.verifier = Verifier(conf.n_chan_in, bool(conf.get('pretrained', True)), self.T)
        with torch.no_grad():
            self.verifier.out.bias.fill_(b0)
            self.verifier.out.weight.div_(self.logit_mult)
        # severity phi_t(N) = u N + v log(1 + N) + r (1 - exp(-N)), via softplus
        self.phi_raw = nn.Parameter(torch.zeros(self.T, 3))
        # saturation rate s of the last term, r (1 - exp(-s N)), s = softplus,
        # 1 at the start: with s large a region counts as "holds lesions or
        # not" (quadrant rules); with s = 1 alone, 3 lesions in 2 regions and
        # 1 in 3 regions give the same severity
        self.phi_rate = nn.Parameter(torch.full((self.T,), math.log(math.e - 1.0)))
        # thresholds theta_0 < theta_1 < ...: theta_0 + cumulative softplus
        self.theta0 = nn.Parameter(torch.tensor(0.5))
        self.dtheta = nn.Parameter(torch.zeros(self.n_class - 2))
        self._gen = torch.Generator().manual_seed(int(conf.get('seed', 0)))
        self._log, self.last = [], []
        self._fit = []                                  # (N, label) of the training images, for fit_head
        self.to(device)

    # -------------------------------------------------------------- plumbing
    def train(self, mode=True):
        super().train(mode)
        for m in self.verifier.modules():           # running statistics, always
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        return self

    def reseed(self, seed):
        self._gen.manual_seed(int(seed))

    def set_epoch(self, ep):
        self._epoch = int(ep)

    def crop(self, img, y0, x0, h, w):
        C, H, W = img.shape
        out = self.pad_val.to(self.device, img.dtype).view(C, 1, 1).expand(C, h, w).clone()
        ya, yb, xa, xb = max(y0, 0), min(y0 + h, H), max(x0, 0), min(x0 + w, W)
        if ya < yb and xa < xb:
            out[:, ya - y0:yb - y0, xa - x0:xb - x0] = img[:, ya:yb, xa:xb].to(self.device)
        return out

    # ------------------------------------------------------------- scanner
    def scan_tile(self, img, r0, r1, c0, c1):
        """(T [+ 1], r1 - r0, c1 - c0) scanner logits of the cells of a tile
        (the last channel is the gate's z if the gate is on)."""
        cs, h = self.cell, self.scanner.halo_px
        x = self.crop(img, r0 * cs - h, c0 * cs - h, (r1 - r0) * cs + 2 * h, (c1 - c0) * cs + 2 * h)
        return self.logit_mult * self.scanner(x.unsqueeze(0))[0]

    def prior_tile(self, img, r0, r1, c0, c1):
        """(T, r1 - r0, c1 - c0) prior probabilities of the cells of a tile."""
        return torch.sigmoid(self.scan_tile(img, r0, r1, c0, c1)[:self.T])

    def scan(self, img):
        """Prior (T, G, G) and, with the gate, the log-sum-exp of z over the image."""
        out = torch.empty(self.T, self.G, self.G, device=self.device, dtype=img.dtype)
        lses = []
        for r0, r1, c0, c1 in self.tiles():
            z = self.scan_tile(img, r0, r1, c0, c1)
            out[:, r0:r1, c0:c1] = torch.sigmoid(z[:self.T])
            if self.gate:
                lses.append(torch.logsumexp(z[self.T].flatten(), 0))
        lse = torch.logsumexp(torch.stack(lses), 0) if self.gate else None
        return out, lse

    def tiles(self):
        t, G = self.tile_cells, self.G
        return [(r0, min(r0 + t, G), c0, min(c0 + t, G)) for r0 in range(0, G, t) for c0 in range(0, G, t)]

    def prior(self, img):
        out = torch.empty(self.T, self.G, self.G, device=self.device, dtype=img.dtype)
        for r0, r1, c0, c1 in self.tiles():
            out[:, r0:r1, c0:c1] = self.prior_tile(img, r0, r1, c0, c1)
        return out

    # ------------------------------------------------------------ verifier
    def verify(self, img, win_rc):
        """(n, T, k, k) posterior probabilities of the cells of windows whose
        top-left cells are win_rc (n, 2); each window read with a halo."""
        cs, k, hc = self.cell, self.k, self.halo_cells
        side = (k + 2 * hc) * cs
        # the trunk's output o is centred on input pixel 8 o (padding of its
        # stride-2 layers): shift the crop by half a cell so that it is
        # centred on the cell (test Q9)
        o = cs // 2
        x = torch.stack([self.crop(img, (r - hc) * cs + o, (c - hc) * cs + o, side, side) for r, c in win_rc])
        q = torch.sigmoid(self.logit_mult * self.verifier(x))
        return q[:, :, hc:hc + k, hc:hc + k]

    # ---------------------------------------------------------------- head
    def phi_params(self):
        """(K, 4): u, v, r, s of each count (a type's values repeated over its regions)."""
        P = torch.cat([F.softplus(self.phi_raw), F.softplus(self.phi_rate).unsqueeze(1)], 1)
        return P.repeat_interleave(self.R, 0)

    def head_parameters(self):
        return [self.phi_raw, self.phi_rate, self.theta0, self.dtheta]

    def severity(self, N):
        """h from counts N (..., K)."""
        uvr = self.phi_params().to(N)                    # device and dtype of N (the stop works on the CPU)
        return (uvr[:, 0] * N + uvr[:, 1] * torch.log1p(N)
                + uvr[:, 2] * (1 - torch.exp(-uvr[:, 3] * N))).sum(-1)

    def region_sum(self, x):
        """(T, G, G) numpy -> (K,) sums over the cells of each region."""
        return (x.reshape(self.T, -1) @ self._oh_np).reshape(-1)

    def cell_values(self, v):
        """(K,) per count -> (T, G, G): the value of each cell's count."""
        return np.asarray(v).reshape(self.T, self.R)[:, self.reg]

    def fit_head(self, iters=100):
        """Fit the thresholds to the severities of the training images seen
        since the last call, by maximum likelihood (L-BFGS), phi and the
        networks fixed. Only the thresholds: fitting phi too, on counts that
        do not yet separate the grades (early epochs), sets phi to about 0,
        the severity becomes constant, dL/dN vanishes and the networks stop
        learning (CPU check, 2026-12-17). Since h is increasing in N, any cut
        points on the count are reachable by the thresholds alone."""
        if not self._fit:
            return None
        N = torch.as_tensor(np.stack([f[0] for f in self._fit]), dtype=torch.float64, device=self.device)
        y = torch.as_tensor([f[1] for f in self._fit], device=self.device)
        self._fit = []
        ps = [self.theta0, self.dtheta]
        with torch.no_grad():
            h = self.severity(N)
        opt = torch.optim.LBFGS(ps, lr=1.0, max_iter=iters, line_search_fn='strong_wolfe')

        def closure():
            opt.zero_grad()
            nll = -self.log_probs(h)[torch.arange(len(y), device=N.device), y].mean()
            nll.backward()
            return nll
        nll = float(opt.step(closure))
        for q in ps:
            q.grad = None
        return nll

    def slopes(self, N):
        uvr = self.phi_params().detach().double().cpu().numpy()
        N = np.asarray(N, float)
        return uvr[:, 0] + uvr[:, 1] / (1 + N) + uvr[:, 2] * uvr[:, 3] * np.exp(-uvr[:, 3] * N)

    def thetas(self):
        return torch.cat([self.theta0.view(1), self.theta0 + torch.cumsum(F.softplus(self.dtheta), 0)])

    def log_probs(self, h):
        """log P(grade = g | h), (..., C)."""
        th = self.thetas().to(h)
        Fc = torch.sigmoid(th - h.unsqueeze(-1))             # P(grade <= g), g < C - 1
        one = torch.ones_like(Fc[..., :1])
        zero = torch.zeros_like(Fc[..., :1])
        P = torch.cat([Fc, one], -1) - torch.cat([zero, Fc], -1)
        return torch.log(P.clamp_min(1e-12))

    @torch.no_grad()
    def grade_of(self, h):
        return int(self.log_probs(torch.as_tensor(float(h), dtype=torch.float64)).argmax())

    # ------------------------------------------------------------ selection
    def plan(self, p):
        """Windows in read order from the prior p (T, G, G) numpy: centred on
        the uncovered cell of largest value of information. Returns
        (win_rc (W, 2), cells (list of (n_i, 2) arrays newly covered))."""
        T, G, k = self.T, self.G, self.k
        w = self.cell_values(self.slopes(self.region_sum(p)))       # (T, G, G)
        voi = (w * p * (1 - p)).sum(0)
        covered = np.zeros((G, G), bool)
        win_rc, cells = [], []
        limit = self.max_windows or G * G
        v = voi.copy()
        while len(win_rc) < limit:
            i = int(np.argmax(v))
            if v.flat[i] <= 0.0:
                break
            r, c = divmod(i, G)
            r0, c0 = min(max(r - k // 2, 0), G - k), min(max(c - k // 2, 0), G - k)
            blk = ~covered[r0:r0 + k, c0:c0 + k]
            rr, cc = np.nonzero(blk)
            cells.append(np.stack([rr + r0, cc + c0], 1))
            covered[r0:r0 + k, c0:c0 + k] = True
            v[r0:r0 + k, c0:c0 + k] = -1.0
            win_rc.append((r0, c0))
        return np.array(win_rc, np.int64).reshape(-1, 2), cells

    def stop_ok(self, N, Vt, mu_un):
        """True when, with probability >= 1 - alpha under the scanner, the
        unread cells cannot change the grade. N (K,) current counts, Vt (K,)
        variance of the unread cells, mu_un (K,) their prior mass."""
        K = len(N)
        if self.stop_target == 'complete' and not self.training:
            return integer_tail(float(np.sum(mu_un)), 1) <= self.alpha
        if self.stop_rule == 'integer':
            # read part N - mu_un is known; the unread part X_k is a whole
            # number in [0, c_k] with probability >= 1 - alpha / K each
            known = np.asarray(N, float) - np.asarray(mu_un, float)
            cap = np.array([integer_cap(float(m), self.alpha / K) for m in mu_un], float)
            lo = known
            hi = np.maximum(known + cap, np.asarray(N, float))      # the reported grade uses N
            with torch.no_grad():
                gl = self.grade_of(float(self.severity(torch.as_tensor(lo, dtype=torch.float64))))
                gh = self.grade_of(float(self.severity(torch.as_tensor(hi, dtype=torch.float64))))
            return gl == gh
        d = self.alpha / (2 * K)
        lo, hi = np.empty(K), np.empty(K)
        for t in range(K):
            dev = bennett_dev(float(Vt[t]), d)
            lo[t] = max(N[t] - dev, N[t] - mu_un[t])
            hi[t] = N[t] + dev
        with torch.no_grad():
            hl = float(self.severity(torch.as_tensor(lo, dtype=torch.float64)))
            hh = float(self.severity(torch.as_tensor(hi, dtype=torch.float64)))
        return self.grade_of(hl) == self.grade_of(hh)

    @torch.no_grad()
    def select(self, img, read_all=False):
        """Pass 1: prior, read order, reads (verifier) until the stop, extra
        random reads in training. Returns a record with numpy arrays."""
        T, G, k = self.T, self.G, self.k
        pt, lse = self.scan(img)
        p = pt.double().cpu().numpy()                                 # (T, G, G)
        lse = float(lse) if lse is not None else None
        e = 1.0 / (1.0 + math.exp(-(lse + float(self.gate_b)))) if self.gate else None
        gated = (self.gate and not self.training and not read_all and e <= self.alpha)
        if read_all:
            win_rc = np.array([(r, c) for r in range(0, G, k) for c in range(0, G, k)], np.int64)
            win_rc = np.minimum(win_rc, G - k)
            cov = np.zeros((G, G), bool)
            cells = []
            for r, c in win_rc:
                blk = ~cov[r:r + k, c:c + k]
                rr, cc = np.nonzero(blk)
                cells.append(np.stack([rr + r, cc + c], 1))
                cov[r:r + k, c:c + k] = True
        else:
            win_rc, cells = self.plan(p)
        q = np.zeros_like(p)
        read = np.zeros((G, G), bool)
        pv = p * (1 - p)
        N = self.region_sum(p)
        Vt = self.region_sum(pv)
        mu = N.copy()
        R = self.R
        n_read, stopped = len(win_rc), read_all
        floor = self.train_min_windows if self.training else 0
        if gated or (not read_all and floor == 0 and self.stop_ok(N, Vt, mu)):
            n_read, stopped = 0, True
        j = 0
        while j < n_read:
            chunk = win_rc[j:j + self.enc_chunk]
            qc = self.verify(img, chunk).double().cpu().numpy()          # (n, T, k, k)
            hit = None
            for m, (r, c) in enumerate(chunk):
                ce = cells[j + m]
                if len(ce):
                    q[:, ce[:, 0], ce[:, 1]] = qc[m][:, ce[:, 0] - r, ce[:, 1] - c]
                    pc = p[:, ce[:, 0], ce[:, 1]]
                    idx = (np.arange(T)[:, None] * R + self.reg[ce[:, 0], ce[:, 1]][None]).ravel()
                    np.add.at(N, idx, (q[:, ce[:, 0], ce[:, 1]] - pc).ravel())
                    np.add.at(Vt, idx, -(pc * (1 - pc)).ravel())
                    np.add.at(mu, idx, -pc.ravel())
                if not read_all and j + m + 1 >= floor and \
                        self.stop_ok(N, np.maximum(Vt, 0), np.maximum(mu, 0)):
                    hit = j + m + 1
                    break
            if hit is not None:
                n_read, stopped = hit, True
                break
            j += len(chunk)
        # only the windows actually used count; drop cells of windows past the stop
        win_rc, cells = win_rc[:n_read], cells[:n_read]
        read[:] = False
        for ce in cells:
            if len(ce):
                read[ce[:, 0], ce[:, 1]] = True
        capped = (not stopped) and not read_all and self.max_windows is not None \
            and len(win_rc) >= self.max_windows
        # calibration reads (training only): aligned blocks not yet covered, each with prob rho
        cal_rc, cal_cells = [], []
        if self.training and self.rho > 0:
            for r in range(0, G, k):
                for c in range(0, G, k):
                    r0, c0 = min(r, G - k), min(c, G - k)
                    if float(torch.rand((), generator=self._gen)) < self.rho:
                        blk = ~read[r0:r0 + k, c0:c0 + k]
                        if blk.any():
                            rr, cc = np.nonzero(blk)
                            cal_rc.append((r0, c0))
                            cal_cells.append(np.stack([rr + r0, cc + c0], 1))
                            read[r0:r0 + k, c0:c0 + k] = True
            if cal_rc:
                qc = torch.cat([self.verify(img, np.array(cal_rc[s:s + self.enc_chunk]))
                                for s in range(0, len(cal_rc), self.enc_chunk)]).double().cpu().numpy()
                for m, (r, c) in enumerate(cal_rc):
                    ce = cal_cells[m]
                    q[:, ce[:, 0], ce[:, 1]] = qc[m][:, ce[:, 0] - r, ce[:, 1] - c]
        all_rc = np.array(list(map(tuple, win_rc)) + cal_rc, np.int64).reshape(-1, 2)
        all_cells = list(cells) + cal_cells
        wcal = np.zeros((G, G))                      # Horvitz-Thompson weights of the calibration term
        for ce in cells:
            if len(ce):
                wcal[ce[:, 0], ce[:, 1]] = 1.0
        for ce in cal_cells:
            wcal[ce[:, 0], ce[:, 1]] = 1.0 / self.rho
        Nfin = self.region_sum(np.where(read[None], q, p))
        sel = SimpleNamespace(p=p, q=q, read=read, win_rc=all_rc, cells=all_cells,
                              n_order=len(win_rc), n_cal=len(cal_rc), N=Nfin, wcal=wcal / (G * G if self.cal_norm == 'mean' else 1.0),
                              capped=capped, gate_lse=lse, gate_e=e, gated=gated)
        if self.training:
            self._log.append({'windows': len(win_rc), 'cal': len(cal_rc), 'capped': float(capped),
                              'N': float(Nfin.sum())})
        return sel

    # ------------------------------------------------------------ forward
    def counts_graph(self, img, sel):
        """N (T,) and the calibration term, one graph (reference)."""
        p = self.prior(img)                                           # (T, G, G), grad
        rd = torch.as_tensor(sel.read, device=self.device)
        oh = self.reg_onehot.to(p.dtype)
        N = (torch.where(rd.unsqueeze(0), torch.zeros_like(p), p).flatten(1) @ oh).flatten()
        cal = p.new_zeros(())
        if len(sel.win_rc):
            q = torch.cat([self.verify(img, sel.win_rc[s:s + self.enc_chunk])
                           for s in range(0, len(sel.win_rc), self.enc_chunk)])
            for m, (r, c) in enumerate(sel.win_rc):
                ce = sel.cells[m]
                if len(ce):
                    qq = q[m][:, ce[:, 0] - r, ce[:, 1] - c]
                    pp = p[:, ce[:, 0], ce[:, 1]]
                    N = N + (qq @ oh[ce[:, 0] * self.G + ce[:, 1]]).flatten()
                    w = torch.as_tensor(sel.wcal[ce[:, 0], ce[:, 1]], device=self.device, dtype=p.dtype)
                    cal = cal + (w * F.binary_cross_entropy(pp, qq.detach(), reduction='none')).sum()
        return N, cal

    def loss_reference(self, imgs, labels, sels):
        """Whole-graph loss (tests): mean over the batch of NLL + calibration."""
        tot = 0.0
        for x, y, s in zip(imgs, labels, sels):
            N, cal = self.counts_graph(x, s)
            tot = tot + (-self.log_probs(self.severity(N))[int(y)] + cal)
            if self.empty_loss and int(y) == 0 and getattr(self, '_epoch', 0) >= self.empty_from_epoch:
                tot = tot + N.sum()
            if self.gate:
                z = self.scan_tile(x, 0, self.G, 0, self.G)[self.T]
                lg = torch.logsumexp(z.flatten(), 0) + self.gate_b
                tot = tot + F.binary_cross_entropy_with_logits(lg, torch.tensor(float(int(y) > 0), dtype=lg.dtype))
        return tot / len(imgs)

    def step(self, imgs, labels, criterion=None, train=True):
        """One batch. Pass 1 (no gradient): selection and counts; the head's
        loss with N as a leaf gives dL/dN. Pass 2: tile by tile (scanner) and
        chunk by chunk (verifier). Returns (log-probabilities, loss), detached."""
        sels = [self.select(x) for x in imgs]
        Ns = torch.as_tensor(np.stack([s.N for s in sels]), device=self.device, dtype=torch.float64)
        self.last = sels
        if not train:
            with torch.no_grad():
                lp = self.log_probs(self.severity(Ns))
                for i, s in enumerate(sels):
                    if s.gated:                         # gated as empty: the lowest grade
                        lp[i] = -1e9
                        lp[i, 0] = 0.0
                return lp.float(), -lp[torch.arange(len(imgs), device=lp.device), labels.to(lp.device)].mean()
        if self.head_fit:
            self._fit += [(n, int(y)) for n, y in zip(Ns.cpu().numpy(), labels)]
        Nl = Ns.clone().requires_grad_(True)
        lp = self.log_probs(self.severity(Nl))
        B = len(imgs)
        nll = -lp[torch.arange(B, device=lp.device), labels.to(lp.device)].mean()
        if self.empty_loss and getattr(self, '_epoch', 0) >= self.empty_from_epoch:   # -log P(no lesion) = N, grade 0
            empty = (labels.to(self.device) == 0).double()
            nll = nll + (empty * Nl.sum(1)).mean()
        gate_loss = 0.0
        if self.gate:                                   # the gate's LSE as a leaf, as N
            Ll = torch.tensor([s.gate_lse for s in sels], device=self.device, dtype=torch.float64,
                              requires_grad=True)
            tgt = (labels.to(self.device) > 0).double()
            gate_loss = F.binary_cross_entropy_with_logits(Ll + self.gate_b.double(), tgt)
            (nll + gate_loss).backward()
            gL = Ll.grad.detach()
        else:
            nll.backward()                              # head parameters and dL/dN
        gN = Nl.grad.detach()                           # (B, K)
        cal_tot = 0.0
        for i, (x, s, g) in enumerate(zip(imgs, sels, gN)):
            g = torch.as_tensor(self.cell_values(g.cpu().numpy()), device=self.device, dtype=x.dtype)  # (T, G, G)
            rd = torch.as_tensor(s.read, device=self.device)
            wc = torch.as_tensor(s.wcal, device=self.device, dtype=x.dtype)
            qd = torch.as_tensor(s.q, device=self.device, dtype=x.dtype)
            for r0, r1, c0, c1 in self.tiles():
                zt = self.scan_tile(x, r0, r1, c0, c1)
                pt = torch.sigmoid(zt[:self.T])
                rt = rd[r0:r1, c0:c1].unsqueeze(0)
                sur = (g[:, r0:r1, c0:c1] * torch.where(rt, torch.zeros_like(pt), pt)).sum()
                if self.gate:                           # d LSE / d z = softmax of z over the image
                    zg = zt[self.T]
                    w = torch.exp(zg.detach() - s.gate_lse)
                    sur = sur + float(gL[i]) * (w * zg).sum()
                if bool(rt.any()):
                    bce = F.binary_cross_entropy(pt, qd[:, r0:r1, c0:c1], reduction='none')
                    calt = (wc[r0:r1, c0:c1].unsqueeze(0) * torch.where(rt, bce, torch.zeros_like(bce))).sum()
                    cal_tot += float(calt.detach())
                    sur = sur + calt / B
                sur.backward()
            for st in range(0, len(s.win_rc), self.enc_chunk):
                rc = s.win_rc[st:st + self.enc_chunk]
                qc = self.verify(x, rc)
                sur = 0.0
                for m, (r, c) in enumerate(rc):
                    ce = s.cells[st + m]
                    if len(ce):
                        sur = sur + (g[:, ce[:, 0], ce[:, 1]] * qc[m][:, ce[:, 0] - r, ce[:, 1] - c]).sum()
                if torch.is_tensor(sur):
                    sur.backward()
        loss = float(nll.detach()) + float(gate_loss) + cal_tot / B
        return lp.detach().float(), torch.tensor(loss, dtype=torch.float64)

    @torch.no_grad()
    def predict(self, img, read_all=False):
        """(grade, record) of one image with the stop (or reading everything)."""
        s = self.select(img, read_all=read_all)
        if s.gated:
            return 0, s
        h = float(self.severity(torch.as_tensor(s.N, dtype=torch.float64)))
        return self.grade_of(h), s

    # ------------------------------------------------- what the suite calls
    def optim_groups(self, conf):
        """AdamW parameter groups: the head (phi, thresholds) learns
        head_lr_mult times faster, without weight decay (probe-count-v3: the
        thresholds otherwise move too slowly to follow the counts)."""
        hm = float(conf.get('head_lr_mult', 1.0))
        head = set(map(id, self.head_parameters()))
        rest = [p for p in self.parameters() if id(p) not in head]
        if hm == 1.0:
            return [{'params': rest + list(self.head_parameters()), 'lr_mult': 1.0}]
        return [{'params': rest, 'lr_mult': 1.0},
                {'params': list(self.head_parameters()), 'lr_mult': hm, 'weight_decay': 0.0}]

    @torch.no_grad()
    def forward(self, imgs):
        """(B, n_class) log-probabilities with the stop, as in evaluation."""
        out = []
        for x in imgs:
            s = self.select(x)
            if s.gated:
                lp = torch.full((self.n_class,), -1e9, dtype=torch.float64)
                lp[0] = 0.0
            else:
                lp = self.log_probs(self.severity(torch.as_tensor(s.N, dtype=torch.float64).unsqueeze(0)))[0].cpu()
            out.append(lp)
        return torch.stack(out).float().to(self.device)

    def cell_count_map(self, s):
        """(G, G) each cell's part of the count: verifier where read, scanner elsewhere."""
        return np.where(s.read[None], s.q, s.p).sum(0)

    def record_row(self, s):
        """What the evaluation saves for one image (fixed shapes): windows read
        (max_windows rows, top-left px, -1 padding), the count confirmed in
        each, the cell map, and a summary."""
        M = self.max_windows or (self.G - self.k + 1) ** 2       # windows may overlap
        coords = -np.ones((M, 3), np.int64)
        w = s.win_rc[:min(s.n_order, M)]
        coords[:len(w), 0] = 0
        coords[:len(w), 1:] = w * self.cell
        weights = np.zeros(M, np.float32)
        for j in range(len(w)):
            ce = s.cells[j]
            if len(ce):
                weights[j] = float(s.q[:, ce[:, 0], ce[:, 1]].sum())
        return {'coords': coords, 'weights': weights,
                'map': self.cell_count_map(s).astype(np.float32).ravel(),
                'support': {'windows': int(s.n_order), 'N': float(np.sum(s.N)),
                            'prior_mass': float(s.p.sum()), 'gated': bool(s.gated),
                            'capped': bool(s.capped)}}

    @torch.no_grad()
    def explain(self, img):
        """(S, S) map in [0, 1] of each cell's part of the count (verifier
        where read, scanner elsewhere), and the grade explained."""
        g, s = self.predict(img)
        m = self.cell_count_map(s).astype(np.float32)
        canvas = np.kron(m, np.ones((self.cell, self.cell), np.float32))[:self.S, :self.S]
        top = canvas.max()
        return (canvas / top if top > 0 else canvas), int(g)

    def pop_log(self):
        L, self._log = self._log, []
        if not L:
            return {}
        a = {k: np.array([d[k] for d in L], float) for k in L[0]}
        return {'windows_mean': float(a['windows'].mean()), 'windows_max': int(a['windows'].max()),
                'cal_windows_mean': float(a['cal'].mean()), 'capped_images': int(a['capped'].sum()),
                'N_mean': float(a['N'].mean()), 'n_images': len(L)}
