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
4. Count N_t = sum_read q + sum_unread p; severity h = sum_t phi_t(N_t),
   phi_t(N) = u N + v log(1 + N) + r (1 - exp(-N)), u, v, r >= 0; grade by
   the cumulative link P(grade <= g) = sigmoid(theta_g - h), theta increasing.
5. Stop: under the scanner, the unread cells add independent Bernoulli(p)
   terms. Bennett's inequality (|X - p| <= 1) bounds each type's deviation
   with probability 1 - alpha / (2T) per tail; since h is increasing in every
   N_t, the grade is fixed when it is the same at both ends of the h range.
   Reading stops at the first window after which this holds (or at the time
   guard max_windows, logged).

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
        self.alpha = float(conf.get('alpha', 0.01))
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

        self.scanner = Scanner(conf.n_chan_in, int(conf.get('scorer_width', 32)),
                               int(conf.get('scorer_depth', 6)), self.cell, self.T)
        with torch.no_grad():                   # prior: one lesion per image on average
            self.scanner.out.bias.fill_(-math.log(self.G * self.G - 1.0) / self.logit_mult)
            self.scanner.out.weight.div_(self.logit_mult)   # same function at start for any multiplier
        self.verifier = Verifier(conf.n_chan_in, bool(conf.get('pretrained', True)), self.T)
        with torch.no_grad():
            self.verifier.out.bias.fill_(-math.log(self.G * self.G - 1.0) / self.logit_mult)
            self.verifier.out.weight.div_(self.logit_mult)
        # severity phi_t(N) = u N + v log(1 + N) + r (1 - exp(-N)), via softplus
        self.phi_raw = nn.Parameter(torch.zeros(self.T, 3))
        # thresholds theta_0 < theta_1 < ...: theta_0 + cumulative softplus
        self.theta0 = nn.Parameter(torch.tensor(0.5))
        self.dtheta = nn.Parameter(torch.zeros(self.n_class - 2))
        self._gen = torch.Generator().manual_seed(int(conf.get('seed', 0)))
        self._log, self.last = [], []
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
    def prior_tile(self, img, r0, r1, c0, c1):
        """(T, r1 - r0, c1 - c0) prior probabilities of the cells of a tile."""
        cs, h = self.cell, self.scanner.halo_px
        x = self.crop(img, r0 * cs - h, c0 * cs - h, (r1 - r0) * cs + 2 * h, (c1 - c0) * cs + 2 * h)
        return torch.sigmoid(self.logit_mult * self.scanner(x.unsqueeze(0))[0])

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
        return F.softplus(self.phi_raw)                  # (T, 3): u, v, r

    def severity(self, N):
        """h from counts N (..., T)."""
        uvr = self.phi_params().to(N)                    # device and dtype of N (the stop works on the CPU)
        return (uvr[:, 0] * N + uvr[:, 1] * torch.log1p(N) + uvr[:, 2] * (1 - torch.exp(-N))).sum(-1)

    def slopes(self, N):
        uvr = self.phi_params().detach().double().cpu().numpy()
        N = np.asarray(N, float)
        return uvr[:, 0] + uvr[:, 1] / (1 + N) + uvr[:, 2] * np.exp(-N)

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
        N0 = p.reshape(T, -1).sum(1)
        w = self.slopes(N0)
        voi = (w[:, None, None] * p * (1 - p)).sum(0)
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
        unread cells cannot change the grade. N (T,) current count, Vt (T,)
        variance of the unread cells, mu_un (T,) their prior mass."""
        d = self.alpha / (2 * self.T)
        lo, hi = np.empty(self.T), np.empty(self.T)
        for t in range(self.T):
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
        p = self.prior(img).double().cpu().numpy()                    # (T, G, G)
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
        N = p.reshape(T, -1).sum(1)
        Vt = pv.reshape(T, -1).sum(1)
        mu = N.copy()
        n_read, stopped = len(win_rc), read_all
        if not read_all and self.stop_ok(N, Vt, mu):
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
                    N += q[:, ce[:, 0], ce[:, 1]].sum(1) - pc.sum(1)
                    Vt -= (pc * (1 - pc)).sum(1)
                    mu -= pc.sum(1)
                if not read_all and self.stop_ok(N, np.maximum(Vt, 0), np.maximum(mu, 0)):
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
        Nfin = np.where(read[None], q, p).reshape(T, -1).sum(1)
        sel = SimpleNamespace(p=p, q=q, read=read, win_rc=all_rc, cells=all_cells,
                              n_order=len(win_rc), n_cal=len(cal_rc), N=Nfin, wcal=wcal / (G * G if self.cal_norm == 'mean' else 1.0),
                              capped=capped)
        if self.training:
            self._log.append({'windows': len(win_rc), 'cal': len(cal_rc), 'capped': float(capped),
                              'N': float(Nfin.sum())})
        return sel

    # ------------------------------------------------------------ forward
    def counts_graph(self, img, sel):
        """N (T,) and the calibration term, one graph (reference)."""
        p = self.prior(img)                                           # (T, G, G), grad
        rd = torch.as_tensor(sel.read, device=self.device)
        N = torch.where(rd.unsqueeze(0), torch.zeros_like(p), p).flatten(1).sum(1)
        cal = p.new_zeros(())
        if len(sel.win_rc):
            q = torch.cat([self.verify(img, sel.win_rc[s:s + self.enc_chunk])
                           for s in range(0, len(sel.win_rc), self.enc_chunk)])
            for m, (r, c) in enumerate(sel.win_rc):
                ce = sel.cells[m]
                if len(ce):
                    qq = q[m][:, ce[:, 0] - r, ce[:, 1] - c]
                    pp = p[:, ce[:, 0], ce[:, 1]]
                    N = N + qq.sum(1)
                    w = torch.as_tensor(sel.wcal[ce[:, 0], ce[:, 1]], device=self.device, dtype=p.dtype)
                    cal = cal + (w * F.binary_cross_entropy(pp, qq.detach(), reduction='none')).sum()
        return N, cal

    def loss_reference(self, imgs, labels, sels):
        """Whole-graph loss (tests): mean over the batch of NLL + calibration."""
        tot = 0.0
        for x, y, s in zip(imgs, labels, sels):
            N, cal = self.counts_graph(x, s)
            tot = tot + (-self.log_probs(self.severity(N))[int(y)] + cal)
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
                return lp.float(), -lp[torch.arange(len(imgs), device=lp.device), labels.to(lp.device)].mean()
        Nl = Ns.clone().requires_grad_(True)
        lp = self.log_probs(self.severity(Nl))
        B = len(imgs)
        nll = -lp[torch.arange(B, device=lp.device), labels.to(lp.device)].mean()
        nll.backward()                                  # head parameters and dL/dN
        gN = Nl.grad.detach()                           # (B, T)
        cal_tot = 0.0
        for x, s, g in zip(imgs, sels, gN):
            g = g.to(x.dtype)
            rd = torch.as_tensor(s.read, device=self.device)
            wc = torch.as_tensor(s.wcal, device=self.device, dtype=x.dtype)
            qd = torch.as_tensor(s.q, device=self.device, dtype=x.dtype)
            for r0, r1, c0, c1 in self.tiles():
                pt = self.prior_tile(x, r0, r1, c0, c1)
                rt = rd[r0:r1, c0:c1].unsqueeze(0)
                sur = (g.view(-1, 1, 1) * torch.where(rt, torch.zeros_like(pt), pt)).sum()
                if bool(rt.any()):
                    bce = F.binary_cross_entropy(pt, qd[:, r0:r1, c0:c1], reduction='none')
                    calt = (wc[r0:r1, c0:c1].unsqueeze(0) * torch.where(rt, bce, torch.zeros_like(bce))).sum()
                    cal_tot += float(calt)
                    sur = sur + calt / B
                sur.backward()
            for st in range(0, len(s.win_rc), self.enc_chunk):
                rc = s.win_rc[st:st + self.enc_chunk]
                qc = self.verify(x, rc)
                sur = 0.0
                for m, (r, c) in enumerate(rc):
                    ce = s.cells[st + m]
                    if len(ce):
                        sur = sur + (g.view(-1, 1) * qc[m][:, ce[:, 0] - r, ce[:, 1] - c]).sum()
                if torch.is_tensor(sur):
                    sur.backward()
        loss = float(nll) + cal_tot / B
        return lp.detach().float(), torch.tensor(loss, dtype=torch.float64)

    @torch.no_grad()
    def predict(self, img, read_all=False):
        """(grade, record) of one image with the stop (or reading everything)."""
        s = self.select(img, read_all=read_all)
        h = float(self.severity(torch.as_tensor(s.N, dtype=torch.float64)))
        return self.grade_of(h), s

    def pop_log(self):
        L, self._log = self._log, []
        if not L:
            return {}
        a = {k: np.array([d[k] for d in L], float) for k in L[0]}
        return {'windows_mean': float(a['windows'].mean()), 'windows_max': int(a['windows'].max()),
                'cal_windows_mean': float(a['cal'].mean()), 'capped_images': int(a['capped'].sum()),
                'N_mean': float(a['N'].mean()), 'n_images': len(L)}
