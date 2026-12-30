"""GMIC (Shen et al., Medical Image Analysis 2021, arXiv 2002.07613), trained on DDR.

Written from the paper (Sections 2.1-2.3); the official code (nyukat/GMIC,
AGPL-3.0) gives inference only and is not copied. Design and the differences
with the paper: own-work/designs/2026-12-29_gmic-full/design.md.

  global network   ResNet-18 on the whole image -> h_g (512, h, w)
  saliency maps    A = sigmoid(conv1x1(h_g)), one map per grade step (y >= c)
  y_global         mean of the top t share of the cells of each map
  retrieval        K crops, greedy on the sum of min-max normalised maps
                   (window of largest sum, then that window set to 0), no gradient
  local network    ResNet-18 on each crop -> 512 features
  y_local          gated attention MIL over the K crops -> z, sigmoid(W z)
  y_fusion         sigmoid(w [max-pool(h_g), z])   (the prediction)
  loss             BCE(y_global) + BCE(y_local) + BCE(y_fusion) + beta * sum |A|

Ordinal grades: targets are the C - 1 steps 1[y >= c]. The step
probabilities of y_fusion are made monotone (cumulative minimum) and the
grade probabilities are their differences; forward() returns their log, so
softmax and argmax of the suite read them as they are.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


def _resnet18(pretrained, n_chan):
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    if n_chan != 3:
        old = net.conv1
        new = nn.Conv2d(n_chan, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            new.weight.copy_(old.weight.mean(1, keepdim=True).repeat(1, n_chan, 1, 1))
        net.conv1 = new
    return net


def _body(net):
    return nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                         net.layer1, net.layer2, net.layer3, net.layer4)


def top_t_mean(A, t):
    """(B, C, h, w) -> (B, C): mean of the top max(1, round(t * h * w)) cells."""
    flat = A.flatten(2)
    k = max(1, int(round(t * flat.shape[-1])))
    return flat.topk(k, dim=-1).values.mean(-1)


@torch.no_grad()
def retrieve(A, S, crop, K):
    """Greedy retrieval (GMIC Algorithm 1) on the sum of the per-image min-max
    normalised maps, upsampled to the image: K top-left corners (B, K, 2) in
    pixels. Each step takes the crop x crop window of largest sum and sets the
    map to 0 inside it."""
    lo = A.amin((2, 3), keepdim=True)
    hi = A.amax((2, 3), keepdim=True)
    m = ((A - lo) / (hi - lo).clamp_min(1e-12)).sum(1, keepdim=True)
    m = F.interpolate(m.float(), size=(S, S), mode='bilinear', align_corners=False)
    B = A.shape[0]
    out = torch.zeros(B, K, 2, dtype=torch.long, device=A.device)
    for k in range(K):
        win = F.avg_pool2d(m, crop, stride=1)                  # (B, 1, S-crop+1, S-crop+1)
        W = win.shape[-1]
        flat = win.flatten(1).argmax(1)
        r, c = flat // W, flat % W
        out[:, k, 0], out[:, k, 1] = r, c
        for b in range(B):
            m[b, :, r[b]:r[b] + crop, c[b]:c[b] + crop] = 0
    return out


def steps_to_logits(p, eps=1e-6):
    """(B, C-1) probabilities of y >= c -> (B, C) log grade probabilities."""
    p = torch.cummin(p, dim=1).values
    one = torch.ones_like(p[:, :1])
    zero = torch.zeros_like(p[:, :1])
    up = torch.cat([one, p], 1)
    lo = torch.cat([p, zero], 1)
    return torch.log((up - lo).clamp_min(0) + eps)


class GMICNet(nn.Module):
    loading = 'eager'

    def __init__(self, conf, device):
        super().__init__()
        self.device = device
        self.conf = conf
        self.S = int(conf.img_size)
        self.n_class = int(conf.n_class)
        self.n_steps = self.n_class - 1 if self.n_class > 2 else 1
        self.K = int(conf.get('gmic_K', 6))
        self.crop = int(conf.get('gmic_crop', 66))
        self.top_t = float(conf.get('gmic_top_t', 0.02))
        self.beta = float(conf.get('gmic_beta', 10 ** -4.5))
        # 0: the global network reads the whole image (the paper); g > 0: a
        # g x g thumbnail, so the global cost does not grow with the image
        self.global_px = int(conf.get('gmic_global_px', 0) or 0)
        self.M = self.K
        pre = bool(conf.pretrained)
        self.global_net = _body(_resnet18(pre, conf.n_chan_in))
        self.saliency = nn.Conv2d(512, self.n_steps, 1)
        loc = _resnet18(pre, conf.n_chan_in)
        loc.fc = nn.Identity()
        self.local_net = loc
        self.attn_V = nn.Linear(512, 128)
        self.attn_U = nn.Linear(512, 128)
        self.attn_w = nn.Linear(128, 1)
        self.local_cls = nn.Linear(512, self.n_steps, bias=False)
        self.fusion = nn.Linear(1024, self.n_steps)
        self.last_rc = None
        self.last_attn = None
        self.last_maps = None

    # ------------------------------------------------------------------ parts
    def _targets(self, labels):
        if self.n_class == 2:
            return labels.float()[:, None]
        c = torch.arange(1, self.n_class, device=labels.device)
        return (labels[:, None] >= c[None]).float()

    def crops(self, imgs, rc):
        B = imgs.shape[0]
        p = self.crop
        out = [imgs[b, :, r:r + p, c:c + p] for b in range(B) for r, c in rc[b].tolist()]
        return torch.stack(out)                                        # (B*K, C, p, p)

    def global_input(self, imgs):
        g = self.global_px
        if not g or g == imgs.shape[-1]:
            return imgs
        return F.interpolate(imgs, size=(g, g), mode='bilinear', align_corners=False, antialias=True)

    def parts(self, imgs):
        h_g = self.global_net(self.global_input(imgs))                 # (B, 512, h, w)
        A = torch.sigmoid(self.saliency(h_g))                          # (B, C-1, h, w)
        y_g = top_t_mean(A, self.top_t)
        rc = retrieve(A.detach(), imgs.shape[-1], self.crop, self.K)
        h_l = self.local_net(self.crops(imgs, rc)).view(imgs.shape[0], self.K, 512)
        a = self.attn_w(torch.tanh(self.attn_V(h_l)) * torch.sigmoid(self.attn_U(h_l)))
        a = torch.softmax(a.squeeze(-1), dim=1)                        # (B, K)
        z = (a.unsqueeze(-1) * h_l).sum(1)
        y_l = torch.sigmoid(self.local_cls(z))
        y_f = torch.sigmoid(self.fusion(torch.cat([h_g.amax((2, 3)), z], 1)))
        self.last_rc, self.last_attn, self.last_maps = rc, a.detach(), A.detach()
        return dict(A=A, y_g=y_g, y_l=y_l, y_f=y_f)

    def _logits(self, y_f):
        if self.n_class == 2:
            p = y_f[:, 0].clamp(1e-6, 1 - 1e-6)
            return torch.stack([torch.log1p(-p), torch.log(p)], 1)
        return steps_to_logits(y_f)

    def loss(self, out, labels):
        T = self._targets(labels)
        bce = sum(F.binary_cross_entropy(out[k].clamp(1e-6, 1 - 1e-6), T)
                  for k in ('y_g', 'y_l', 'y_f'))
        return bce + self.beta * out['A'].sum((1, 2, 3)).mean()

    # --------------------------------------------------------- what the suite calls
    def forward(self, imgs):
        return self._logits(self.parts(imgs)['y_f'])

    def step(self, imgs, labels, criterion, train):
        with (torch.enable_grad() if train else torch.no_grad()):
            out = self.parts(imgs)
            loss = self.loss(out, labels)
            if train:
                loss.backward()
        return self._logits(out['y_f'].detach()), loss.detach()

    @torch.no_grad()
    def explain(self, img):
        """GMIC's own explanation: the sum of the min-max normalised saliency
        maps, upsampled to the image, in [0, 1]; and the predicted grade."""
        out = self.parts(img.unsqueeze(0))
        A = out['A']
        lo, hi = A.amin((2, 3), keepdim=True), A.amax((2, 3), keepdim=True)
        m = ((A - lo) / (hi - lo).clamp_min(1e-12)).sum(1, keepdim=True)
        m = F.interpolate(m, size=(self.S, self.S), mode='bilinear', align_corners=False)[0, 0]
        m = m / m.max().clamp_min(1e-12)
        c = int(self._logits(out['y_f'])[0].argmax())
        return m.cpu().numpy(), c

    def coords_rows(self):
        """Per image of the last batch: (K, 3) rows (scale 0, top-left row, col)."""
        rc = self.last_rc.cpu()
        z = torch.zeros(rc.shape[0], rc.shape[1], 1, dtype=torch.long)
        return torch.cat([z, rc], 2).numpy(), self.last_attn.float().cpu().numpy()
