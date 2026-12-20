"""Analytic descriptors of a fundus patch: colour, contrast, dark and bright
spots at two sizes, edges. Computed, not learned (no gradient), on the patch
as the encoder receives it, and given to the aggregator BESIDE the encoder's
features (design of 2026-12-20, own-work/designs/2026-12-20_indexer-v1b):

    emb_i = projector(encoder(patch_i)) + W_f BN(d(patch_i))

with W_f initialised to zero, so at the start the model is exactly the model
without descriptors. Lesson of design v4 (CountNet): a narrow bottleneck that
must carry everything fails; the descriptors are an extra channel, not a
replacement (concept embedding models keep the embedding next to the
concepts: espinosa2022concept, from memory).

Spot detection by a difference of box filters (a cheap approximation of the
difference of Gaussians / Laplacian of Gaussian blob detector,
lindeberg1998feature, from memory). Red lesions (microaneurysms,
haemorrhages) are dark spots in the green channel; exudates are bright and
yellow. Contrast relative to the local background, so the descriptors do not
depend on the brightness of the photograph.
"""

import torch
import torch.nn.functional as F

NAMES = ('mean_r', 'mean_g', 'mean_b', 'std_g',
         'dark_10', 'dark_25', 'bright_10', 'bright_25',
         'dog_small_min', 'dog_small_max', 'dog_large_min', 'dog_large_max',
         'edges', 'yellow_bright')
N_DESC = len(NAMES)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _box(x, k):
    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


@torch.no_grad()
def patch_descriptors(x):
    """x (n, 3, p, p), ImageNet-normalised RGB -> (n, N_DESC) float32."""
    if x.shape[1] != 3:
        raise ValueError("patch descriptors need RGB patches")
    x = x.float()
    m = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    rgb = (x * s + m).clamp(0, 1)                     # back to [0, 1]
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    eps = 1e-3
    bg = _box(g, 15)                                  # local background of the green channel
    rel = (g - bg) / (bg + eps)                       # contrast relative to it
    bright = (rel > 0.10).float()
    flat = lambda t: t.flatten(1)                     # noqa: E731
    g3, g9, g25 = _box(g, 3), _box(g, 9), _box(g, 25)
    dog_s = (g3 - g9) / (g9 + eps)                    # spots of about 3-9 px
    dog_l = (g9 - g25) / (g25 + eps)                  # spots of about 9-25 px
    gy = g[:, :, 1:, :] - g[:, :, :-1, :]
    gx = g[:, :, :, 1:] - g[:, :, :, :-1]
    edges = (gy.abs().mean((1, 2, 3)) + gx.abs().mean((1, 2, 3))) / (flat(g).mean(1) + eps)
    yellow = ((r + g) / 2 - b)
    yb = (flat(yellow * bright).sum(1) / (flat(bright).sum(1) + 1.0))
    out = torch.stack([
        flat(r).mean(1), flat(g).mean(1), flat(b).mean(1), flat(g).std(1),
        flat((rel < -0.10).float()).mean(1), flat((rel < -0.25).float()).mean(1),
        flat(bright).mean(1), flat((rel > 0.25).float()).mean(1),
        flat(dog_s).amin(1), flat(dog_s).amax(1), flat(dog_l).amin(1), flat(dog_l).amax(1),
        edges, yb], 1)
    return torch.nan_to_num(out, 0.0, 0.0, 0.0)
