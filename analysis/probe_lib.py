"""Helpers of the design probes (2026-12-12): geometry and statistics only.

numpy and scikit-learn only, so every function is tested on a laptop
(tests/test_probe_lib.py). The probes themselves (probe_*.py) use torch and
the ips_suite package.

Conventions: a position is the TOP-LEFT corner (row, col) of a p x p patch in
an S x S image, as in ips_suite.data.tiling. Two positions are "separated" when
their patches overlap by less than half a side in each direction:
max(|dr|, |dc|) >= sep.
"""
import numpy as np
from sklearn.metrics import cohen_kappa_score


def integral(mask):
    """Integral image with a zero first row and column (int64)."""
    ii = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), np.int64)
    ii[1:, 1:] = mask.astype(np.int64).cumsum(0).cumsum(1)
    return ii


def box_sums(ii, rows, cols, p):
    """Sum of the mask in the p x p boxes at (rows, cols); outside counts 0."""
    H, W = ii.shape[0] - 1, ii.shape[1] - 1
    r = np.clip(np.asarray(rows), 0, H)
    c = np.clip(np.asarray(cols), 0, W)
    r2, c2 = np.clip(r + p, 0, H), np.clip(c + p, 0, W)
    return ii[r2, c2] - ii[r, c2] - ii[r2, c] + ii[r, c]


def grid_positions(S, p):
    """Top-left corners of the padded grid of ips_suite.data.tiling.TileSpec."""
    k = -(-S // p)
    r, c = np.divmod(np.arange(k * k), k)
    return np.stack([r * p, c * p], 1)


def dense_positions(S, p, stride):
    """Top-left corners every `stride` px, patches fully inside the image."""
    v = np.arange(0, S - p + 1, stride)
    rr, cc = np.meshgrid(v, v, indexing='ij')
    return np.stack([rr.ravel(), cc.ravel()], 1)


def greedy_separated(positions, scores, k, sep):
    """Indices of up to k positions, best score first, each at Chebyshev
    distance >= sep from those already kept. Ties: lowest index first."""
    order = np.lexsort((np.arange(len(scores)), -np.asarray(scores, float)))
    kept = []
    for i in order:
        if len(kept) == k:
            break
        if kept:
            d = np.abs(positions[kept] - positions[i]).max(1)
            if d.min() < sep:
                continue
        kept.append(int(i))
    return np.asarray(kept, np.int64)


def oracle_positions(mask, positions, p, k, sep=None):
    """The k positions whose patch contains the most lesion pixels, separated
    by `sep` if given. Returns (indices, lesion pixels of each kept patch).
    Positions without any lesion pixel are never returned: fewer than k may
    come back, the caller decides how to fill."""
    ii = integral(mask)
    s = box_sums(ii, positions[:, 0], positions[:, 1], p).astype(float)
    pos_ok = s > 0
    idx_ok = np.nonzero(pos_ok)[0]
    if sep is None:
        order = idx_ok[np.lexsort((idx_ok, -s[idx_ok]))][:k]
    else:
        order = idx_ok[greedy_separated(positions[idx_ok], s[idx_ok], k, sep)]
    return order, s[order]


def fill_to_k(chosen, fallback, k):
    """chosen, then fallback entries not already chosen, up to k (row arrays)."""
    out = [tuple(x) for x in chosen]
    for x in fallback:
        if len(out) == k:
            break
        if tuple(x) not in out:
            out.append(tuple(x))
    return np.asarray(out, np.int64).reshape(-1, 2)


def recall_at_k(ref, found, tol):
    """Share of the reference positions with a found position within `tol`
    (Chebyshev distance, px). ref, found: (n, 2)."""
    ref, found = np.asarray(ref), np.asarray(found)
    if len(ref) == 0:
        return float('nan')
    if len(found) == 0:
        return 0.0
    d = np.abs(ref[:, None, :] - found[None, :, :]).max(-1)
    return float((d.min(1) <= tol).mean())


def lesion_hits(mask, positions, p):
    """(share of patches touching a lesion, share of lesion pixels covered)."""
    ii = integral(mask)
    hit = box_sums(ii, positions[:, 0], positions[:, 1], p) > 0
    canvas = np.zeros_like(mask, bool)
    for r, c in positions:
        canvas[max(r, 0):r + p, max(c, 0):c + p] = True
    total = mask.sum()
    return float(hit.mean()), float((canvas & mask).sum() / total) if total else float('nan')


def qwk(y_true, y_pred, n_class=5):
    return float(cohen_kappa_score(y_true, y_pred, labels=list(range(n_class)),
                                   weights='quadratic'))


def paired_bootstrap(y_true, pred_a, pred_b, metric, n=1000, seed=0):
    """metric(a) - metric(b) on the same images: (difference, low, high), 95 %."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    base = metric(y_true, pred_a) - metric(y_true, pred_b)
    m = len(y_true)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, m, m)
        diffs.append(metric(y_true[i], pred_a[i]) - metric(y_true[i], pred_b[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(base), float(lo), float(hi)
