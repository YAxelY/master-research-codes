"""Shared set-up of the design probes: the package on the path, a trained model
from its weights file, datasets without augmentation, predictions for given
patch positions, and timing on the GPU."""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('IPS_WORKERS', '3')
os.environ.setdefault('IPS_DDR_GEOMETRY', 'retina')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # /kaggle/working
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))  # the repository

import numpy as np            # noqa: E402
import torch                  # noqa: E402

from ips_suite.config.environment import device, set_seed      # noqa: E402
from ips_suite.config.experiments import make_conf             # noqa: E402
from ips_suite.data.datasets import build_dataset              # noqa: E402
from ips_suite.models.batching import _embed_single            # noqa: E402
from ips_suite.models.factory import build_model               # noqa: E402


def load_trained(name, seed, artifacts):
    """Model `name` with the weights of its best epoch (artifacts folder of the Hub)."""
    conf = make_conf(name, seed)
    net = build_model(conf, device)
    path = Path(artifacts) / name / 'checkpoints' / f"{conf.run_name}_weights.pt"
    if path.exists():
        net.load_state_dict(torch.load(path, map_location=device))
        print(f"weights: {path}")
    else:
        print(f"[warning] no weights at {path}: random weights (local test only)")
    net.eval()
    return conf, net


def dataset(conf, split):
    """A split with images normalised and NOT augmented, whatever the split."""
    ds = build_dataset(conf, split)
    ds.aug_on_device = False
    ds.aug = None
    return ds


def image(ds, i):
    img = ds[i][0]
    return img.to(device) if img.device != device else img


@torch.no_grad()
def predict(net, img, rc, sid=0):
    """Class probabilities of a selector model for the patches at the top-left
    corners rc (n, 2), in the given order. Same embedding path as evaluation."""
    rc = torch.as_tensor(np.asarray(rc), dtype=torch.long, device=device)
    coords = torch.cat([torch.full((rc.shape[0], 1), sid, dtype=torch.long, device=device), rc], 1)
    emb = _embed_single(net, img, coords)
    return torch.softmax(net.classify(emb), -1)[0].float().cpu().numpy()


@torch.no_grad()
def patch_logits(net, img, rc, p, batch=512, sid=0):
    """Attention logit of IPS (group-independent, as its heatmaps) for every
    patch at the corners rc (n, 2)."""
    out = []
    rc = torch.as_tensor(np.asarray(rc), dtype=torch.long, device=device)
    for s in range(0, rc.shape[0], batch):
        part = rc[s:s + batch]
        coords = torch.cat([torch.full((part.shape[0], 1), sid, dtype=torch.long,
                                       device=device), part], 1)
        emb = net.embed_coords(img, coords)
        out.append(net.transf.get_logits(emb.unsqueeze(0))[0].float())
    return torch.cat(out).cpu().numpy()


def timed(fn, warmup=3, repeat=20):
    """Median wall time of fn() in ms, GPU synchronised."""
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    for _ in range(warmup):
        fn()
    sync()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(1000 * (time.perf_counter() - t0))
    return float(np.median(ts))


def peak_mb(fn):
    """Peak allocated GPU memory during fn(), in MB, including what is already
    allocated (weights, optimiser state, images): as the suite's profiler."""
    if not torch.cuda.is_available():
        fn()
        return float('nan')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1e6


__all__ = ['np', 'torch', 'device', 'set_seed', 'load_trained', 'dataset', 'image',
           'predict', 'patch_logits', 'timed', 'peak_mb']
