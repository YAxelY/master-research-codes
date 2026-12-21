#!/usr/bin/env python3
"""Probe (2026-12-20): where the training memory of one optimiser step goes,
per model. Random images, no data set, one GPU.

    python analysis/probe_memsplit.py --out DIR [--runs a,b,...]

For each configuration one training step is replicated as run_epoch does it
(images 4 at a time on the GPU, 16 images per step; the step of
analysis/probe_costs.py), and the memory is split into:
  - weights, gradients and optimiser states (allocated after a first step);
  - activations kept for the backward pass, attributed to the module that
    saved them (encoder, aggregator, other), with torch.autograd.graph
    saved_tensors_hooks;
  - on a GPU, the peaks of the selection stage and of the step (CUDA
    allocator), to check against the peaks the runs recorded.
The saved-activation bytes do not depend on the device (run on CPU too).
Indexer models also keep the indexer's own AdamW (counted in the optimiser).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_common import torch, device, set_seed                                     # noqa: E402
from probe_costs import ips_train_step, alloc, empty                                 # noqa: E402
from ips_suite.config.experiments import make_conf                                   # noqa: E402
from ips_suite.evaluation.metrics import IPSLoss                                     # noqa: E402
from ips_suite.models.factory import build_model                                     # noqa: E402

MB = 1e6
RUNS = ['ddr_ips66', 'ddr_ms66_33', 'ddr_h66_33', 'ddr_h66_33_tc', 'ddr_idx66',
        'ddr_idx66_c16', 'ddr_idx66_cross']


class SavedBytes:
    """Bytes of tensors saved for backward, by the module running when saved."""

    def __init__(self, net):
        self.where = ['other']
        self.bytes = {}
        self.seen = set()
        self.handles = []
        for name in ('encoder', 'projector', 'transf'):
            mod = getattr(net, name, None)
            if mod is None:
                continue
            self.handles.append(mod.register_forward_pre_hook(
                lambda m, a, n=name: self.where.append(n) and None))
            self.handles.append(mod.register_forward_hook(
                lambda m, a, o: self.where.pop() and None))

    def pack(self, t):
        key = (t.device.type, t.untyped_storage().data_ptr())
        if key not in self.seen:       # a storage counts once
            self.seen.add(key)
            w = self.where[-1]
            self.bytes[w] = self.bytes.get(w, 0) + t.untyped_storage().nbytes()
        return t

    @staticmethod
    def unpack(t):
        return t

    def mb(self):
        return {k: round(v / MB, 1) for k, v in self.bytes.items()}

    def close(self):
        for h in self.handles:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', default=','.join(RUNS))
    ap.add_argument('--n-img', type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(0)
    crit = IPSLoss()
    res = {'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'torch': torch.__version__, 'runs': {}}
    for run in a.runs.split(','):
        empty()
        base = alloc()
        conf = make_conf(run, 42)
        net = build_model(conf, device)
        net.train()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-9, weight_decay=conf.wd)
        row = {'params_m': round(sum(q.numel() for q in net.parameters()) / 1e6, 3),
               'params_encoder_m': round(sum(q.numel() for q in net.encoder.parameters()) / 1e6, 3),
               'params_aggregator_m': round(sum(q.numel() for q in net.transf.parameters()) / 1e6, 3),
               'weights_mb': round(sum(q.numel() * q.element_size() for q in net.parameters()) / MB, 1)}
        ips_train_step(net, opt, crit, n_img=a.n_img)                   # creates optimiser states
        n_par = sum(q.numel() * q.element_size() for q in net.parameters())
        n_opt = sum(t.numel() * t.element_size() for st in opt.state.values()
                    for t in st.values() if torch.is_tensor(t))
        row['weights_grads_opt_mb'] = round((2 * n_par + n_opt) / MB, 1)
        sb = SavedBytes(net)
        with torch.autograd.graph.saved_tensors_hooks(sb.pack, sb.unpack):
            peaks = ips_train_step(net, opt, crit, n_img=a.n_img)
        sb.close()
        row.update({k: round(v - base, 1) for k, v in peaks.items() if v == v})  # GPU only
        row['saved_for_backward_mb'] = sb.mb()
        row['saved_total_mb'] = round(sum(sb.bytes.values()) / MB, 1)
        res['runs'][run] = row
        print(run, row, flush=True)
        del net, opt
    (out / 'summary.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
