"""Isolated complete-KKT executor test; no training updates or task SR."""
from pathlib import Path
import argparse
import json
import time

import torch

from normal_projection_history_candidate import history_projection
from normal_projection_graph_candidate import GraphNormalProjection

p = argparse.ArgumentParser()
p.add_argument('--device', choices=['cpu', 'cuda'], required=True)
p.add_argument('--output', required=True)
a = p.parse_args()
out = Path(a.output)
out.mkdir(parents=True, exist_ok=False)
torch.set_num_threads(2)
device = torch.device(a.device)
raw = history_projection()
receipts = []
adapter = GraphNormalProjection(raw, event=receipts.append)
side, dt = 50e-6, .0005
reports = []


def flatten(values):
    return [*values[:4], *(v for v in values[4].values() if torch.is_tensor(v))]


def synchronize():
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


for batch in [1, 4, 16]:
    dtype = torch.float64
    normal = torch.zeros(batch, 10, 3, device=device, dtype=dtype)
    normal[:, 0, 0], normal[:, 1, 0], normal[:, 2:, 2] = 1., -1., 1.
    vertex = torch.tensor([[x, y, z] for x in [-1., 1.] for y in [-1., 1.]
        for z in [-1., 1.]], device=device, dtype=dtype)*side/2
    lever = torch.cat((torch.tensor([[-side/2, 0., 0.], [side/2, 0., 0.]],
        device=device, dtype=dtype), vertex), 0)[None].expand(batch, -1, -1).clone()
    gap = torch.zeros(batch, 10, device=device, dtype=dtype)
    gap[:, :2] = 2e-6
    gap[:, 2:] = vertex[:, 2]+side/2
    velocity = torch.zeros(batch, 3, device=device, dtype=dtype)
    velocity[:, 0] = torch.linspace(-1., 1., batch, device=device)*1e-6
    velocity[:, 2] = -2e-5
    omega = torch.zeros_like(velocity)
    boundary = torch.zeros_like(lever)
    history = torch.zeros_like(gap)
    kwargs = dict(gap=gap, normal=normal, lever=lever, boundary=boundary,
                  side=side, dt=dt, upstream_bound=history)
    with torch.no_grad():
        expected, actual = raw(velocity, omega, **kwargs), adapter(velocity, omega, **kwargs)
        assert all(torch.equal(x, y) for x, y in zip(flatten(expected), flatten(actual)))
        times = {}
        for label, function in [('reference', raw), ('candidate', adapter)]:
            synchronize()
            start = time.perf_counter()
            for _ in range(8):
                function(velocity, omega, **kwargs)
            synchronize()
            times[label] = (time.perf_counter()-start)/8
    grad_result = None
    if batch in (1, 4):
        leaves = [v.detach().clone().requires_grad_(True) for v in
                  (velocity, omega, gap, normal, lever, boundary, history)]
        v, w, g, n, r, b, h = leaves
        answer = adapter(v, w, gap=g, normal=n, lever=r, boundary=b, side=side,
                         dt=dt, upstream_bound=h)
        loss = answer[0].square().sum()+side*answer[1].square().sum()+answer[2].square().sum()
        gradients = torch.autograd.grad(loss, leaves, allow_unused=True)
        assert all(x is None or bool(torch.isfinite(x).all()) for x in gradients)
        grad_result = dict(finite=True, active_basis_rank=answer[4]['active_basis_rank'].tolist())
    reports.append(dict(batch=batch, forward_bitwise_equal=True, mean_kernel_seconds=times,
                        gradient=grad_result))
result = dict(phase='complete', device=str(device), reports=reports, actual_signature_checks=receipts,
    scope='Isolated complete normal KKT microbenchmark; not full model training or MPC latency',
    full_model_update_proven=False, actual_optimizer_updates=0, formal_SR=None, epoch=time.time())
(out/'REPORT.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2), flush=True)
