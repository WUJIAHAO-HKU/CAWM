"""Check normal projection state/impulse/validity on contact-boundary cases."""
import json
import os
from pathlib import Path
import sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch
torch.set_num_threads(1)
sys.path[:0] = ['/opt/qawm-contact/round5/integrated-release-v6']
from exact_inference_projection import install
adapter = install()
torch.manual_seed(20261101)
records = []
with torch.no_grad():
    for mode in ('strict_feasible', 'boundary', 'penetrating_velocity', 'mixed'):
        B, N = 8, 10
        normal = torch.zeros(B, N, 3)
        normal[:, 0, 0] = 1
        normal[:, 1, 0] = -1
        normal[:, 2:, 2] = 1
        lever = (torch.rand(B, N, 3) - .5) * 50e-6
        gap = torch.full((B, N), 2e-6)
        boundary = torch.zeros(B, N, 3)
        velocity = (torch.rand(B, 3) - .5) * 2e-5
        omega = (torch.rand(B, 3) - .5) * .1
        if mode == 'boundary':
            gap[:, 2:] = 0
            velocity.zero_()
            omega.zero_()
        elif mode == 'penetrating_velocity':
            gap[:, 2:] = 0
            velocity[:, 2] = -1e-5
        elif mode == 'mixed':
            gap[::2, 2:] = 0
            velocity[::2, 2] = -1e-5
        kwargs = dict(gap=gap, normal=normal, lever=lever, boundary=boundary, side=50e-6, dt=.0005)
        ref = adapter['original'](velocity, omega, **kwargs)
        opt = adapter['optimized'](velocity, omega, **kwargs)
        errors = [float((ref[i] - opt[i]).abs().max()) for i in range(3)]
        same = torch.equal(ref[3], opt[3])
        if max(errors) > 1e-10 or not same:
            raise RuntimeError('Projection equivalence failed: ' + str((mode, errors, same)))
        records.append(dict(case=mode, state_and_impulse_max_abs_errors=errors, same_validity=same))
print(json.dumps(dict(passed=True, records=records, counters=adapter['counters']), indent=2))
