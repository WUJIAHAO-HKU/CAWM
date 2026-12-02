"""Causal CPU replay qualification; no SDK, policy, private labels or postlude simulation."""
from pathlib import Path
import json
import os
import sys
import time
import traceback
import torch

torch.set_num_threads(1)
F = Path(__file__).resolve().parent
S = F.parent
P = S / 'package-resilient-transport-v147'
sys.path.insert(0, str(P))
from public_completion_silhouette_geometry_v151 import SilhouetteRGBGeometry
import public_completion_monitor_v126 as monitor_module


if __name__ == '__main__':
    monitor_module.RGBGeometry = SilhouetteRGBGeometry
    job = S / 'jobs/M0-resilient-transport-v147-development-H10'
    plan = json.loads((job / 'plan.json').read_text())
    monitor = monitor_module.PublicCompletionMonitor(plan['declared_robot_CAD']['path'])
    source = job / 'seed2026112101'
    paths = sorted(source.glob('public-observation-*.pt'))[:100]
    output = dict(pid=os.getpid(), phase='running', epoch=time.time(), rows=[],
                  first_trigger_control=None, actual_new_task_success=None,
                  actor_or_current_monitor_modified=False, private_diagnostics_read=False,
                  original_success_thresholds_and_fixed1second_retained=True,
                  actual_native_postlude_still_required=True)
    for path in paths:
        control = int(path.stem.rsplit('-', 1)[1])
        observation = torch.load(path, map_location='cpu', weights_only=True)
        row = monitor.observe_public(observation, control)
        output['rows'].append(row)
        if row['trigger'] and output['first_trigger_control'] is None:
            output['first_trigger_control'] = control
        output['epoch'] = time.time()
        (F / 'PUBLIC_SILHOUETTE_REPLAY_V151.json').write_text(json.dumps(output, indent=2))
    output['phase'] = 'public_RGB_replay_complete'
    output['CUDA_started'] = torch.cuda.is_initialized()
    assert not output['CUDA_started']
    output['monitor_contract'] = monitor.disclosure()
    (F / 'PUBLIC_SILHOUETTE_REPLAY_V151.json').write_text(json.dumps(output, indent=2))
    print(json.dumps(dict(phase=output['phase'], frames=len(output['rows']),
                         first_trigger_control=output['first_trigger_control'],
                         valid_fits=sum(r['valid'] for r in output['rows']),
                         actual_new_task_success=None)), flush=True)
