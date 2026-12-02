"""One isolated complete K16 planning call between native collection episodes."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

R=Path(__file__).resolve().parent.parent
out=R/'k16-gpu-planning-benchmark-v1'
out.mkdir(exist_ok=False)
def save(value):
    p=out/'status.tmp';p.write_text(json.dumps(value,indent=2)+'\n');p.replace(out/'status.json')
save(dict(phase='queued_behind_native_collection',pid=os.getpid(),formal_SR=None))
plan=json.loads((R/'task2-k16-plan.json').read_text())
with Path(plan['native_queue_lock']).open('a+') as lease:
    fcntl.flock(lease,fcntl.LOCK_EX)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    if apps.strip():raise RuntimeError('GPU occupied; no process interrupted')
    sys.path[:0]=[str(R/'operations'),plan['development_source']['path']]
    from diagnostic_policy import DiagnosticPolicy
    import torch
    torch.set_num_threads(2)
    policy=DiagnosticPolicy(plan,device='cuda:0')
    policy.reset(plan['episode_seeds'][0])
    observation=torch.load(R/'operations/public-observation-000.pt',map_location='cpu',weights_only=True)
    save(dict(phase='complete_model_K16_H10_I1_running',pid=os.getpid(),formal_SR=None))
    action,record=policy.act(observation)
    save(dict(phase='complete',action=action.cpu().tolist(),record=record,
              parameters=policy.parameter_inventory,architecture_unchanged=True,
              hardware=torch.cuda.get_device_name(0),formal_SR=None,
              scope='isolated offline development observation; complete learned planning, not native task success'))
