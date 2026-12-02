"""After utility fitting, exercise the learned selector in actual full-model planning."""
import fcntl
import json
import subprocess
from pathlib import Path
import torch
from prepare import D,S
from deployment import make_policy


def main():
    lease=open('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock','a+')
    fcntl.flock(lease,fcntl.LOCK_EX)
    if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
        raise RuntimeError('GPU occupied')
    torch.set_num_threads(1)
    policy=make_policy()
    root=S/'jobs/M0-rigid-position-v186-development-H1/seed2026112101'
    with torch.no_grad():
        for i in range(3):
            values=torch.load(root/('public-observation-%03d.pt'%i),weights_only=True,map_location='cpu')
            if i==2:
                action, record=policy.act(values)
                result=dict(scope='development_replay_integration_not_closed_loop_SR',frame=i,
                    action=action.tolist(),allocation=record['planner']['budget_allocation'],
                    outcome=record['planner'].get('outcome'))
                (D/'ADAPTIVE_REPLAY.json').write_text(json.dumps(result,indent=2))
                print(json.dumps(result),flush=True)
            else:
                obs=policy.PublicObservation.from_dict({k:v.cuda() for k,v in values.items()},policy.model.cfg.image_size)
                policy._observability.update(obs)
                policy.belief=policy.model.observe(obs,policy.belief,initial_velocity_is_known_zero=i==0)

if __name__=='__main__':main()
