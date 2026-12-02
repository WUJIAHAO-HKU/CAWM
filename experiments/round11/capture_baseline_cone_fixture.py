"""Replay a rejected training batch on CPU and retain the analytic cone inputs."""
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import torch
torch.set_num_threads(1)
B=Path('/opt/qawm-contact')
M=B/'round11/matched-contact-campaign-v3'
OUT=B/'round11/cone-canonicalization-v1'
OUT.mkdir(exist_ok=False)
checkpoint=M/'runs/M0/seed0/H1/checkpoint.pt'
os.link(checkpoint,OUT/'frozen-checkpoint.pt')
payload=torch.load(OUT/'frozen-checkpoint.pt',map_location='cpu',weights_only=True)
count=payload['resume']['phase_updates']['H1']
rows=[json.loads(l) for l in (checkpoint.parent/'training.jsonl').read_text().splitlines()]
rejected=[r for r in rows if r.get('phase_updates')==count and r.get('rejected')=='requested_full_physical_horizon_failed']
if not rejected:
    raise RuntimeError('No rejected batch at this exact checkpoint; preserve snapshot and inspect')
batch=rejected[-1]
sys.path[:0]=[str(M/'source'),str(B/'source-v4-kernel5'),str(B/'round5/integrated-release-v6')]
from full_model import restore_full_model
from joint_data import PublicJointEpisodes
from joint_objective import batch_windows,full_joint_objective
import load_aware_residual
ready=json.loads((M/'READY.json').read_text())['bindings']
data=PublicJointEpisodes(ready['dataset']['path'],ready['dataset']['sha256'],ready['labels']['path'],ready['labels']['sha256'],
    ready['quality']['path'],ready['quality']['sha256'],events=ready['events']['path'],event_sha=ready['events']['sha256'],
    reward_sidecar=ready['rewards']['path'],reward_sha=ready['rewards']['sha256'])
episodes={str(e['entry']['episode_id']):e for e in data.episodes}
selected=[(episodes[eid],start) for eid,start in zip(batch['episode_id'],batch['frame_or_start'])]
model=restore_full_model(payload,runtime_path=str(B/'round5/integrated-release-v6'),
    runtime_sha256='71e25cbb823d8b196dde180a526fb6015bc2881209ab0873716eaee79594fb38',device='cpu',backend='tensor').eval()
original=load_aware_residual.load_aware_proposal
captures=[]


def proposal(**kwargs):
    result=original(**kwargs)
    if not bool(result['baseline_cone_feasible'].all()) and len(captures)<12:
        inputs={k:(v.detach().cpu().clone() if torch.is_tensor(v) else dataclasses.asdict(v) if dataclasses.is_dataclass(v) else v) for k,v in kwargs.items()}
        name='rejected-cone-%02d.pt'%len(captures)
        torch.save(inputs,OUT/name)
        c=kwargs['limits'];n=kwargs['base_normal_impulse_n_s']/c.mass_kg
        t=kwargs['base_tangent_impulse_n_s']/c.mass_kg;adh=kwargs['cohesive_impulse_n_s']/c.mass_kg
        radius=kwargs['mu']*(n+adh);length=t.norm(dim=-1)
        entry=dict(fixture=name,baseline_feasible=result['baseline_cone_feasible'].tolist(),normal_per_mass=n.tolist(),
            friction_violation_per_mass=(length-radius).tolist(),guard_per_mass=c.hard_normal_reaction_guard_n*kwargs['dt_s']/c.mass_kg,
            residual_cone_roundoff=(torch.finfo(n.dtype).eps*32*(length+radius.abs())).tolist(),
            baseline_cone_roundoff=model.physics.last_pressure_audit['cone_tolerance_over_mass_m_s'].tolist())
        captures.append(entry)
        (OUT/'captured.json').write_text(json.dumps(captures,indent=2))
    return result


load_aware_residual.load_aware_proposal=proposal
status=dict(phase='running',pid=os.getpid(),checkpoint_H1_updates=count,original_batch=batch,
    checkpoint_sha256=hashlib.sha256((OUT/'frozen-checkpoint.pt').read_bytes()).hexdigest(),source='public training data and model-only analytic physics',GPU_used=False)
(OUT/'status.json').write_text(json.dumps(status,indent=2))
started=time.monotonic()
with torch.no_grad():
    loss,motion,stats=full_joint_objective(model,batch_windows(selected,3,1),0,3,1,'cpu')
status.update(phase='complete',wall_s=time.monotonic()-started,captured_microsteps=len(captures),
              objective_accepted=loss is not None,stats=stats)
(OUT/'status.json').write_text(json.dumps(status,indent=2))
