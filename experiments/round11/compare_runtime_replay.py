"""Compare old/new differentiable physics on identical frozen model inputs."""
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys
import time

p=argparse.ArgumentParser()
p.add_argument('--runtime',required=True,type=Path)
p.add_argument('--output',required=True,type=Path)
p.add_argument('--batch',choices=['rejected','last_committed'],default='rejected')
a=p.parse_args()
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import torch
torch.set_num_threads(1)
B=Path('/opt/qawm-contact');M=B/'round11/matched-contact-campaign-v3'
fixture=B/'round11/cone-canonicalization-v1';out=a.output;out.mkdir(exist_ok=False)
sys.path[:0]=[str(M/'source'),str(B/'source-v4-kernel5'),str(a.runtime),str(B/'round11/canonical-backend-v5')]
from full_model import FullVisualQAWMContact
from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig
from integrated_entry import prepare_integrated_model
from world_prior_observer import install_world_prior_observer
from joint_data import PublicJointEpisodes
from joint_objective import batch_windows,full_joint_objective
from exact_repair_exit import install as install_repair_exit
import load_aware_residual
payload=torch.load(fixture/'frozen-checkpoint.pt',map_location='cpu',weights_only=True)
model=FullVisualQAWMContact(NativeCubeModelConfig(**payload['config']))
model.load_state_dict(payload['state_dict'],strict=True)
prepare_integrated_model(model,backend='tensor',compile_geometry=False,strict=False)
install_world_prior_observer(model);install_repair_exit(model.physics,enable_training=True)
ready=json.loads((M/'READY.json').read_text())['bindings']
data=PublicJointEpisodes(ready['dataset']['path'],ready['dataset']['sha256'],ready['labels']['path'],ready['labels']['sha256'],
    ready['quality']['path'],ready['quality']['sha256'],events=ready['events']['path'],event_sha=ready['events']['sha256'],
    reward_sidecar=ready['rewards']['path'],reward_sha=ready['rewards']['sha256'])
if a.batch=='rejected':
    batch=json.loads((fixture/'status.json').read_text())['original_batch']
else:
    rows=[json.loads(l) for l in (M/'runs/M0/seed0/H1/training.jsonl').read_text().splitlines()]
    batch=[r for r in rows if r.get('optimizer_committed') and r['phase_updates_after']==payload['resume']['phase_updates']['H1']][-1]
episodes={str(e['entry']['episode_id']):e for e in data.episodes}
selected=[(episodes[eid],start) for eid,start in zip(batch['episode_id'],batch['frame_or_start'])]
def plain(value):
    if torch.is_tensor(value):return value.detach().cpu().tolist()
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if value is None or isinstance(value,(bool,int,float,str)):return value
    return type(value).__name__
original=load_aware_residual.load_aware_proposal;rejections=[]
def proposal(**kwargs):
    result=original(**kwargs)
    if len(rejections)<6 and not bool(result['baseline_cone_feasible'].all()):
        name='rejected-proposal-%02d.pt'%len(rejections)
        torch.save({k:(v.detach().clone() if torch.is_tensor(v) else dataclasses.asdict(v) if dataclasses.is_dataclass(v) else v) for k,v in kwargs.items()},out/name)
        rejections.append(dict(fixture=name,baseline_cone_feasible=plain(result['baseline_cone_feasible'])))
    return result
load_aware_residual.load_aware_proposal=proposal
status=dict(phase='forward',pid=os.getpid(),runtime=str(a.runtime),runtime_sha256=hashlib.sha256((a.runtime/'source-manifest.json').read_bytes()).hexdigest(),
    frozen_checkpoint_sha256=hashlib.sha256((fixture/'frozen-checkpoint.pt').read_bytes()).hexdigest(),batch=batch['sample_indices'],
    gradient_enabled=True,actual_optimizer_updates=0,scope='Numerical replay with old frozen weights; no new checkpoint or task result')
def save():
    path=out/'status.json';q=path.with_suffix('.tmp');q.write_text(json.dumps(status,indent=2));q.replace(path)
save();start=time.monotonic()
try:
    model.train();loss,motion,stats=full_joint_objective(model,batch_windows(selected,3,1),0,3,1,'cpu')
    status.update(forward_s=time.monotonic()-start,objective_accepted=loss is not None,stats=stats,
        audits={name:plain(getattr(model.physics,name,None)) for name in ['last_integrated_physics_audit','last_pressure_audit','last_position_audit','last_load_aware_residual_audit']},
        rejected_baseline_proposals=rejections)
    if loss is not None:
        status.update(phase='backward',loss=float(loss.detach()));save();loss.backward()
        groups={}
        for name,param in model.named_parameters():
            g=groups.setdefault(name.split('.')[0],dict(tensors=0,nonzero_gradients=0))
            g['tensors']+=1
            if param.grad is not None:
                assert bool(torch.isfinite(param.grad).all()),name
                g['nonzero_gradients']+=int(bool((param.grad!=0).any()))
        status['gradient_groups']=groups
    status.update(phase='complete',wall_s=time.monotonic()-start);save()
except BaseException as error:
    status.update(phase='failed',error=repr(error),wall_s=time.monotonic()-start);save();raise
