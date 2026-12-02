"""Compare actual complete H1 forecasts before/after inference-only reuse."""
from pathlib import Path
import json,sys,time,os,copy,hashlib
from dataclasses import fields
import torch
D=Path(__file__).resolve().parent;R=D.parent;sys.path[:0]=[str(D),str(D/'package')]
torch.set_num_threads(1)
from diagnostic_policy import DiagnosticPolicy
from inference_static_residual_cache_candidate import install
plan=json.loads((D/'CPU-proof-plan.json').read_text())
policy=DiagnosticPolicy(plan,device='cpu')
source=R/'M0-H5-feasibility-restart-native-v1'
payload=torch.load(source/'contact-consistent-final-public-belief.pt',map_location='cpu',weights_only=True)
o=torch.load(R/'intermediate-M0-H5-complete-native-v32-support-consistent-RGB/seed202610902/public-observation-000.pt',map_location='cpu',weights_only=True)
with torch.no_grad():prototype=policy.model.observe(policy.PublicObservation.from_dict(o,512),initial_velocity_is_known_zero=True)
physical=type(prototype.physical)(**payload['physical']);belief=type(prototype)(**dict(payload,physical=physical))
current=torch.load(R/'intermediate-M0-H5-complete-native-v32-support-consistent-RGB/seed202610902/public-observation-026.pt',map_location='cpu',weights_only=True)
policy._observability.update(policy.PublicObservation.from_dict(current,512))
actions=torch.zeros(1,1,5)
state=dict(phase='actual_uncached_full_H1_prediction',pid=os.getpid(),GPU_jobs_started=0,executed_actions=0,optimizer_updates=0)
def save(**v):
 state.update(v,epoch=time.time());p=D/'STATIC_RESIDUAL_CACHE_CPU.pending';p.write_text(json.dumps(state,indent=2));p.replace(D/'STATIC_RESIDUAL_CACHE_CPU.json')
save()
with torch.no_grad():
 baseline=policy.model.imagine(copy.deepcopy(belief),actions)
 tensors={f.name:getattr(baseline,f.name).detach().clone() for f in fields(baseline) if torch.is_tensor(getattr(baseline,f.name))}
 stats=install(policy.model)
 save(phase='actual_cached_full_H1_prediction')
 candidate=policy.model.imagine(copy.deepcopy(belief),actions)
 differences={name:float((value-getattr(candidate,name)).abs().max()) if value.dtype!=torch.bool else float((value!=getattr(candidate,name)).any()) for name,value in tensors.items()}
 exact=all(v==0 for v in differences.values())
 assert stats['cache_hits']>0 and stats['raw_head_evaluations']<stats['callbacks']
 save(phase='actual_full_H1_tensor_equality_passed' if exact else 'actual_full_H1_tensor_equality_rejected',
  differences=differences,cache_statistics=stats,all_tensor_fields_equal=exact,physical_step_validity=candidate.step_validity.tolist(),
  scope='CPU numerical equivalence only, not a GPU speed or task success result')
 assert exact
