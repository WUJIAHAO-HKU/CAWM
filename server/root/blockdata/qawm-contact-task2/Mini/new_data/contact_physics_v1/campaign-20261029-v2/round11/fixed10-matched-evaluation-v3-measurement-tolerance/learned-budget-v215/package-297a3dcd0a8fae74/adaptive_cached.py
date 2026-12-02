"""Exact whole-batch fallback with cached selectors and fewer host transfers.

Failed subgroup equivalence never silently promotes a selective implementation.
This adapter preserves the admitted full-batch fine solve and all row outputs.
"""
from types import MethodType
import torch
from independent_adaptive_inference_v2 import clone,choose
from selector_metadata import build

def install(physics,near_substep_s=.002):
 if torch.is_grad_enabled():raise RuntimeError('Inference-only installation')
 reference=getattr(physics,'_adaptive_numerical_reference_step',physics.step.__func__)
 owner,selectors=build(physics,near_substep_s)
 stats=dict(schema='qawm-cached-adaptive-v204',controls=0,retries=0,actual_microsteps_including_retries=0,
  accepted_coarse_rows=0,refined_rows=0,attempts=[],selector_metadata_host_copies=0,feasibility_host_copies=0,
  original_selector_host_copies_per_attempt=3,candidate_selector_host_copies_per_attempt=1,
  entire_fine_batch_retained=True,all_physical_and_neural_modules_retained=True)
 def select(self,dt):owner.step,policy=selectors[dt];self.integration_policy=dict(policy)
 names=['last_physics_feasible','last_integrated_physics_audit','last_position_audit','last_load_aware_residual_audit','_valid_during_step','_guard_hit_during_step']
 def step(self,state,action,residual=None):
  if torch.is_grad_enabled():raise RuntimeError('Inference-only execution')
  initial=clone(state);select(self,near_substep_s)
  try:
   coarse=reference(self,state,action,residual);flag=self.last_physics_feasible.detach().clone();count=int(self._load_aware_microsteps)
   flags=flag.cpu().tolist();bad=sum(not x for x in flags)
   saved=clone(coarse) if bad else coarse
   audits={n:clone(getattr(self,n)) for n in names if hasattr(self,n)} if bad else {}
  finally:select(self,.0005)
  stats['controls']+=1;stats['accepted_coarse_rows']+=len(flags)-bad;stats['actual_microsteps_including_retries']+=count
  stats['selector_metadata_host_copies']+=1;stats['feasibility_host_copies']+=1
  attempt=dict(coarse_feasible=flags,coarse_microsteps=count,retry=False)
  output=coarse
  if bad and near_substep_s!=.0005:
   fine=reference(self,initial,action,residual);fine_flag=self.last_physics_feasible.detach().clone();n=int(self._load_aware_microsteps)
   output=choose(saved,fine,flag)
   for name,old in audits.items():
    if hasattr(self,name):setattr(self,name,choose(old,getattr(self,name),flag))
   self.last_physics_feasible=torch.where(flag,flag,fine_flag)
   stats['retries']+=1;stats['refined_rows']+=bad;stats['actual_microsteps_including_retries']+=n;stats['selector_metadata_host_copies']+=1
   attempt.update(retry=True,fine_microsteps=n)
  stats['attempts'].append(attempt)
  return output
 physics.step=MethodType(step,physics);physics._adaptive_numerical_reference_step=reference
 physics._adaptive_numerical_stats=stats;physics._independent_adaptive_installed=True
 return stats
