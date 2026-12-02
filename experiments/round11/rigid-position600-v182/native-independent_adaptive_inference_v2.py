"""Keep each candidate's actually validated adaptive-integration result.

One rejected coarse row must not replace other rows' accepted coarse states.
Both resolutions retain the complete contact/residual solver and its flags.
The first repair still computes the full fine retry; acceptance is per row.
"""
from dataclasses import fields,replace,is_dataclass
from pathlib import Path
from types import MethodType
import hashlib
import torch
from predictor_substep_candidate import install as numerical_resolution

def clone(value):
    if torch.is_tensor(value):return value.clone()
    if is_dataclass(value):return replace(value,**{f.name:clone(getattr(value,f.name)) for f in fields(value)})
    if isinstance(value,dict):return {k:clone(v) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(clone(x) for x in value)
    if isinstance(value,list):return [clone(x) for x in value]
    return value

def choose(coarse,fine,mask):
    if torch.is_tensor(coarse):
        if coarse.ndim and coarse.shape[0]==len(mask) and coarse.shape==fine.shape:
            return torch.where(mask.reshape(len(mask),*([1]*(coarse.ndim-1))),coarse,fine)
        return fine
    if is_dataclass(coarse):return replace(fine,**{f.name:choose(getattr(coarse,f.name),getattr(fine,f.name),mask) for f in fields(fine)})
    if isinstance(coarse,dict) and isinstance(fine,dict):
        return {k:choose(coarse[k],v,mask) if k in coarse else v for k,v in fine.items()}
    if isinstance(coarse,tuple):return tuple(choose(c,f,mask) for c,f in zip(coarse,fine))
    return fine

def install(physics,near_substep_s):
    if near_substep_s not in [.0005,.001,.002,.005,.01]:raise ValueError('Undeclared resolution')
    if getattr(physics,'_independent_adaptive_installed',False):raise RuntimeError('Use one installation')
    reference=getattr(physics,'_adaptive_numerical_reference_step',physics.step.__func__)
    numerical_resolution(physics,.0005)
    physics._adaptive_numerical_reference_step=reference
    stats=dict(schema='qawm-independent-adaptive-candidate-results-v2',coarse_substep_s=near_substep_s,
        fine_substep_s=.0005,controls=0,retries=0,actual_microsteps_including_retries=0,
        accepted_coarse_rows=0,refined_rows=0,attempts=[],training_or_QAT_admitted=False,
        all_neural_layers_physical_laws_iterations_and_feasibility_thresholds_retained=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    physics._adaptive_numerical_stats=stats
    names=['last_physics_feasible','last_integrated_physics_audit','last_position_audit',
           'last_load_aware_residual_audit','_valid_during_step','_guard_hit_during_step']
    def step(self,state,action,residual=None):
        if torch.is_grad_enabled():raise RuntimeError('Independent adaptive adapter is inference-only')
        tracking=self._adaptive_numerical_stats
        initial=clone(state)
        numerical_resolution(self,near_substep_s)
        try:
            coarse=self._adaptive_numerical_reference_step(self,state,action,residual)
            flag=self.last_physics_feasible.detach().clone();count=int(self._load_aware_microsteps)
            saved=clone(coarse)
            audits={k:clone(getattr(self,k)) for k in names if hasattr(self,k)}
        finally:numerical_resolution(self,.0005)
        tracking['controls']+=1;tracking['actual_microsteps_including_retries']+=count
        tracking['accepted_coarse_rows']+=int(flag.sum())
        attempt=dict(coarse_feasible=flag.cpu().tolist(),coarse_microsteps=count,retry=False,
                     accepted_source=['coarse' if v else 'pending_fine' for v in flag.cpu().tolist()])
        output=coarse
        if not bool(flag.all()) and near_substep_s!=.0005:
            fine=self._adaptive_numerical_reference_step(self,initial,action,residual)
            fine_flag=self.last_physics_feasible.detach().clone();fine_count=int(self._load_aware_microsteps)
            output=choose(saved,fine,flag)
            for k,old in audits.items():
                if hasattr(self,k):setattr(self,k,choose(old,getattr(self,k),flag))
            # Every true bit comes from the solver that produced that row's
            # returned state; no rejected fine/coarse row is promoted.
            self.last_physics_feasible=torch.where(flag,flag,fine_flag)
            tracking['retries']+=1;tracking['refined_rows']+=int((~flag).sum())
            tracking['actual_microsteps_including_retries']+=fine_count
            attempt.update(retry=True,fine_microsteps=fine_count,fine_feasible=fine_flag.cpu().tolist(),
                returned_feasible=self.last_physics_feasible.cpu().tolist(),
                accepted_source=['coarse' if c else 'fine' for c in flag.cpu().tolist()],
                unrelated_accepted_rows_retained=True)
        else:attempt['returned_feasible']=flag.cpu().tolist()
        tracking['attempts'].append(attempt)
        return output
    physics.step=MethodType(step,physics);physics._independent_adaptive_installed=True
    return dict(near_substep_s=near_substep_s,adaptive_integration=stats,
                scope='Independent per-candidate acceptance; current version retains whole-batch fine computation')
