"""Retry only failed candidate rows, retaining the original complete solver.

Coarse rows/flags are unchanged. Fine retries retain0.5ms, every constraint,
iteration and residual NN. Padding to1/4/8/16 limits CUDA graph residency.
The residual NN still receives its original full batch shape/order so its
arithmetic cannot change simply because physical rows were compacted.
"""
from dataclasses import fields,is_dataclass,replace
from types import MethodType,FunctionType
import hashlib,time
from pathlib import Path
import torch
from predictor_substep_candidate import install as numerical_resolution


def clone(x):
    if torch.is_tensor(x):return x.clone()
    if is_dataclass(x):return replace(x,**{f.name:clone(getattr(x,f.name)) for f in fields(x)})
    if isinstance(x,dict):return {k:clone(v) for k,v in x.items()}
    if isinstance(x,list):return [clone(v) for v in x]
    if isinstance(x,tuple):return tuple(clone(v) for v in x)
    return x


def subset(x,index,batch):
    if torch.is_tensor(x):return x.index_select(0,index) if x.ndim and x.shape[0]==batch else x
    if is_dataclass(x):return replace(x,**{f.name:subset(getattr(x,f.name),index,batch) for f in fields(x)})
    if isinstance(x,dict):return {k:subset(v,index,batch) for k,v in x.items()}
    if isinstance(x,list):return [subset(v,index,batch) for v in x]
    if isinstance(x,tuple):return tuple(subset(v,index,batch) for v in x)
    return x


def merge(coarse,fine,index,accepted,batch):
    if torch.is_tensor(coarse):
        if coarse.ndim and coarse.shape[0]==batch and fine.ndim and fine.shape[0]==len(index) and coarse.shape[1:]==fine.shape[1:]:
            scattered=coarse.index_copy(0,index,fine)
            return torch.where(accepted.reshape(batch,*([1]*(coarse.ndim-1))),coarse,scattered)
        return fine
    if is_dataclass(coarse):return replace(coarse,**{f.name:merge(getattr(coarse,f.name),getattr(fine,f.name),index,accepted,batch) for f in fields(coarse)})
    if isinstance(coarse,dict) and isinstance(fine,dict):return {k:merge(coarse[k],v,index,accepted,batch) if k in coarse else v for k,v in fine.items()}
    if isinstance(coarse,tuple):return tuple(merge(a,b,index,accepted,batch) for a,b in zip(coarse,fine))
    return fine


def install(physics,original_receipt):
    if getattr(physics,'_compacted_retry_installed',False):raise RuntimeError('Use a fresh predictor')
    old_step=physics.step;coarse_dt=physics._adaptive_numerical_stats['coarse_substep_s']
    physics._compacted_retry_enabled=True
    stats=dict(schema='qawm-compacted-full-physics-retry-v135',coarse_substep_s=coarse_dt,
        fine_substep_s=.0005,controls=0,retries=0,failed_rows=0,fine_rows_computed=0,
        original_fine_rows_avoided=0,coarse_row_microsteps=0,fine_row_microsteps=0,
        buckets=[1,4,8,16],all_constraints_and_solver_iterations_unchanged=True,
        original_full_residual_NN_batch_shape_retained=True,training_or_QAT_changed=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),attempts=[])
    physics._compacted_retry_stats=stats
    names=['last_physics_feasible','last_integrated_physics_audit','last_position_audit',
        'last_load_aware_residual_audit','_valid_during_step','_guard_hit_during_step']
    def step(self,state,action,residual=None):
        if not self._compacted_retry_enabled:return old_step(state,action,residual)
        if torch.is_grad_enabled():raise RuntimeError('Inference-only compaction; training source is unchanged')
        batch=len(action);initial=clone(state)
        numerical_resolution(self,coarse_dt)
        try:
            coarse=self._adaptive_numerical_reference_step(self,state,action,residual)
            flag=self.last_physics_feasible.detach().clone();coarse_count=int(self._load_aware_microsteps)
            audits={k:clone(getattr(self,k)) for k in names if hasattr(self,k)}
            saved=clone(coarse)
            # The original selector uses a conservative whole-batch swept
            # condition. Save it rather than changing it after compaction.
            original_near=str(self.last_step_diagnostic['mode']).startswith('near')
        finally:numerical_resolution(self,.0005)
        stats['controls']+=1;stats['coarse_row_microsteps']+=coarse_count*batch
        attempt=dict(batch=batch,coarse_feasible=flag.cpu().tolist(),coarse_microsteps=coarse_count,retry=False)
        if bool(flag.all()) or coarse_dt==.0005:
            attempt['returned_feasible']=flag.cpu().tolist();stats['attempts'].append(attempt)
            return coarse
        failed=(~flag).nonzero(as_tuple=False).flatten();n=len(failed)
        bucket=next((v for v in stats['buckets'] if n<=v<=batch),batch)
        extra=flag.nonzero(as_tuple=False).flatten()[:bucket-n]
        index=torch.cat((failed,extra)).sort().values
        # Keep the original residual context/action batch and matrix-multiply
        # shape. Only the unused live physical rows are padded with zeros.
        if callable(residual):
            def selected_residual(live,dt):
                full=dict(live)
                for k in ['actual_normal_impulse_Ns','actual_tangent_impulse_world_Ns','attraction_impulse_world_Ns','gap']:
                    value=live[k]
                    full[k]=value.new_zeros((batch,)+tuple(value.shape[1:])).index_copy(0,index,value)
                return residual(full,dt).index_select(0,index)
        elif torch.is_tensor(residual):selected_residual=residual.index_select(0,index)
        else:selected_residual=residual
        # A selector-only wrapper retains the original FULL-batch near/far
        # branch. It adds no transition and alters no integration arithmetic.
        owner=next(c for c in type(self).__mro__ if c.__module__=='cad_contact_physics' and 'step' in c.__dict__)
        original_selector=owner.__dict__['step']
        selector_globals=dict(original_selector.__globals__)
        # This FUNCTION's only bool() is the conservative regime test. Clone
        # its globals; other class methods retain their real bool() checks.
        # In particular, position projection must never inherit this override.
        selector_globals['bool']=lambda value:original_near
        forced_selector=FunctionType(original_selector.__code__,selector_globals,
            original_selector.__name__,original_selector.__defaults__,original_selector.__closure__)
        forced_selector.__kwdefaults__=original_selector.__kwdefaults__
        owner.step=forced_selector
        try:
            fine=self._adaptive_numerical_reference_step(self,subset(initial,index,batch),action.index_select(0,index),selected_residual)
            fine_flag=self.last_physics_feasible.detach().clone();fine_count=int(self._load_aware_microsteps)
            output=merge(saved,fine,index,flag,batch)
            for k,old in audits.items():
                if hasattr(self,k):setattr(self,k,merge(old,getattr(self,k),index,flag,batch))
        finally:
            owner.step=original_selector
        stats['retries']+=1;stats['failed_rows']+=n;stats['fine_rows_computed']+=len(index)
        stats['original_fine_rows_avoided']+=batch-len(index);stats['fine_row_microsteps']+=fine_count*len(index)
        attempt.update(retry=True,failed_rows=n,fine_batch=len(index),fine_microsteps=fine_count,
            index=index.cpu().tolist(),fine_feasible=fine_flag.cpu().tolist(),
            returned_feasible=self.last_physics_feasible.cpu().tolist(),coarse_accepted_rows_bitwise_retained=True)
        stats['attempts'].append(attempt)
        return output
    physics.step=MethodType(step,physics);physics._compacted_retry_installed=True
    return dict(original_receipt,compacted_retry=stats,
        scope='Per-row exact coarse/fine selection; complete fine solver only on failed bucket')
