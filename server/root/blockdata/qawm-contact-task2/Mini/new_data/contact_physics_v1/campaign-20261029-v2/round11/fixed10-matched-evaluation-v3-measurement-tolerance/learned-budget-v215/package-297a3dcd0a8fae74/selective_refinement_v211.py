"""Inference-only selective fine integration, retaining the complete solver.

The full batch takes its original coarse path. Only failed rows take the fine
path. Neural callbacks retain their original batch/context shape. A changed
swept-contact integration regime falls back to the original full-batch retry.
"""
from dataclasses import fields,is_dataclass,replace
from types import MethodType
import hashlib
from pathlib import Path
import torch
import predictor_substep_candidate as resolution
from independent_adaptive_inference_v2 import clone,choose

def take(value,indices,batch):
    if torch.is_tensor(value):
        return value.index_select(0,indices) if value.ndim and value.shape[0]==batch else value
    if is_dataclass(value):return replace(value,**{f.name:take(getattr(value,f.name),indices,batch) for f in fields(value)})
    if isinstance(value,dict):return {k:take(v,indices,batch) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(take(v,indices,batch) for v in value)
    if isinstance(value,list):return [take(v,indices,batch) for v in value]
    return value

def scatter(coarse,fine,indices,batch):
    if torch.is_tensor(coarse) and torch.is_tensor(fine):
        if coarse.ndim and coarse.shape[0]==batch and fine.shape==(len(indices),*coarse.shape[1:]):
            return coarse.index_copy(0,indices,fine)
        return fine
    if is_dataclass(coarse) and is_dataclass(fine):
        return replace(coarse,**{f.name:scatter(getattr(coarse,f.name),getattr(fine,f.name),indices,batch) for f in fields(coarse)})
    if isinstance(coarse,dict) and isinstance(fine,dict):
        return {k:scatter(coarse[k],v,indices,batch) if k in coarse else v for k,v in fine.items()}
    if isinstance(coarse,tuple) and isinstance(fine,tuple):return tuple(scatter(a,b,indices,batch) for a,b in zip(coarse,fine))
    return fine

def expand_live(value,indices,batch):
    if torch.is_tensor(value):
        if value.ndim and value.shape[0]==len(indices):
            return value.new_zeros((batch,*value.shape[1:])).index_copy(0,indices,value)
        return value
    if isinstance(value,dict):return {k:expand_live(v,indices,batch) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(expand_live(v,indices,batch) for v in value)
    if isinstance(value,list):return [expand_live(v,indices,batch) for v in value]
    return value

def install(physics,near_substep_s=.002):
    if torch.is_grad_enabled():raise RuntimeError('Install in torch.no_grad; this is not a training change')
    if getattr(physics,'_selective_refinement_v201',False):raise RuntimeError('Use a fresh physics instance')
    reference=getattr(physics,'_adaptive_numerical_reference_step',None)
    if reference is None:reference=physics.step.__func__
    owner=next(c for c in type(physics).__mro__ if c.__module__=='cad_contact_physics' and 'step' in c.__dict__)
    # Preserve the geometry kernel's original batch shape. CUDA batched
    # reductions may round differently after shrinking B, even though each
    # contact is independent. The expensive integrator/contact solves remain
    # restricted to the failed subset; NN and geometry batching stay stable.
    geometry_scope=[None]
    for name in ['_finger_contact','_vertices']:
        original_geometry=getattr(physics,name)
        def geometry(state,*args,_original=original_geometry,**kwargs):
            scope=geometry_scope[0]
            if scope is None or len(state.object_position_m)!=len(scope[0]):
                return _original(state,*args,**kwargs)
            indices,batch,base=scope
            dense=scatter(base,state,indices,batch)
            return take(_original(dense,*args,**kwargs),indices,batch)
        setattr(physics,name,geometry)
    from selector_metadata import build as cached_metadata_selectors
    selector_owner,selectors=cached_metadata_selectors(physics,near_substep_s)
    assert selector_owner is owner
    # These exact cached functions avoid per-transition inspect/hash/file reads.
    def select(self,dt):
        owner.step,policy=selectors[dt];self.integration_policy=dict(policy)
    stats=dict(schema='qawm-selective-refinement-v211',controls=0,retries=0,
        actual_microsteps_including_retries=0,accepted_coarse_rows=0,refined_rows=0,
        coarse_row_microsteps=0,fine_row_microsteps=0,full_batch_fine_row_microsteps_avoided=0,
        mode_fallbacks=0,flag_host_transfers=0,attempts=[],
        selector_metadata_host_copies_per_attempt=1,selector_compilation_and_hashing_cached=True,all_neural_and_physical_modules_retained=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    physics._adaptive_numerical_stats=stats
    def audit_names(self):
        return [n for n in vars(self) if n.startswith('last_') or n in ['_valid_during_step','_guard_hit_during_step','_position_context','_load_aware_used']]
    def step(self,state,action,residual=None):
        if torch.is_grad_enabled():raise RuntimeError('Selective integration is inference-only')
        batch=len(action);initial=clone(state)
        select(self,near_substep_s)
        try:
            coarse=reference(self,state,action,residual)
            flag=self.last_physics_feasible.detach().clone();count=int(self._load_aware_microsteps)
            # One device->host boundary replaces repeated all/sum/tolist syncs.
            flags=flag.cpu().tolist();stats['flag_host_transfers']+=1
            indices_list=[i for i,ok in enumerate(flags) if not ok]
            saved=clone(coarse) if indices_list and near_substep_s!=.0005 else coarse
            audits={n:clone(getattr(self,n)) for n in audit_names(self)} if indices_list else {}
            parent_mode=getattr(self,'last_step_diagnostic',{}).get('mode','').startswith('near')
        finally:select(self,.0005)
        stats['controls']+=1;stats['actual_microsteps_including_retries']+=count
        stats['accepted_coarse_rows']+=batch-len(indices_list);stats['coarse_row_microsteps']+=batch*count
        attempt=dict(coarse_feasible=flags,coarse_microsteps=count,retry=False)
        output=coarse
        if indices_list and near_substep_s!=.0005:
            indices=torch.tensor(indices_list,device=action.device,dtype=torch.long)
            subset=len(indices)<batch
            if subset:
                # Context-dependent NN math keeps its original dense batch.
                # Only the contact solver/integrator consumes the smaller batch.
                if callable(residual):
                    def callback(live,dt):return residual(expand_live(live,indices,batch),dt).index_select(0,indices)
                elif torch.is_tensor(residual):callback=residual.index_select(0,indices)
                else:callback=residual
                geometry_scope[0]=(indices,batch,initial)
                try:fine=reference(self,take(initial,indices,batch),action.index_select(0,indices),callback)
                finally:geometry_scope[0]=None
                fine_mode=getattr(self,'last_step_diagnostic',{}).get('mode','').startswith('near')
                fine_count=int(self._load_aware_microsteps)
                stats['actual_microsteps_including_retries']+=fine_count
                stats['fine_row_microsteps']+=fine_count*len(indices)
                if fine_mode!=parent_mode:
                    # The original selector uses any-row swept contact. A
                    # subgroup must not silently change the numerical regime.
                    stats['mode_fallbacks']+=1;subset=False
                    fine=reference(self,initial,action,residual)
                    fine_count=int(self._load_aware_microsteps)
                    stats['actual_microsteps_including_retries']+=fine_count
                    stats['fine_row_microsteps']+=fine_count*batch
                else:stats['full_batch_fine_row_microsteps_avoided']+=fine_count*(batch-len(indices))
            else:
                fine=reference(self,initial,action,residual);fine_count=int(self._load_aware_microsteps)
                stats['actual_microsteps_including_retries']+=fine_count;stats['fine_row_microsteps']+=fine_count*batch
            fine_flag=self.last_physics_feasible.detach().clone()
            if subset:
                output=scatter(saved,fine,indices,batch)
                for name,old in audits.items():
                    if hasattr(self,name):setattr(self,name,scatter(old,getattr(self,name),indices,batch))
                self.last_physics_feasible=flag.index_copy(0,indices,fine_flag)
            else:
                output=choose(saved,fine,flag)
                for name,old in audits.items():
                    if hasattr(self,name):setattr(self,name,choose(old,getattr(self,name),flag))
                self.last_physics_feasible=torch.where(flag,flag,fine_flag)
            stats['retries']+=1;stats['refined_rows']+=len(indices_list)
            attempt.update(retry=True,refined_indices=indices_list,fine_batch_size=len(indices) if subset else batch,
                           fine_microsteps=fine_count,full_batch_mode_fallback=not subset and len(indices)<batch)
        stats['attempts'].append(attempt)
        return output
    physics.step=MethodType(step,physics);physics._selective_refinement_v201=True
    physics._independent_adaptive_installed=True;physics._adaptive_numerical_reference_step=reference
    return stats
