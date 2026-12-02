"""Exact early rejection of an already irreversibly invalid TRAIN window.

Accepted windows still compute every requested substep and their original
objective. Rejected partial controls are explicitly distinguished from complete
controls. This never changes inference planning or physical admissibility.
"""
from pathlib import Path
import functools,json,types
import torch

class _FailedMicrostep(RuntimeError):
    def __init__(self,validity,reasons):
        super().__init__('Computed monotone physical audit failed')
        self.validity=validity;self.reasons=reasons

class EarlyTrainingImaginationMixin:
    def imagine(self,*args,**kwargs):
        previous=getattr(self,'_early_training_context',None)
        active=bool(getattr(self,'training_abort_on_invalid_chain',False))
        context=dict(control=0,microstep=0,complete_masks=[])
        self._early_training_context=context if active else None
        self._early_training_last_failure=None
        try:return super().imagine(*args,**kwargs)
        except _FailedMicrostep as error:
            from full_model import InvalidPhysicalTrainingChain
            record=dict(partial_control_index=context['control'],partial_microstep=context['microstep'],
                computed_complete_controls=len(context['complete_masks']),
                computed_prefix_validity=context['complete_masks']+[error.validity],
                failed_monotone_audits=error.reasons,
                last_mask_semantics='Computed partial-control prefix only; true rows are unqualified for remaining substeps',
                uncomputed_substeps_treated_as_valid=False)
            self._early_training_last_failure=record
            self._early_training_counters['early_rejected_windows']+=1
            with (self._early_training_output/'EARLY_PHYSICS_FAILURES.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')
            raise InvalidPhysicalTrainingChain(context['control'],record['computed_prefix_validity']) from error
        finally:self._early_training_context=previous

def install(model,output):
    if isinstance(model,EarlyTrainingImaginationMixin):return model._early_training_counters
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    model.__class__=type('EarlyTraining'+type(model).__name__,(EarlyTrainingImaginationMixin,type(model)),{})
    model._early_training_context=None;model._early_training_last_failure=None;model._early_training_output=output
    counters=dict(early_rejected_windows=0,checked_substeps=0,accepted_windows_shortened=False,
        physical_bounds_or_model_equations_changed=False,inference_behavior_changed=False)
    model._early_training_counters=counters
    physics=model.physics
    original_step=physics.step;original_velocity=physics._velocity_solve;original_position=physics._project_positions
    def check():
        context=model._early_training_context
        if context is None or not context['control']:return
        masks={}
        base=getattr(physics,'_valid_during_step',None)
        if torch.is_tensor(base):masks['baseline']=base.detach().bool().reshape(-1)
        for name,field in [('last_position_audit','feasible'),('last_load_aware_residual_audit','valid')]:
            audit=getattr(physics,name,None)
            if audit is not None and torch.is_tensor(audit.get(field)):
                masks[name]=audit[field].detach().bool().reshape(-1)
        if not masks:return
        valid=torch.stack(list(masks.values())).all(0)
        if not bool(valid.all()):
            raise _FailedMicrostep(valid.cpu().tolist(),{k:v.cpu().tolist() for k,v in masks.items()})
    def step(self,*args,**kwargs):
        context=model._early_training_context
        if context is not None:context['control']+=1;context['microstep']=0
        result=original_step(*args,**kwargs)
        if context is not None:context['complete_masks'].append(self.last_physics_feasible.detach().bool().reshape(-1).cpu().tolist())
        return result
    def velocity(self,*args,**kwargs):
        context=model._early_training_context
        if context is not None:context['microstep']+=1;counters['checked_substeps']+=1
        result=original_velocity(*args,**kwargs);check();return result
    def position(self,*args,**kwargs):
        result=original_position(*args,**kwargs);check();return result
    physics.step=types.MethodType(step,physics)
    physics._velocity_solve=types.MethodType(velocity,physics)
    physics._project_positions=types.MethodType(position,physics)
    return counters

def install_objective_metadata():
    import joint_objective
    original=joint_objective.full_joint_objective
    @functools.wraps(original)
    def objective(model,*args,**kwargs):
        model._early_training_last_failure=None
        loss,prediction,stats=original(model,*args,**kwargs)
        record=getattr(model,'_early_training_last_failure',None)
        if record is not None:
            if loss is not None or prediction is not None:raise RuntimeError('Early-invalid window produced a training objective')
            stats=dict(stats,computed_controls=record['computed_complete_controls'],partial_control_failure=record,
                complete_control_count_excludes_partial=True)
        return loss,prediction,stats
    joint_objective.full_joint_objective=objective
