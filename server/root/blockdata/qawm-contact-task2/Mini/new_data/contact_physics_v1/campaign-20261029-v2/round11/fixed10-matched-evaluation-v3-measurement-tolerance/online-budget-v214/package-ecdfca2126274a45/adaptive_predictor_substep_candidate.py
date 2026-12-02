"""Inference-only adaptive integration; failed coarse controls are recomputed.

Every rejected coarse trajectory is retained in counters. A retry starts from
the same input state and uses the original0.5ms solver, including all residual
callbacks and final constraints. This adapter changes no network or contact law.
"""
from dataclasses import fields,replace
import hashlib
from types import MethodType

from predictor_substep_candidate import install as numerical_resolution


def install(physics,near_substep_s):
    import torch
    if near_substep_s not in (.0005,.001,.002,.005,.01):raise ValueError('Undeclared integration candidate')
    if hasattr(physics,'_adaptive_numerical_reference_step'):raise RuntimeError('Use a fresh physics instance')
    base=numerical_resolution(physics,.0005)
    stats=dict(coarse_substep_s=near_substep_s,fine_substep_s=.0005,controls=0,retries=0,
        actual_microsteps_including_retries=0,attempts=[],training_or_QAT_admitted=False,
        source_sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest())
    if near_substep_s==.0005:return dict(base,adaptive_integration=stats)
    physics._adaptive_numerical_reference_step=physics.step.__func__
    physics._adaptive_numerical_stats=stats

    def adaptive_step(self,state,action,residual=None):
        # Cloning preserves the incoming value and autograd path without
        # depending on mutation details inside the failed coarse attempt.
        reference=replace(state,**{field.name:getattr(state,field.name).clone()
            for field in fields(state) if torch.is_tensor(getattr(state,field.name))})
        numerical_resolution(self,near_substep_s)
        try:
            output=self._adaptive_numerical_reference_step(self,state,action,residual)
            coarse_flag=self.last_physics_feasible.detach().clone()
            coarse_count=int(self._load_aware_microsteps)
        finally:numerical_resolution(self,.0005)
        self._adaptive_numerical_stats['controls']+=1
        self._adaptive_numerical_stats['actual_microsteps_including_retries']+=coarse_count
        attempt=dict(coarse_feasible=coarse_flag.cpu().tolist(),coarse_microsteps=coarse_count,retry=False)
        if not bool(coarse_flag.all()):
            # The original solver's result/flag is used as-is; failure is
            # never overwritten by a success constant or a projected action.
            output=self._adaptive_numerical_reference_step(self,reference,action,residual)
            fine_count=int(self._load_aware_microsteps)
            self._adaptive_numerical_stats['retries']+=1
            self._adaptive_numerical_stats['actual_microsteps_including_retries']+=fine_count
            attempt.update(retry=True,fine_microsteps=fine_count,fine_feasible=self.last_physics_feasible.detach().cpu().tolist())
        self._adaptive_numerical_stats['attempts'].append(attempt)
        return output

    physics.step=MethodType(adaptive_step,physics)
    return dict(base,adaptive_integration=stats,near_substep_s=near_substep_s,
        scope='Inference-only coarse-to-fine candidate; retry whole failed control from original input')
