"""Feasibility backtracking for a learned-model MPPI update.

The weighted update, candidate bank and learned scores are unchanged. When
the returned sequence is invalid, shrink the update towards a model-evaluated
feasible sequence and re-evaluate each trial with the same complete model.
No state truth, task-action template, action projection or validity override.
"""
import copy
import hashlib
from pathlib import Path
import sys
from types import MethodType


def install(planner):
    import torch
    if getattr(planner,'_feasibility_backtracking_installed',False):raise RuntimeError('Use a fresh planner')
    module=next(sys.modules[base.__module__] for base in planner.__class__.__mro__
        if base.__module__ in sys.modules and hasattr(sys.modules[base.__module__],'trajectory_scores')
        and hasattr(sys.modules[base.__module__],'PlanningFailure'))
    original=planner.plan
    configuration=dict(factors=[.5,.25,.125,.0625,0.],
        anchor='current nominal if catalogue-valid, otherwise highest learned-score feasible candidate',
        each_trial_full_model_re_evaluated=True,physical_validity_overridden=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),development_only=True)

    @torch.no_grad()
    def plan(self,belief,*,budget=None,generator=None):
        try:return original(belief,budget=budget,generator=generator)
        except module.PlanningFailure as error:
            if str(error)!='weighted_mean_infeasible':raise
            record=error.record
            catalogue=record['iterations'][-1]
            flags=catalogue['feasible'];scores=catalogue['scores']
            feasible=[i for i,valid in enumerate(flags) if valid]
            if not feasible:raise
            anchor_index=0 if flags[0] else max(feasible,key=lambda i:scores[i])
            anchor=belief.hidden.new_tensor(catalogue['proposals'][anchor_index])
            target=belief.hidden.new_tensor(record['returned_sequence'])
            backtracking=dict(configuration,anchor_index=anchor_index,original_weighted_mean=target.cpu().tolist(),
                original_mean_score=record.get('returned_score'),original_mean_feasible=False,
                original_failure='weighted_mean_infeasible',trials=[])
            b=(budget or self.budget).validate()
            for factor in configuration['factors']:
                trial=anchor+factor*(target-anchor)
                predicted=self.model.imagine(belief,trial[None],mode=self.mode)
                trial_score,valid=module.trajectory_scores(predicted,b)
                attempt=dict(factor=factor,returned_feasible=bool(valid[0]),score=float(trial_score[0]),
                    step_validity=predicted.step_validity.cpu().tolist())
                backtracking['trials'].append(attempt)
                if not bool(valid[0]):continue
                self._warm_sequence=trial.detach().clone()
                backtracking.update(accepted_factor=factor,accepted_sequence_re_evaluated=True)
                record.update(outcome='plan_ready',feasibility_backtracking=backtracking,
                    returned_sequence=trial.cpu().tolist(),returned_score=float(trial_score[0]),returned_feasible=True,
                    returned_mean_re_evaluated=True,returned_sequence_is_weighted_mean=False,
                    best_sample_substitution=bool(factor==0 and anchor_index!=0),
                    first_action=trial[0].cpu().tolist())
                self._record(record)
                return trial[0].clone(),record
            record.update(outcome='no_feasible_backtracked_update',feasibility_backtracking=backtracking,
                returned_feasible=False,executed_actions=0)
            self._record(record)
            raise module.PlanningFailure(record['outcome'],record) from error

    planner.plan=MethodType(plan,planner)
    planner._feasibility_backtracking_installed=True
    return configuration
