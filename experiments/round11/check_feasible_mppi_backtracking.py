"""Exercise mean rejection, re-evaluated recovery and complete rejection.

Explicit test predictors are used only for optimizer tests, never control.
"""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import json
import sys
import torch

from feasible_mppi_backtracking import install

ROOT=Path(__file__).resolve().parent;R=ROOT.parent
plan=json.loads((R/'intermediate-M0-H5-complete-native-v25-AR1-MPPI/plan.json').read_text())
spec=importlib.util.spec_from_file_location('backtracking_original_mppi',plan['planner']['path'])
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)

class TestBelief:
    hidden=torch.zeros(1,128)

class TestPlanner(module.FormalMPPI):
    def __init__(self,reject_all=False,normal=False):
        self.model=self;self.reject_all=reject_all;self.normal=normal;self.calls=0
        self.budget=module.MPPIBudget(horizon=5,candidates=16,iterations=1)
        self.mode='hybrid';self._warm_sequence=None;self.record_callback=None
    def plan(self,belief,*,budget=None,generator=None):
        if self.normal:return torch.ones(5)*.1,dict(outcome='original_healthy_return')
        anchor=torch.zeros(5,5);target=torch.ones(5,5)
        record=dict(iterations=[dict(proposals=[anchor.tolist(),(-target).tolist()],feasible=[True,True],scores=[0.,1.])],
            returned_sequence=target.tolist(),returned_score=2.,returned_feasible=False)
        raise module.PlanningFailure('weighted_mean_infeasible',record)
    def imagine(self,belief,actions,mode):
        self.calls+=1
        valid=not self.reject_all and bool(actions.abs().max()<=.26)
        xyz=actions[...,:3];q=torch.zeros(*actions.shape[:2],4);q[...,0]=1
        return SimpleNamespace(reward=actions.sum(-1),step_validity=torch.full(actions.shape[:2],valid,dtype=torch.bool),
            object_position_m=xyz,object_velocity_m_s=xyz,object_quaternion_wxyz=q)

normal=TestPlanner(normal=True);install(normal);action,record=normal.plan(TestBelief())
assert torch.equal(action,torch.ones(5)*.1) and normal.calls==0
recover=TestPlanner();install(recover);action,record=recover.plan(TestBelief())
assert recover.calls==2 and torch.equal(action,torch.ones(5)*.25)
assert record['feasibility_backtracking']['accepted_factor']==.25
assert record['returned_feasible'] and record['returned_mean_re_evaluated']
reject=TestPlanner(reject_all=True);install(reject)
try:reject.plan(TestBelief());raise AssertionError('All-invalid trials returned an action')
except module.PlanningFailure as error:
    assert str(error)=='no_feasible_backtracked_update' and error.record['executed_actions']==0
assert reject.calls==5
result=dict(phase='passed_re_evaluated_backtracking_and_all_invalid_rejection',
    healthy_original_action_unchanged=True,recovery_after_two_actual_test_rollouts=True,
    no_action_returned_when_all_five_trials_invalid=True,physical_flags_overridden=False,
    actual_model_actions_executed=0,formal_admitted=False,
    scope='Test-predictor optimizer behavior only; not learned-model task success')
(ROOT/'BACKTRACKING_TESTS.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
