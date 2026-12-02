"""Check rho=0 against the real original MPPI loop, using a test predictor.

This is a planner algorithm test; it is not a learned-model evaluation.
"""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import json
import sys
import torch
from correlated_mppi_candidate import install

ROOT=Path(__file__).resolve().parent
R=ROOT.parent
plan=json.loads((R/'intermediate-M0-H5-complete-native-v24-temporal-RGB/plan.json').read_text())
spec=importlib.util.spec_from_file_location('checked_actual_original_mppi',plan['planner']['path'])
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
torch.set_num_threads(2)

class TestBelief:
    def __init__(self,batch=1):self.hidden=torch.zeros(batch,128)
    def repeat_interleave(self,n):return TestBelief(len(self.hidden)*n)

class TestPredictor:
    def __init__(self):self.training=False;self.calls=0
    def imagine(self,belief,actions,mode):
        self.calls+=1
        position=actions[...,:3].cumsum(1)*.01
        reward=-((position-.02)**2).sum(-1)-(actions**2).sum(-1)*.003
        q=torch.zeros(*actions.shape[:2],4);q[...,0]=1
        return SimpleNamespace(reward=reward,step_validity=torch.ones(actions.shape[:2],dtype=torch.bool),
            object_position_m=position,object_velocity_m_s=position,object_quaternion_wxyz=q)

class TestPlanner(module.FormalMPPI):
    def _check_ready(self,belief):
        assert self.qualification==dict(scope='test_predictor_only_not_model_evaluation')

def run(planner):
    generator=torch.Generator().manual_seed(20261102)
    return [planner.plan(TestBelief(),generator=generator) for _ in range(2)]

results=[]
original_update=module.mppi_update
for H in [1,5,10]:
    module.mppi_update=original_update
    budget=module.MPPIBudget(horizon=H,candidates=16,iterations=2)
    kwargs=dict(budget=budget,qualification=dict(scope='test_predictor_only_not_model_evaluation'))
    reference_model=TestPredictor();baseline=TestPlanner(reference_model,**kwargs)
    reference=run(baseline)
    candidate_model=TestPredictor();candidate=TestPlanner(candidate_model,**kwargs)
    install(candidate,rho=0)
    actual=run(candidate)
    for (a,ar),(b,br) in zip(reference,actual):
        assert torch.equal(a,b)
        assert ar['returned_sequence']==br['returned_sequence']
        assert ar['returned_score']==br['returned_score']
        assert ar['iterations']==br['iterations']
        assert br['returned_mean_re_evaluated'] and br['returned_feasible']
    assert reference_model.calls==candidate_model.calls==6
    results.append(dict(horizon=H,iterations=2,candidates=16,warm_start_calls=2,
        actual_returned_action_bitwise_equal=True,all_scores_weights_proposals_equal=True,
        each_returned_mean_re_evaluated=True,total_prediction_calls=6))
result=dict(phase='passed_original_full_loop_rho_zero_and_warm_start_equivalence',results=results,
    predictor='Explicit synthetic test predictor, never used in native control or training',
    actual_model_actions_executed=0,formal_result=False)
(ROOT/'LOOP_EQUIVALENCE_TESTS.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
