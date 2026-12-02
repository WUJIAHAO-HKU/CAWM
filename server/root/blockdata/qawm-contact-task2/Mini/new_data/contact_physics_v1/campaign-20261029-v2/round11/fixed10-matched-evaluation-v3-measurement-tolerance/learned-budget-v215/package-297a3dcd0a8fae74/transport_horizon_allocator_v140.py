"""Explicit development budget rule: retain H5 reach/release, H3 held transport.

This is a deterministic development allocator, not a trained PPO selector.
It never changes a candidate, its validity, the solver, or an executed action.
"""
from dataclasses import dataclass,asdict,replace
from pathlib import Path
from types import MethodType
import hashlib

@dataclass(frozen=True)
class HorizonSettings:
 default_horizon:int=5
 transport_horizon:int=3
 minimum_lift_m:float=5e-6
 maximum_finger_gap_m:float=2e-6
 minimum_target_distance_m:float=25e-6

def choose(gaps,xy,settings=HorizonSettings()):
 if gaps.shape!=(1,3) or xy.shape!=(1,):raise ValueError('One robot, three estimated gaps required')
 import torch
 finite=bool(torch.isfinite(gaps).all() and torch.isfinite(xy).all())
 carrying=finite and bool(gaps[0,2]>=settings.minimum_lift_m and
  gaps[0,:2].amax()<=settings.maximum_finger_gap_m and xy[0]>settings.minimum_target_distance_m)
 return settings.transport_horizon if carrying else settings.default_horizon

def install(policy,settings=HorizonSettings()):
 if hasattr(policy.planner,'_transport_horizon_allocator'):raise RuntimeError('Fresh planner required')
 assert (settings.default_horizon,settings.transport_horizon)==(5,3)
 assert policy.planner.budget.horizon==5
 original=policy.planner.plan
 receipt=dict(schema='qawm-public-belief-development-budget-v140',settings=asdict(settings),
  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
  learned_or_PPO_allocator=False,all_NN_and_physical_modules_retained=True,
  task_actions_or_candidates_overridden=False,hidden_simulator_input=False,
  common_all_float_ablation_and_precision_profiles=True)
 def plan(self,belief,*,budget=None,generator=None):
  nominal=(budget or self.budget).validate()
  gaps,_,_=policy.model.physics.gaps_and_normals(belief.physical)
  xy=(belief.physical.object_position_m[:,:2]-belief.goal_position_m[:,:2]).norm(dim=-1)
  h=choose(gaps,xy,settings);selected=replace(nominal,horizon=h).validate()
  evidence=dict(receipt,selected_horizon=h,nominal_budget=dict(nominal.__dict__),
   selected_budget=dict(selected.__dict__),estimated_gaps_m=gaps.detach().cpu().tolist(),
   visually_estimated_xy_distance_m=xy.detach().cpu().tolist())
  try:action,record=original(belief,budget=selected,generator=generator)
  except Exception as error:
   if isinstance(getattr(error,'record',None),dict):error.record['budget_allocation']=evidence
   raise
  record['budget_allocation']=evidence
  return action,record
 policy.planner.plan=MethodType(plan,policy.planner)
 policy.planner._transport_horizon_allocator=receipt
 return receipt

def unit_checks():
 import torch
 from types import SimpleNamespace
 s=HorizonSettings();far=torch.tensor([100e-6]);near=torch.tensor([10e-6])
 assert choose(torch.tensor([[0.,0.,10e-6]]),far,s)==3
 assert choose(torch.tensor([[100e-6,100e-6,0.]]),far,s)==5
 assert choose(torch.tensor([[0.,0.,0.]]),far,s)==5
 assert choose(torch.tensor([[0.,0.,10e-6]]),near,s)==5
 assert choose(torch.tensor([[10e-6,0.,10e-6]]),far,s)==5
 assert choose(torch.tensor([[float('nan'),0.,10e-6]]),far,s)==5
 @dataclass(frozen=True)
 class Budget:
  horizon:int=5
  candidates:int=16
  iterations:int=1
  profile:str='FP32'
  def validate(self):return self
 class Physics:
  def gaps_and_normals(self,state):return state.gaps,None,None
 class Planner:
  budget=Budget()
  def plan(self,belief,*,budget=None,generator=None):
   # Checking the original planner result passes through by object identity.
   self.received=budget;return action,{'budget':dict(budget.__dict__)}
 action=torch.tensor([.1,-.2,.3,-.4,.5]);policy=SimpleNamespace(model=SimpleNamespace(physics=Physics()),planner=Planner())
 receipt=install(policy,s)
 state=SimpleNamespace(gaps=torch.tensor([[0.,0.,10e-6]]),object_position_m=torch.zeros(1,3))
 belief=SimpleNamespace(physical=state,goal_position_m=torch.tensor([[100e-6,0.,0.]]))
 rng=torch.get_rng_state().clone();returned,record=policy.planner.plan(belief)
 assert returned is action and torch.equal(torch.get_rng_state(),rng)
 assert policy.planner.received==Budget(horizon=3)
 assert record['budget_allocation']['selected_horizon']==3 and policy.planner.budget==Budget(horizon=5)
 return dict(passed=True,checks=9,receipt=receipt,RNG_and_actions_unchanged=True)

if __name__=='__main__':
 import json
 print(json.dumps(unit_checks()))
