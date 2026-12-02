import dataclasses,json
import numpy as np
import pytest
import torch
from qawm_assembly.contact_physics_v1.contracts import VERSION,ROBOT_SHAPES,validate_observation,ActionV1
from qawm_assembly.contact_physics_v1.data import save_episode,load_episode
from qawm_assembly.contact_physics_v1.gates import require,write_report,REQUIREMENTS,GateError
from qawm_assembly.contact_physics_v1.planner import ContactMPPI,PlannerConfig
from qawm_assembly.contact_physics_v1.selector import BudgetActorCritic,BudgetSelector,PPOTrainer,PPOConfig,FEATURE_DIM,discounted_returns

def observation(group=26010000,step=0):
    result=dict(schema_version=VERSION,episode_id=group,step=step,rgb=np.zeros((2,512,512,3),np.uint8),camera_K=np.tile(np.eye(3),(2,1,1)),camera_world_from_camera=np.tile(np.eye(4),(2,1,1)),previous_action=np.zeros(5),time_remaining=np.ones(1))
    result.update({'robot_'+k:np.zeros(s) for k,s in ROBOT_SHAPES.items()})
    result['robot_finger_radius'][:]=15e-6
    return result

def test_public_input_boundary_and_camera_rotation():
    o=observation();validate_observation(o)
    with pytest.raises(ValueError):validate_observation(dict(o,object_pose=np.zeros(7)))
    o['camera_world_from_camera'][0,0,0]=-1
    with pytest.raises(ValueError):validate_observation(o)
    with pytest.raises(ValueError):ActionV1().validate([0,0,0,0,2])

def test_replay_split_hash_and_no_scripted_demos(tmp_path):
    obs=[observation(step=i) for i in range(3)]
    path=save_episode(tmp_path,obs,[np.zeros(5)]*2,[0,0],[False,True],reset_group=26010000,provenance={'collector':'bounded_random'})
    data,meta=load_episode(path);assert data['actions'].shape==(2,5)
    with pytest.raises(ValueError):load_episode(path,('holdout',))
    with pytest.raises(ValueError):save_episode(tmp_path,obs,[np.zeros(5)]*2,[0,0],[False,True],reset_group=26010000,provenance={'collector':'scripted_peel'})
    path.write_bytes(path.read_bytes()+b'corruption')
    with pytest.raises(ValueError):load_episode(path)

def test_gate_missing_failed_stale_cannot_launch(tmp_path):
    with pytest.raises(GateError):require(tmp_path,'collect','sha')
    for name in ('physics','vision'):
        write_report(tmp_path,name,dict.fromkeys(REQUIREMENTS[name],True),{'artifact':'unit fixture'},'sha')
    assert require(tmp_path,'collect','sha')
    with pytest.raises(GateError):require(tmp_path,'collect','new-source')
    with pytest.raises(GateError):require(tmp_path,'train','sha')

@dataclasses.dataclass
class FakeBelief:
    hidden:torch.Tensor
    def repeat_interleave(self,n):return FakeBelief(self.hidden.repeat_interleave(n,0))

class QuadraticModel:
    def predict(self,belief,actions,mode):
        class Result:pass
        r=Result();r.rewards=-((actions-.4)**2).sum(-1);r.uncertainty=torch.zeros_like(actions[...,:3]);return r

def test_mppi_optimizes_continuous_actions_and_keeps_rng():
    config=PlannerConfig(horizon=3,candidates=64,iterations=3,elites=8)
    planner=ContactMPPI(QuadraticModel(),config,seed=4);b=FakeBelief(torch.zeros(1,128))
    a=planner.plan(b);state=planner.generator.get_state().clone()
    assert a.shape==(5,) and a.abs().max()<=1
    assert ((a-.4)**2).mean()<.3
    planner.plan(b);assert not torch.equal(state,planner.generator.get_state())
    planner.set_budget(True);assert planner.config.horizon==3 and planner.config.candidates==512
    planner.reset();assert planner.mean is None

def test_selector_cadence_and_real_ppo_update(tmp_path):
    actor=BudgetActorCritic();x=torch.randn(20,FEATURE_DIM);selector=BudgetSelector(actor)
    first=selector.choose(x[:1]);assert all(selector.choose(x[:1])==first for _ in range(4))
    with pytest.raises(GateError):PPOTrainer(actor,tmp_path,'sha')
    for name in ('closed_loop','fixed_budget_evaluation'):
        write_report(tmp_path,name,dict.fromkeys(REQUIREMENTS[name],True),{'artifact':'unit fixture'},'sha')
    trainer=PPOTrainer(actor,tmp_path,'sha',PPOConfig(updates_per_round=2))
    with torch.no_grad():
        logits,values=actor(x);dist=torch.distributions.Categorical(logits=logits);choices=dist.sample();logs=dist.log_prob(choices)
    original=next(actor.parameters()).detach().clone()
    trainer.update(x,choices,logs,torch.randn(20),values)
    assert trainer.actual_updates==2 and not torch.equal(original,next(actor.parameters()))
    assert torch.allclose(discounted_returns(torch.tensor([1.,2.,3.]),torch.tensor([False,True,True]),1),torch.tensor([3.,2.,3.]))
