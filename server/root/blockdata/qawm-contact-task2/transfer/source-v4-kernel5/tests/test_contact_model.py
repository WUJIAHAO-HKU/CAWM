from dataclasses import replace
import pytest
import torch
from qawm_assembly.contact_physics_v1.model import ContactWorldModel, Belief
from qawm_assembly.contact_physics_v1.vision import GeometryEstimate
from qawm_assembly.contact_physics_v1.physics import PhysicalState, PhysicsParams, PhysicsStepper, contact_geometry
from qawm_assembly.contact_physics_v1.training import validate_window, assert_training_gates

def make_belief(model,B=2):
    p=torch.tensor([[0.,0.,32e-6]]).repeat(B,1);r=torch.full((B,1),25e-6)
    n=torch.tensor([[.08,-.05,1.]]).repeat(B,1);n=n/torch.linalg.vector_norm(n,dim=-1,keepdim=True)
    d=torch.full((B,1),7e-6);p[:,2]=(d[:,0]+r[:,0])/n[:,2]
    fingers=torch.tensor([[[-70e-6,0.,32e-6],[70e-6,0.,32e-6]]]).repeat(B,1,1)
    g=GeometryEstimate(p,torch.zeros_like(p),r,n,d,p+torch.tensor([[100e-6,0,0]]),torch.ones(B,1),torch.eye(3)[None].repeat(B,1,1)*1e-12,torch.ones(B,2,dtype=torch.bool),torch.ones(B,1),torch.ones(B,1))
    s=PhysicalState(p,torch.zeros_like(p),r,fingers,torch.zeros_like(fingers),torch.full((B,1),10e-6),n,d,torch.tensor([[0.,0.,1.]]).repeat(B,1))
    return Belief(s,torch.zeros(B,128),g,torch.zeros(B,128),{'time_remaining':torch.ones(B,1)})

def small_model():return ContactWorldModel(physics=PhysicsStepper(PhysicsParams(control_dt=.1,solver_dt=.1,gravity=0.)))

def test_all_three_modes_h10_and_belief_repetition():
    model=small_model();belief=make_belief(model);actions=torch.zeros(2,10,5)
    for mode in model.modes:
        result=model.predict(belief,actions,mode)
        assert result.position.shape==(2,10,3)
        assert result.rewards.shape==(2,10)
        assert result.contact_probabilities.shape==(2,10,3)
        assert result.event_probabilities.shape==(2,10,4)
        assert torch.isfinite(result.position).all()
        assert torch.isfinite(result.rewards).all()
        assert (result.uncertainty>0).all()
        if mode=='physics_only':assert torch.count_nonzero(result.residuals)==0
    assert belief.repeat_interleave(3).physical.position.shape==(6,3)
    assert not result.final_belief.detach().hidden.requires_grad

def test_plane_convention_consistent_and_contact_history_preserved():
    model=small_model();belief=make_belief(model,B=1)
    gaps,_,_=contact_geometry(belief.physical)
    assert gaps[0,2].abs()<1e-10
    nodes,edges=model._graph_inputs(belief.physical,belief.geometry)
    point=belief.physical.position+nodes[:,3,:3]*model.position_scale
    assert torch.allclose((point*belief.physical.table_normal).sum(-1,keepdim=True),belief.physical.table_offset,atol=1e-10)
    model.contact_head.weight.data.zero_();model.contact_head.bias.data.fill_(-20)
    result=model.predict(belief,torch.zeros(1,1,5),'physics_only')
    assert result.states[0].contact_prob[0,2]>.5
    assert result.contact_probabilities[0,0,2]<1e-5

def test_reward_gradients_and_time_remaining_conditioning():
    model=small_model();belief=make_belief(model,B=1);actions=torch.zeros(1,2,5)
    full=model.predict(belief,actions,'learned_only')
    empty=model.predict(replace(belief,proprio={'time_remaining':torch.zeros(1,1)}),actions,'learned_only')
    assert not torch.allclose(full.rewards,empty.rewards)
    (full.rewards.square().mean()+full.position.square().mean()).backward()
    assert model.reward_head[-1].weight.grad is not None
    assert torch.isfinite(model.recurrent.weight_hh.grad).all()

def test_hybrid_zero_residual_backward_is_finite():
    model=small_model();belief=make_belief(model,B=1)
    result=model.predict(belief,torch.zeros(1,2,5),'hybrid')
    objective=result.rewards.square().mean()+(result.position/model.position_scale).square().mean()
    objective.backward()
    gradients=[p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)

def test_no_privileged_training_inputs_and_mandatory_gates():
    with pytest.raises(ValueError):validate_window({'object_position':torch.zeros(1,3)})
    with pytest.raises(RuntimeError):assert_training_gates({})
    assert_training_gates(dict(geometry_qualified=True,physics_qualified=True,coverage_passed=True,split_integrity_passed=True))

def test_public_rgb_training_loss_and_holdout_metrics():
    from test_contact_vision import render_scene
    from qawm_assembly.contact_physics_v1.contracts import ROBOT_SHAPES
    from qawm_assembly.contact_physics_v1.training import TrainingConfig,training_loss,evaluate_prediction
    image,camera,*_=render_scene();length=11
    model=small_model()
    proprio={k:torch.zeros(1,length,*shape) for k,shape in ROBOT_SHAPES.items()}
    proprio['finger_positions'][:]=torch.tensor([[[-70e-6,0.,25e-6],[70e-6,0.,25e-6]]])
    proprio['finger_targets'][:]=proprio['finger_positions']
    proprio['finger_radius'][:]=10e-6
    proprio['previous_action']=torch.zeros(1,length,5)
    proprio['time_remaining']=torch.ones(1,length,1)
    batch=dict(images=image[:,None].repeat(1,length,1,1,1,1),camera_K=camera.K[:,None].repeat(1,length,1,1,1),camera_world_from_camera=camera.world_from_camera[:,None].repeat(1,length,1,1,1),proprio=proprio,actions=torch.zeros(1,length-1,5),rewards=torch.zeros(1,length-1),valid=torch.ones(1,length-1),split='train',episode_ids=torch.tensor([26010000]),burn_in=8)
    config=TrainingConfig(mode='learned_only')
    loss,metrics=training_loss(model,batch,config)
    assert torch.isfinite(loss) and metrics['visible_fraction']>0
    loss.backward()
    assert torch.isfinite(model.cnn.encoder[0].weight.grad).all()
    heldout=dict(batch,split='holdout',episode_ids=torch.tensor([26020000]))
    report=evaluate_prediction(model,[heldout],config)
    assert report['episode_ids']==[26020000]
    assert len(report['horizons'])==2
    assert report['horizons'][0]['count']==1
    assert report['horizons'][0]['constant_position_rmse_m']<1e-10
    with pytest.raises(ValueError):training_loss(model,heldout,config)
