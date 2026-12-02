"""Small CPU contract tests, not physical validation or task performance."""
import argparse,json,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--model-source',required=True);p.add_argument('--runtime',required=True);p.add_argument('--public-shard',required=True);p.add_argument('--fit-shard',required=True);a=p.parse_args()
sys.path[:0]=[a.model_source,a.runtime]
import torch
torch.set_num_threads(2)
from full_model import FullVisualQAWMContact,VisualContactGraph,ARCHITECTURE,InvalidPhysicalTrainingChain
from joint_losses import event_loss,gaussian_reprojection_nll,symmetric_corner_loss
from joint_objective import grounding_objective,batch_windows
from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig,PublicObservation
from integrated_entry import prepare_integrated_model

results=[]
def check(name,fn):
    fn();results.append(dict(name=name,passed=True))

def edge_shapes_and_visual_gradients():
    graph=VisualContactGraph();nr=torch.randn(2,4,12);er=torch.randn(2,3,12)
    nv=torch.randn(2,4,64,requires_grad=True);ev=torch.randn(2,3,32,requires_grad=True);h=torch.randn(2,128,requires_grad=True)
    n,e=graph(nr,er,nv,ev,h);(n.square().mean()+e.square().mean()).backward()
    assert n.shape==(2,4,64) and e.shape==(2,3,32)
    assert all(x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().max()>0 for x in (nv,ev,h))
    assert all(m[-1].weight.grad is not None and m[-1].weight.grad.abs().max()>0 for m in graph.edge_updates)
check('two_round_edges_nodes_receive_visual_and_history_gradients',edge_shapes_and_visual_gradients)

def unknown_events_are_not_negatives():
    x=torch.randn(1,3,3,requires_grad=True);target=torch.zeros_like(x);mask=torch.zeros_like(x);confidence=torch.ones_like(x)
    loss,report=event_loss(x,target,mask,confidence);loss.backward()
    assert loss.item()==0 and x.grad.eq(0).all() and report['known_slots']==0
    x.grad=None;mask[0,1,2]=1;target[0,1,2]=1
    loss,_=event_loss(x,target,mask,confidence);loss.backward()
    assert x.grad[0,1,2]<0 and x.grad.ne(0).sum()==1
check('nine_event_unknown_masks_preserve_only_known_slot',unknown_events_are_not_negatives)

def proper_score_trains_scale():
    pos=torch.tensor([[0.,0.,1.]],requires_grad=True);sigma=torch.full((1,3),.01,requires_grad=True)
    K=torch.eye(3)[None,None].repeat(1,2,1,1);K[:,:,0,0]=100.;K[:,:,1,1]=100.
    c=torch.eye(4)[None,None].repeat(1,2,1,1);target=torch.zeros(1,2,2)
    loss,report=gaussian_reprojection_nll(pos,sigma,target,torch.ones(1,2),K,c);loss.backward()
    assert report['count']==2 and sigma.grad.isfinite().all() and sigma.grad.abs().max()>0
check('proper_image_score_propagates_uncertainty_gradient',proper_score_trains_scale)

raw=torch.load(a.public_shard,map_location='cpu',weights_only=True)
fit=torch.load(a.fit_shard,map_location='cpu',weights_only=True)
torch.manual_seed(0);model=FullVisualQAWMContact(NativeCubeModelConfig(keypoint_kernel_size=5))
prepare_integrated_model(model,backend='tensor',compile_geometry=False,strict=False,observer_source=None)
observation=PublicObservation.from_dict({k:v[:1] for k,v in raw['observations'].items()})

def learned_observation_no_fitter():
    import sys
    before=set(sys.modules);belief=model.observe(observation)
    assert belief.physical.finger_rotation_m.shape==(1,2,3,3)
    assert belief.physical.finger_joint_position_m.shape==(1,2)
    assert belief.event_logits.shape==(1,3,3)
    assert belief.orientation_raw.requires_grad and belief.keypoint_pixels.requires_grad
    assert not belief.velocity_valid.any()
    assert not any('fitter' in n or 'online_rgb_observer' in n or 'generate_fit_sidecars' in n for n in set(sys.modules)-before)
    rejected=False
    try:model.imagine(belief,torch.zeros(1,1,5))
    except ValueError:rejected=True
    assert rejected,'An unqualified first neural observation cannot fabricate velocity or motion readiness'
check('learned_observe_uses_public_RGB_and_robot_CAD_not_fitted_pose',learned_observation_no_fitter)

def imagined_boundary_and_batch_shapes():
    from dataclasses import replace
    class ContractOnlyPhysics:
        # Synthetic interface double; this does not validate physical dynamics.
        def gaps_and_normals(self,state):
            B=len(state.object_position_m)
            return torch.zeros(B,3),torch.zeros(B,2,3),torch.zeros(B,2,3)
        def step(self,state,action,local_impulse):
            self.last_physics_feasible=torch.tensor([True,False])
            return state,torch.zeros(2,3,3)
    belief=model.observe(observation).repeat_interleave(2)
    belief=replace(belief,geometry_valid=torch.ones(2,2,dtype=torch.bool),velocity_valid=torch.ones(2,1,dtype=torch.bool))
    old=model.physics;model.physics=ContractOnlyPhysics()
    original_encode=model.vision.encode
    def forbidden(*args,**kwargs):raise AssertionError('Future imagination called RGB encoder')
    model.vision.encode=forbidden
    try:
        pred=model.imagine(belief,torch.zeros(2,2,5))
        assert pred.reward.shape==(2,2) and pred.event_logits.shape==(2,2,3,3)
        assert pred.step_validity.shape==(2,2) and pred.step_validity.dtype==torch.bool
        assert pred.step_validity.tolist()==[[True,True],[False,False]]
        assert pred.feasible.tolist()==[[True,True],[False,False]]
        model.training_abort_on_invalid_chain=True
        try:
            model.imagine(belief,torch.zeros(2,10,5))
            raise AssertionError('A failed H1 prefix cannot count as completed H10 training')
        except InvalidPhysicalTrainingChain as error:
            assert error.step==1 and len(error.validity)==1
        finally:model.training_abort_on_invalid_chain=False
    finally:model.physics=old;model.vision.encode=original_encode
check('B2_reward_event_validity_shapes_and_imagination_no_RGB',imagined_boundary_and_batch_shapes)

def real_visual_gradient_routes():
    episode=dict(raw=raw,fit=fit)
    model.zero_grad(set_to_none=True)
    frame=int(fit['fit_valid'].nonzero()[0])
    loss,stats=grounding_objective(model,episode,frame,0,'cpu')
    assert loss.isfinite();loss.backward()
    names=['vision.features.0.weight','vision.keypoints.weight','orientation_head.2.weight','visibility_head.weight','uncertainty_head.weight','fusion.0.weight','posterior.weight_ih']
    parameters=dict(model.named_parameters())
    gradients={n:float(parameters[n].grad.abs().max()) if parameters[n].grad is not None else 0 for n in names}
    assert all(torch.isfinite(parameters[n].grad).all() for n in names if parameters[n].grad is not None),gradients
    assert gradients['vision.features.0.weight']>0 and gradients['vision.keypoints.weight']>0 and gradients['visibility_head.weight']>0
    # Initial geometry can be invalid: report actual orientation gradient rather
    # than pretending every raw frame supports all pose components.
    results.append(dict(name='actual_RGB_grounding_gradient_routes',passed=True,frame=frame,gradients=gradients,stats=stats))
check('real_public_RGB_grounding_backward_is_finite',real_visual_gradient_routes)

def true_batch_grounding_contract():
    episode=dict(raw=raw,fit=fit,events={k:torch.zeros(len(raw['actions']),3,3) for k in ('event_target','event_mask','event_confidence')},qa=torch.ones(len(raw['actions']),dtype=torch.bool))
    frame=int(fit['fit_valid'].nonzero()[0])
    batch=batch_windows([(episode,frame),(episode,frame)],0,0)
    single,_=grounding_objective(model,episode,frame,0,'cpu')
    combined,report=grounding_objective(model,batch,0,0,'cpu')
    assert torch.allclose(single,combined,rtol=1e-5,atol=1e-6)
    assert len(report['neural_geometry_valid'])==2
check('true_B2_public_grounding_matches_repeated_single_example',true_batch_grounding_contract)

print(json.dumps(dict(architecture=ARCHITECTURE,tests=results,logical_parameters=sum(v.numel() for v in model.parameters()),
    source_truth_used=False,optimizer_updates=0,qualification_promoted=False),indent=2))
