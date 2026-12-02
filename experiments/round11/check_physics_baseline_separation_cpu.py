"""Exercise B1's physical-dynamics separation using actual model predictions.

Perception/reward/event representations remain shared and are disclosed.
This checks predictor identity; it is neither a task trial nor a training run.
"""
from pathlib import Path
import copy,hashlib,json,sys,time,traceback
ROOT=Path(__file__).resolve().parent;R=ROOT.parent
trial=R/'intermediate-M0-H5-complete-native-v27-observable-MPPI'
plan=json.loads((trial/'plan.json').read_text())
sys.path[:0]=[str(ROOT),plan['package']['path'],plan['model_source']['path'],plan['runtime']['path'],plan['framework']['path']]
import torch
torch.set_num_threads(2)
from full_model import restore_full_model
from Mini.contact_physics_v1.native_model.contracts import PublicObservation
from pixel_likelihood_goal_plane_candidate import install as pixel_goal
from temporal_rgb_keypoint_candidate import install as RGB_tracking
state=dict(phase='setup',formal=False,optimizer_updates=0,robot_actions_executed=0)
def save(**v):
    state.update(v,epoch=time.time());p=ROOT/'status.pending';p.write_text(json.dumps(state,indent=2));p.replace(ROOT/'status.json')
save()
try:
    payload=torch.load(plan['checkpoint']['path'],map_location='cpu',weights_only=True)
    model=restore_full_model(payload,runtime_path=plan['runtime']['path'],runtime_sha256=plan['runtime']['sha256'],device='cpu',backend='tensor').eval()
    from coupled_friction_completion_candidate import install as friction
    from normal_projection_history_candidate import install as history
    from consistent_residual_certificate_candidate import install as cone
    from joint_contact_velocity_candidate import install as jaw
    for installer in [friction,history,cone,jaw]:installer(model)
    pixel_goal(model);RGB_tracking(model)
    raw=torch.load(R/'intermediate-M0-H5-complete-native-v26-feasible-MPPI/seed202610902/public-observation-000.pt',map_location='cpu',weights_only=True)
    o=PublicObservation.from_dict(raw,512)
    with torch.no_grad():belief=model.observe(o,initial_velocity_is_known_zero=True)
    assert bool(belief.geometry_valid.all() and belief.velocity_valid.all())
    physical=copy.deepcopy(model.physics)
    def forbidden(*args,**kwargs):raise RuntimeError('B1 called the learned residual')
    model.predict_control_residual=forbidden
    # Two hypothetical controls exercise the next-step contact update as well
    # as initialization. They are not sent to a robot or admitted as data.
    actions=belief.hidden.new_tensor([[[0.,0.,0.,0.,0.],[.1,-.1,.05,0.,-.1]]])
    save(phase='reference_two_step_physics_only_prediction')
    with torch.no_grad():left=model.imagine(belief,actions,mode='physics_only')
    model.physics=copy.deepcopy(physical)
    with torch.no_grad():
        for head in [model.event_head,model.contact_head]:
            for parameter in head.parameters():parameter.fill_(.12345)
    save(phase='perturbed_learned_event_and_contact_heads_physics_only_prediction')
    with torch.no_grad():right=model.imagine(belief,actions,mode='physics_only')
    fields=['object_position_m','object_velocity_m_s','object_quaternion_wxyz','object_angular_velocity_rad_s','contact_probability','step_validity']
    compared={name:torch.equal(getattr(left,name),getattr(right,name)) for name in fields}
    event_changed=not torch.equal(left.event_probability,right.event_probability)
    assert all(compared.values()),'Learned head changed B1 physical dynamics'
    assert event_changed,'Head perturbation was not exercised'
    save(phase='qualified_physics_only_predictor_separation',physical_fields_bitwise_equal=compared,
        changed_event_output_exercised=event_changed,residual_callback_calls=0,
        actual_control_step_validity=left.step_validity.tolist(),
        checkpoint_sha256=plan['checkpoint']['sha256'],
        scope='B1 uses shared learned perception and reward representation, with geometric contact gates and no learned residual dynamics',
        main_model_weights_changed=False,task_success_or_formal_baseline_SR_claimed=False)
except BaseException as error:
    save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
