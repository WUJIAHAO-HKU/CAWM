"""Validate learned RGB pose repair + complete corrected contact dynamics."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
from dataclasses import fields
from types import MethodType
import sys,json,time,traceback,hashlib
import torch
torch.set_num_threads(1)
G=Path(__file__).resolve().parent;S=G.parent/'fixed10-matched-evaluation-v3-measurement-tolerance'
plan=json.loads((S/'jobs/M0-H10-contact-v6-U10/plan.json').read_text());plan['inference_backend']='tensor'
p=G/'measurement-pose-tolerance20-probe.json';plan['measurement_pose_tolerance_contract']=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
sys.path.insert(0,plan['package']['path'])
from diagnostic_policy import DiagnosticPolicy
report=dict(scope='Complete learned model with separately counted RGB-pose auxiliary repair; TRAIN fitting verification, not native SR',tests=[])
def val(v):
    if torch.is_tensor(v):return v.detach().cpu().tolist()
    if isinstance(v,dict):return {k:val(x) for k,x in v.items()}
    return v
def save(phase,**kw):
    for name,value in [('SYNC_GRASP_V22_STATUS.json',dict(phase=phase,pid=os.getpid(),epoch=time.time(),**kw)),('SYNC_GRASP_V22.json',report)]:
        p=G/name;q=p.with_suffix('.pending');q.write_text(json.dumps(value,indent=2));q.replace(p)
try:
    save('restore_complete_learned_RGB_model')
    policy=DiagnosticPolicy(plan,device='cpu');model=policy.model
    cp=G/'visual-pose-repair-v1/checkpoint.pt';warm=torch.load(cp,map_location='cpu',weights_only=True)
    model.load_state_dict(warm['state_dict'],strict=True);model.eval();physics=model.physics;physics.compile_geometry=False;physics._geometry_core=None
    report['checkpoint']=dict(path=str(cp),sha256=hashlib.sha256(cp.read_bytes()).hexdigest())
    report['parameters']=sum(p.numel() for p in model.parameters());report['actual_visual_auxiliary_updates']=48;report['actual_world_optimizer_steps']=int(model.world_optimizer_steps)
    raw=torch.load(G.parent/'full-task-60substep-data-v1/episodes/202611030002/episode-202611030002.pt',map_location='cpu',weights_only=True,mmap=True)
    previous=None;beliefs={};policy._temporal_RGB_tracker.anchor=None
    for t in range(25):
        save('causal_RGB_replay_after_pose_updates',frame=t)
        o=policy.PublicObservation.from_dict({k:v[t:t+1] for k,v in raw['observations'].items()},512);policy._observability.update(o)
        with torch.no_grad():b=model.observe(o,previous,initial_velocity_is_known_zero=previous is None)
        previous=b
        if t in [8,12,16,18,20,24]:beliefs[t]=b
    b=beliefs[20];report['observed_grasp']=dict(position_m=val(b.physical.object_position_m),quaternion=val(b.physical.object_quaternion_wxyz),
        geometry_valid=val(b.geometry_valid),velocity_valid=val(b.velocity_valid),raw_CAD_gaps_m=val(physics.gaps_and_normals(b.physical)[0]))
    from contact_batch_independence_v7 import install as boxes
    from estimated_contact_geometry_v12 import install as geometry
    from actuator_tracking_v9 import install as tracking
    from contact_limited_actuator_v17 import install as travel
    from sticking_floor_feasibility_v13 import install as sticking
    from matched_contact_activation_v19 import install as activation
    report['repairs']=dict(boxes=boxes(physics),geometry=geometry(physics),tracking=tracking(physics),sticking=sticking(physics),
        activation=activation(model,Path(plan['runtime']['path'])/'full-condition.json'))
    from synchronous_contact_integration_v21 import install as synchronous
    report['repairs']['integration']=synchronous(physics)
    physics.step=MethodType(physics._adaptive_numerical_reference_step,physics)
    from predictor_substep_candidate import install as resolution
    resolution(physics,.002)
    for label,state,actions in [('teacher_lift_H1',b,raw['actions'][20:21][None]),
        ('mixed_lift_hold_open',b.repeat_interleave(3),torch.stack([raw['actions'][20],torch.zeros(5),torch.tensor([0.,0.,0.,0.,1.])])[:,None]),
        ('teacher_lift_H5',beliefs[18],raw['actions'][18:23][None]),
        ('teacher_close_hold_lift_H16',beliefs[8],raw['actions'][8:24][None])]:
        save('validate_successful_demonstration_segment',case=label);started=time.perf_counter()
        with torch.no_grad():pred=model.imagine(state,actions,mode='hybrid')
        report['tests'].append(dict(label=label,validity=val(pred.step_validity),positions_m=val(pred.object_position_m),
            displacements_um=val((pred.object_position_m-state.physical.object_position_m[:,None])*1e6),
            predicted_quaternions=val(pred.object_quaternion_wxyz),reward=val(pred.reward),
            solver_audits=val(physics.last_integrated_physics_audit),wall_s_cpu_diagnostic_only=time.perf_counter()-started))
        save('demonstration_segment_recorded')
        if label=='teacher_lift_H5':
            one=report['tests'][0];mixed=report['tests'][1];z=pred.object_position_m[0,-1,2]-state.physical.object_position_m[0,2]
            difference=max(abs(x-y) for x,y in zip(one['positions_m'][0][0],mixed['positions_m'][0][0]))*1e6
            ready=bool(pred.step_validity.all()) and float(z)>10e-6 and all(one['validity'][0]) and mixed['validity'][0][0] and difference<.1
            report['admission']=dict(ready_for_native_development=ready,teacher_lift_H5_um=float(z)*1e6,
                singleton_vs_mixed_difference_um=difference,formal_SR=None,full_task_success_not_established=True)
            (G/'GRASP_REPAIR_ADMISSION_V22.json').write_text(json.dumps(report['admission'],indent=2))
    save('complete')
except BaseException as error:save('failed',error=repr(error),traceback=traceback.format_exc());raise
