"""Fast full-world-model checks on the already saved public TRAIN belief."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
from types import MethodType
from dataclasses import fields,replace
import json,sys,hashlib,time,traceback
import torch
torch.set_num_threads(1)
D=Path(__file__).resolve().parent;S=D.parent/'fixed10-matched-evaluation-v3-measurement-tolerance'
plan=json.loads((S/'jobs/M0-H10-contact-v6-U10/plan.json').read_text());plan['inference_backend']='tensor'
p=D/'measurement-pose-tolerance20-probe.json';plan['measurement_pose_tolerance_contract']=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
sys.path.insert(0,plan['package']['path'])
from diagnostic_policy import DiagnosticPolicy
report=dict(scope='Full model, saved TRAIN grasp, inference repair check; not native SR',tests=[])
def val(v):
    if torch.is_tensor(v):return v.detach().cpu().tolist()
    if isinstance(v,dict):return {k:val(x) for k,x in v.items()}
    return v
def save(phase,**kw):
    for name,value in [('GRASP_REPAIR_V9_STATUS.json',dict(phase=phase,pid=os.getpid(),epoch=time.time(),**kw)),('GRASP_REPAIR_V9.json',report)]:
        p=D/name;q=p.with_suffix('.pending');q.write_text(json.dumps(value,indent=2));q.replace(p)
try:
    save('restore_complete_model_and_actual_public_belief')
    policy=DiagnosticPolicy(plan,device='cpu');model=policy.model
    saved=torch.load(D/'TRAIN_GRASP20_PUBLIC_BELIEF.pt',map_location='cpu',weights_only=True)
    o=policy.PublicObservation.from_dict(saved['raw_observation'],512);policy._observability.update(o)
    with torch.no_grad():prototype=model.observe(o,None,initial_velocity_is_known_zero=False)
    b=type(prototype)(physical=type(prototype.physical)(**saved['physical']),**saved['belief'])
    fitted=replace(b,physical=type(prototype.physical)(**saved['RGB_fit_physical']))
    physics=model.physics
    from contact_batch_independence_v7 import install as boxes
    from pose_position_projection_v7 import install as pose
    from physics_state_precision_v8 import install as precision
    from actuator_tracking_v9 import install as tracking
    report['repairs']=dict(boxes=boxes(physics),pose=pose(physics,iterations=24),precision=precision(physics),tracking=tracking(physics))
    physics.step=MethodType(physics._adaptive_numerical_reference_step,physics)
    from predictor_substep_candidate import install as resolution
    report['parameters']=sum(p.numel() for p in model.parameters())
    for substep in [.002]:
        resolution(physics,substep)
        for label,belief,mode in [('neural','neural','hybrid'),('RGB_fit_diagnostic','fit','physics_only')]:
            state=b if belief=='neural' else fitted
            save('predict_actual_demonstrated_lift',case=label,substep_s=substep);start=time.perf_counter()
            with torch.no_grad():pred=model.imagine(state,saved['actions'][None],mode=mode)
            audit=physics.last_position_audit
            report['tests'].append(dict(label=label,mode=mode,substep_s=substep,validity=val(pred.step_validity),
                displacement_um=val((pred.object_position_m[:,0]-state.physical.object_position_m)*1e6),
                final_gaps_m=val(physics.gaps_and_normals(pred.states[-1])[0]),
                maximum_position_correction_um=val(audit['maximum_object_correction_m']*1e6),
                maximum_rotation_correction_rad=val(audit['maximum_angular_correction_rad']),
                final_aperture_m=val(pred.states[-1].finger_joint_position_m.sum(-1)),
                audits=val(physics.last_integrated_physics_audit),wall_s=time.perf_counter()-start))
            save('case_recorded')
    save('complete')
except BaseException as error:save('failed',error=repr(error),traceback=traceback.format_exc());raise
