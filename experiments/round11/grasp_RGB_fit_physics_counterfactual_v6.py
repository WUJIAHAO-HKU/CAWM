"""Offline RGB-target pose counterfactual to separate perception and physics.

This TRAIN-only test uses existing image-space weak targets. Its fitted pose
never enters a policy or native task. Actual native evaluation is unchanged.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
from dataclasses import replace
from types import MethodType
import hashlib,itertools,json,sys,time,traceback
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch
torch.set_num_threads(1)
D=Path(__file__).resolve().parent;R=D.parent;S=R/'fixed10-matched-evaluation-v3-measurement-tolerance'
plan=json.loads((S/'jobs/M0-H10-contact-v6-U10/plan.json').read_text());plan['inference_backend']='tensor'
p=D/'measurement-pose-tolerance20-probe.json';plan['measurement_pose_tolerance_contract']=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
sys.path.insert(0,plan['package']['path'])
from diagnostic_policy import DiagnosticPolicy
report=dict(scope='TRAIN-only RGB-fit counterfactual, fitted pose is diagnostic only and never used by policy',tests=[],environment_controls=0,optimizer_updates=0)
def small(v):
    if torch.is_tensor(v):return v.detach().cpu().tolist()
    if isinstance(v,dict):return {k:small(x) for k,x in v.items()}
    return v
def save(phase,**kw):
    for name,value in [('RGB_FIT_PHYSICS_CF_STATUS.json',dict(phase=phase,pid=os.getpid(),epoch=time.time(),**kw)),('RGB_FIT_PHYSICS_CF.json',report)]:
        p=D/name;q=p.with_suffix('.pending');q.write_text(json.dumps(value,indent=2));q.replace(p)
try:
    save('loading_TRAIN_RGB_and_existing_weak_targets')
    raw=torch.load(R/'full-task-60substep-data-v1/episodes/202611030002/episode-202611030002.pt',map_location='cpu',weights_only=True,mmap=True)
    target=torch.load(D/'one-train-RGB-fit-labels.pt',map_location='cpu',weights_only=True)
    policy=DiagnosticPolicy(plan,device='cpu');model=policy.model;previous=None
    for frame in range(21):
        o=policy.PublicObservation.from_dict({k:v[frame:frame+1] for k,v in raw['observations'].items()},512);policy._observability.update(o)
        with torch.no_grad():b=model.observe(o,previous,initial_velocity_is_known_zero=previous is None)
        previous=b;save('replaying_permitted_RGB_history',frame=frame)
    side=model.cfg.cube_half_side_m*2;signs=np.asarray(list(itertools.product((-1.,1.),repeat=3)))*side/2
    initial=b.physical.object_position_m[0].numpy().astype(float);fits=[]
    for frame in [19,20]:
        K=raw['observations']['intrinsic'][frame].numpy().astype(float);T=raw['observations']['camera_to_world'][frame].numpy().astype(float)
        xy=target['object_corners_px'][frame].numpy().astype(float);mask=target['object_corners_visible'][frame].numpy().astype(bool)
        assert bool(target['fit_valid'][frame]) and int(mask.sum())>=6
        def residual(x):
            points=initial+x[:3]*side+signs@Rotation.from_rotvec(x[3:]).as_matrix().T
            camera=np.einsum('vji,vkj->vki',T[:,:3,:3],points[None]-T[:,None,:3,3])
            image=np.einsum('vij,vkj->vki',K,camera)
            projected=image[...,:2]/image[...,2:3]
            return (projected-xy)[mask].ravel()
        results=[]
        for angle in [np.zeros(3),np.array([.2,.2,.2])]:
            fit=least_squares(residual,np.r_[np.zeros(3),angle],loss='soft_l1',f_scale=1,max_nfev=100)
            results.append((float(np.square(residual(fit.x)).mean()),fit.x))
        mse,x=min(results,key=lambda r:r[0]);matrix=Rotation.from_rotvec(x[3:]).as_matrix();quat=Rotation.from_matrix(matrix).as_quat()
        fits.append(dict(frame=frame,position_m=(initial+x[:3]*side).tolist(),quaternion_wxyz=np.r_[quat[3],quat[:3]].tolist(),
            rotation=matrix.tolist(),pixel_rms=float(np.sqrt(mse)),observed_corners=int(mask.sum())))
    report['RGB_target_fits']=fits
    position=b.physical.object_position_m.new_tensor([fits[-1]['position_m']]);quat=position.new_tensor([fits[-1]['quaternion_wxyz']])
    velocity=position.new_tensor([(np.array(fits[-1]['position_m'])-np.array(fits[-2]['position_m']))/.1])
    omega=position.new_tensor([Rotation.from_matrix(np.array(fits[-1]['rotation'])@np.array(fits[-2]['rotation']).T).as_rotvec()/.1])
    from full_model import _quaternion_yaw
    fitted=replace(b,physical=replace(b.physical,object_position_m=position,object_quaternion_wxyz=quat,
        object_yaw_rad=_quaternion_yaw(quat),object_velocity_m_s=velocity,object_angular_velocity_rad_s=omega))
    report['state_comparison']={key:dict(neural=small(getattr(b.physical,key)),RGB_fit=small(getattr(fitted.physical,key)))
        for key in ['object_position_m','object_quaternion_wxyz','object_velocity_m_s','object_angular_velocity_rad_s']}
    report['CAD_gaps_m']=dict(neural=small(model.physics.gaps_and_normals(b.physical)[0]),RGB_fit=small(model.physics.gaps_and_normals(fitted.physical)[0]))
    physics=model.physics;reference=physics._adaptive_numerical_reference_step;physics.step=MethodType(reference,physics)
    from predictor_substep_candidate import install as resolution
    resolution(physics,.01)
    original=physics._velocity_solve.__func__;active={}
    def trace(self,state,dt,attraction):
        result=original(self,state,dt,attraction);active['microsteps']+=1
        if active['microsteps']<=3:
            active['first_microsteps'].append(dict(index=active['microsteps'],dt_s=dt,position_m=small(state.object_position_m),
                gap_m=small(self.gaps_and_normals(state)[0]),velocity_after_m_s=small(result.object_velocity_m_s),
                normal_impulse_Ns=small(self.last_contact_solution_live['actual_normal_impulse_Ns']),
                tangent_impulse_Ns=small(self.last_contact_solution_live['actual_tangent_impulse_world_Ns']),
                baseline_valid=small(self._valid_during_step),position_valid=small(self.last_position_audit['feasible'])))
        return result
    physics._velocity_solve=MethodType(trace,physics)
    for label,belief in [('neural_pose',b),('RGB_weak_target_pose_counterfactual',fitted)]:
        for mode in ['physics_only','hybrid']:
            active=dict(label=label,mode=mode,microsteps=0,first_microsteps=[]);save('predict_teacher_lift_counterfactual',label=label,mode=mode)
            with torch.no_grad():pred=model.imagine(belief,raw['actions'][20:21][None],mode=mode)
            active.update(validity=small(pred.step_validity),displacement_um=small((pred.object_position_m[:,0]-belief.physical.object_position_m)*1e6),
                predicted_position_m=small(pred.object_position_m),residual_impulse=small(pred.residual_impulse))
            report['tests'].append(active);save('case_recorded')
    save('complete')
except BaseException as error:save('failed',error=repr(error),traceback=traceback.format_exc());raise
