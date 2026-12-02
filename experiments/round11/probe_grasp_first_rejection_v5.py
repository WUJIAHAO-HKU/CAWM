"""Locate the first actual rejected physical microstep of demonstrated lift.

Untimed CPU diagnostics on one TRAIN trajectory. Stop immediately on a real
failure rather than integrating the rest of a known-rejected control. No flag,
loss, deployment model, action or physical acceptance threshold is changed.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
from types import MethodType
import json,sys,time,traceback,hashlib
import torch
torch.set_num_threads(1)
D=Path(__file__).resolve().parent;R=D.parent;S=R/'fixed10-matched-evaluation-v3-measurement-tolerance'
plan=json.loads((S/'jobs/M0-H10-contact-v6-U10/plan.json').read_text());plan['inference_backend']='tensor'
p=D/'measurement-pose-tolerance20-probe.json'
plan['measurement_pose_tolerance_contract']=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
sys.path.insert(0,plan['package']['path'])
from diagnostic_policy import DiagnosticPolicy
report=dict(scope='First genuine failure of the demonstrated TRAIN lift, diagnostic only',tests=[],environment_controls=0,optimizer_updates=0)
def small(v):
    if torch.is_tensor(v):return v.detach().cpu().tolist() if v.numel()<256 else dict(shape=list(v.shape))
    if isinstance(v,dict):return {k:small(x) for k,x in v.items()}
    return v if isinstance(v,(bool,str,int,float,type(None))) else str(type(v))
def save(phase,**kw):
    for name,value in [('FIRST_GRASP_REJECTION_STATUS.json',dict(phase=phase,pid=os.getpid(),epoch=time.time(),**kw)),('FIRST_GRASP_REJECTION.json',report)]:
        p=D/name;q=p.with_suffix('.pending');q.write_text(json.dumps(value,indent=2));q.replace(p)
class DiagnosticStop(RuntimeError):pass
try:
    save('loading_public_TRAIN_grasp_history')
    raw=torch.load(R/'full-task-60substep-data-v1/episodes/202611030002/episode-202611030002.pt',map_location='cpu',weights_only=True,mmap=True)
    policy=DiagnosticPolicy(plan,device='cpu');model=policy.model;previous=None
    for frame in range(21):
        o=policy.PublicObservation.from_dict({k:v[frame:frame+1] for k,v in raw['observations'].items()},512)
        policy._observability.update(o)
        with torch.no_grad():b=model.observe(o,previous,initial_velocity_is_known_zero=previous is None)
        previous=b;save('replaying_current_RGB_history',frame=frame)
    assert bool(b.geometry_valid.all() and b.velocity_valid.all())
    report['input']=dict(position_m=small(b.physical.object_position_m),quaternion=small(b.physical.object_quaternion_wxyz),
        gaps_m=small(model.physics.gaps_and_normals(b.physical)[0]),action=small(raw['actions'][20]))
    physics=model.physics
    physical_reference=physics._adaptive_numerical_reference_step
    physics.step=MethodType(physical_reference,physics)
    original_velocity=physics._velocity_solve.__func__
    active={}
    def inspect_velocity(self,state,dt,attraction):
        result=original_velocity(self,state,dt,attraction);active['microsteps']+=1
        checks={'baseline_prefix':getattr(self,'_valid_during_step',None),
            'position':getattr(self,'last_position_audit',{}).get('feasible'),
            'load_aware_residual':(getattr(self,'last_load_aware_residual_audit',{}) or {}).get('valid')}
        failed=[k for k,x in checks.items() if torch.is_tensor(x) and not bool(x.all())]
        if failed:
            active.update(first_rejected_microstep=active['microsteps'],dt_s=dt,rejected_by=failed,
                state_before_velocity=dict(position_m=small(state.object_position_m),velocity_m_s=small(state.object_velocity_m_s),
                    quaternion=small(state.object_quaternion_wxyz),gaps_m=small(self.gaps_and_normals(state)[0])),
                state_after_velocity=dict(position_m=small(result.object_position_m),velocity_m_s=small(result.object_velocity_m_s)),
                audits={key:small(getattr(self,key,None)) for key in ['last_pressure_audit','last_position_audit','last_load_aware_residual_audit','last_contact_audit','last_contact_solution_live']})
            raise DiagnosticStop('First genuine physical microstep rejected')
        return result
    physics._velocity_solve=MethodType(inspect_velocity,physics)
    from predictor_substep_candidate import install as resolution
    for substep in [.01,.0005]:
        for mode in ['hybrid','residual_off','physics_only']:
            resolution(physics,substep);active=dict(substep_s=substep,mode=mode,microsteps=0)
            save('probing_first_rejected_microstep',substep_s=substep,mode=mode)
            started=time.perf_counter()
            try:
                with torch.no_grad():prediction=model.imagine(b,raw['actions'][20:21][None],mode=mode)
                active.update(completed=True,final_validity=small(prediction.step_validity),predicted_position_m=small(prediction.object_position_m))
            except DiagnosticStop:active['diagnostic_stopped_at_actual_rejection']=True
            active['wall_s']=time.perf_counter()-started;report['tests'].append(active);save('case_recorded')
    save('complete')
except BaseException as error:save('failed',error=repr(error),traceback=traceback.format_exc());raise
