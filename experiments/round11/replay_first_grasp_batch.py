"""Isolate recorded grasp failure with the exact frozen checkpoint, CPU only."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import json,sys,time,traceback
import torch
torch.set_num_threads(1)
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'package-warm-reference-v4'))
from diagnostic_policy import DiagnosticPolicy
job=D/'jobs/M0-H5-U10';plan=json.loads((job/'plan.json').read_text());plan['inference_backend']='tensor'
policy=DiagnosticPolicy(plan,device='cpu');model=policy.model
history=job/'seed2026112101';report=dict(checkpoint=plan['checkpoint'],public_history_only=True,
    environment_actions_executed=0,optimizer_updates=0,model_architecture_or_weights_changed=False,tests=[])
status=D/'FIRST_GRASP_BATCH_REPLAY_STATUS.json'
def small(x):
    if torch.is_tensor(x):return x.detach().cpu().tolist() if x.numel()<=96 else dict(shape=list(x.shape),finite=bool(torch.isfinite(x).all()))
    if isinstance(x,dict):return {k:small(v) for k,v in x.items() if any(t in k for t in ['valid','feasib','violat','metric','flag','energy','guard','maximum','finite','bound'])}
    return x if isinstance(x,(bool,int,float,str,type(None))) else str(type(x))
def save(phase,**kw):
    value=dict(phase=phase,pid=os.getpid(),epoch=time.time(),**kw)
    pending=status.with_suffix('.pending');pending.write_text(json.dumps(value,indent=2));pending.replace(status)
    p=D/'FIRST_GRASP_BATCH_REPLAY.json';tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(report,indent=2));tmp.replace(p)
try:
    previous=None;policy.reset(2026112101)
    for path in sorted(history.glob('public-observation-*.pt')):
        frame=int(path.stem.split('-')[-1]);save('causal_RGB_replay',frame=frame)
        o=policy.PublicObservation.from_dict(torch.load(path,map_location='cpu',weights_only=True),512)
        policy._observability.update(o)
        with torch.no_grad():b=model.observe(o,previous,initial_velocity_is_known_zero=previous is None)
        previous=b
    assert frame==42
    gap,_,_=model.physics.gaps_and_normals(b.physical)
    report['initial_public_belief']=dict(geometry_valid=small(b.geometry_valid),velocity_valid=small(b.velocity_valid),
        CAD_gaps_m=small(gap),object_confidence=small(b.object_confidence),
        state={k:small(getattr(b.physical,k,None)) for k in ['object_position_m','object_velocity_m_s','object_quaternion_wxyz',
            'object_angular_velocity_rad_s','commanded_aperture_m','finger_joint_position_m','finger_tip_m','hand_position_m']})
    for label,B,Horizon in [('B1H1',1,1),('B16H1',16,1),('B1H5',1,5)]:
        mode='hybrid'
        save('recorded_belief_zero_action_transition',mode=mode,label=label)
        started=time.perf_counter()
        with torch.no_grad():pred=model.imagine(b.repeat_interleave(B),torch.zeros(B,Horizon,5),mode=mode)
        physics=model.physics
        report['tests'].append(dict(mode=mode,label=label,batch=B,horizon=Horizon,zero_action=True,wall_s=time.perf_counter()-started,
            validity=small(pred.step_validity),position_m=small(pred.object_position_m),
            audits={name:small(getattr(physics,name)) for name in vars(physics)
                if any(t in name for t in ['last_position_audit','last_integrated','last_physics_feasible','last_load_aware_residual_audit',
                                         '_valid_during_step','last_control_residual_callback_audit'])}))
        save('transition_recorded',mode=mode)
    save('complete')
except BaseException as e:
    save('failed',error=repr(e),traceback=traceback.format_exc());raise
