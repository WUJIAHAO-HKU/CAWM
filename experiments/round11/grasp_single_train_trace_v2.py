"""One TRAIN success: public action alignment, causal belief, teacher-action prediction.

This is an untimed CPU fitting diagnosis. No environment controls, optimizer
updates, extra trajectories, simulator truth or protected test seeds are used.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
import sys,json,time,traceback,dataclasses
import torch
torch.set_num_threads(1)
D=Path(__file__).resolve().parent
R=D.parent;S=R/'fixed10-matched-evaluation-v3-measurement-tolerance'
plan=json.loads((S/'jobs/M0-H10-contact-v6-U10/plan.json').read_text());plan['inference_backend']='tensor'
sys.path.insert(0,plan['package']['path'])
from diagnostic_policy import DiagnosticPolicy
report=dict(scope='One successful TRAIN episode fitting audit, not closed-loop evaluation',
    episode=202611030002,checkpoint=plan['checkpoint'],environment_controls=0,optimizer_updates=0,frames=[],predictions=[])
def value(x):
    if torch.is_tensor(x):return x.detach().cpu().tolist() if x.numel()<300 else dict(shape=list(x.shape))
    if isinstance(x,dict):return {k:value(v) for k,v in x.items()}
    return x
def save(phase,**extra):
    for name,content in [('SINGLE_TRAIN_TRACE_STATUS.json',dict(phase=phase,pid=os.getpid(),epoch=time.time(),**extra)),('SINGLE_TRAIN_TRACE.json',report)]:
        p=D/name;q=p.with_suffix('.pending');q.write_text(json.dumps(content,indent=2));q.replace(p)
def frame_record(model,b,frame):
    state=b.physical;gap,_,_=model.physics.gaps_and_normals(state)
    return dict(frame=frame,geometry_valid=value(b.geometry_valid),fresh=value(b.fresh_geometry_valid),velocity_valid=value(b.velocity_valid),
        confidence=value(b.object_confidence),position_m=value(state.object_position_m),velocity_m_s=value(state.object_velocity_m_s),
        quaternion=value(state.object_quaternion_wxyz),finger_gaps_m=value(gap),commanded_aperture_m=value(state.commanded_aperture_m),
        contact_probability=value(state.contact_probability),event_probabilities=value(b.event_logits.sigmoid()),
        hidden_norm=float(b.hidden.norm()),observation_correction=policy._oriented_support['records'][-1:])
try:
    save('loading_one_successful_TRAIN_episode')
    raw=torch.load(R/'full-task-60substep-data-v1/episodes/202611030002/episode-202611030002.pt',map_location='cpu',weights_only=True,mmap=True)
    obs=raw['observations'];actions=raw['actions']
    # The native environment updates public command memory using these exact SI rates.
    xyz=obs['commanded_position_m'][1:]-obs['commanded_position_m'][:-1]-actions[:,:3]*200e-6*.1
    yaw=obs['commanded_yaw_rad'][1:]-obs['commanded_yaw_rad'][:-1]-actions[:,3:4]*.1*.1
    opening_expected=(obs['commanded_aperture_m'][:-1]+actions[:,4:5]*200e-6*.1).clamp(0,.95e-3)
    report['action_alignment']=dict(translation_max_absolute_error_m=float(xyz.abs().max()),yaw_max_absolute_error_rad=float(yaw.abs().max()),
        aperture_max_absolute_error_m=float((obs['commanded_aperture_m'][1:]-opening_expected).abs().max()),
        previous_action_max_absolute_error=float((obs['previous_action'][1:]-actions).abs().max()),
        recorded_actions=value(actions[:28]),commanded_apertures_m=value(obs['commanded_aperture_m'][:29]))
    save('loading_full_frozen_world_model')
    policy=DiagnosticPolicy(plan,device='cpu');model=policy.model;report['parameters']=sum(p.numel() for p in model.parameters())
    previous=None;beliefs={}
    for frame in range(29):
        save('causal_successful_train_replay',frame=frame)
        o=policy.PublicObservation.from_dict({k:v[frame:frame+1] for k,v in obs.items()},512)
        policy._observability.update(o)
        with torch.no_grad():b=model.observe(o,previous,initial_velocity_is_known_zero=previous is None)
        if frame in [12,16,18,20,22,24,28]:beliefs[frame]=b
        report['frames'].append(frame_record(model,b,frame));previous=b
    for frame in [16,20,24]:
        save('compare_training_four_frame_history',frame=frame)
        previous=None
        for t in range(frame-3,frame+1):
            o=policy.PublicObservation.from_dict({k:v[t:t+1] for k,v in obs.items()},512)
            policy._observability.update(o)
            with torch.no_grad():short=model.observe(o,previous,initial_velocity_is_known_zero=False)
            previous=short
        report.setdefault('history_comparison',[]).append(dict(frame=frame,
            full=frame_record(model,beliefs[frame],frame),short=frame_record(model,short,frame),
            position_difference_um=float((beliefs[frame].physical.object_position_m-short.physical.object_position_m).norm()*1e6),
            hidden_difference_norm=float((beliefs[frame].hidden-short.hidden).norm())))
    # Isolate H1 prediction at the demonstrated lift, with the SAME input belief.
    frame=20;b=beliefs[frame]
    if bool(b.geometry_valid.all() and b.velocity_valid.all()):
        bank=torch.stack([actions[frame].clone(),torch.zeros(5),torch.tensor([0.,0.,0.,0.,1.])])[:,None]
        save('same_grasp_state_teacher_hold_open_prediction',frame=frame)
        started=time.perf_counter()
        with torch.no_grad():pred=model.imagine(b.repeat_interleave(3),bank,mode='hybrid')
        report['predictions'].append(dict(frame=frame,labels=['demonstrated_lift','hold','open'],actions=value(bank),validity=value(pred.step_validity),
            predicted_position_m=value(pred.object_position_m),predicted_displacement_um=value((pred.object_position_m[:,0]-b.physical.object_position_m)*1e6),
            learned_reward=value(pred.reward),task_score=value(pred.visual_task_potential),task_components=value(pred.visual_task_potential_components),
            next_observed_position_m=report['frames'][frame+1]['position_m'],wall_s_diagnostic_only=time.perf_counter()-started))
    save('complete')
except BaseException as error:
    save('failed',error=repr(error),traceback=traceback.format_exc());raise
