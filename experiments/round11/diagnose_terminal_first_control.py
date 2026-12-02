"""Use public observations to locate the first-control model failure on CPU."""
from pathlib import Path
import copy,json,os,sys,time,traceback
import torch
D=Path(__file__).resolve().parent;R=D.parent
sys.path.insert(0,str(D/'package'));torch.set_num_threads(1)
from diagnostic_policy import DiagnosticPolicy
plan=json.loads((D/'CPU-proof-plan.json').read_text())
state=dict(phase='observe_actual_terminal_public_history',pid=os.getpid(),GPU_jobs_started=0,
           optimizer_updates=0,executed_actions=0,simulator_truth_loaded=False,formal_Task2_SR=None)
def save(**values):
    state.update(values,epoch=time.time());p=D/'FIRST_CONTROL.pending';p.write_text(json.dumps(state,indent=2));p.replace(D/'FIRST_CONTROL_DIAGNOSIS.json')
def compact(value,depth=0):
    if torch.is_tensor(value):
        x=value.detach().cpu()
        if x.numel()<=160:return x.tolist()
        return dict(shape=list(x.shape),finite=bool(torch.isfinite(x).all()),min=float(x.min()),max=float(x.max()))
    if isinstance(value,(str,int,float,bool)) or value is None:return value
    if depth>3:return type(value).__name__
    if isinstance(value,dict):return {str(k):compact(v,depth+1) for k,v in list(value.items())[:60]}
    if isinstance(value,(list,tuple)):return [compact(v,depth+1) for v in value[:30]]
    return type(value).__name__
save()
try:
    policy=DiagnosticPolicy(plan,device='cpu');policy.reset(202610902)
    old=R/'intermediate-M0-H5-complete-native-v32-support-consistent-RGB/seed202610902'
    with torch.no_grad():
        belief=None
        for frame in range(27):
            observation=policy.PublicObservation.from_dict(torch.load(old/('public-observation-%03d.pt'%frame),map_location='cpu',weights_only=True),512)
            policy._observability.update(observation)
            belief=policy.model.observe(observation,belief,initial_velocity_is_known_zero=(frame==0))
        gap,normal,points=policy.model.physics.gaps_and_normals(belief.physical)
        from dataclasses import asdict
        save(phase='initial_estimated_geometry_measured',initial_gaps_m=compact(gap),initial_normals=compact(normal),
             initial_contact_points=compact(points),estimated_input_state=compact(asdict(belief.physical)),
             physics_state_keys=list(policy.model.physics.__dict__))
        final=json.loads((old/'public-policy-calls.jsonl').read_text().splitlines()[-1])
        mean=final['planning_record']['iterations'][0]['proposals'][0][0]
        actions=belief.hidden.new_tensor([[mean],[[0.,0.,0.,0.,0.]]])
        before=time.time();prediction=policy.model.imagine(copy.deepcopy(belief).repeat_interleave(2),actions)
        physical=policy.model.physics
        audits={k:compact(v) for k,v in physical.__dict__.items() if
                k.startswith('last_') or k.startswith('_last_') or 'certificate' in k or k.endswith('_feasible')}
        output_gaps=physical.gaps_and_normals(prediction.states[0])[0]
        save(phase='actual_first_control_failure_localized',actions=['original_learned_nominal_first_action','zero_control_prediction_only'],
             physical_step_validity=prediction.step_validity.tolist(),predicted_object_position_m=prediction.object_position_m.tolist(),
             predicted_object_velocity_m_s=prediction.object_velocity_m_s.tolist(),predicted_gap_m=compact(output_gaps),
             physics_audits=audits,prediction_wall_s_for_resource_accounting=time.time()-before,
             not_a_latency_benchmark=True,no_validity_flags_or_constraints_changed=True)
except BaseException as error:save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
