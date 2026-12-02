"""Apply already frozen physical-resolution bounds to full-model predictions."""
from pathlib import Path
import hashlib,json,math,torch
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(2)
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
c=read(ROOT/'RESOLUTION_CRITERIA.json')
a=torch.load(ROOT/'reference/predictions.pt',map_location='cpu',weights_only=True)
b=torch.load(ROOT/'candidate/predictions.pt',map_location='cpu',weights_only=True)
left=read(ROOT/'reference/status.json');right=read(ROOT/'candidate/status.json')
assert left['phase']==right['phase']=='complete'
assert len(a['predictions'])==len(b['predictions'])
rows=[]
for index,(x,y) in enumerate(zip(a['predictions'],b['predictions'])):
    pos=float((x['object_position_m']-y['object_position_m']).norm(dim=-1).max())
    tip=float((x['finger_tip_m']-y['finger_tip_m']).norm(dim=-1).max())
    q1=x['object_quaternion_wxyz'].double();q2=y['object_quaternion_wxyz'].double()
    q1/=q1.norm(dim=-1,keepdim=True);q2/=q2.norm(dim=-1,keepdim=True)
    angle=2*torch.acos((q1*q2).sum(-1).abs().clamp(max=1))
    surface=float((2*math.sqrt(3)*25e-6*torch.sin(angle/2)).max())
    event=float((x['event_probability']-y['event_probability']).abs().max())
    flags=torch.equal(x['step_validity'],y['step_validity'])
    accepted=(pos<=c['full_prediction_position_max_error_m'] and tip<=c['full_prediction_finger_tip_max_error_m']
        and surface<=c['object_orientation_surface_error_m'] and event<=c['event_probability_max_absolute_error'] and flags)
    rows.append(dict(call=index,position_error_m=pos,tip_error_m=tip,orientation_surface_error_m=surface,
        event_error=event,physical_flags_identical=flags,accepted=accepted))
delta=(a['action']-b['action']).double();cal=a['calibration'];dt=cal['control_dt_s']
bound=float(dt*cal['max_translation_speed_m_s']*delta[:3].norm()
    +2*cal['tool_lever_m']*torch.sin(delta[3].abs()*dt*cal['max_yaw_speed_rad_s']/2)
    +.5*dt*cal['max_aperture_speed_m_s']*delta[4].abs())
ar=a['record'];br=b['record']
flags=([x['feasible'] for x in ar['iterations']]==[x['feasible'] for x in br['iterations']]
    and ar['returned_feasible']==br['returned_feasible'])
scores=torch.tensor(ar['iterations'][-1]['scores']);valid=torch.tensor(ar['iterations'][-1]['feasible'])
scale=float(scores[valid].std(unbiased=False))
score_error=abs(ar['returned_score']-br['returned_score'])
score_accepted=score_error<=max(c['return_score_absolute_floor'],c['return_score_max_error_fraction_of_bank_std']*scale)
exercised=right.get('actual_fused_core',{}).get('calls',0)>0
passed=all(row['accepted'] for row in rows) and flags and bound<=c['returned_command_tip_motion_difference_bound_m'] and score_accepted and exercised
result=dict(phase='qualified_physical_resolution_execution' if passed else 'not_qualified',
    rows=rows,returned_command_tip_motion_difference_bound_m=bound,candidate_and_returned_flags_identical=flags,
    returned_score_error=score_error,bank_return_std=scale,score_accepted=score_accepted,fused_core_exercised=exercised,
    first_and_repeat_timings=dict(reference_cold_s=left['cold_setup_including_checks_s'],reference_warm_s=left['warm_engineering_probe_s'],
        candidate_cold_s=right['cold_setup_including_checks_s'],candidate_warm_s=right['warm_engineering_probe_s']),
    primary_paper_latency=False,actual_robot_actions=0,task_success_claimed=False,
    criteria_sha256=sha(ROOT/'RESOLUTION_CRITERIA.json'),reference_evidence_sha256=sha(ROOT/'reference/predictions.pt'),
    candidate_evidence_sha256=sha(ROOT/'candidate/predictions.pt'))
(ROOT/'ADMISSION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if not passed:raise SystemExit(2)
