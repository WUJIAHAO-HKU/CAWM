"""Compare actually executed RGB/robot history with recorded model futures."""
from pathlib import Path
import torch,numpy as np,json,time
torch.set_num_threads(1)
F=Path(__file__).parent;S=F.parent
N=S/'jobs/M0-public-stop-recorded-v128-development-H10/seed2026112101'
O=S/'jobs/M0-memory-safe-executor-v114-development-H10/seed2026112101'
read=lambda p:torch.load(p,map_location='cpu',weights_only=True)
out={'epoch':time.time(),'scope':'Offline diagnosis only; no action or labels changed','new_rows':[],'old_public_progress':[]}
for index in range(15, min(65,len(list((N/'model-visualization').glob('model-*.pt')))-1)):
    file=N/'model-visualization'/('model-%03d.pt'%index)
    if not file.exists():continue
    d=read(file);future=read(N/'model-visualization'/('model-%03d.pt'%(index+1)))
    current=d['belief']['physical'];observed=future['belief']['physical']
    plan=d['planner_record']['planner'];chosen=np.asarray(plan.get('returned_sequence'))
    matches=[r for r in d['rollouts'] if tuple(r['actions'].shape)==(1,)+chosen.shape and np.allclose(r['actions'][0].numpy(),chosen,atol=1e-7,rtol=0)]
    if not matches:continue
    pred=matches[-1];p=pred['object_position_m'][0,0];observed_p=observed['object_position_m'][0]
    goal=d['belief']['goal_position_m'][0];position=current['object_position_m'][0]
    fingers=current['finger_tip_m'][0].mean(0);next_fingers=observed['finger_tip_m'][0].mean(0)
    row=dict(control=index,action=plan['first_action'],
        predicted_next_um=(p-position).mul(1e6).tolist(),observed_next_um=(observed_p-position).mul(1e6).tolist(),
        one_step_prediction_error_um=float((p-observed_p).norm()*1e6),
        observed_finger_center_motion_um=(next_fingers-fingers).mul(1e6).tolist(),
        object_z_um=float(position[2]*1e6),next_object_z_um=float(observed_p[2]*1e6),
        xy_error_um=float((position[:2]-goal[:2]).norm()*1e6),predicted_next_xy_error_um=float((p[:2]-goal[:2]).norm()*1e6),
        belief_contact=current['contact_probability'][0].tolist(),predicted_next_contact=pred['contact_probability'][0,0].tolist(),
        predicted_horizon_z_um=pred['object_position_m'][0,:,2].mul(1e6).tolist(),
        predicted_horizon_xy_um=(pred['object_position_m'][0,:,:2]-goal[:2]).norm(dim=-1).mul(1e6).tolist(),
        finger_joint_um=current['finger_joint_position_m'][0].mul(1e6).tolist(),
        commanded_aperture_um=float(current['commanded_aperture_m'][0,0]*1e6))
    out['new_rows'].append(row)
# Old trajectory is fitted from its own original public RGB; this does not
# infer old GRU activations or relabel old outcomes as new-protocol results.
from public_completion_monitor_v126 import PublicCompletionMonitor,CompletionSettings
plan=json.loads((O.parent/'plan.json').read_text());monitor=PublicCompletionMonitor(plan['declared_robot_CAD']['path'],CompletionSettings())
for index in range(65):
    f=O/('public-observation-%03d.pt'%index)
    if not f.exists():continue
    r=monitor.observe_public(read(f),index)
    if r.get('valid'):
        out['old_public_progress'].append({k:r.get(k) for k in ['control','estimated_xy_error_m','estimated_object_position_m','conservative_tool_clearance_m','peak_observed_public_lift_m','trigger']})
(F/'TRANSPORT_DIVERGENCE_V135.json').write_text(json.dumps(out,indent=2))
print(json.dumps({'rows':len(out['new_rows']),'new_contact_transition':[{k:r[k] for k in ['control','action','xy_error_um','one_step_prediction_error_um','observed_next_um','belief_contact','predicted_next_contact']} for r in out['new_rows'] if 20<=r['control']<=32],'old_public_final':out['old_public_progress'][-1]},indent=2))
