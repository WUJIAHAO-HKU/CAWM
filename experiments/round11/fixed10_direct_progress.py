"""Read live status via SFTP, independently of potentially busy GPU queries."""
from pathlib import Path
import json,time
from transfer_public_targets import connection,read
H=Path(__file__).resolve().parent
N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 state=read(s,N+'/EVALUATION_STATUS.json');result=dict(local_read_epoch=time.time(),owner={k:v for k,v in state.items() if k!='results'})
 result['results']=read(s,N+'/PAIRED_RESULTS.json')
 if state.get('job') and state.get('seed'):
  job=N+'/jobs/'+state['job'];out=job+'/seed'+str(state['seed'])
  result['current_worker']=read(s,out+'/status.json')
  for name in ['public-policy-calls.jsonl','bridge-control-times.jsonl']:
   try:
    size=s.stat(out+'/'+name).st_size
    with s.open(out+'/'+name,'rb') as f:f.seek(max(0,size-4*1024*1024));tail=f.read().decode()
    lines=tail.splitlines();rows=[]
    for line in lines[-2:]:
     try:rows.append(json.loads(line))
     except json.JSONDecodeError:pass
    if name.startswith('public'):
     result['last_policy_calls']=[dict(index=r.get('index'),action=r.get('action'),failed=r.get('failed'),error=r.get('error'),
      timing=r.get('record',{}).get('timing',r.get('timing')),planner_summary={k:v for k,v in r.get('record',{}).get('planner',{}).items() if k in ['best_return','selected_return','valid_candidates','candidate_counts','actual_candidates','horizon','prediction_mode']}) for r in rows]
    else:result['last_bridge_times']=rows
   except OSError as e:result[name+'_error']=str(e)
  native=out+'/native/'+str(state['seed'])
  try:
   initial=read(s,native+'/private-initial-diagnostic.json');rows=[]
   paths=sorted([f for f in s.listdir(native) if f.startswith('private-control-') and f.endswith('.json') and not f.endswith('-failed.json')])
   for name in paths:rows.append(read(s,native+'/'+name))
   keys=['object_position_m','object_velocity_m_s','object_angular_velocity_rad_s','support_gap_m','tool_minimum_surface_gap_m','finger_contact_counts','finger_adhesion_forces_n','commanded_position_m','hand_position_m']
   if rows:result['private_offline_task_progress']=dict(scope='Read-only task progress, never fed to policy; not fixed300-control success',
    actual_recorded_controls=len(rows),initial={k:initial.get(k) for k in keys},last={k:rows[-1].get(k) for k in keys},
    peak_vertical_object_displacement_um=max(r['object_position_m'][2]-initial['object_position_m'][2] for r in rows)*1e6)
  except OSError as e:result['private_progress_error']=str(e)
 (H/'FIXED10_DIRECT_PROGRESS.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
finally:s.close();c.close()
