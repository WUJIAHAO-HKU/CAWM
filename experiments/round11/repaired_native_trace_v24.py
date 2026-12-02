from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent;c=connection('219.223.181.7',25118)
try:
 code=r'''from pathlib import Path
import json
R=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11');S=R/'fixed10-matched-evaluation-v3-measurement-tolerance';G=R/'grasp-root-cause-v1'
owner=json.loads((S/'EVALUATION_STATUS.json').read_text());J=S/'jobs'/owner['job'];E=J/('seed'+str(owner['seed']))
out={'owner':{k:v for k,v in owner.items() if k not in ['results','attempt']},'calls':[],'truth_for_diagnostics_only':[]}
for line in (E/'public-policy-calls.jsonl').read_text().splitlines():
 v=json.loads(line);out['call_keys']=list(v);r=v.get('record',{})
 out['record_keys']=list(r)
 out['calls'].append(dict(index=v.get('index'),action=v.get('action'),**{k:x for k,x in r.items() if k in ['reason','wall_s','planning_wall_s','estimated_position_m','predicted_position_m','current_position_m','belief_summary','predicted_reward','outcome']}))
out['last_call_excerpt']={k:r[k] for k in r if any(z in k for z in ['state','position','timing','reason','outcome','geometry','velocity']) and k not in ['contact_consistent_RGB_observer','support_RGB_geometry']}
pl=r.get('planner',{});out['planner_keys']=list(pl)
out['planner_excerpt']={k:x for k,x in pl.items() if any(z in k for z in ['belief','position','contact','potential','outcome','reason'])}
priv=list((E/'native'/str(owner['seed'])).glob('private-control-*.json'))
for p in sorted(priv)[-4:]:
 v=json.loads(p.read_text());out['truth_keys']=list(v)
 out['truth_for_diagnostics_only'].append({'file':p.name,**{k:x for k,x in v.items() if k in ['object_position_m','object_velocity_m_s','actual_pinch_position_m','commanded_aperture_m','finger_joint_positions_m','finger_contact_counts','finger_adhesion_forces_n','support_gap_m']}})
d=json.loads((G/'SYNC_GRASP_V22.json').read_text());out['train_prediction']=[dict(label=v['label'],validity=v['validity'],displacements_um=v['displacements_um']) for v in d['tests']]
print(json.dumps(out))'''
 out=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=25))
 (H/'REPAIRED_NATIVE_TRACE_V24.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
 compact={k:v for k,v in out.items() if k not in ['train_prediction','calls','truth_keys','call_keys','record_keys']}
 compact['recent_actions']=out['calls'][-3:]
 print(json.dumps(compact))
finally:c.close()
