from pathlib import Path
import json
from transfer_public_targets import connection
H=Path(__file__).resolve().parent
ROOT='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v2-reprojection10px'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 with s.open(ROOT+'/jobs/M0-H1-U10/seed2026112101/public-policy-calls.jsonl') as f:lines=f.read().decode().splitlines()
 rows=[];previous=0
 for line in lines:
  r=json.loads(line);p=r.get('record',{}).get('planner',{});timing=r.get('record',{}).get('timing',{})
  a=p.get('adaptive_integration',{}).get('adaptive_integration',{})
  micro=a.get('actual_microsteps_including_retries',previous);delta=micro-previous;previous=micro
  if timing.get('policy_ms',0)<20000 and r.get('index') not in [0,20]:continue
  back=p.get('feasibility_backtracking',{});restart=p.get('bounded_search_restart',{})
  rows.append(dict(index=r.get('index'),policy_ms=timing.get('policy_ms'),microsteps=delta,
   counts_of_last_numerics=[{k:v for k,v in row.items() if k not in ['coarse_feasible','fine_feasible']} for row in a.get('attempts',[])[-10:]],
   search_banks=len(restart.get('banks',[])),model_calls=restart.get('work'),
   backtracking_trials=back.get('trials'),returned_as_best_sample=p.get('best_sample_substitution')))
 v=dict(source='Recorded full-architecture native M0 Task2 development calls, same checkpoint and actual controls',rows=rows)
 (H/'FIXED10_CONTACT_PLANNING_COST.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
