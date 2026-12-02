from pathlib import Path
import json
from transfer_public_targets import connection,read
H=Path(__file__).resolve().parent
N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v2-reprojection10px'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 state=read(s,N+'/EVALUATION_STATUS.json');job=N+'/jobs/'+state['job'];out=job+'/seed'+str(state['seed'])
 with s.open(out+'/public-policy-calls.jsonl') as f:lines=f.read().decode().splitlines()
 rows=[]
 for i,line in enumerate(lines):
  try:r=json.loads(line)
  except ValueError:continue
  if i not in [0,1,5,10,20,len(lines)-1]:continue
  p=r.get('record',{}).get('planner',{});iterations=p.get('iterations',[])
  banks=[]
  for bank in iterations:
   feasible=[j for j,v in enumerate(bank.get('feasible',[])) if v]
   ranked=sorted(feasible,key=lambda j:bank['scores'][j],reverse=True)
   banks.append(dict(feasible_count=len(feasible),top_scores=[bank['scores'][j] for j in ranked[:3]],
    top_first_actions=[bank['proposals'][j][0] for j in ranked[:3]],weights=bank.get('weights')))
  rows.append(dict(index=r.get('index'),action=r.get('action'),all_planner_keys=list(p),
   returned_score=p.get('returned_score'),score_banks=banks,
   visual_potential=p.get('visual_task_potential'),return_scaling=p.get('predicted_return_scaling'),
   support_RGB=p.get('support_RGB_geometry'),temporal_RGB=p.get('temporal_RGB_measurement')))
 v=dict(job=state['job'],source_episode=out,rows=rows)
 (H/'FIXED10_MOTION_SCORE_AUDIT.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
