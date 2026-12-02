from pathlib import Path
import json,shlex
from transfer_public_targets import connection,read
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
S=R+'/fixed10-matched-evaluation-v3-measurement-tolerance'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 out={}
 for name in ['M0-H10-contact-v6-U10','A2-H10-contact-v6-U10']:
  p=S+'/jobs/'+name;plan=read(s,p+'/plan.json');out[name]={}
  for seed in plan['episode_seeds']:
   try:
    state=read(s,p+'/seed'+str(seed)+'/status.json');out[name][str(seed)]=state
    q=p+'/seed'+str(seed)+'/public-policy-calls.jsonl'
    with s.open(q) as f:rows=[json.loads(v) for v in f.read().decode().splitlines()]
    out[name][str(seed)]['last_calls']=rows[-1:]
   except OSError:pass
 for name in ['diagnostic_policy.py','visual_task_potential_v1.py','warm_reference_mppi_v1.py','formal_mppi.py']:
  try:s.get(S+'/package-contact-root-v6/'+name,str(H/('grasp-v6-'+name)))
  except OSError:pass
 out['owner']=read(s,S+'/EVALUATION_STATUS.json')
 (H/'GRASP_LIVE_V2.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
 print(json.dumps(out))
finally:s.close();c.close()
