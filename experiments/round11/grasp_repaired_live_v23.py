from pathlib import Path
import json,shlex
from transfer_public_targets import connection,read
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
out={}
for host,port,key in [('219.223.181.7',25118,'native'),('10.103.9.37',50791,'training')]:
 c=connection(host,port)
 try:
  if key=='native':
   code=r'''from pathlib import Path
import json
R=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11');S=R/'fixed10-matched-evaluation-v3-measurement-tolerance';G=R/'grasp-root-cause-v1'
out={}
for name,path in [('owner',S/'EVALUATION_STATUS.json'),('grasp_prediction',G/'SYNC_GRASP_V22_STATUS.json')]:
 try:out[name]=json.loads(path.read_text())
 except Exception as e:out[name]={'error':str(e)}
out['job_files']={}
J=S/'jobs/M0-grasp-repaired-v22r2-U10'
for p in J.rglob('*'):
 if p.is_file() and (p.name.lower().endswith(('.json','.jsonl','.log'))):
  data=p.read_text(errors='replace');out['job_files'][str(p.relative_to(J))]=data[-10000:]
for p in [S/'owner-repaired-v5.log',G/'SYNC_GRASP_V22.json']:
 if p.exists():out[str(p.name)]=p.read_text(errors='replace')[-12000:]
print(json.dumps(out))'''
  else:
   code=r'''from pathlib import Path
import json
N=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2');out={}
for gpu in [0,1]:
 p=N/('OWNER_GPU'+str(gpu)+'.json')
 if p.exists():out[p.name]=json.loads(p.read_text())
 p=N/('owner-gpu'+str(gpu)+'.log')
 if p.exists():out[p.name]=p.read_text(errors='replace')[-8000:]
for variant in ['M0','A2']:
 for p in (N/'runs'/variant).rglob('status.json'):
  out[str(p.relative_to(N))]=json.loads(p.read_text())
for p in N.rglob('GRASP_DYNAMICS_REPAIR.json'):out[str(p.relative_to(N))]=json.loads(p.read_text())
print(json.dumps(out))'''
  out[key]=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=35))
 finally:c.close()
(H/'GRASP_REPAIRED_LIVE_V23.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
summary={}
for key,v in out.items():
 if key=='native':
  summary[key]=dict(owner={k:x for k,x in v.get('owner',{}).items() if k not in ['results','attempt']},prediction=v.get('grasp_prediction'))
 else:
  summary[key]={k:({z:x.get(z) for z in ['phase','H','substage_target','phase_updates','actual_optimizer_updates_this_block','error']} if isinstance(x,dict) else x[-1000:]) for k,x in v.items() if 'GRASP_DYNAMICS' not in k}
print(json.dumps(summary))
