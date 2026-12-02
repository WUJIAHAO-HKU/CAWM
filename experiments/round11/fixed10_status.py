from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
for host,port,kind in [('10.103.9.37',50791,'a100'),('219.223.181.7',25118,'native')]:
 c=connection(host,port)
 try:
  code=r'''from pathlib import Path
import json,time,subprocess
def read(p):
 try:return json.loads(Path(p).read_text())
 except Exception as e:return {'error':repr(e)}
kind=KIND;v={'host':kind,'epoch':time.time()}
if kind=='a100':
 D=Path('/opt/qawm-contact/round11/full-task-fixed10-matched-v1')
 v['data']={k:x for k,x in read(D/'DATA_READY.json').items() if k!='episodes'}
 v['owners']={p.name:{k:x for k,x in read(p).items() if k not in ['command','actual_status']} for p in D.glob('OWNER_GPU*.json')}
 v['training']={str(p.relative_to(D)):{k:x for k,x in read(p).items() if k in ['pid','phase','phase_updates','complete','error','elapsed_s','actual_optimizer_updates_this_block','training_error','full_source_sha256']} for p in (D/'runs').glob('*/*/status.json')}
 v['logs']={str(p.relative_to(D)):p.read_text()[-1000:] for p in (D/'runs').glob('*/*/worker.log')}
 v['exports']=[str(p.relative_to(D)) for p in (D/'exports').glob('*/*/EXPORT.json')]
else:
 D=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
 v['evaluation']={k:x for k,x in read(D/'EVALUATION_STATUS.json').items() if k!='results'}
 v['owner_log']=(D/'evaluation-owner.log').read_text()[-1000:]
 v['jobs']=[p.name for p in (D/'jobs').iterdir()]
v['GPU']=subprocess.check_output(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used','--format=csv,noheader'],text=True)
print(json.dumps(v))'''.replace('kind=KIND','kind='+repr(kind))
  v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=20));(H/('FIXED10_STATUS_'+kind.upper()+'.json')).write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
 finally:c.close()
