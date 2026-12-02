import json, shlex, sys
from pathlib import Path
from transfer_public_targets import connection
from transfer_completed_native import execute

L=Path(__file__).resolve().parent
code=r'''
from pathlib import Path
import json,time,subprocess
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
F=S/'public-stop-v126'
def read(p):
 try:return json.loads(p.read_text())
 except Exception:return None
out={'epoch':time.time(),'active':read(S/'ACTIVE_EVALUATION_FAMILY.json'),'evaluation':read(S/'EVALUATION_STATUS.json'),'publisher':read(F/'PUBLISHER_STATUS.json'),'jobs':{}}
for trial in (S/'jobs/M0-public-stop-v126-development-H10').glob('seed*'):
 item={}
 for p in trial.rglob('*'):
  if p.is_file() and (p.suffix in ('.log',) or p.name in ('STATUS.json','status.json','PAIRED_ATTEMPT.json','termination_record.json')):
   if p.suffix=='.json':item[str(p.relative_to(trial))]=read(p)
   else:item[str(p.relative_to(trial))]=p.read_text(errors='replace')[-8500:]
 out['jobs'][trial.name]=item
out['processes']=subprocess.check_output(['ps','-eo','pid,ppid,args'],text=True).splitlines()
out['processes']=[x for x in out['processes'] if 'public_stop' in x or 'run_diagnostic_native' in x]
print(json.dumps(out))
'''
c=connection('219.223.181.7',25118)
try:
 result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
 (L/'PUBLIC_STOP_INSPECTION_V127.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 print(json.dumps(result,indent=2))
finally:c.close()
