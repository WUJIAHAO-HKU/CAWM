from pathlib import Path
import json,shlex,sys
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent))
from transfer_public_targets import connection
from transfer_completed_native import execute
CODE=r'''
from pathlib import Path
import json,time
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance');J=S/'jobs/M0-frozen-current-v199-final_test-H10'
def read(p):
 try:return json.loads(p.read_text())
 except FileNotFoundError:return None
def proc(pid):
 try:
  p=Path('/proc')/str(pid);return {'state':(p/'stat').read_text().rsplit(')',1)[1].split()[0],'command':(p/'cmdline').read_text().replace(chr(0),' ')}
 except FileNotFoundError:return None
family=read(S/'ACTIVE_EVALUATION_FAMILY.json') or {}
selected=family.get('formal_job_names',{}).get('M0',J.name)
if Path(selected).name!=selected:raise RuntimeError('Unsafe active evaluation job')
J=S/'jobs'/selected
v=read(S/'EVALUATION_STATUS.json');rows=[]
for p in sorted(J.glob('seed*/PAIRED_ATTEMPT.json')):rows.append(read(p))
r=dict(epoch=time.time(),job=J.name,assigned=32,completed=len(rows),successes=sum(x['success'] is True for x in rows),
       attempts=rows,complete_cohort_SR=sum(x['success'] is True for x in rows)/32 if len(rows)==32 else None,
       active={k:v.get(k) for k in ['phase','job','seed','worker_pid']},owner_process=proc(v['pid']),worker_process=proc(v.get('worker_pid')),
       current=v.get('current') if v.get('job')==J.name else None,technical_repair=read(J/'ENGINEERING_REPAIR_REQUIRED.json'))
if selected!='M0-frozen-current-v199-final_test-H10':
 r['prior_technical_interruption']=read(S/'jobs/M0-frozen-current-v199-final_test-H10/ENGINEERING_REPAIR_REQUIRED.json')
if selected=='M0-frozen-current-v211-final_test-H10':
 r['user_runtime_switch']=read(S/'selective-formal-v211/SWITCH_REQUEST.json')
 r['selective_runtime_activation']=read(S/'selective-formal-v211/ACTIVATED.json')
if v.get('job')==J.name and v.get('seed'):
 E=J/('seed'+str(v['seed']));r['current_seed_status']=read(E/'status.json')
 p=E/'public-policy-calls.jsonl'
 if p.exists():
  # A policy record includes full contact/planner audits; reading the whole
  # growing file makes a read-only status query contend with inference.
  with p.open('rb') as f:
   f.seek(0,2);end=f.tell();window=min(end,65536);data=b''
   while window:
    f.seek(end-window);data=f.read(window)
    if data.count(b'\n')>=2 or window==end:break
    window=min(end,window*2)
  lines=data.decode(errors='replace').splitlines()
  if lines:
   try:
    x=json.loads(lines[-1]);r['latest_call']={k:x.get(k) for k in ['index','action','failed','error']};r['latest_timing']=x.get('record',{}).get('timing')
   except json.JSONDecodeError:pass
print(json.dumps(r))
'''
if __name__=='__main__':
 c=connection('219.223.181.7',25118)
 try:r=json.loads(execute(c,'python3 -c '+shlex.quote(CODE),timeout=30))
 finally:c.close()
 (D/'LIVE_EVALUATION.json').write_text(json.dumps(r,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({k:v for k,v in r.items() if k not in ['attempts','latest_timing']},indent=2))
