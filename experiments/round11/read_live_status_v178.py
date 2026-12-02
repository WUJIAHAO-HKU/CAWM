"""Read current training and registered evaluation receipts, without mutations."""
from pathlib import Path
import json,shlex,concurrent.futures
from transfer_public_targets import connection
from transfer_completed_native import execute
L=Path(__file__).resolve().parent
TRAIN=r'''
from pathlib import Path
import json,time
D=Path('/opt/qawm-contact/round11/continuation600-v175');Q=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2/QAT-fixed10-v44')
def slim(p,keys):
 if not p.exists():return None
 v=json.loads(p.read_text());return {k:v[k] for k in keys if k in v}
r={'epoch':time.time(),'owner':slim(D/'OWNER_STATUS.json',['pid','phase','epoch','error','traceback','worker_pid','variant','H','float_counts','actual_status','actual_QAT','cycle','output']), 'QAT_old':slim(Q/'fit/status.json',['phase','actual_qat_optimizer_updates','complete','elapsed_s','error']), 'QAT600':slim(D/'qat-fit/status.json',['phase','actual_qat_optimizer_updates','complete','elapsed_s','error']), 'float_runs':{}}
for p in D.glob('runs/*/H*/status.json'):r['float_runs'][str(p.relative_to(D))]=slim(p,['phase','phase_updates','actual_optimizer_updates_this_block','complete','elapsed_s','error','traceback'])
r['log_tail']=(D/'owner.log').read_text()[-2800:]
if r['owner'].get('output'):
 p=Path(r['owner']['output'])/'worker.log'
 if p.exists():r['worker_tail']=p.read_text()[-3500:]
for label,pid in [('owner',r['owner'].get('pid')),('worker',r['owner'].get('worker_pid'))]:
 p=Path('/proc')/str(pid)
 r[label+'_alive']=p.exists() and (p/'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
print(json.dumps(r))
'''
EVAL=r'''
from pathlib import Path
import json,time
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
f=json.loads((S/'ACTIVE_EVALUATION_FAMILY.json').read_text());r={'epoch':time.time(),'results':{},'incomplete':{}}
v=json.loads((S/'EVALUATION_STATUS.json').read_text());r['active']={k:v.get(k) for k in ['phase','pid','worker_pid','job','variant','split','seed','epoch','error']};r['active']['controls']=v.get('current',{}).get('executed_controls')
for v,name in f['formal_job_names'].items():
 rows=[];unfinished=[]
 for d in sorted((S/'jobs'/name).glob('seed*')):
  p=d/'PAIRED_ATTEMPT.json'
  if p.exists():
   a=json.loads(p.read_text());rows.append(dict(seed=d.name,**{k:a.get(k) for k in ['success','executed_controls','outcome','worker_exit_code','task_controls','observation_controls']}))
  elif (d/'status.json').exists():
   a=json.loads((d/'status.json').read_text());unfinished.append(dict(seed=d.name,**{k:a.get(k) for k in ['phase','executed_controls','error']}))
 r['results'][v]=rows;r['incomplete'][v]=unfinished
v=json.loads((Path(f['path'])/'PUBLISHER_STATUS.json').read_text());r['publisher']={k:v.get(k) for k in ['phase','pid','epoch','error']}
for label,pid in [('owner',r['active'].get('pid')),('worker',r['active'].get('worker_pid'))]:
 p=Path('/proc')/str(pid);r[label+'_alive']=p.exists() and (p/'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
print(json.dumps(r))
'''
def query(host,port,code):
 c=connection(host,port)
 try:return json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=40))
 finally:c.close()
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(2) as pool:
  jobs={'train':pool.submit(query,'10.103.9.37',50791,TRAIN),'eval':pool.submit(query,'219.223.181.7',25118,EVAL)}
  for name,f in jobs.items():
   try:
    r=f.result();(L/('LIVE_'+name.upper()+'_V178.json')).write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8');print(name,json.dumps(r,ensure_ascii=False))
   except Exception as e:print(name,repr(e))
