from pathlib import Path
import concurrent.futures,json,shlex,time,sys
L=Path(__file__).resolve().parents[1];sys.path.insert(0,str(L))
from transfer_public_targets import connection
from transfer_completed_native import execute
TRAIN=r'''
from pathlib import Path
import json,time
B=Path('/opt/qawm-contact/round11');F=B/'rigid-position600-v182';C=B/'position-graph-v190'
def rd(p):
 try:return json.loads(p.read_text())
 except FileNotFoundError:return None
def proc(pid):
 p=Path('/proc')/str(pid)
 try:return {'state':(p/'stat').read_text().rsplit(')',1)[1].split()[0],'command':(p/'cmdline').read_text().replace(chr(0),' ')}
 except FileNotFoundError:return None
r={'epoch':time.time(),'owner':rd(F/'OWNER_STATUS.json'),'qat':rd(B/'qat-rigid600-v184/OWNER_STATUS.json'),'gpu_qualifier':rd(C/'GPU_SLOT_R4_STATUS.json'),'h10_comparison':rd(C/'H10_GPU_R4_COMPARISON.json'),'h10_status':rd(C/'H10_GPU_R4_STATUS.json')}
for key in ['owner','qat','gpu_qualifier']:
 v=r[key] or {};r[key+'_proc']=proc(v.get('pid'));r[key+'_worker']=proc(v.get('worker_pid'))
if r['owner'].get('output'):
 p=Path(r['owner']['output']);r['train_status']=rd(p/'status.json');r['worker_tail']=(p/'worker.log').read_text()[-2000:] if (p/'worker.log').exists() else None
r['run_statuses']={str(p.relative_to(F)): {k:v for k,v in rd(p).items() if k in ['phase','phase_updates','actual_optimizer_updates_this_block','elapsed_s','error']} for p in F.glob('runs/*/H*/status.json')}
r['exports']={str(p.relative_to(F)):rd(p) for p in F.glob('exports/*/*/*.json')}
r['qualifier_log']=(C/'full-H10-owner-r4.log').read_text()[-2500:] if (C/'full-H10-owner-r4.log').exists() else None
print(json.dumps(r))
'''
NATIVE=r'''
from pathlib import Path
import json,time
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
v=json.loads((S/'EVALUATION_STATUS.json').read_text());r={'epoch':time.time(),'active':{k:v.get(k) for k in ['phase','pid','worker_pid','job','variant','split','seed','error']},'current':v.get('current')}
j=S/'jobs'/v['job']/('seed'+str(v['seed'])) if v.get('job') and v.get('seed') else None
r['episode_directory']=str(j) if j else None
for name in ['status.json','PAIRED_ATTEMPT.json','VIDEO_RENDER_QUEUED.json']:
 if j and (j/name).exists():r[name]=json.loads((j/name).read_text())
r['top_files']=[p.name for p in j.iterdir()] if j and j.exists() else []
print(json.dumps(r))
'''
def query(host,port,code):
 c=connection(host,port)
 try:return json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
 finally:c.close()
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(2) as pool:
  jobs={'train':pool.submit(query,'10.103.9.37',50791,TRAIN),'native':pool.submit(query,'219.223.181.7',25118,NATIVE)}
  for name,f in jobs.items():
   try:
    r=f.result();(Path(__file__).parent/('LIVE_'+name.upper()+'_V194.json')).write_text(json.dumps(r,indent=2),encoding='utf-8');print(name,json.dumps(r))
   except Exception as e:print(name,repr(e))
