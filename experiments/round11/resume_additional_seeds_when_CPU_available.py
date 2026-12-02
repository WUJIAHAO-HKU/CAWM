"""Resume real seed checkpoints only when the actual container quota permits.

The observer is CPU-light and does not start CUDA. Four CPU cores are reserved
for the existing two GPU training workers; each future-seed worker needs three.
"""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
B='/opt/qawm-contact'
D=B+'/round11/additional-seeds-CPU-grounding-v3-quota-aware'

OWNER=r'''from pathlib import Path
import fcntl,hashlib,json,os,signal,subprocess,time,traceback
ROOT=Path(__file__).resolve().parent;B=Path('/opt/qawm-contact')
T=B/'round11/matched-contact-campaign-v5-visual-reference'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
children={};completed=[];blocks={};torch=None
state=dict(phase='check_actual_container_CPU_quota',pid=os.getpid(),GPU_jobs_started=0,formal_Task2_SR=None)
def save(**v):
 state.update(v,epoch=time.time());p=ROOT/'STATUS.pending';p.write_text(json.dumps(state,indent=2));p.replace(ROOT/'STATUS.json')
def capacity():
 affinity=sorted(os.sched_getaffinity(0));cores=float(len(affinity));source='affinity'
 v2=Path('/sys/fs/cgroup/cpu.max')
 if v2.exists():
  quota,period=v2.read_text().split()
  if quota!='max':cores=min(cores,float(quota)/float(period));source=str(v2)
 else:
  q=Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us');p=q.with_name('cpu.cfs_period_us')
  if not q.exists() or not p.exists():return 0,dict(launch_blocked='Cannot verify actual container CPU quota')
  quota=int(q.read_text());period=int(p.read_text())
  if quota>0:cores=min(cores,quota/period);source=str(q)
 slots=max(0,min(4,int((cores-4)//3)))
 return slots,dict(actual_quota_cores=cores,quota_source=source,affinity_visible_CPUs=len(affinity),
   reserved_GPU_host_cores=4,threads_per_CPU_worker=3,worker_slots=slots)
def stop(row,reason):
 p=row['process']
 if p.poll() is None:
  p.send_signal(signal.SIGINT)
  try:p.wait(timeout=45)
  except subprocess.TimeoutExpired:p.terminate();p.wait(timeout=30)
 row['log'].close()
 save(phase='CPU_worker_checkpoint_preserved',stopped_variant=row['job'],reason=reason)
def interrupted(*_):raise KeyboardInterrupt('Quota-aware additional-seed owner stopped')
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGALRM,interrupted);signal.alarm(48*3600)
try:
 with (ROOT/'owner.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  config=read(ROOT/'CONFIG.json');ready=read(T/'READY.json')
  for v in config['immutable_inputs']:assert sha(v['path'])==v['sha256'],v['path']
  jobs=config['jobs'];finished=set()
  def launch(job,index):
   global torch
   if torch is None:
    import torch as torch_module
    torch=torch_module;torch.set_num_threads(1)
   role,seed=job['variant'],job['seed'];out=T/'runs'/role/('seed'+str(seed))/'grounding';ckpt=out/'checkpoint.pt'
   payload=torch.load(ckpt,map_location='cpu',weights_only=True);counts=payload['resume']['phase_updates']
   assert all(counts[k]==0 for k in ['H1','H5','H10'])
   assert payload['training_protocol']['seed']==seed and payload['training_protocol']['variant_id']==role
   if counts['grounding']==5000:
    finished.add((role,seed));completed.append(dict(variant=role,seed=seed,actual_grounding_updates=5000,actual_joint_updates=0,checkpoint_sha256=sha(ckpt)));return
   assert 0<counts['grounding']<5000
   args=[str(B/'envs/train/bin/python'),'-u',str(T/'source/train_full_joint.py'),
    '--model-source',str(T/'source'),'--model-source-sha',ready['source_manifest_sha256'],
    '--runtime',str(B/'round11/integrated-release-v7-margin2'),'--runtime-sha','794f46c9485326fcd61e96a3075dbafc6ddafd028435dbef9316431001393624',
    '--campaign',str(T/'campaign'),'--seed',str(seed),'--variant',role,'--device','cpu','--phase','grounding','--horizon','1',
    '--burn-in','3','--max-seconds','6900','--output',str(out),'--resume',str(ckpt)]
   for key in ['dataset','labels','quality','events']:
    v=ready['bindings'][key];args+=['--'+key,v['path'],'--'+key+'-sha',v['sha256']]
   v=ready['bindings']['rewards'];args+=['--reward-sidecar',v['path'],'--reward-sha',v['sha256']]
   if role=='A2':
    helper=B/'round6/formal-main-campaign-v1/ablation_variants.py';args+=['--variant-source',str(helper),'--variant-sha',sha(helper)]
   available=sorted(os.sched_getaffinity(0));cores=available[index*3:index*3+3];assert len(cores)==3
   key=(role,seed);block=blocks.get(key,0)+1;blocks[key]=block;assert block<=24
   command=['nice','-n','10','taskset','--cpu-list',','.join(map(str,cores)),*args]
   log=(ROOT/('%s-seed%d-block%d.log'%(role,seed,block))).open('ab')
   p=subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(B/'source-v4-kernel5'),
     OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='3',NUMEXPR_NUM_THREADS='1'),
     stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   children[key]=dict(process=p,log=log,job=job,output=out,before=counts['grounding'],command=command,slot=index)
  while len(finished)<len(jobs):
   slots,resources=capacity()
   for key,row in list(children.items()):
    p=row['process']
    if p.poll() is None:continue
    row['log'].close();status=read(row['output']/'status.json')
    if p.returncode or status.get('phase')=='failed':raise RuntimeError('Actual resumed CPU seed training failed:'+str(key)+' '+str(status.get('error')))
    if status['phase_updates']['grounding']<=row['before']:raise RuntimeError('CPU grounding block committed zero actual updates')
    if status.get('complete'):
     assert status['phase_updates']['grounding']==5000
     payload=torch.load(row['output']/'checkpoint.pt',map_location='cpu',weights_only=True)
     assert payload['resume']['phase_updates']==dict(grounding=5000,H1=0,H5=0,H10=0)
     finished.add(key);completed.append(dict(variant=key[0],seed=key[1],actual_grounding_updates=5000,actual_joint_updates=0,checkpoint_sha256=sha(row['output']/'checkpoint.pt')))
    del children[key]
   while len(children)>slots:
    key=next(reversed(children));stop(children.pop(key),'Actual container CPU quota decreased')
   for job in jobs:
    key=(job['variant'],job['seed'])
    if len(children)>=slots:break
    if key not in finished and key not in children:
     used={r['slot'] for r in children.values()};index=next(i for i in range(slots) if i not in used);launch(job,index)
   save(phase='resumed_own_seed_CPU_grounding' if children else 'awaiting_actual_CPU_quota_increase',
    resources=resources,completed=completed,children=[dict(job=r['job'],pid=r['process'].pid,checkpoint=str(r['output']/'checkpoint.pt'),before_grounding_updates=r['before']) for r in children.values()],
    existing_M0_A2_GPU_jobs_changed=False,world_model_joint_updates_in_this_owner=0)
   if len(finished)<len(jobs):time.sleep(30)
  save(phase='all_additional_seed_grounding_complete',completed=completed,actual_joint_updates=0)
except BaseException as error:
 save(phase='owner_failed',error=repr(error),traceback=traceback.format_exc());raise
finally:
 for row in children.values():stop(row,'Quota-aware owner teardown')
'''

def main():
 c=connection('10.103.9.37',50791);s=c.open_sftp()
 try:
  code=r'''from pathlib import Path
import json,shutil
D=Path(%r);old=D.parent/'additional-seeds-CPU-grounding-v2'
assert json.loads((old/'STATUS.json').read_text())['phase']=='CPU_grounding_cohort_stopped'
if D.exists():raise RuntimeError('Preserve existing quota-aware owner')
D.mkdir();shutil.copy2(old/'CONFIG.json',D/'CONFIG.json');shutil.copy2(old/'PRESERVED_CHECKPOINT_COUNTS.json',D/'PRESERVED_CHECKPOINT_COUNTS.json')
print('prepared')
'''%D
  execute(c,'python3 -c '+shlex.quote(code),timeout=30)
  compile(OWNER,'quota_aware_CPU_owner.py','exec')
  with s.open(D+'/quota_aware_CPU_owner.py','w') as f:f.write(OWNER)
  with s.open(D+'/SOURCE_MANIFEST.json','w') as f:f.write(json.dumps(dict(files={'quota_aware_CPU_owner.py':hashlib.sha256(OWNER.encode()).hexdigest()}),indent=2))
  code=r'''from pathlib import Path
import subprocess,json,time
D=Path(%r);p=subprocess.Popen(['/opt/qawm-contact/envs/train/bin/python','-u',str(D/'quota_aware_CPU_owner.py')],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D),GPU_jobs_started=0);(D/'DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''%D
  value=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30));(HERE/'QUOTA_AWARE_CPU_SEEDS_DEPLOY.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps(value))
 finally:s.close();c.close()

if __name__=='__main__':main()
