"""Use otherwise available CPU cores for full future-seed visual pretraining.

GPU training and native evaluation retain their leases and source versions.
Each own variant/seed starts at zero, trains effectiveB16 to5000 real grounding
updates, and keeps every joint/QAT counter at zero until its later real fitting.
"""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
B='/opt/qawm-contact'
T=B+'/round11/matched-contact-campaign-v5-visual-reference'
D=B+'/round11/additional-seeds-CPU-grounding-v1'

OWNER=r'''from pathlib import Path
import fcntl,hashlib,json,os,signal,subprocess,time,traceback
ROOT=Path(__file__).resolve().parent;B=Path('/opt/qawm-contact')
T=B/'round11/matched-contact-campaign-v5-visual-reference'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
state=dict(phase='preflight_CPU_only_future_seed_grounding',pid=os.getpid(),children=[],
          GPU_jobs_started=0,formal_joint_updates=0,formal_QAT_updates=0)
def save(**values):
 state.update(values,epoch=time.time());p=ROOT/'STATUS.pending';p.write_text(json.dumps(state,indent=2));p.replace(ROOT/'STATUS.json')
def interrupted(*_):raise KeyboardInterrupt('Owned CPU grounding cohort interrupted')
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGALRM,interrupted);signal.alarm(24*3600)
children={};logs=[]
try:
 with (ROOT/'owner.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  config=read(ROOT/'CONFIG.json');ready=read(T/'READY.json')
  available=sorted(os.sched_getaffinity(0));assert len(available)>=48
  memory=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
  assert memory>64*1024**3
  for row in config['immutable_inputs']:
   assert sha(row['path'])==row['sha256'],row['path']
  cpu_pool=available[-48:]
  def launch(job,block=1):
   role,seed=job['variant'],job['seed'];out=T/'runs'/role/('seed'+str(seed))/'grounding'
   checkpoint=out/'checkpoint.pt'
   if block==1 and out.exists():raise RuntimeError('Existing future-seed output is not overwritten:'+str(out))
   if block>1 and not checkpoint.exists():raise RuntimeError('An incomplete CPU block must have an actual checkpoint')
   args=[str(B/'envs/train/bin/python'),'-u',str(B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood/run_canonical_backend.py'),
     str(T/'source/train_full_joint.py'),'--model-source',str(T/'source'),'--model-source-sha',ready['source_manifest_sha256'],
     '--runtime',str(B/'round11/integrated-release-v7-margin2'),'--runtime-sha','794f46c9485326fcd61e96a3075dbafc6ddafd028435dbef9316431001393624',
     '--campaign',str(T/'campaign'),'--seed',str(seed),'--variant',role,'--device','cpu','--phase','grounding','--horizon','1',
     '--burn-in','3','--max-seconds','6900','--output',str(out)]
   for name in ['dataset','labels','quality','events']:
    binding=ready['bindings'][name];args+=['--'+name,binding['path'],'--'+name+'-sha',binding['sha256']]
   binding=ready['bindings']['rewards'];args+=['--reward-sidecar',binding['path'],'--reward-sha',binding['sha256']]
   if role=='A2':
    helper=B/'round6/formal-main-campaign-v1/ablation_variants.py';args+=['--variant-source',str(helper),'--variant-sha',sha(helper)]
   if block>1:args+=['--resume',str(checkpoint)]
   index=config['jobs'].index(job);cores=cpu_pool[index*12:(index+1)*12]
   command=['nice','-n','10','taskset','--cpu-list',','.join(map(str,cores)),*args]
   env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(B/'source-v4-kernel5'),
    OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='3',NUMEXPR_NUM_THREADS='1')
   log=(ROOT/('%s-seed%d-block%d.log'%(role,seed,block))).open('ab');logs.append(log)
   child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   children[(role,seed)]=dict(process=child,job=job,block=block,output=out,command=command,
      cores=cores,started_epoch=time.time(),before_updates=0 if block==1 else read(out/'status.json').get('phase_updates',{}).get('grounding',0))
  for job in config['jobs']:launch(job)
  while children:
   active=[];finished=[]
   for key,row in list(children.items()):
    child=row['process'];out=row['output'];status=read(out/'status.json') if (out/'status.json').exists() else None
    active.append(dict(variant=key[0],seed=key[1],pid=child.pid,block=row['block'],CPU_affinity=row['cores'],
      live=child.poll() is None,status=status,output=str(out),command=row['command']))
    if child.poll() is None:continue
    if child.returncode or not status or status.get('phase')=='failed':
     raise RuntimeError('Actual CPU grounding failed; source and logs retained: '+str(key)+' '+str(status))
    if status.get('complete'):
     assert status.get('phase_updates',{}).get('grounding')==5000
     for k in ['H1','H5','H10']:assert status['phase_updates'][k]==0
     finished.append(dict(variant=key[0],seed=key[1],checkpoint=str(out/'checkpoint.pt'),checkpoint_sha256=sha(out/'checkpoint.pt'),
       actual_grounding_updates=5000,actual_joint_updates=0,initialization='own fresh native seed; no borrowed seed0 tensors'))
     del children[key]
    else:
     after=status.get('phase_updates',{}).get('grounding',0)
     if after<=row['before_updates']:raise RuntimeError('No actual optimizer updates in an entire bounded CPU block')
     if row['block']>=12:raise RuntimeError('CPU grounding bounded-block limit reached')
     launch(row['job'],row['block']+1)
   prior=state.get('completed',[]);save(phase='CPU_full_grounding_running' if children else 'all_additional_seed_grounding_complete',
     children=active,completed=prior+finished,active_processes=len(children),
     caveat='Grounding completion is not a completed joint world model or task result')
   if children:time.sleep(10)
except BaseException as error:
 save(phase='CPU_grounding_cohort_stopped',error=repr(error),traceback=traceback.format_exc());raise
finally:
 for row in children.values():
  child=row['process']
  if child.poll() is None:
   child.send_signal(signal.SIGINT)
   try:child.wait(timeout=30)
   except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=30)
 for log in logs:log.close()
'''

def main():
    c=connection('10.103.9.37',50791);s=c.open_sftp()
    try:
        code=r'''from pathlib import Path
import hashlib,json,os,shutil
B=Path(%r);T=Path(%r);D=Path(%r);ready=json.loads((T/'READY.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert len(os.sched_getaffinity(0))>=48
assert shutil.which('nice') and shutil.which('taskset')
if D.exists():raise RuntimeError('Preserve existing additional-seed CPU cohort')
jobs=[dict(variant=v,seed=s) for s in [1,2] for v in ['M0','A2']]
for job in jobs:
 assert not (T/'runs'/job['variant']/('seed'+str(job['seed']))/'grounding').exists()
contract=json.loads((T/'campaign/training_protocol.json').read_text())
assert contract['seeds']==[0,1,2] and contract['observation_grounding']['optimizer_updates']==5000
assert contract['observation_grounding']['effective_batch']==16
inputs=[T/'READY.json',T/'source/source-manifest.json',T/'campaign/contract-manifest.json',T/'campaign/training_protocol.json',
 B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood/source-manifest.json',B/'round6/formal-main-campaign-v1/ablation_variants.py']
for row in ready['bindings'].values():
 assert sha(row['path'])==row['sha256'];inputs.append(Path(row['path']))
D.mkdir();config=dict(schema='qawm-additional-seed-full-model-CPU-grounding-v1',jobs=jobs,
 immutable_inputs=[dict(path=str(p),sha256=sha(p)) for p in inputs],
 planned_actual_updates_per_own_variant_seed=5000,actual_updates_at_initialization=0,effective_batch=16,
 same_full_neural_architecture=True,own_fresh_native_initialization=True,original_corrected_grounding_dataset_not_expanded_H10_data=True,
 CPU_execution=dict(threads_per_worker=3,allocated_cores_per_worker=12,priority='nice10',CUDA_VISIBLE_DEVICES='',maximum_workers=4),
 preserved_seed0_lineage='Historical marker-correction/resume details remain in its original receipts; future seeds start from zero on the frozen corrected grounding labels, not borrowed seed0 tensors',
 full_joint_and_QAT_not_run_or_claimed=True,existing_GPU_jobs_interrupted=False)
(D/'CONFIG.json').write_text(json.dumps(config,indent=2));print(json.dumps(config))
'''%(B,T,D)
        config=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=45))
        compile(OWNER,'run_CPU_grounding_owner.py','exec')
        with s.open(D+'/run_CPU_grounding_owner.py','w') as f:f.write(OWNER)
        with s.open(D+'/SOURCE_MANIFEST.json','w') as f:f.write(json.dumps(dict(files={'run_CPU_grounding_owner.py':hashlib.sha256(OWNER.encode()).hexdigest()}),indent=2))
        code="from pathlib import Path;import subprocess,json,time;D=Path(%r);p=subprocess.Popen(['python3','-u',str(D/'run_CPU_grounding_owner.py')],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);time.sleep(1);assert p.poll() is None;v=dict(pid=p.pid,root=str(D),GPU_jobs_started=0);(D/'DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%D
        deployment=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        (HERE/'ADDITIONAL_SEED_CPU_GROUNDING_DEPLOY.json').write_text(json.dumps(deployment,indent=2),encoding='utf-8')
        print(json.dumps(dict(deployment=deployment,jobs=config['jobs'],effective_batch=16,target_updates=5000)))
    finally:s.close();c.close()

if __name__=='__main__':main()
