"""Fit real own seeds after primary M0/QAT and A2/A1/A3 release their GPUs."""
from pathlib import Path
import argparse,fcntl,hashlib,json,os,signal,subprocess,time,traceback

B=Path('/opt/qawm-contact');T=B/'round11/matched-contact-campaign-v5-visual-reference'
D=Path(__file__).resolve().parent;PY=str(B/'envs/train/bin/python')
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,**value):
 value.update(pid=os.getpid(),epoch=time.time());path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(value,indent=2)+chr(10));tmp.replace(path)
def interrupt(*_):raise KeyboardInterrupt('Additional-seed queue stopped')
signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGALRM,interrupt);signal.alarm(7*24*3600)

def primary_done(gpu):
 roles=['M0','QAT'] if gpu==0 else ['A2','A1','A3']
 for role in roles:
  p=T/'operations'/(role+'-owner-status.json')
  if not p.exists() or read(p).get('phase')!='complete':return False
 if gpu==0:
  p=T/'QAT/seed0/fit/status.json'
  if not p.exists():return False
  status=read(p)
  if not status.get('complete') or status.get('actual_qat_optimizer_updates')!=dict(ordinary=300,contact=300):return False
 return True

def idle(gpu):
 with (B/'leases'/('gpu'+str(gpu)+'.lock')).open('a+') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return False
  uuid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
  apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
  return not any(row.split(',')[0].strip()==uuid for row in apps.splitlines())

def wait_resources(gpu,queue_status,role,seed,stage,needs_grounding=False):
 while True:
  ground=T/'runs'/role/('seed'+str(seed))/'grounding'
  returned=(ground/'NATIVE_CPU_RETURN.json').exists()
  if primary_done(gpu) and (not needs_grounding or returned) and idle(gpu):return
  save(queue_status,phase='waiting_actual_primary_completion_and_own_seed_resources',GPU=gpu,
   variant=role,seed=seed,stage=stage,primary_status_complete=primary_done(gpu),actual_grounding_return_receipt_exists=returned,
   counts_in_this_queue_are_not_training_results=True)
  time.sleep(30)

def fit(gpu,role,seed,config,queue_status):
 import torch
 torch.set_num_threads(1)
 base=read(T/'READY.json');phase=read(config['phase_ready']['path'])
 ground=T/'runs'/role/('seed'+str(seed))/'grounding';return_receipt=read(ground/'NATIVE_CPU_RETURN.json')
 assert return_receipt['variant']==role and return_receipt['seed']==seed
 previous=ground/'checkpoint.pt';payload=torch.load(previous,map_location='cpu',weights_only=True)
 assert sha(previous)==return_receipt['checkpoint_sha256']
 assert payload['resume']['phase_updates']==config['required_grounding_counts']
 assert payload['training_protocol']['variant_id']==role and payload['training_protocol']['seed']==seed
 owner_status=T/'operations'/(role+'-seed'+str(seed)+'-owner-status.json')
 for H in [1,5,10]:
  stage='H'+str(H);out=T/'runs'/role/('seed'+str(seed))/stage;checkpoint=out/'checkpoint.pt'
  backend=B/'round11'/('canonical-runtime-v17-exact-normal-graph' if H<10 else 'canonical-runtime-v18-stable-RGB-contact-likelihood')
  assert read(backend/'ADMISSION.json')['phase']=='qualified_for_training_continuation'
  amendment=None
  if H==10 and not checkpoint.exists():
   result=subprocess.check_output([PY,str(D/'bind_additional_seed_H10_parent.py'),'--role',role,'--seed',str(seed),
    '--phase-ready',config['phase_ready']['path'],'--parent',str(previous)],text=True)
   amendment=json.loads(result)['contract']
  for block in range(1,65):
   before=0;old=read(out/'status.json') if (out/'status.json').exists() else {}
   if checkpoint.exists():
    state=torch.load(checkpoint,map_location='cpu',weights_only=True);before=state['resume']['phase_updates'][stage]
    assert state['training_protocol']['variant_id']==role and state['training_protocol']['seed']==seed
    if before==100:
     assert old.get('complete');break
   elif old.get('phase')=='failed':raise RuntimeError('Inspect actual scientific seed failure before resuming:'+str(old.get('error')))
   wait_resources(gpu,queue_status,role,seed,stage)
   entry=T/'source/train_full_joint.py' if H<10 else Path(phase['training_entry']['path'])
   campaign=T/'campaign' if H<10 else Path(phase['campaign']);bindings=base['bindings'] if H<10 else phase['bindings']
   command=[PY,'-u',str(backend/'run_canonical_backend.py'),str(entry),
    '--model-source',str(T/'source'),'--model-source-sha',base['source_manifest_sha256'],
    '--runtime',str(B/'round11/integrated-release-v7-margin2'),'--runtime-sha','794f46c9485326fcd61e96a3075dbafc6ddafd028435dbef9316431001393624',
    '--campaign',str(campaign),'--seed',str(seed),'--variant',role,'--device','cuda','--gpu',str(gpu),
    '--max-seconds','6900','--phase','joint','--horizon',str(H),'--burn-in','3','--output',str(out),
    '--resume',str(checkpoint if checkpoint.exists() else previous)]
   if role=='A2':
    helper=B/'round6/formal-main-campaign-v1/ablation_variants.py';command+=['--variant-source',str(helper),'--variant-sha',sha(helper)]
   if amendment and not checkpoint.exists():command+=['--resume-amendment',amendment]
   for key in ['dataset','labels','quality','events']:
    bound=bindings[key];command+=['--'+key,bound['path'],'--'+key+'-sha',bound['sha256']]
   bound=bindings['rewards'];command+=['--reward-sidecar',bound['path'],'--reward-sha',bound['sha256']]
   save(owner_status,phase='training_own_seed_joint',variant=role,seed=seed,stage=stage,previous_actual_updates=before,command=command)
   with (D/(role+'-seed'+str(seed)+'-'+stage+'-block'+str(block)+'.log')).open('ab') as log:
    child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
    save(queue_status,phase='actual_seed_joint_worker_running',GPU=gpu,variant=role,seed=seed,stage=stage,worker_pid=child.pid,
     previous_committed_updates=before,command=command)
    try:rc=child.wait()
    finally:
     if child.poll() is None:
      child.send_signal(signal.SIGINT)
      try:child.wait(timeout=45)
      except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=30)
   new=read(out/'status.json')
   if rc or new.get('phase')=='failed':raise RuntimeError('Actual additional-seed training failed:'+str(new.get('error')))
   actual=torch.load(checkpoint,map_location='cpu',weights_only=True);after=actual['resume']['phase_updates'][stage]
   if after<=before and not new.get('complete'):raise RuntimeError('A whole own-seed bounded block committed no update')
   if new.get('complete'):
    assert after==100;break
  else:raise RuntimeError('Own seed joint block limit reached')
  previous=checkpoint
 result=torch.load(previous,map_location='cpu',weights_only=True)
 assert result['resume']['phase_updates']==config['target_counts'] and not result['resume']['pending']
 save(owner_status,phase='complete',variant=role,seed=seed,checkpoint=str(previous),checkpoint_sha256=sha(previous),
  actual_counts=result['resume']['phase_updates'],formal_Task2_SR=None)
 return previous

def main():
 p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,choices=[0,1],required=True);a=p.parse_args()
 status=D/('GPU'+str(a.gpu)+'-STATUS.json')
 with (D/('GPU'+str(a.gpu)+'.lock')).open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   source=read(D/'SOURCE_MANIFEST.json')
   for name,digest in source['files'].items():assert sha(D/name)==digest,name
   config=read(D/'CONFIG.json')
   for bound in config['immutable_inputs']:assert sha(bound['path'])==bound['sha256'],bound['path']
   assert sha(config['phase_ready']['path'])==config['phase_ready']['sha256']
   for job in config['jobs'][str(a.gpu)]:
    role,seed=job['variant'],job['seed'];wait_resources(a.gpu,status,role,seed,'H1',needs_grounding=True)
    with (T/'operations'/(role+'-seed'+str(seed)+'.lock')).open('a+') as role_lock:
     fcntl.flock(role_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);checkpoint=fit(a.gpu,role,seed,config,status)
    if role=='M0':
     save(status,phase='own_complete_M0_seed_handoff_to_actual_QAT',GPU=a.gpu,variant=role,seed=seed,checkpoint=str(checkpoint))
     with (D/('QAT-seed'+str(seed)+'-owner.log')).open('ab') as log:
      child=subprocess.Popen([PY,'-u',str(D/'additional_seed_QAT_owner.py'),'QAT','--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT)
      try:rc=child.wait()
      finally:
       if child.poll() is None:child.terminate();child.wait(timeout=45)
     assert rc==0,'Own seed QAT failed; preserve its checkpoint and component cursor'
   save(status,phase='complete',GPU=a.gpu,jobs=config['jobs'][str(a.gpu)],formal_Task2_SR=None)
  except BaseException as error:save(status,phase='failed',GPU=a.gpu,error=repr(error),traceback=traceback.format_exc());raise
if __name__=='__main__':main()
