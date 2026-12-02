"""Bounded matched full-task training, frozen10 episodes and exact actual updates."""
from pathlib import Path
import hashlib,json,os,signal,subprocess,sys,time,traceback
B=Path('/opt/qawm-contact');D=Path(__file__).resolve().parent
T=B/'round11/matched-contact-campaign-v5-visual-reference'
BACKEND=B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood'
RUNTIME=B/'round11/integrated-release-v7-margin2';PY=B/'envs/train/bin/python'
gpu=int(sys.argv[1]);variants=['M0','A3'] if gpu==0 else ['A2','A1']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
state=dict(pid=os.getpid(),gpu=gpu,variants=variants,phase='waiting_fixed10_data',full_main_architecture=True)
def save(**v):
 state.update(v,epoch=time.time());p=D/('OWNER_GPU'+str(gpu)+'.pending');p.write_text(json.dumps(state,indent=2));p.replace(D/('OWNER_GPU'+str(gpu)+'.json'))
def stop(*_):raise KeyboardInterrupt('Fixed10 training owner interrupted')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(72*3600)
child=None
try:
 deadline=time.time()+1800
 while not (D/'DATA_READY.json').exists():
  q=D/'DATA_PREPARATION_STATUS.json'
  if q.exists() and read(q).get('phase')=='failed':raise RuntimeError('Fixed10 RGB supervision preparation failed')
  if time.time()>deadline:raise TimeoutError('Fixed10 data preparation timeout')
  save();time.sleep(3)
 data=read(D/'DATA_READY.json');assert data['training_episode_count']==10
 for variant in variants:
  init=read(D/'initializers'/variant/'INITIALIZATION.json');resume=None
  for H in [1,5,10]:
   out=D/'runs'/variant/('H'+str(H));out.mkdir(parents=True,exist_ok=True)
   while True:
    checkpoint=out/'checkpoint.pt';status_path=out/'status.json'
    previous=read(status_path) if status_path.exists() else {}
    if previous.get('complete'):resume=str(checkpoint);break
    if checkpoint.exists():resume=str(checkpoint)
    command=[str(PY),'-u',str(BACKEND/'run_canonical_backend.py'),str(D/'entry/train_full_joint.py'),
     '--model-source',str(T/'source'),'--model-source-sha',sha(T/'source/source-manifest.json'),
     '--runtime',str(RUNTIME),'--runtime-sha',sha(RUNTIME/'source-manifest.json'),
     '--seed','0','--device','cuda','--gpu',str(gpu),'--phase','joint','--horizon',str(H),'--burn-in','3',
     '--variant',variant,'--output',str(out),'--max-seconds','6900',
     '--development-only','--development-updates','100','--development-batch','4']
    if variant!='M0':command+=['--variant-source',str(D/'ablation_variants.py'),'--variant-sha',sha(D/'ablation_variants.py')]
    for name,entry in data['manifests'].items():command+=['--'+name,entry['path'],'--'+name+'-sha',entry['sha256']]
    if resume:command+=['--resume',resume]
    else:command+=['--initialize-from',init['initial_checkpoint'],'--initialize-from-sha',init['sha256']]
    save(phase='full_joint_training',variant=variant,H=H,command=command,effective_batch=4)
    with (out/'worker.log').open('ab') as log:
     child=subprocess.Popen(command,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
     while child.poll() is None:
      status=read(status_path) if status_path.exists() else {}
      save(phase='full_joint_training',variant=variant,H=H,child_pid=child.pid,actual_status=status);time.sleep(5)
    if child.returncode:raise RuntimeError('Trainer exited '+str(child.returncode)+'; '+str(out/'worker.log'))
    current=read(status_path);resume=str(checkpoint)
    if current.get('complete'):break
    if current.get('actual_optimizer_updates_this_block',0)==0:raise RuntimeError('No committed full effective-batch motion update; inspect rejection reasons')
   # Freeze a copy before publishing the receipt; downstream sees immutable weights.
   import shutil,torch
   export=D/'exports'/variant/('H'+str(H));export.mkdir(parents=True,exist_ok=True)
   frozen=export/'checkpoint.pt'
   if not frozen.exists():shutil.copy2(checkpoint,frozen)
   payload=torch.load(frozen,map_location='cpu',weights_only=True)
   actual=payload['resume']['phase_updates'];assert actual['H'+str(H)]==100
   assert payload['training_protocol']['variant_id']==variant
   receipt=dict(schema='qawm-fixed10-trained-stage-export-v1',variant_id=variant,H=H,
    checkpoint=dict(path=str(frozen),sha256=sha(frozen)),snapshot_sha256=sha(D/'SNAPSHOT10.json'),
    dataset_manifest_sha256=data['manifests']['dataset']['sha256'],training_episodes=10,
    actual_new_data_phase_updates=actual,logical_parameters=payload['training_protocol']['logical_parameters'],
    pretraining_lineage=init,all_active_learned_modules_trainable=True,
    full_native_condition_sha256=read(D/'SNAPSHOT10.json')['full_native_condition_sha256'],
    final_training_stage=H==10,heldout_success_rate=None,epoch=time.time())
   pending=export/'EXPORT.pending';pending.write_text(json.dumps(receipt,indent=2));pending.replace(export/'EXPORT.json')
   save(phase='horizon_completed_exported',variant=variant,H=H,export=receipt)
 save(phase='all_assigned_fixed10_variants_trained')
except BaseException as e:save(phase='failed',error=repr(e),traceback=traceback.format_exc());raise
finally:
 if child is not None and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()
