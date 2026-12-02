"""Matched full-objective curriculum with early H5/H10 exports and exact final budgets."""
from pathlib import Path
import hashlib,json,os,signal,subprocess,sys,time,traceback,shutil
import torch
torch.set_num_threads(1)
B=Path('/opt/qawm-contact');D=Path(__file__).resolve().parent
T=B/'round11/matched-contact-campaign-v5-visual-reference';RUNTIME=B/'round11/integrated-release-v7-margin2'
BACKEND=B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood';PY=B/'envs/train/bin/python'
gpu=int(sys.argv[1]);variants=['M0','A3'] if gpu==0 else ['A2','A1']
schedule=[(1,100),(5,10),(10,10),(5,100),(10,100)]
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
state=dict(pid=os.getpid(),gpu=gpu,variants=variants,phase='starting_interleaved_full_model_training',schedule=schedule)
def save(**v):
 state.update(v,epoch=time.time());p=D/('OWNER_GPU'+str(gpu)+'.pending');p.write_text(json.dumps(state,indent=2));p.replace(D/('OWNER_GPU'+str(gpu)+'.json'))
def stop(*_):raise KeyboardInterrupt('Owned interleaved trainer interrupted')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(7*24*3600)
child=None
def latest(variant):
 candidates=[]
 for p in (D/'runs'/variant).glob('H*/checkpoint.pt'):
  payload=torch.load(p,map_location='cpu',weights_only=True)
  counts=payload['resume']['phase_updates']
  candidates.append((sum(counts.values()),p.stat().st_mtime,str(p),dict(counts)))
 return max(candidates,key=lambda v:(v[0],v[1])) if candidates else None
try:
 data=read(D/'DATA_READY.json');assert data['training_episode_count']==10
 for variant in variants:
  init=read(D/'initializers'/variant/'INITIALIZATION.json')
  for H,target in schedule:
   out=D/'runs'/variant/('H'+str(H));out.mkdir(parents=True,exist_ok=True)
   while True:
    current=latest(variant);counts=current[3] if current else dict(grounding=0,H1=0,H5=0,H10=0)
    if counts['H'+str(H)]>=target:break
    command=[str(PY),'-u',str(BACKEND/'run_canonical_backend.py'),str(D/'entry/train_full_joint.py'),
     '--model-source',str(T/'source'),'--model-source-sha',sha(T/'source/source-manifest.json'),
     '--runtime',str(RUNTIME),'--runtime-sha',sha(RUNTIME/'source-manifest.json'),
     '--seed','0','--device','cuda','--gpu',str(gpu),'--phase','joint','--horizon',str(H),'--burn-in','3',
     '--variant',variant,'--output',str(out),'--max-seconds','6900',
     '--development-only','--development-updates',str(target),'--development-batch','4']
    if variant!='M0':command+=['--variant-source',str(D/'ablation_variants.py'),'--variant-sha',sha(D/'ablation_variants.py')]
    for name,entry in data['manifests'].items():command+=['--'+name,entry['path'],'--'+name+'-sha',entry['sha256']]
    if current:command+=['--resume',current[2]]
    else:command+=['--initialize-from',init['initial_checkpoint'],'--initialize-from-sha',init['sha256']]
    save(phase='full_joint_training',variant=variant,H=H,substage_target=target,effective_batch=4,
     actual_completed_updates=counts,command=command)
    with (out/'worker.log').open('ab') as log:
     child=subprocess.Popen(command,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
     while child.poll() is None:
      status=read(out/'status.json') if (out/'status.json').exists() else {}
      save(phase='full_joint_training',variant=variant,H=H,substage_target=target,child_pid=child.pid,actual_status=status);time.sleep(5)
    if child.returncode:raise RuntimeError('Full objective trainer exited'+str(child.returncode)+'; '+str(out/'worker.log'))
    status=read(out/'status.json')
    if status.get('actual_optimizer_updates_this_block',0)==0:raise RuntimeError('No actual full-batch motion update; inspect cause')
   current=latest(variant);checkpoint=Path(current[2]);payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
   actual=payload['resume']['phase_updates'];assert actual['H'+str(H)]>=target
   stem='H'+str(H)+('-progress10' if target==10 else '')
   export=D/'exports'/variant/stem;export.mkdir(parents=True,exist_ok=True)
   if (export/'EXPORT.json').exists():continue
   frozen=export/'checkpoint.pt';shutil.copy2(checkpoint,frozen)
   final=all(actual['H'+str(k)]==100 for k in [1,5,10])
   receipt=dict(schema='qawm-fixed10-interleaved-trained-export-v1',variant_id=variant,H=H,
    checkpoint=dict(path=str(frozen),sha256=sha(frozen)),snapshot_sha256=sha(D/'SNAPSHOT10.json'),
    dataset_manifest_sha256=data['manifests']['dataset']['sha256'],training_episodes=10,
    actual_new_data_phase_updates=actual,logical_parameters=payload['training_protocol']['logical_parameters'],
    pretraining_lineage=init,all_active_learned_modules_trainable=True,
    full_native_condition_sha256=read(D/'SNAPSHOT10.json')['full_native_condition_sha256'],
    interim_training_progress=target==10,minimum_stage_updates=target,final_training_stage=final,
    heldout_success_rate=None,curriculum=schedule,epoch=time.time())
   p=export/'EXPORT.pending';p.write_text(json.dumps(receipt,indent=2));p.replace(export/'EXPORT.json')
   save(phase='actual_multistep_substage_exported',variant=variant,H=H,substage_target=target,export=receipt)
 save(phase='all_assigned_fixed10_variants_trained')
except BaseException as e:save(phase='failed',error=repr(e),traceback=traceback.format_exc());raise
finally:
 if child is not None and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()
