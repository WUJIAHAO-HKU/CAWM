"""Full-architecture joint fine-tuning on a frozen nine-episode TRAIN snapshot."""
from pathlib import Path
import hashlib,json,os,signal,subprocess,time,traceback

D=Path(__file__).resolve().parent;B=Path('/opt/qawm-contact');T=B/'round11/matched-contact-campaign-v5-visual-reference'
PY=B/'envs/train/bin/python';BACKEND=B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood'
RUNTIME=B/'round11/integrated-release-v7-margin2'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
state=dict(pid=os.getpid(),phase='waiting_complete_snapshot',new_data_optimizer_updates=0,full_architecture=True)
def save(**values):
 state.update(values,epoch=time.time());p=D/'TRAINING_STATUS.pending';p.write_text(json.dumps(state,indent=2));p.replace(D/'TRAINING_STATUS.json')
child=None
def stop(*_):raise KeyboardInterrupt('Full-task joint training owner interrupted')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(48*3600)
try:
 deadline=time.time()+3600
 while not (D/'DATA_READY.json').exists():
  p=D/'DATA_PREPARATION_STATUS.json'
  if p.exists() and read(p).get('phase')=='failed':raise RuntimeError('RGB-only snapshot preparation failed')
  if time.time()>deadline:raise TimeoutError('Snapshot preparation exceeded1hour')
  save();time.sleep(3)
 data=read(D/'DATA_READY.json');assert data['training_episode_count']==9
 bindings=data['manifests'];resume=None;init=read(D/'INITIALIZATION.json')
 for H in [1,5,10]:
  out=D/'runs'/('H'+str(H));out.mkdir(parents=True,exist_ok=True)
  blocks=0
  while True:
   existing=out/'checkpoint.pt'
   status_path=out/'status.json';previous=read(status_path) if status_path.exists() else {}
   if previous.get('complete'):
    resume=str(existing);break
   if existing.exists():resume=str(existing)
   command=[str(PY),'-u',str(BACKEND/'run_canonical_backend.py'),str(D/'entry/train_full_joint.py'),
    '--model-source',str(T/'source'),'--model-source-sha',sha(T/'source/source-manifest.json'),
    '--runtime',str(RUNTIME),'--runtime-sha',sha(RUNTIME/'source-manifest.json'),
    '--seed','0','--device','cuda','--gpu','0','--phase','joint','--horizon',str(H),'--burn-in','3',
    '--variant','M0','--output',str(out),'--max-seconds','6900',
    '--development-only','--development-updates','100','--development-batch','4']
   for name,entry in bindings.items():command+=['--'+name,entry['path'],'--'+name+'-sha',entry['sha256']]
   if resume:command+=['--resume',resume]
   else:command+=['--initialize-from',init['initial_checkpoint'],'--initialize-from-sha',init['sha256']]
   save(phase='running_full_joint_training',H=H,effective_batch=4,child_command=command,first_complete_episode_snapshot=True,
    initializer_sha256=init['sha256'],future_data_will_not_mutate_training=True)
   env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
   with (out/'worker.log').open('ab') as log:
    child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
    while child.poll() is None:
     current=read(status_path) if status_path.exists() else {}
     save(phase='running_full_joint_training',H=H,child_pid=child.pid,child_status=current,
      new_data_optimizer_updates=sum(current.get('phase_updates',{}).get('H'+str(k),0) for k in [1,5,10]))
     time.sleep(5)
   if child.returncode:raise RuntimeError('Joint trainer exited'+str(child.returncode)+'; inspect'+str(out/'worker.log'))
   current=read(status_path);resume=str(existing);blocks+=1
   if current.get('complete'):break
   if current.get('actual_optimizer_updates_this_block',0)==0:raise RuntimeError('No optimizer update committed on this full-task block; zero updates are not counted')
  save(phase='full_joint_horizon_completed',H=H,checkpoint=str(existing),checkpoint_sha256=sha(existing),
   phase_updates=read(status_path).get('phase_updates'),new_data_optimizer_updates=sum(read(status_path).get('phase_updates',{}).values()))
 save(phase='full_task_stage1_H1_H5_H10_complete',checkpoint=resume,trained_on_complete_task_snapshot=True,
  final_paper_SR_or_independent_test_qualification=False)
except BaseException as error:save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
finally:
 if child is not None and child.poll() is None:child.terminate()
