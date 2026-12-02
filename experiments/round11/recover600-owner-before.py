"""Two independent SDK collectors share one owned lease; no latency benchmark."""
from pathlib import Path
import fcntl,json,os,signal,subprocess,time,traceback
D=Path(__file__).resolve().parent;R=D.parent
PY='/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python'
read=lambda p:json.loads(Path(p).read_text())
children=[];logs=[];state=dict(phase='waiting_current_collection_episode',pid=os.getpid(),actual_successful_training_episodes=0)
def save(**v):
 state.update(v,epoch=time.time());p=D/'STATUS.pending';p.write_text(json.dumps(state,indent=2));p.replace(D/'STATUS.json')
def interrupted(*_):raise KeyboardInterrupt('Parallel full-task collection owner interrupted')
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGALRM,interrupted);signal.alarm(48*3600)
def live(pid,path):
 p=Path('/proc')/str(pid)/'cmdline'
 return p.exists() and str(path).encode() in p.read_bytes().split(bytes([0]))
try:
 with (D/'owner.lock').open('a+') as own:
  fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB);save()
  previous=None
  fast=R/'full-task-60substep-data-v1';old=R/'full-task-RGB-servo-cohort-v3'
  save(phase='waiting_actual_fresh600Hz_TRAIN_success_before_parallel_handoff')
  deadline=time.time()+3*3600
  while time.time()<deadline:
   successes=[]
   for p in (fast/'episodes').glob('*/RESULT.json'):
    r=read(p)
    if r.get('split')=='train' and r.get('episode_id')!='202611030001' and r.get('success') and r.get('endpoint',{}).get('success'):successes.append(dict(path=str(p),result=r))
   if successes:break
   time.sleep(5)
  else:raise TimeoutError('No fresh complete600Hz TRAIN task within bounded handoff wait; existing workers remain intact')
  (D/'FRESH_TRAIN_HANDOFF_EVIDENCE.json').write_text(json.dumps(successes,indent=2))
  # Both SDKs are owned collection participants. Preserve their completed
  # actual results; any interrupted remainder stays outside success counts.
  for root in [fast,old]:
   p=root/'STATUS.json'
   if not p.exists():continue
   st=read(p);pid=int(st['pid']);cmd=Path('/proc')/str(pid)/'cmdline'
   expected=root/('parallel_full_task_collection_owner.py' if root==old else 'run_rgb_full_task_collection.py')
   if cmd.exists() and str(expected).encode() in cmd.read_bytes().split(bytes([0])):os.kill(pid,signal.SIGTERM)
  deadline=time.time()+150
  while time.time()<deadline:
   alive=[]
   for proc in Path('/proc').iterdir():
    if not proc.name.isdigit():continue
    try:
     argv=(proc/'cmdline').read_bytes().split(bytes([0]))
     if any(x in argv for x in [str(fast/'run_rgb_full_task_collection.py').encode(),str(old/'parallel_full_task_collection_owner.py').encode(),str(old/'worker0/run_rgb_full_task_collection.py').encode(),str(old/'worker1/run_rgb_full_task_collection.py').encode()]):alive.append(int(proc.name))
    except OSError:pass
   if not alive:break
   time.sleep(3)
  else:
   kept=[]
   for pid in alive:
    cmd=Path('/proc')/str(pid)/'cmdline'
    if not cmd.exists():continue
    argv=cmd.read_bytes().split(bytes([0]))
    if any(x.startswith(str(fast).encode()+b'/') or x.startswith(str(old).encode()+b'/') for x in argv):
     kept.append(dict(pid=pid,argv=[v.decode(errors='replace') for v in argv if v]));os.kill(pid,signal.SIGKILL)
   (D/'OWNED_OLD_SDK_CLEANUP_AFTER_SAVED_SUCCESS.json').write_text(json.dumps(kept,indent=2))
  lock_path='/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock'
  with open(lock_path,'a+') as lease:
   save(phase='waiting_exclusive_GPU_after_actual_episode',previous_episode_success=(previous or {}).get('success'))
   deadline=time.time()+1800
   while time.time()<deadline:
    try:
     fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
     apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
     if not apps.strip():break
     fcntl.flock(lease,fcntl.LOCK_UN)
    except BlockingIOError:pass
    time.sleep(5)
   else:raise TimeoutError('Prior owned SDK did not release native GPU')
   pool=sorted(os.sched_getaffinity(0))[-20:]
   for slot in [0,1]:
    cores=pool[slot*8:slot*8+8];assert len(cores)==8
    log=(D/('worker'+str(slot)+'.log')).open('ab');logs.append(log)
    p=subprocess.Popen(['taskset','--cpu-list',','.join(map(str,cores)),PY,'-u',str(D/('worker'+str(slot))/'run_rgb_full_task_collection.py')],
     env=dict(os.environ,QAWM_COLLECTION_LEASE_FD=str(lease.fileno()),QAWM_COLLECTION_COHORT_ROOT=str(D),
      OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2'),pass_fds=(lease.fileno(),),stdout=log,stderr=subprocess.STDOUT)
    children.append(dict(slot=slot,process=p,cores=cores))
   save(phase='two_actual_native_full_task_collection_workers',workers=[dict(slot=x['slot'],pid=x['process'].pid,CPU_affinity=x['cores']) for x in children],
    shared_GPU_lease_owned=True,deployed_model_latency_claimed=False)
   while any(x['process'].poll() is None for x in children):
    statuses={};rows=[]
    for x in children:
     root=D/('worker'+str(x['slot']));p=root/'STATUS.json';st=read(p) if p.exists() else None
     statuses[str(x['slot'])]=dict(worker_pid=x['process'].pid,returncode=x['process'].poll(),status=st)
     q=root/'DATASET_PROGRESS.json'
     if q.exists():rows+=read(q)['episodes']
    train=[r for r in rows if r['split']=='train'];success=sum(r['success'] for r in train)
    save(phase='collecting_two_independent_full_task_streams',workers=statuses,actual_successful_training_episodes=success,
     actual_failed_training_attempts=sum(not r['success'] for r in train),actual_recorded_training_attempts=len(train))
    (D/'DATASET_PROGRESS.json').write_text(json.dumps(dict(schema='qawm-two-worker-full-task-collection-v2',episodes=rows,
      actual_successful_training_episodes=success,all_failures_retained=True,collection_teacher_not_model_SR=True),indent=2))
    time.sleep(10)
   save(phase='collection_workers_terminal',workers=[dict(slot=x['slot'],pid=x['process'].pid,returncode=x['process'].returncode) for x in children])
except BaseException as error:save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
finally:
 for x in children:
  p=x['process']
  if p.poll() is None:p.send_signal(signal.SIGTERM)
 for x in children:
  p=x['process']
  if p.poll() is None:
   try:p.wait(timeout=45)
   except subprocess.TimeoutExpired:p.kill();p.wait()
 for log in logs:log.close()
