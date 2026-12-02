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
  first=R/'full-task-RGB-servo-data-v1';target=first/'episodes/202611020002/RESULT.json'
  while not target.exists() and live(54163,first/'run_rgb_full_task_collection.py'):time.sleep(5)
  previous=read(target) if target.exists() else None
  if live(54163,first/'run_rgb_full_task_collection.py'):
   (D/'V1_COMPLETE_EPISODE_RESOURCE_HANDOFF.json').write_text(json.dumps(dict(previous_complete_collection_result=previous,
     owned_old_pid=54163,reason='Completed current actual episode; move data collection to two registered RGB-servo workers',epoch=time.time()),indent=2))
   os.kill(54163,signal.SIGTERM)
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
    if len(train)>=4 and success==0:
     pause=D/'PAUSE_BETWEEN_EPISODES.json'
     if not pause.exists():pause.write_text(json.dumps(dict(reason='First4actual training attempts contain no complete task success; adjust RGB collector before more collection',epoch=time.time()),indent=2))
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
