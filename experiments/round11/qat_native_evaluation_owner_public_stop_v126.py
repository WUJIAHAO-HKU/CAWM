"""Serial exclusive-GPU paired Task2 evaluation, no training or checkpoint selection."""
from pathlib import Path
import fcntl,json,math,os,signal,subprocess,time,traceback
D=Path(__file__).resolve().parent;R=D.parent
import sys
sys.path.insert(0,str(R))
from evaluation_io_resilience_v2 import read_json,write_json
read=lambda p:read_json(p,required=False)
state=dict(pid=os.getpid(),phase='waiting_actual_fixed10_trained_exports',SR=None)
def save(**v):
 state.update(v,epoch=time.time());write_json(D/'EVALUATION_STATUS.json',state,essential=False)
def stop(*_):raise KeyboardInterrupt('Fixed10 evaluation owner interrupted')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(7*24*3600)
child=None
def summarize():
 rows=[]
 for job in (D/'jobs').glob('*'):
  plan=read(job/'plan.json')
  if not plan:continue
  attempts=[read(job/('seed'+str(seed))/'PAIRED_ATTEMPT.json') for seed in plan['episode_seeds']]
  attempts=[r for r in attempts if r is not None];n=len(attempts);success=sum(bool(r.get('success')) for r in attempts)
  interval=None
  if n:
   z=1.959963984540054;p=success/n;denom=1+z*z/n;center=(p+z*z/(2*n))/denom
   radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom;interval=[center-radius,center+radius]
  receipt=read(job/'training-receipt.json') or {}
  rows.append(dict(deployment_id=plan.get('deployment_id',job.name),neural_profile=plan['budget']['profile'],quantization=plan.get('quantization'),variant=plan['variant'],stage=plan['trained_horizon'],split=plan['split'],interim_training_progress=plan.get('interim_training_progress',False),actual_new_data_updates=receipt.get('actual_phase_updates'),
   assigned_episodes=len(plan['episode_seeds']),completed_attempts=n,successes=success,
   completed_attempt_SR=success/n if n else None,Wilson95CI=interval,all_assigned_complete=n==len(plan['episode_seeds']),
   final_paired_SR=success/n if n and n==len(plan['episode_seeds']) and plan['split']=='final_test' else None,
   checkpoint_sha256=plan['checkpoint']['sha256'],attempts=attempts))
 write_json(D/'PAIRED_RESULTS.json',dict(schema='qawm-fixed10-actual-paired-results-v1',rows=rows,epoch=time.time()),essential=False)
 return rows
try:
 (D/'jobs').mkdir(exist_ok=True)
 clean_session_deadline=time.time()+6*86400
 while True:
  if time.time()>=clean_session_deadline:
   save(phase='bounded_evaluation_session_complete_resume_required');break
  rows=summarize();queue=[]
  for job in (D/'jobs').glob('*'):
   p=read(job/'plan.json')
   if not p or (job/'ENGINEERING_REPAIR_REQUIRED.json').exists() or (job/'DEVELOPMENT_SUPERSEDED.json').exists():continue
   required=read(D/'REQUIRED_PHYSICS_PROFILE.json')
   if required and p.get('package')!=required['package']:continue
   if p['split']=='final_test' and not p.get('repaired_training_provenance'):continue
   for seed in p['episode_seeds']:
    out=job/('seed'+str(seed))
    if (out/'PAIRED_ATTEMPT.json').exists():continue
    if (out/'ATTEMPT_STARTED.json').exists():
     # A prior owner interruption is retained, never silently rerun as the first attempt.
     previous=read(out/'status.json')
     write_json(out/'PAIRED_ATTEMPT.json',dict(episode_seed=seed,success=False,outcome='interrupted_assigned_attempt',actual_status=previous,epoch=time.time()),essential=True)
     continue
    finished=sum((job/('seed'+str(s))/'PAIRED_ATTEMPT.json').exists() for s in p['episode_seeds'])
    minimum=int(job.name.rsplit('-U',1)[1]) if '-U' in job.name else 100
    priority=(0 if p['split']=='final_test' else 1,-p['trained_horizon'],-minimum,finished,['M0','A2','A3','A1'].index(p['variant']),seed)
    queue.append((priority,job,p,seed,out));break
  if not queue:
   save(phase='waiting_actual_fixed10_trained_exports',results=rows)
   tags=['M0-'+r+'-'+p+'-H10' for r in ['PTQ','QAT-ordinary','QAT-contact'] for p in ['FP16','W8A8']]
   if all((D/'jobs'/tag/'plan.json').exists() and all((D/'jobs'/tag/('seed'+str(seed))/'PAIRED_ATTEMPT.json').exists() for seed in read(D/'jobs'/tag/'plan.json')['episode_seeds']) for tag in tags):
    save(phase='matched_QAT_PTQ_all_six_profiles_SR_complete',results=rows);break
   time.sleep(15);continue
  _,job,plan,seed,out=sorted(queue,key=lambda x:x[0])[0]
  with open(plan['native_queue_lock'],'a+') as lease:
   try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:
    save(phase='waiting_shared_native_GPU',job=job.name);time.sleep(5);continue
   try:apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=15)
   except subprocess.TimeoutExpired:
    fcntl.flock(lease,fcntl.LOCK_UN);save(phase='waiting_GPU_query_recovery');time.sleep(5);continue
   if apps.strip():
    fcntl.flock(lease,fcntl.LOCK_UN);save(phase='waiting_idle_native_GPU',GPU_preflight=apps);time.sleep(5);continue
   command=[os.environ['QAWM_NATIVE_PYTHON'],'-u',str(Path(plan['package']['path'])/'run_diagnostic_native.py'),
    '--plan',str(job/'plan.json'),'--output',str(out),'--seed',str(seed),'--execute']
   # The runner creates its output atomically; record assignment outside it first.
   assignment=job/('ASSIGNED-'+str(seed)+'.json')
   write_json(assignment,dict(seed=seed,command=command,checkpoint_sha256=plan['checkpoint']['sha256'],epoch=time.time()),essential=True)
   with (job/('native-'+str(seed)+'.log')).open('ab') as log:
    child=subprocess.Popen(command,env=dict(os.environ,QAWM_DEVELOPMENT_LEASE_FD=str(lease.fileno())),pass_fds=(lease.fileno(),),stdout=log,stderr=subprocess.STDOUT)
    started=time.time();marked=False
    while child.poll() is None:
     if out.exists() and not marked:
      write_json(out/'ATTEMPT_STARTED.json',dict(worker_pid=child.pid,started_epoch=started,assignment=str(assignment)),essential=True);marked=True
     current=read(out/'status.json')
     save(phase='learned_model_closed_loop_running',job=job.name,variant=plan['variant'],split=plan['split'],seed=seed,worker_pid=child.pid,current=current,results=rows)
     if time.time()-started>plan['per_trial_hard_timeout_s']:
      child.send_signal(signal.SIGINT)
      try:child.wait(timeout=30)
      except subprocess.TimeoutExpired:
       child.terminate()
       try:child.wait(timeout=30)
       except subprocess.TimeoutExpired:child.kill();child.wait()
      break
     time.sleep(5)
   out.mkdir(exist_ok=True);current=read(out/'status.json') or {}
   if not current or current.get('phase')=='diagnostic_failure':
    # Package/SDK/instrumentation errors do not measure learned-policy SR.
    # Preserve the assigned technical failure and stop this job for repair.
    # Perception/planning task failures are returned normally by run_episode
    # and remain failures in the denominator below.
    failure=dict(episode_seed=seed,worker_pid=child.pid,worker_exit_code=child.returncode,
      actual_status=current,reason='Infrastructure/runner exception; no task-SR result committed',epoch=time.time())
    write_json(job/'ENGINEERING_REPAIR_REQUIRED.json',failure,essential=True)
    save(phase='evaluation_package_repair_required',job=job.name,failure=failure);continue
   result=dict(episode_seed=seed,success=current.get('success') is True,
    outcome=current.get('outcome',current.get('phase','worker_start_failure')),executed_controls=current.get('executed_controls',0),
    actual_status=current,worker_pid=child.pid,worker_exit_code=child.returncode,started_epoch=started,ended_epoch=time.time(),
    checkpoint_sha256=plan['checkpoint']['sha256'],maximum_controls=300,
    termination_protocol=current.get('termination_protocol'),task_controls=current.get('task_controls'),
    observation_controls=current.get('observation_controls'),trigger_control=current.get('trigger_control'),
    hidden_truth_used_by_policy=False,teacher_actions_used=False)
   write_json(out/'PAIRED_ATTEMPT.json',result,essential=True);summarize()
   save(phase='paired_attempt_committed',job=job.name,attempt=result)
except BaseException as e:save(phase='failed',error=repr(e),traceback=traceback.format_exc());raise
finally:
 if child is not None and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()
