"""Wait for the shared GPU lease, then run two bounded fresh replay workers."""
from pathlib import Path
import fcntl,hashlib,json,os,signal,subprocess,time,traceback
import numpy as np
D=Path(__file__).resolve().parent;S=D.parent
PY='/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python'
state=dict(pid=os.getpid(),formal_SR=None);child=None
def save(**kw):
 state.update(kw,epoch=time.time());p=D/'OWNER_STATUS.json';q=p.with_suffix('.pending');q.write_text(json.dumps(state,indent=2));q.replace(p)
def stop(*_):raise TimeoutError('Bounded native replay qualification stopped')
def death_signal():
 import ctypes
 ctypes.CDLL(None).prctl(1,signal.SIGTERM)
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(4*3600+4400)
owner_lock=(D/'owner.lock').open('a+');fcntl.flock(owner_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
try:
 for name,digest in json.loads((D/'SOURCE_FILES.json').read_text()).items():
  assert Path(name).name==name and hashlib.sha256((D/name).read_bytes()).hexdigest()==digest,name
 proof=json.loads((D/'GPU_ROWWISE_COMPARISON_R3.json').read_text());assert proof['all_passed']
 plan=json.loads((S/'jobs/M0-frozen-current-v199-final_test-H10/plan.json').read_text())
 lease=Path(plan['native_queue_lock']).open('a+');deadline=time.monotonic()+4*3600
 while time.monotonic()<deadline:
  try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:
   save(phase='waiting_current_episode_shared_GPU_lease');time.sleep(5);continue
  apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True)
  if apps.strip():
   fcntl.flock(lease,fcntl.LOCK_UN);save(phase='waiting_GPU_cleanup',apps=apps);time.sleep(5);continue
  break
 else:raise TimeoutError('Lease wait expired; current scientific episode not interrupted')
 save(phase='exclusive_native_GPU_acquired',GPU_idle_preflight=apps)
 for mode in ['reference','rowwise','combined']:
  with (D/(mode+'.log')).open('ab') as log:
   child=subprocess.Popen([PY,'-u',str(D/'native_replay_v202.py'),'--mode',mode],stdout=log,stderr=log,
    preexec_fn=death_signal,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
   save(phase='full_MPPI_replay_running',mode=mode,worker_pid=child.pid)
   child.wait(timeout=1400)
  assert child.returncode==0,(D/(mode+'.log')).read_text()[-2000:]
  child=None
 comparisons_by_mode={}
 for mode in ['rowwise','combined']:
  ref=json.loads((D/'reference/result.json').read_text());can=json.loads((D/mode/'result.json').read_text())
  assert ref['input_bindings']==can['input_bindings'] and ref['checkpoint']==can['checkpoint'] and ref['package']==can['package']
  comparisons=[]
  for a,b in zip(ref['calls'],can['calls']):
   assert a['frame']==b['frame']
   x,y=a['record']['planner'],b['record']['planner']
   assert len(x['iterations'])==len(y['iterations'])
   equal_flags=([r['feasible'] for r in x['iterations']]==[r['feasible'] for r in y['iterations']] and x.get('returned_feasible')==y.get('returned_feasible'))
   iteration_checks=[]
   for u,v in zip(x['iterations'],y['iterations']):
    us,vs=np.asarray(u['scores']),np.asarray(v['scores'])
    finite=np.isfinite(us)&np.isfinite(vs)
    iteration_checks.append(dict(proposals_identical=bool(np.array_equal(u['proposals'],v['proposals'])),
     scores_close=bool(np.allclose(us,vs,atol=1e-4,rtol=1e-5)),
     score_max_absolute_difference=float(np.max(np.abs(us[finite]-vs[finite]))) if finite.any() else None,
     best_sample_equal=int(np.argmax(us))==int(np.argmax(vs)),
     ranking_identical=bool(np.array_equal(np.argsort(us),np.argsort(vs)))))
   iteration_pass=all(r['proposals_identical'] and r['scores_close'] and r['best_sample_equal'] for r in iteration_checks)
   difference=float(np.max(np.abs(np.asarray(a['action'])-np.asarray(b['action']))))
   sequence_error=float(np.max(np.abs(np.asarray(x['returned_sequence'])-np.asarray(y['returned_sequence']))))
   comparisons.append(dict(frame=a['frame'],action_max_difference=difference,sequence_max_difference=sequence_error,
    feasibility_equal=equal_flags,iterations=iteration_checks,passed=equal_flags and iteration_pass and difference<=5e-6 and sequence_error<=5e-6,
    reference_timing=a['record']['timing'],candidate_timing=b['record']['timing']))
  result=dict(schema='qawm-native-full-MPPI-selective-refinement-v202',mode=mode,all_passed=all(r['passed'] for r in comparisons),
   checkpoint=ref['checkpoint'],package=ref['package'],comparisons=comparisons,
   reference_neural_state_unchanged=ref['neural_state_unchanged'],candidate_neural_state_unchanged=can['neural_state_unchanged'],
   executed_actions=0,Isaac_started=False,native_deployed=False,formal_SR=None,
   scope='Three prerecorded development histories, reset sampler; first call includes reference calibration. No formal latency or closed-loop SR claim')
  (D/(mode+'-COMPARISON.json')).write_text(json.dumps(result,indent=2))
  assert result['all_passed'],mode+' full-MPPI comparison rejected'
  comparisons_by_mode[mode]=result
 save(phase='complete',results=comparisons_by_mode,native_deployed=False,training_resumed=False)
except BaseException as error:
 save(phase='requires_repair',error=repr(error),traceback=traceback.format_exc());raise
finally:
 if child and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=20)
  except subprocess.TimeoutExpired:child.kill();child.wait()
