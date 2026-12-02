"""Native owner: actual old terminal replay -> actual trial -> own CPU cohort."""
from pathlib import Path
import fcntl,json,os,signal,subprocess,time,traceback
D=Path(__file__).resolve().parent;R=D.parent
PY=os.environ['QAWM_NATIVE_PYTHON'];read=lambda p:json.loads(Path(p).read_text())
child=None;state=dict(phase='await_actual_A2_native_exit',pid=os.getpid(),formal_Task2_SR=None)
def save(**v):
 state.update(v,epoch=time.time());p=D/'OWNER.pending';p.write_text(json.dumps(state,indent=2));p.replace(D/'COORDINATOR.json')
def interrupt(*_):raise KeyboardInterrupt('Bounded-search trial owner interrupted')
signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGALRM,interrupt);signal.alarm(30*3600)
def teacher_ready():return any(R.glob('matched-M0-transfer-v*/EXPORT.json'))
def launch_CPU_afterward():
 C=R/'native-CPU-grounding-offload-v1';script=C/'native_CPU_grounding_owner.py'
 for path in Path('/proc').glob('[0-9]*/cmdline'):
  try:args=[x.decode() for x in path.read_bytes().split(b'\0') if x]
  except (OSError,UnicodeDecodeError):continue
  if str(script) in args:return dict(existing_actual_CPU_owner=int(path.parent.name))
 p=subprocess.Popen([PY,'-u',str(script)],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH='/opt/qawm-contact/source-v4-kernel5',
  OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=(C/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
 value=dict(pid=p.pid,resumed_after_M0_bounded_restart_trial=True);(C/'RESUMED_AFTER_RESTART_TRIAL.json').write_text(json.dumps(value,indent=2));return value
try:
 save();plan=read(D/'plan.json')
 with Path(plan['native_queue_lock']).open('a+') as lease:
  deadline=time.time()+26*3600
  while time.time()<deadline:
   if teacher_ready():save(phase='yield_to_actual_completed_M0');raise SystemExit(0)
   try:
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():break
    fcntl.flock(lease,fcntl.LOCK_UN)
   except BlockingIOError:pass
   time.sleep(10)
  else:raise TimeoutError('Wait for actual A2/native GPU teardown expired')
  child=subprocess.Popen([PY,'-u',str(D/'replay_terminal_MPPI_restart.py')],stdout=(D/'replay.log').open('ab'),stderr=subprocess.STDOUT)
  save(phase='actual_M0_terminal_catalogue_replay_running',worker_pid=child.pid)
  rc=child.wait(timeout=1800);child=None;result=read(D/'REPLAY.json')
  if rc or result.get('development_native_restart_admitted') is not True:
   save(phase='actual_replay_failed_no_new_native_actions',replay=result);raise SystemExit(0)
  deadline=time.time()+120
  while time.time()<deadline:
   if not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():break
   time.sleep(2)
  else:raise RuntimeError('Replay CUDA process teardown incomplete')
 if teacher_ready():save(phase='yield_to_actual_completed_M0_after_replay');raise SystemExit(0)
 child=subprocess.Popen([PY,'-u',str(D/'run_H5_native_development_owner.py')],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT)
 save(phase='actual_M0_bounded_restart_closed_loop_running',native_owner_pid=child.pid,replay_outcome=result['phase'])
 rc=child.wait(timeout=26*3600);child=None
 save(phase='actual_M0_bounded_restart_native_attempt_finished',native_owner_returncode=rc,
   actual_native_owner=read(D/'OWNER.json') if (D/'OWNER.json').exists() else None)
except BaseException as error:
 if not isinstance(error,SystemExit):save(phase='failed',error=repr(error),traceback=traceback.format_exc())
 raise
finally:
 if child is not None and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=45)
  except subprocess.TimeoutExpired:child.kill();child.wait()
 value=launch_CPU_afterward();(D/'CPU_COHORT_RESTART_HANDOFF.json').write_text(json.dumps(value,indent=2))
