from pathlib import Path
import fcntl,json,os,signal,subprocess,time
ROOT=Path(__file__).resolve().parent;R=ROOT.parent
plan=ROOT/'plan.json';configuration=json.loads(plan.read_text())
state=dict(phase='waiting_native_GPU',pid=os.getpid(),formal_SR=None,intermediate_checkpoint=True)
def save(**v):
 state.update(v,epoch=time.time());(ROOT/'OWNER.json').write_text(json.dumps(state,indent=2))
def final_teacher_ready():return any(R.glob('matched-M0-transfer-v*/EXPORT.json'))
def interrupt(*_):raise KeyboardInterrupt('Bounded intermediate H5 native pilot interrupted')
signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGALRM,interrupt);signal.alarm(26*3600)
child=None
try:
 with open(configuration['native_queue_lock'],'a+') as lease:
  deadline=time.time()+3600
  while time.time()<deadline:
   if final_teacher_ready():save(phase='skipped_final_teacher_has_priority');raise SystemExit(0)
   try:
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    if not apps.strip():break
    fcntl.flock(lease,fcntl.LOCK_UN)
   except BlockingIOError:pass
   save();time.sleep(5)
  else:raise TimeoutError('Intermediate pilot idle-GPU wait expired')
  output=ROOT/'seed202610902'
  command=[os.environ['QAWM_NATIVE_PYTHON'],'-u',str(Path(configuration['development_source']['path'])/'run_diagnostic_native.py'),
      '--plan',str(plan),'--output',str(output),'--seed','202610902','--execute']
  child=subprocess.Popen(command,env=dict(os.environ,QAWM_DEVELOPMENT_LEASE_FD=str(lease.fileno())),
      pass_fds=(lease.fileno(),),stdout=(ROOT/'native.log').open('ab'),stderr=subprocess.STDOUT)
  save(phase='intermediate_H5_native_closed_loop_running',worker_pid=child.pid,output=str(output))
  deadline=time.time()+24*3600
  while child.poll() is None and time.time()<deadline:
   if final_teacher_ready():
    save(phase='yielding_native_GPU_to_actual_completed_M0',intermediate_partial_attempt_retained=True)
    child.send_signal(signal.SIGINT)
    try:child.wait(timeout=30)
    except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=30)
    break
   time.sleep(5)
  if child.poll() is None:raise TimeoutError('Intermediate native pilot wall bound reached')
  result=json.loads((output/'status.json').read_text()) if (output/'status.json').exists() else None
  save(phase='intermediate_native_pilot_exited',worker_returncode=child.returncode,actual_result=result)
finally:
 if child is not None and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()
