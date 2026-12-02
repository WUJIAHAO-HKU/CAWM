from pathlib import Path
import os,json,time,fcntl,subprocess,traceback
r=Path(__file__).resolve().parent
state=dict(phase='waiting_exclusive_GPU',pid=os.getpid(),formal=False,actual_optimizer_updates=0)
def save(**v):
 state.update(v,epoch=time.time());p=r/'QUEUE_STATUS.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(state,indent=2));t.replace(p)
save();child=None
try:
 context=json.loads((r.parent/'compiled-development-v2/launch-context.json').read_text())
 plan=json.loads((r.parent/'geometry-deployment-v1/benchmark-plan.json').read_text())
 with Path(plan['native_queue_lock']).open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
  while True:
   apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
   if not any(line.split(',')[0].strip()==uuid for line in apps.splitlines()):break
   save(phase='waiting_exclusive_GPU');time.sleep(10)
  env=os.environ.copy();env.update(context['environment']);env['CUDA_VISIBLE_DEVICES']='0'
  entry=r/'source/contact_H10_joint_update_preflight.py';backend=r.parent/'canonical-runtime-v11-contact-recovery-candidate/run_canonical_backend.py'
  command=[context['python'],'-u',str(backend),str(entry),'--model-source',str(r/'inputs/source'),'--runtime',str(r/'inputs/runtime'),'--output',str(r/'update'),'--horizon','10']
  child=subprocess.Popen(command,env=env,cwd=context['cwd'],stdout=(r/'update.log').open('a'),stderr=subprocess.STDOUT)
  save(phase='running_full_B4_H10_development_update',child_pid=child.pid,command=command,GPU_UUID=uuid)
  try:code=child.wait(timeout=5400)
  except subprocess.TimeoutExpired:
   child.terminate()
   try:child.wait(timeout=30)
   except subprocess.TimeoutExpired:child.kill();child.wait(timeout=10)
   raise RuntimeError('Declared90min owned job wall bound reached; partial evidence retained')
  result=json.loads((r/'update/status.json').read_text())
  if code or result.get('phase')!='complete' or result.get('actual_optimizer_updates')!=1:raise RuntimeError('Full joint update failed: '+str(result.get('error')))
  save(phase='complete',actual_optimizer_updates=1,formal=False)
except BaseException as error:
 save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
