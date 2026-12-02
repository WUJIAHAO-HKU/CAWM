from pathlib import Path
import os,json,time,fcntl,subprocess,traceback
r=Path(__file__).resolve().parent
status=dict(phase='waiting_exclusive_GPU',pid=os.getpid(),actual_optimizer_updates=0,formal_result=False)
def save(**v):
 status.update(v,epoch=time.time());p=r/'QUEUE_STATUS.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(status,indent=2));t.replace(p)
save()
try:
 context=json.loads((r.parent/'compiled-development-v2/launch-context.json').read_text())
 plan=json.loads((r.parent/'geometry-deployment-v1/benchmark-plan.json').read_text())
 with Path(plan['native_queue_lock']).open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
  while True:
   apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
   if not any(s.split(',')[0].strip()==uuid for s in apps.splitlines()):break
   save(phase='waiting_exclusive_GPU');time.sleep(10)
  env=os.environ.copy();env.update(context['environment']);env['CUDA_VISIBLE_DEVICES']='0';env['TORCHINDUCTOR_COMPILE_THREADS']='2'
  f=(r/'probe.log').open('a');p=subprocess.Popen([context['python'],'-u',str(r/'source/first_contact_failure_probe.py')],env=env,cwd=context['cwd'],stdout=f,stderr=subprocess.STDOUT)
  save(phase='running_first_contact_failure_probe',child_pid=p.pid,GPU_UUID=uuid)
  code=p.wait(timeout=5400)
  result=json.loads((r/'probe/status.json').read_text())
  if code or result.get('phase')!='complete':raise RuntimeError('Contact probe failed; original evidence retained:'+str(result.get('error')))
  save(phase='complete',child_pid=p.pid,first_projection_failure_rows=result['first_projection_failure_rows'],formal_result=False,actual_optimizer_updates=0)
except BaseException as error:
 save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
