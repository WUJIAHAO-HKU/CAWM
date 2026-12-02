from pathlib import Path
import os,json,time,fcntl,subprocess,hashlib,traceback
r=Path(__file__).resolve().parent
status=dict(phase='waiting_exclusive_GPU',pid=os.getpid(),formal_QAT_updates=0)
def save(**v):
 status.update(v,epoch=time.time());p=r/'status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(status,indent=2));t.replace(p)
save()
try:
 context=json.loads((r.parent/'compiled-development-v2/launch-context.json').read_text())
 plan=json.loads((r.parent/'compiled-development-v3/benchmark-plan.json').read_text())
 with Path(plan['native_queue_lock']).open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
  while True:
   lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
   if not any(x.split(',')[0].strip()==uuid for x in lines.splitlines()):break
   save(phase='waiting_exclusive_GPU');time.sleep(10)
  for name,digest in json.loads((r/'source-manifest.json').read_text())['files'].items():
   if hashlib.sha256((r/'source'/name).read_bytes()).hexdigest()!=digest:raise ValueError('Frozen source changed')
  env=os.environ.copy();env.update(context['environment']);env['CUDA_VISIBLE_DEVICES']='0'
  command=[context['python'],'-u',str(r/'source/check_integer_profile_math.py'),'--device','cuda','--source',str(r/'source'),'--output',str(r/'RESULT.json')]
  with (r/'check.log').open('a') as log:
   p=subprocess.Popen(command,env=env,cwd=context['cwd'],stdout=log,stderr=subprocess.STDOUT)
   save(phase='GPU_math_check',child_pid=p.pid,GPU_UUID=uuid);code=p.wait(timeout=300)
  if code:raise RuntimeError('GPU INT8 math check rejected: '+str(code))
  result=json.loads((r/'RESULT.json').read_text())
  save(phase='complete',real_operator_cases=result['real_operator_cases'],actual_GPU_integer_operator_calls=result['actual_GPU_integer_operator_calls'],formal_QAT_updates=0,task_success_claimed=False)
except BaseException as error:
 save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
