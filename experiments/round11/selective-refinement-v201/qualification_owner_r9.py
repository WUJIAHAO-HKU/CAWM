"""Sequential fresh numerical workers on idle A100 GPU1; no optimizer."""
from pathlib import Path
import fcntl,hashlib,json,os,signal,subprocess,time,traceback
import numpy as np
D=Path(__file__).resolve().parent;F=D.parent/'rigid-position600-v182';B=Path('/opt/qawm-contact')
PY=str(B/'envs/train/bin/python');child=None
def save(**v):
 p=D/'GPU_QUALIFICATION_R9_STATUS.json';q=p.with_suffix('.pending');q.write_text(json.dumps(dict(pid=os.getpid(),epoch=time.time(),**v),indent=2));q.replace(p)
def compare(ref,can):
 rows=[]
 for a,b in zip(ref,can):
  assert a['case']==b['case']
  differences={}
  for key,v in a['output'].items():
   if v is None:assert b['output'][key] is None;continue
   x,y=np.asarray(v),np.asarray(b['output'][key]);assert x.shape==y.shape,(key,x.shape,y.shape)
   atol=1e-10 if key.endswith('_m') else 1e-8 if key.endswith('_m_s') else 1e-6
   differences[key]=dict(maximum_absolute_error=float(np.max(np.abs(x-y))),passed=bool(np.allclose(x,y,atol=atol,rtol=1e-6)),bitwise_equal=bool(np.array_equal(x,y)))
  impulse=bool(np.allclose(a['used_impulses'],b['used_impulses'],atol=1e-17,rtol=1e-5))
  rows.append(dict(case=a['case'],feasible_identical=a['feasible']==b['feasible'],fields=differences,impulses_close=impulse,
                   passed=a['feasible']==b['feasible'] and impulse and all(v['passed'] for v in differences.values()),
                   reference_seconds=a['seconds'],candidate_seconds=b['seconds']))
 return dict(all_passed=bool(rows) and len(ref)==len(can) and all(r['passed'] for r in rows),rows=rows)
def die(*_):raise TimeoutError('Bounded numerical qualification stopped')
def parent_death():
 import ctypes
 ctypes.CDLL(None).prctl(1,signal.SIGTERM)
signal.signal(signal.SIGTERM,die);signal.signal(signal.SIGALRM,die);signal.alarm(4200)
try:
 for name,digest in json.loads((D/'SOURCE_FILES_R9.json').read_text()).items():assert hashlib.sha256((D/name).read_bytes()).hexdigest()==digest,name
 # Let the current CPU sanity replay complete before performance measurements.
 deadline=time.monotonic()+950
 while not (D/'CPU-reference-r3/REPORT.json').exists():
  start=Path('/proc/697089')
  assert start.exists(),'CPU sanity worker ended without its completion report'
  assert time.monotonic()<deadline
  save(phase='waiting_CPU_reference_sanity');time.sleep(5)
 lease=(B/'leases/gpu1.lock').open('a+');deadline=time.monotonic()+1200
 while True:
  try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB);break
  except BlockingIOError:
   assert time.monotonic()<deadline;save(phase='waiting_existing_GPU1_qualification');time.sleep(5)
 uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
 assert not any(row.split(',')[0].strip()==uuid for row in apps.splitlines()),'GPU1 occupied; no other work stopped'
 cfg=json.loads((F/'PROTOCOL.json').read_text());results={'independent_dense':json.loads((D/'GPU-independent_dense-r7/RESULTS.json').read_text())}
 for mode in ['independent_selective']:
  out=D/('GPU-'+mode+'-r9');assert not out.exists(),'Preserve earlier qualification attempt'
  command=[PY,'-u',str(F/'launch.py'),'float',str(D/'compare_physics_r9.py'),'--model-source',cfg['model_source']['path'],'--runtime',cfg['runtime']['path'],
       '--output',str(out),'--gpu','1','--device','cuda:0','--mode',mode,'--case-count','6']
  with (D/('gpu-'+mode+'-r9.log')).open('ab') as log:
   child=subprocess.Popen(command,stdout=log,stderr=log,preexec_fn=parent_death,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
   save(phase='GPU_numerical_qualification_running',mode=mode,worker_pid=child.pid,device_uuid=uuid)
   child.wait(timeout=800)
  assert child.returncode==0,(D/('gpu-'+mode+'-r9.log')).read_text()[-2400:]
  child=None;report=json.loads((out/'REPORT.json').read_text());assert report['weights_unchanged'] and report['actual_optimizer_updates']==0
  results[mode]=json.loads((out/'RESULTS.json').read_text())
  if mode=='independent_selective':
   proof=compare(results['independent_dense'],results[mode]);(D/('GPU_'+mode.upper()+'_COMPARISON_R9.json')).write_text(json.dumps(proof,indent=2));assert proof['all_passed'],mode+' equivalence failed'
 assert results['independent_dense'][-1]['adaptive']['retries']>0,'No physical fine-retry branch was exercised'
 assert results['independent_selective'][-1]['adaptive']['full_batch_fine_row_microsteps_avoided']>0,'Selective subset branch not exercised'
 proof={mode:compare(results['independent_dense'],results[mode]) for mode in ['independent_selective']}
 (D/'GPU_COMPARISONS_R9.json').write_text(json.dumps(proof,indent=2));save(phase='complete',all_passed=all(v['all_passed'] for v in proof.values()),optimizer_updates=0,native_deployed=False)
except BaseException as error:
 save(phase='requires_repair',error=repr(error),traceback=traceback.format_exc());raise
finally:
 if child and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=15)
  except subprocess.TimeoutExpired:child.kill();child.wait()
