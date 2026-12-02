"""Retry the full original contact-core fusion with compiler FMA disabled.

All original full-MPPI comparison thresholds remain fixed. This is inference
engineering only; neither a Task2 success nor training/QAT backend admission.
"""
import hashlib
import json
from pathlib import Path
import shlex
import sys

from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly'
R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
OLD=R+'/combined-native-core-rank-v2'
D=R+'/combined-native-core-no-fma-v4'


def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        try:s.stat(D)
        except IOError:pass
        else:raise RuntimeError('Keep a previous no-FMA attempt unchanged')
        mkdir(s,D);source={}
        previous=read(s,OLD+'/SOURCE_MANIFEST.json')
        for name,digest in previous['files'].items():
            if name.startswith('queue') or name=='priority-wrapper.py':continue
            raw=s.open(OLD+'/'+name).read()
            if hashlib.sha256(raw).hexdigest()!=digest:raise RuntimeError('Original fusion source changed')
            if name=='check_rank_cache_full_mppi.py':
                text=raw.decode()
                anchor="    plan=read(Path(binding['inputs']['plan']['path']))"
                assert text.count(anchor)==1
                text=text.replace(anchor,"    if os.environ.get('TRITON_DEFAULT_FP_FUSION')!='0':raise RuntimeError('FMA-disable candidate not active')\n"+anchor,1)
                anchor="        rank_binding=rank_cache(model)"
                assert text.count(anchor)==1
                text=text.replace(anchor,anchor+"\n        fused_core['compiler_fp_fusion_enabled']=False",1)
                raw=text.encode()
            if name.endswith('.py'):compile(raw,name,'exec')
            with s.open(D+'/'+name,'wb') as stream:stream.write(raw)
            source[name]=hashlib.sha256(raw).hexdigest()
        observation=s.open(OLD+'/public-observation-000.pt').read()
        with s.open(D+'/public-observation-000.pt','wb') as stream:stream.write(observation)
        queue=r'''from pathlib import Path
import fcntl,json,os,signal,subprocess,time
ROOT=Path(__file__).resolve().parent
state=dict(phase='waiting_predictor_resolution_sweep',pid=os.getpid(),formal_SR=None)
def save(**v):
 state.update(v,epoch=time.time());(ROOT/'queue-status.json').write_text(json.dumps(state,indent=2))
def interrupt(*_):raise KeyboardInterrupt('Bounded no-FMA fusion check interrupted')
signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGALRM,interrupt);signal.alarm(14400)
child=None
try:
 for _ in range(1440):
  path=ROOT.parent/'predictor-substep-sweep-v2/queue-status.json'
  value=json.loads(path.read_text()) if path.exists() else {}
  if value.get('phase')=='numerical_sweep_exited':break
  save();time.sleep(5)
 else:raise TimeoutError('Numerical-resolution predecessor did not finish')
 if (ROOT.parent/'matched-M0-native-v8/OWNER.json').exists():
  save(phase='skipped_actual_completed_teacher_has_priority');raise SystemExit(0)
 with open('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock','a+') as lease:
  for _ in range(720):
   try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB);break
   except BlockingIOError:save(phase='waiting_native_GPU_lease');time.sleep(5)
  else:raise TimeoutError('Bounded native GPU lease wait expired')
  env=dict(os.environ,TRITON_DEFAULT_FP_FUSION='0',TORCHINDUCTOR_COMPILE_THREADS='4',
      TORCHINDUCTOR_CACHE_DIR='/tmp/qawm-core-no-fma-v4/inductor',TRITON_CACHE_DIR='/tmp/qawm-core-no-fma-v4/triton')
  child=subprocess.Popen(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(ROOT/'check_rank_cache_full_mppi.py')],
        env=env,pass_fds=(lease.fileno(),),stdout=(ROOT/'check.log').open('ab'),stderr=subprocess.STDOUT)
  save(phase='full_MPPI_strict_no_FMA_check_running',worker_pid=child.pid)
  rc=child.wait(timeout=5400);save(phase='complete' if rc==0 else 'failed',returncode=rc)
finally:
 if child is not None and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()
'''
        name='run_no_fma_core_queue.py'
        compile(queue,name,'exec')
        with s.open(D+'/'+name,'w') as stream:stream.write(queue)
        source[name]=hashlib.sha256(queue.encode()).hexdigest()
        raw=json.dumps(dict(schema='qawm-original-core-no-FMA-inference-candidate-v3',files=source,
            compiler=dict(TRITON_DEFAULT_FP_FUSION='0',fresh_inductor_and_triton_caches=True),
            full_MPPI_action_tolerance_unchanged=5e-6),indent=2).encode()
        with s.open(D+'/SOURCE_MANIFEST.json','wb') as stream:stream.write(raw)
        binding=read(s,OLD+'/BINDINGS.json')
        binding['inputs']['own_source_manifest']=dict(path=D+'/SOURCE_MANIFEST.json',sha256=hashlib.sha256(raw).hexdigest())
        binding['inputs']['observation']=dict(path=D+'/public-observation-000.pt',sha256=hashlib.sha256(observation).hexdigest())
        binding['scope']='Full original contact core with FMA disabled; unchanged strict full-MPPI comparison'
        with s.open(D+'/BINDINGS.json','w') as stream:stream.write(json.dumps(binding,indent=2))
        launcher='\n'.join(['cd '+P,'source scripts/local_runtime.sh',
            'export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
            'export PYTHONPATH="'+P+':'+P+'/Mini:'+P+'/src"',
            'exec '+P+'/envs/isaac-glibc235/bin/python -u '+shlex.quote(D+'/run_no_fma_core_queue.py')])
        code='''import json,pathlib,subprocess,time
D=pathlib.Path(%r)
p=subprocess.Popen(['bash','-c',%r],stdout=(D/'queue.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(1)
if p.poll() is not None:raise RuntimeError('No-FMA queue exited at launch')
value=dict(phase='no_FMA_original_core_check_queued',pid=p.pid,root=str(D),epoch=time.time(),A100_training_unchanged=True)
(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(value,indent=2));print(json.dumps(value))
''' % (D,launcher)
        result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        (HERE/'NO_FMA_CORE_V4_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result))
    finally:s.close();c.close()


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
