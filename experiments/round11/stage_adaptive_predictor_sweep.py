"""Stage the constrained adaptive successor, preserving all fixed-step results."""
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
OLD=R+'/predictor-substep-sweep-v2'
D=R+'/adaptive-predictor-sweep-v1'


def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        try:s.stat(D)
        except IOError:pass
        else:raise RuntimeError('Preserve an existing adaptive numerical attempt')
        mkdir(s,D)
        previous=read(s,OLD+'/SOURCE_MANIFEST.json');source={}
        for name,digest in previous['files'].items():
            if name=='run_predictor_sweep_queue.py':continue
            raw=s.open(OLD+'/'+name).read()
            if hashlib.sha256(raw).hexdigest()!=digest:raise RuntimeError('Fixed-grid experiment source changed')
            if name=='evaluate_predictor_substep_candidates.py':
                text=raw.decode();anchor='from predictor_substep_candidate import install as substep'
                assert text.count(anchor)==1;text=text.replace(anchor,'from adaptive_predictor_substep_candidate import install as substep',1)
                text=text.replace("scope='Numerical-resolution prediction experiment only; no Task2 success or formal deployed latency claim'",
                    "scope='Adaptive numerical-resolution prediction experiment only; includes failed coarse attempts and full retries; no Task2 success or formal deployed latency claim'")
                raw=text.encode()
            if name.endswith('.py'):compile(raw,name,'exec')
            with s.open(D+'/'+name,'wb') as stream:stream.write(raw)
            source[name]=hashlib.sha256(raw).hexdigest()
        name='adaptive_predictor_substep_candidate.py';raw=(HERE/name).read_bytes();compile(raw,name,'exec')
        with s.open(D+'/'+name,'wb') as stream:stream.write(raw)
        source[name]=hashlib.sha256(raw).hexdigest()
        # Fixed frozen inputs are copied on the native host, without changing
        # any original data/checkpoint byte or using the Windows disk as cache.
        code='''from pathlib import Path
import shutil
left=Path(%r);right=Path(%r)
shutil.copy2(left/'checkpoint.pt',right/'checkpoint.pt')
shutil.copytree(left/'data',right/'data')
for name in ['dataset-manifest.json','labels-manifest.json']:shutil.copy2(left/name,right/name)
''' % (OLD,D)
        execute(c,'python3 -c '+shlex.quote(code))
        queue=r'''from pathlib import Path
import fcntl,json,os,signal,subprocess,time
ROOT=Path(__file__).resolve().parent
state=dict(phase='waiting_shared_native_GPU',pid=os.getpid(),formal_SR=None)
def save(**v):
 state.update(v,epoch=time.time());(ROOT/'queue-status.json').write_text(json.dumps(state,indent=2))
def interrupt(*_):raise KeyboardInterrupt('Bounded adaptive integration experiment interrupted')
signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGALRM,interrupt);signal.alarm(14400)
child=None
try:
 with open('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock','a+') as lease:
  for _ in range(1800):
   try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB);break
   except BlockingIOError:save();time.sleep(5)
  else:raise TimeoutError('Adaptive numerical lease wait expired')
  child=subprocess.Popen(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(ROOT/'evaluate_predictor_substep_candidates.py')],
      stdout=(ROOT/'evaluation.log').open('ab'),stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),))
  save(phase='full_model_adaptive_prediction_running',worker_pid=child.pid)
  rc=child.wait(timeout=3300);save(phase='complete' if rc==0 else 'failed',returncode=rc)
finally:
 if child is not None and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()
'''
        name='run_adaptive_prediction_queue.py';compile(queue,name,'exec')
        with s.open(D+'/'+name,'w') as stream:stream.write(queue)
        source[name]=hashlib.sha256(queue.encode()).hexdigest()
        raw=json.dumps(dict(schema='qawm-adaptive-full-predictor-candidate-v1',files=source,
            scope='Coarse failure is retained and retried from original input at0.5ms; all constraints kept'),indent=2).encode()
        with s.open(D+'/SOURCE_MANIFEST.json','wb') as stream:stream.write(raw)
        binding=read(s,OLD+'/BINDINGS.json')
        for name,value in binding['inputs'].items():
            if value['path'].startswith(OLD+'/'):value['path']=D+value['path'][len(OLD):]
        binding['inputs']['own_source_manifest']=dict(path=D+'/SOURCE_MANIFEST.json',sha256=hashlib.sha256(raw).hexdigest())
        binding.update(scope='Same TRAIN windows and unchanged numerical accuracy criteria; failed coarse controls trigger original fine solve',
            previous_fixed_grid_results=dict(path=OLD+'/status.json',sha256=hashlib.sha256(s.open(OLD+'/status.json').read()).hexdigest()))
        with s.open(D+'/BINDINGS.json','w') as stream:stream.write(json.dumps(binding,indent=2))
        launcher='\n'.join(['cd '+P,'source scripts/local_runtime.sh',
            'export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
            'export PYTHONPATH="'+P+':'+P+'/Mini:'+P+'/src"',
            'exec '+P+'/envs/isaac-glibc235/bin/python -u '+shlex.quote(D+'/run_adaptive_prediction_queue.py')])
        code='''import json,pathlib,subprocess,time
D=pathlib.Path(%r)
p=subprocess.Popen(['bash','-c',%r],stdout=(D/'queue.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(1)
if p.poll() is not None:raise RuntimeError('Adaptive sweep queue exited at launch')
value=dict(phase='adaptive_full_prediction_sweep_queued',pid=p.pid,root=str(D),epoch=time.time(),A100_training_unchanged=True)
(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(value,indent=2));print(json.dumps(value))
''' % (D,launcher)
        result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        (HERE/'ADAPTIVE_PREDICTOR_SWEEP_V1_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result))
    finally:s.close();c.close()


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
