"""One bounded GPU qualification after the current owned training transaction."""
from pathlib import Path
import json,os,signal,subprocess,time,traceback
D=Path(__file__).resolve().parent;F=D.parent/'rigid-position600-v182';PY='/opt/qawm-contact/envs/train/bin/python'
child=None;watchdog=None;paused=None
def proc(pid):
    try:
        p=Path('/proc')/str(pid);s=(p/'stat').read_text().rsplit(')',1)[1].split()
        return dict(start=s[19],state=s[0],cmd=(p/'cmdline').read_text().replace('\0',' '))
    except FileNotFoundError:return None
def save(**v):
    v.update(pid=os.getpid(),epoch=time.time());p=D/'GPU_SLOT_R2_STATUS.json';q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
def stop(*_):raise KeyboardInterrupt('GPU qualification stopped')
def parent_death_signal():
    import ctypes
    ctypes.CDLL(None).prctl(1,signal.SIGTERM)
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(3600)
try:
    v=json.loads((F/'OWNER_STATUS.json').read_text());identity=proc(v['pid']);worker=proc(v['worker_pid'])
    assert v['phase']=='running_float' and v['variant'] in ['M0','A1','A2','A3'] and v['H']==1
    assert identity and identity['state']!='T' and str(F/'owner.py') in identity['cmd']
    assert worker and str(F/'launch.py') in worker['cmd']
    # The QAT queue cannot own this early stage: its actual600 teacher is absent.
    assert not (F/'FORMAL_QAT_READY.json').exists()
    paused=(v['pid'],identity);os.kill(v['pid'],signal.SIGSTOP)
    mine=proc(os.getpid())
    code="""from pathlib import Path
import time,os,signal
def start(pid):
 try:return (Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[19]
 except FileNotFoundError:return None
for _ in range(420):
 if start(SELF)!=SELF_START:
  if start(OWNER)==OWNER_START:os.kill(OWNER,signal.SIGCONT)
  break
 time.sleep(10)
""".replace('SELF_START',repr(mine['start'])).replace('SELF',str(os.getpid())).replace('OWNER_START',repr(identity['start'])).replace('OWNER',str(v['pid']))
    watchdog=subprocess.Popen([PY,'-c',code],start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    deadline=time.monotonic()+2100
    while time.monotonic()<deadline:
        live=proc(v['worker_pid'])
        if not live or live['state']=='Z':break
        assert live['start']==worker['start']
        save(phase='waiting_owned_training_transaction',training_worker=v['worker_pid']);time.sleep(15)
    else:raise TimeoutError('Current training transaction exceeded bound')
    out=Path(v['output']);status=json.loads((out/'status.json').read_text())
    assert status['phase'] in ['complete','bounded_incomplete']
    with (D/'GPU-benchmark-r2.log').open('ab') as log:
        child=subprocess.Popen([PY,'-u',str(D/'benchmark_gpu.py')],stdout=log,stderr=subprocess.STDOUT,preexec_fn=parent_death_signal,env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
        save(phase='GPU_QP_qualification_running',worker_pid=child.pid)
        child.wait(timeout=260)
    assert child.returncode==0,(D/'GPU-benchmark-r2.log').read_text()[-1400:]
    proof=json.loads((D/'GPU_BENCHMARK.json').read_text());assert proof['all_passed']
    save(phase='GPU_QP_qualification_complete',proof={k:v for k,v in proof.items() if k!='details'})
    # Proceed directly to the entire H10 chain if the isolated speed result is useful.
    if proof['captured_s'] < proof['early_KKT_s']:
        with (D/'full-H10-owner.log').open('ab') as log:
            child=subprocess.Popen([PY,'-u',str(D/'full_H10_gpu.py')],stdout=log,stderr=subprocess.STDOUT,preexec_fn=parent_death_signal)
            save(phase='full_H10_GPU_qualification_running',worker_pid=child.pid)
            child.wait(timeout=1280)
        assert child.returncode==0,(D/'full-H10-owner.log').read_text()[-1800:]
        full=json.loads((D/'H10_GPU_COMPARISON.json').read_text());assert full['all_passed']
        save(phase='full_H10_GPU_qualification_complete',proof=full)
    else:
        save(phase='candidate_rejected_no_GPU_speed_gain',proof={k:v for k,v in proof.items() if k!='details'})
except BaseException as error:
    save(phase='requires_repair',error=repr(error),traceback=traceback.format_exc());raise
finally:
    if child and child.poll() is None:
        child.terminate()
        try:child.wait(timeout=15)
        except subprocess.TimeoutExpired:child.kill();child.wait()
    if paused:
        pid,identity=paused;live=proc(pid)
        if live and live['start']==identity['start']:os.kill(pid,signal.SIGCONT)
    if watchdog:watchdog.terminate();watchdog.wait(timeout=10)
