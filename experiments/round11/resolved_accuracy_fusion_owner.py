"""Exclusive, bounded, sequential fresh workers; no simulator or training."""
from pathlib import Path
import fcntl,json,os,signal,subprocess,time
ROOT=Path(__file__).resolve().parent
PY='/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python'
state=dict(pid=os.getpid(),phase='waiting_shared_GPU_lease',formal=False,executed_actions=0)
def save(**v):
    state.update(v,epoch=time.time());p=ROOT/'OWNER.pending';p.write_text(json.dumps(state,indent=2));p.replace(ROOT/'OWNER.json')
def apps():return subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
child=None
def stop(*_):raise KeyboardInterrupt('Bounded numerical execution validation interrupted')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop);signal.alarm(3600)
save()
try:
    with open('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock','a+') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        if apps():raise RuntimeError('GPU not actually idle after acquiring shared lease')
        for role in ['reference','candidate']:
            cmd=[PY,'-u',str(ROOT/'resolved_accuracy_fusion_worker.py'),'--role',role]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',QAWM_QA_LEASE_FD=str(lease.fileno()))
            child=subprocess.Popen(cmd,env=env,pass_fds=(lease.fileno(),),stdout=(ROOT/(role+'.log')).open('ab'),stderr=subprocess.STDOUT)
            save(phase='full_model_numerical_worker_running',role=role,worker_pid=child.pid)
            rc=child.wait(timeout=1400)
            if rc:raise RuntimeError('Actual worker failed; keep evidence:'+role)
            deadline=time.time()+120
            while apps() and time.time()<deadline:time.sleep(2)
            if apps():raise RuntimeError('Prior numerical worker did not release GPU')
        save(phase='workers_complete_comparison_pending')
except BaseException as e:
    save(phase='failed',error=repr(e));raise
finally:
    if child is not None and child.poll() is None:
        child.terminate()
        try:child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.kill();child.wait()
