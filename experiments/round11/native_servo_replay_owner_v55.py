"""Bounded two-process native servo diagnosis behind the active shared lease."""
from pathlib import Path
import fcntl, hashlib, json, os, signal, subprocess, time, traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PY = '/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python'


def save(**value):
    value.update(pid=os.getpid(), epoch=time.time(), formal_SR=None)
    path=HERE/'OWNER_STATUS.pending'; path.write_text(json.dumps(value, indent=2)+'\n')
    path.replace(HERE/'OWNER_STATUS.json')


def main():
    binding=json.loads((HERE/'BINDING.json').read_text())
    for name, digest in binding['files'].items():
        path=(HERE/name).resolve()
        if path.parent!=HERE.resolve() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Frozen replay input/source changed: '+name)
    plan=json.loads(Path(binding['plan']).read_text())
    # Preserve the execution environment in memory only; never print secrets.
    env=os.environ.copy()
    owner=ROOT/'EVALUATION_STATUS.json'
    if owner.exists():
        pid=json.loads(owner.read_text()).get('pid')
        proc=Path('/proc')/str(pid)/'cmdline'
        if proc.exists() and b'evaluation_owner' in proc.read_bytes():
            for field in (proc.parent/'environ').read_bytes().split(b'\0'):
                if b'=' in field:
                    key,value=field.split(b'=',1); env[key.decode()]=value.decode()
    env['CUDA_VISIBLE_DEVICES']='0'
    lease=Path(plan['native_queue_lock']).open('a+')
    child=None
    try:
        save(phase='waiting_shared_lease_no_assigned_trial_interrupted')
        signal.alarm(7*86400)
        fcntl.flock(lease,fcntl.LOCK_EX)
        signal.alarm(0)
        env['QAWM_DEVELOPMENT_LEASE_FD']=str(lease.fileno())
        for mode in ['baseline','boundary-reference']:
            output=HERE/('replay-'+mode)
            status=output/'STATUS.json'
            if status.exists():
                existing=json.loads(status.read_text())
                if existing.get('phase')=='complete_engineering_replay':continue
                raise RuntimeError('Incomplete replay output is preserved for review; no overwrite')
            until=time.time()+120
            while True:
                apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
                if not apps:break
                if time.time()>=until:raise RuntimeError('GPU occupied under acquired lease; no process terminated')
                time.sleep(5)
            command=[PY,str(HERE/'native_servo_action_replay_v55.py'),
                '--plan',binding['plan'],'--actions',str(HERE/'ACTIONS.json'),
                '--output',str(output),'--mode',mode]
            log=(HERE/(mode+'.log')).open('ab')
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,
                cwd='/opt/data/private/qawm_assembly',pass_fds=(lease.fileno(),),start_new_session=True)
            save(phase='native_diagnostic_replay_running',mode=mode,worker_pid=child.pid)
            try:code=child.wait(timeout=5400)
            except subprocess.TimeoutExpired:
                # Only this explicitly owned process group is cleaned up.
                os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=60)
                raise RuntimeError('Owned diagnostic replay exceeded 90 minute limit')
            finally:log.close()
            child=None
            if code!=0:raise RuntimeError('Diagnostic worker failed; inspect preserved log: '+mode)
        rows={mode:json.loads((HERE/('replay-'+mode)/'STATUS.json').read_text()) for mode in ['baseline','boundary-reference']}
        save(phase='two_native_execution_replays_complete',results=rows,
             candidate_automatically_admitted=False,scientific_review_required=True)
    except BaseException as exc:
        save(phase='requires_repair',error=repr(exc),traceback=traceback.format_exc())
        raise
    finally:
        fcntl.flock(lease,fcntl.LOCK_UN);lease.close()


if __name__=='__main__':main()
