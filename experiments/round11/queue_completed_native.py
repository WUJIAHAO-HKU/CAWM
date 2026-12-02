"""Automatically execute the completed M0 after the native GPU is free."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

R=Path(__file__).resolve().parent.parent
plan_path=R/'matched-M0-native-v3/plan.json'
configuration=json.loads(plan_path.read_text())
status=R/'matched-M0-native-v3/OWNER.json'


def save(**values):
    values.update(epoch=time.time(),PID=os.getpid())
    p=status.with_suffix('.tmp');p.write_text(json.dumps(values,indent=2));p.replace(status)


save(phase='waiting_idle_native_GPU',formal_SR=None)
deadline=time.time()+24*3600
with Path(configuration['native_queue_lock']).open('a+') as lease:
    while time.time()<deadline:
        try:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
            if not apps.strip():break
            fcntl.flock(lease,fcntl.LOCK_UN)
        except BlockingIOError:pass
        time.sleep(15)
    else:save(phase='idle_wait_expired',formal_SR=None);raise SystemExit(1)
    output=R/'matched-M0-native-v3/seed202610901'
    command=[os.environ['QAWM_NATIVE_PYTHON'],'-u',str(Path(configuration['development_source']['path'])/'run_diagnostic_native.py'),
             '--plan',str(plan_path),'--output',str(output),'--seed','202610901','--execute']
    environment=dict(os.environ,QAWM_DEVELOPMENT_LEASE_FD=str(lease.fileno()))
    with (output.parent/'native.log').open('w') as log:
        child=subprocess.Popen(command,env=environment,pass_fds=(lease.fileno(),),stdout=log,stderr=subprocess.STDOUT)
        save(phase='complete_M0_native_closed_loop_running',worker_PID=child.pid,output=str(output),formal_SR=None)
        try:result=child.wait(timeout=43200)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            save(phase='owned_trial_wall_bound_reached',formal_SR=None);raise SystemExit(1)
    save(phase='native_trial_finished',returncode=result,actual_result=json.loads((output/'status.json').read_text()),formal_SR=None)
