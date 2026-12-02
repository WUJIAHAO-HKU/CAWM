"""Queue one complete 300-control development trial without disturbing other jobs."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

O=Path('/root/blockdata/qawm-contact-task2/opt/qawm-contact')
root=O/'round11'
plan=root/'task2-k16-plan.json'
configuration=json.loads(plan.read_text())
status_path=root/'K16_CLOSED_LOOP_OWNER.json'
deadline=time.time()+24*3600
state=dict(phase='waiting_for_idle_shared_GPU',architecture='complete_QAWM_Contact',
           budget=configuration['budget'],formal_SR=None,PID=os.getpid())
def save(**values):
    state.update(values,epoch=time.time());temporary=status_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state,indent=2));temporary.replace(status_path)
save()
with Path(configuration['native_queue_lock']).open('a+') as lease:
    while time.time()<deadline:
        try:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
            if not apps.strip():break
            fcntl.flock(lease,fcntl.LOCK_UN)
        except BlockingIOError:pass
        time.sleep(30)
    else:
        save(phase='GPU_wait_deadline');raise SystemExit(1)
    output=root/'task2-K16-seed202610901-v1'
    command=['/root/isaacsim/python.sh',str(root/'complete-k16-package/run_diagnostic_native.py'),
             '--plan',str(plan),'--output',str(output),'--seed','202610901','--execute']
    environment=dict(os.environ,PYTHONPATH=str(root/'operations'),
                     OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='4',
                     QAWM_DEVELOPMENT_LEASE_FD=str(lease.fileno()))
    with (root/'task2-K16-seed202610901-v1.log').open('w') as log:
        child=subprocess.Popen(command,env=environment,pass_fds=(lease.fileno(),),stdout=log,stderr=subprocess.STDOUT)
        save(phase='complete_architecture_closed_loop_running',worker_PID=child.pid,output=str(output))
        try:code=child.wait(timeout=43200)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            save(phase='trial_wall_bound_reached',formal_SR=None);raise SystemExit(1)
    save(phase='trial_finished',worker_returncode=code,
         actual_status=json.loads((output/'status.json').read_text()) if (output/'status.json').exists() else None)
