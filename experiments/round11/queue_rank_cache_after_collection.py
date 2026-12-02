"""Use a free native GPU after all fixed TRAIN attempts, never ahead of them."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT=Path(__file__).resolve().parent
R=ROOT.parent
LOCAL=Path('/tmp/qawm-normal-rank-cache-queue-v1.json')


def save(**values):
    values.update(pid=os.getpid(),epoch=time.time(),formal_SR=None)
    p=LOCAL.with_suffix('.pending');p.write_text(json.dumps(values,indent=2)+'\n');p.replace(LOCAL)


def main():
    deadline=time.time()+24*3600
    while time.time()<deadline:
        p=Path('/tmp/qawm-contact-cohort-resume-v3.json')
        state=json.loads(p.read_text()) if p.exists() else {}
        if state.get('phase')=='all_predeclared_attempts_finished':break
        if state.get('phase')=='failed':raise RuntimeError('Collection owner failed; repair it before borrowing its GPU')
        save(phase='waiting_all_fixed_TRAIN_attempts',collection_phase=state.get('phase'))
        time.sleep(15)
    else:raise TimeoutError('Bounded wait for collection completion expired')
    # Completed-model native execution remains higher priority than a check.
    teacher=R/'matched-M0-native-v8/OWNER.json'
    if teacher.exists():
        save(phase='skipped_completed_teacher_native_owner_already_present')
        return
    with open('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock','a+') as lease:
        while time.time()<deadline:
            try:
                fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
                if not apps.strip():break
                fcntl.flock(lease,fcntl.LOCK_UN)
            except BlockingIOError:pass
            save(phase='waiting_idle_native_GPU_after_collection')
            time.sleep(10)
        else:raise TimeoutError('Bounded idle-GPU wait expired')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0')
        with (ROOT/'check.log').open('ab') as log:
            child=subprocess.Popen(['timeout','--signal=TERM','--kill-after=30','5400',
                '/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(ROOT/'check_rank_cache_full_mppi.py')],
                env=env,pass_fds=(lease.fileno(),),stdout=log,stderr=subprocess.STDOUT)
            save(phase='full_MPPI_rank_reuse_check_running',worker_pid=child.pid,native_actions_executed=0)
            result=child.wait()
        status=ROOT/'result/status.json'
        save(phase='complete' if result==0 else 'failed',worker_returncode=result,
             actual_result=json.loads(status.read_text()) if status.exists() else None)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        save(phase='failed',error=repr(error),traceback=traceback.format_exc())
        raise
