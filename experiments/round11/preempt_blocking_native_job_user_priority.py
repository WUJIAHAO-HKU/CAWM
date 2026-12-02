"""User-authorized stop of the identified job blocking QAWM Task2 collection.

No process on the two-A100 host is touched. Prefer SIGINT so the identified
collector can flush its files; escalate only against that same verified PID.
The user's explicit priority instruction supersedes the earlier shared-job
noninterruption preference for this identified native GPU task.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

R = Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11')
TARGET = '/opt/data/private/qawm_assembly/new_mini/qualification/server24-400hz-video-all-20261101'
PID = 63674
FLOCK_PID = 50896
RECEIPT = R/'operations/USER_PRIORITY_PREEMPTION_20261101.json'


def argv(pid):
    p = Path('/proc', str(pid), 'cmdline')
    try:
        return [v.decode() for v in p.read_bytes().split(b'\0') if v]
    except FileNotFoundError:
        return []


def is_target():
    row = argv(PID)
    return 'recollection/collect.py' in row and TARGET in row and '--num-envs' in row


def main():
    if RECEIPT.exists():
        raise RuntimeError('Inspect the existing preemption receipt instead of repeating signals')
    record = dict(phase='identity_check', user_explicitly_authorized=True,
        user_instruction='可以把那边的GPU任务直接停了，现在我们的优先级最高',
        target_pid=PID, target_argv=argv(PID), target_output=TARGET,
        target_supervisor_pid=FLOCK_PID, target_supervisor_argv=argv(FLOCK_PID),
        signals=[], original_files_deleted=False, A100_training_touched=False, epoch=time.time())

    def save(**values):
        record.update(values, updated_epoch=time.time())
        p = RECEIPT.with_suffix('.pending')
        p.write_text(json.dumps(record, indent=2)+'\n')
        p.replace(RECEIPT)

    if not is_target():
        save(phase='identified_task_already_absent_no_signal_sent')
        print(json.dumps(record), flush=True)
        return
    save(phase='requesting_graceful_collector_stop')
    for sig, duration in [(signal.SIGINT, 25), (signal.SIGTERM, 15), (signal.SIGKILL, 10)]:
        if not is_target():
            break
        record['signals'].append(dict(pid=PID, signal=sig.name, epoch=time.time()))
        save(phase='waiting_identified_collector_exit')
        os.kill(PID, sig)
        end = time.time()+duration
        while time.time() < end and is_target():
            time.sleep(.5)
    if is_target():
        save(phase='identified_task_stop_not_confirmed')
        raise RuntimeError('Identified collector still live after bounded stop attempts')
    row = argv(FLOCK_PID)
    if 'flock' in row and any('run_server_24env_pilot.sh' in x for x in row):
        os.kill(FLOCK_PID, signal.SIGTERM)
        record['signals'].append(dict(pid=FLOCK_PID, signal='SIGTERM', role='identified_task_lock_supervisor', epoch=time.time()))
    gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], text=True)
    save(phase='identified_competing_collector_stopped', target_worker_exited=True,
         GPU_snapshot_after_stop=gpu, next_QAWM_cohort=str(R/'contact-wide-aperture-train-v1'),
         forced_kill_used=any(v['signal'] == 'SIGKILL' for v in record['signals']))
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
