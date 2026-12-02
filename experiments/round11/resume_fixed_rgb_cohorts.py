"""Finish unattempted fixed TRAIN seeds; preserve all failures and active workers."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from retry_cohort_io import install

install()
ROOT = Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11')
OWN = ROOT/'operations/cohort-io-resume-v1'
LOCAL = Path('/tmp/qawm-contact-cohort-resume-v1.json')
LEASE = '/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock'
ORDER = ['contact-motion-excitation-train-v1', 'contact-wide-aperture-train-v1']


def read(path):
    return json.loads(Path(path).read_text())


def save(**value):
    value.update(epoch=time.time(), pid=os.getpid(), no_actions_or_physics_changed=True,
                 no_seed_resampling=True, failed_attempts_preserved=True)
    temporary = LOCAL.with_suffix('.pending')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(LOCAL)


def active_native_workers():
    found = []
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv = [v.decode() for v in path.read_bytes().split(b'\0') if v]
            if any(str(ROOT/name/'training_runner.py') in argv for name in ORDER):
                found.append(int(path.parent.name))
        except (OSError, UnicodeDecodeError):
            pass
    return found


def idle():
    with open(LEASE, 'a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True)
            return not apps.strip() and not active_native_workers()
        except BlockingIOError:
            return False


def main():
    lock = open('/tmp/qawm-contact-fixed-cohort-resume-v1.lock', 'a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    history = []
    deadline = time.time()+20*3600
    for name in ORDER:
        cohort = ROOT/name
        protocol = read(cohort/'COLLECTION_PROTOCOL.json')
        for seed in protocol['training_ids']:
            attempt = cohort/'attempts'/str(seed)
            # Never relaunch a seed whose simulator has already been started.
            # Current orphan SDK workers finish normally before later seeds.
            if attempt.exists():
                while active_native_workers() and time.time() < deadline:
                    save(phase='waiting_existing_native_worker', cohort=name, seed=seed, history=history,
                         active_workers=active_native_workers())
                    time.sleep(10)
                detail = read(attempt/'STATUS.json') if (attempt/'STATUS.json').exists() else {'status':'attempt_exists_without_status'}
                history.append(dict(cohort=name, seed=seed, outcome=detail, action='preserved_no_relaunch'))
                continue
            while not idle():
                if time.time() > deadline:
                    raise TimeoutError('Bounded collection GPU wait expired')
                save(phase='waiting_native_GPU', cohort=name, seed=seed, history=history)
                time.sleep(10)
            command = ['timeout', '--signal=TERM', '--kill-after=30', '3600',
                       'bash', str(OWN/(name+'-run-one.sh')), str(seed)]
            with (OWN/('launch-'+str(seed)+'.log')).open('ab') as stream:
                child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                while child.poll() is None:
                    detail = read(attempt/'STATUS.json') if (attempt/'STATUS.json').exists() else {}
                    save(phase='collecting_fixed_TRAIN', cohort=name, seed=seed, child_pid=child.pid,
                         actual_worker=detail, history=history)
                    time.sleep(10)
            detail = read(attempt/'STATUS.json') if (attempt/'STATUS.json').exists() else {'status':'no_worker_status'}
            history.append(dict(cohort=name, seed=seed, outcome=detail, returncode=child.returncode))
    save(phase='all_predeclared_attempts_finished', history=history)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        save(phase='failed', error=repr(error), traceback=traceback.format_exc())
        raise
