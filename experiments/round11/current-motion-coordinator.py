"""Collect fixed new TRAIN seeds behind the shared native lease.

Actions are correlated zero-mean random exploration, never a task controller.
Current training data, inspected development images and nominal tests are not
modified or reused by this cohort.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parent
PROJECT = Path('/opt/data/private/qawm_assembly')
LOCK = '/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock'


def main():
    history = []
    state = dict(phase='waiting_shared_GPU', pid=os.getpid(), SDK_jobs_started=0,
                 history=history, formal_SR=None, new_training_updates=0)

    def save(**values):
        state.update(values, epoch=time.time())
        p = ROOT/'COORDINATOR.pending'
        p.write_text(json.dumps(state, indent=2)+'\n')
        p.replace(ROOT/'COORDINATOR.json')

    save()
    target = None
    try:
        protocol = json.loads((ROOT/'COLLECTION_PROTOCOL.json').read_text())
        for name, digest in json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())['files'].items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Frozen collection input changed: '+name)
        deadline = time.time()+24*3600
        for seed in protocol['training_ids']:
            if (ROOT/'STOP_BEFORE_NEXT.json').exists():
                save(phase='stopped_before_next_episode')
                return
            while time.time() < deadline:
                with open(LOCK, 'a+') as lease:
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
                        free = not apps
                        fcntl.flock(lease, fcntl.LOCK_UN)
                    except BlockingIOError:
                        free = False
                if free:
                    break
                save(phase='waiting_shared_GPU', next_seed=seed)
                time.sleep(15)
            else:
                raise RuntimeError('No collection GPU slot within bounded one-day queue')
            if target is None:
                env = os.environ.copy()
                env.update(QAWM_CONTACT_COHORT=str(ROOT), CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                target = subprocess.Popen(['bash', str(ROOT/'run-targets.sh')], env=env,
                    stdout=(ROOT/'target-preparation.log').open('ab'), stderr=subprocess.STDOUT,
                    start_new_session=True)
                save(target_owner_pid=target.pid)
            command = ['timeout', '--signal=TERM', '--kill-after=30', '3600',
                       'bash', str(ROOT/'run-one.sh'), str(seed)]
            with (ROOT/('launch-'+str(seed)+'.log')).open('ab') as stream:
                child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                save(phase='collecting_new_TRAIN', current_seed=seed, child_pid=child.pid,
                     launch_attempts_started=len(history)+1)
                while child.poll() is None:
                    path = ROOT/'attempts'/str(seed)/'STATUS.json'
                    active = json.loads(path.read_text()) if path.exists() else {}
                    save(SDK_jobs_started=sum(int(x['worker'].get('SDK_started') is True) for x in history)
                         + int(active.get('SDK_started') is True), active_worker=active)
                    time.sleep(5)
                code = child.returncode
            path = ROOT/'attempts'/str(seed)/'STATUS.json'
            detail = json.loads(path.read_text()) if path.exists() else dict(status='no_worker_status')
            history.append(dict(seed=seed, returncode=code, worker=detail,
                                failed_attempt_preserved=True, resampled=False))
            save(phase='between_fixed_TRAIN_episodes', history=history)
        save(phase='all_fixed_TRAIN_attempts_finished', history=history)
    except BaseException as error:
        save(phase='failed', error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
