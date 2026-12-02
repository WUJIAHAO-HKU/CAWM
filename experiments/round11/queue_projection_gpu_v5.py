"""Bounded exclusive GPU0 preflight between owned M0 training blocks.

The current worker is never interrupted. The maintenance-aware M0 owner waits
for this record to become terminal, then resumes the unchanged v16 training.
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
BASE = Path('/opt/qawm-contact')
T = BASE/'round11/matched-contact-campaign-v5-visual-reference'
GATE = T/'operations/normal-projection-v5-maintenance.json'
STATE = ROOT/'QUEUE_STATUS.json'
DEADLINE = time.time()+6*3600


def save(**values):
    values.update(epoch=time.time(), queue_pid=os.getpid(), formal=False,
                  changes_training_backend=False, interrupts_current_training_worker=False)
    values.setdefault('deadline_epoch', DEADLINE)
    for p in [STATE, GATE]:
        tmp = p.with_suffix('.pending')
        tmp.write_text(json.dumps(values, indent=2)+'\n')
        tmp.replace(p)


def main():
    deadline = DEADLINE
    save(phase='waiting_owned_M0_block_release', deadline_epoch=deadline)
    lease = (BASE/'leases/gpu0.lock').open('a+')
    try:
        for name, digest in json.loads((ROOT/'source-manifest.json').read_text())['files'].items():
            member = (ROOT/'source'/name).resolve()
            if not member.is_relative_to(ROOT.resolve()) or hashlib.sha256(member.read_bytes()).hexdigest() != digest:
                raise RuntimeError('Frozen candidate file changed: '+name)
        while time.time() < deadline:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                uuid = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
                apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
                if not any(line.split(',')[0].strip() == uuid for line in apps.splitlines()):
                    break
                fcntl.flock(lease, fcntl.LOCK_UN)
            except BlockingIOError:
                pass
            time.sleep(5)
        else:
            raise RuntimeError('No exclusive GPU0 preflight slot within six hours')
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = '0'
        env['PYTHONPATH'] = str(ROOT/'source')+':'+env.get('PYTHONPATH', '')
        commands = []
        for variant in ['reference', 'candidate']:
            cmd = [str(BASE/'envs/train/bin/python'), '-u',
                str(BASE/'round11/canonical-runtime-v16-inactive-cone-certificate/run_canonical_backend.py'),
                str(ROOT/'source/full_projection_joint_preflight_v5.py'),
                '--model-source', str(T/'source'), '--runtime', str(BASE/'round11/integrated-release-v7-margin2'),
                '--output', str(ROOT/variant), '--projection-variant', variant]
            commands.append(cmd)
            with (ROOT/(variant+'.log')).open('ab', buffering=0) as stream:
                child = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
                save(phase='untimed_full_B4_H10_'+variant, child_pid=child.pid, commands=commands)
                try:
                    code = child.wait(timeout=1800)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                    raise RuntimeError('Bounded development preflight timed out: '+variant)
            if code:
                raise RuntimeError('Preserved preflight failure: '+variant)
        cmd = [str(BASE/'envs/train/bin/python'), str(ROOT/'source/compare_projection_joint_v5.py'), str(ROOT)]
        code = subprocess.call(cmd, env=env, stdout=(ROOT/'comparison.log').open('ab'), stderr=subprocess.STDOUT)
        if code:
            raise RuntimeError('Full-model numerical comparison rejected; original training stays on v16')
        save(phase='complete', comparison=str(ROOT/'COMPARISON.json'),
             automatic_training_backend_promotion=False, native_MPPI_admission_pending=True)
    except BaseException as error:
        save(phase='failed', error=repr(error), traceback=traceback.format_exc(),
             original_training_may_resume_on_unchanged_v16=True)
        raise
    finally:
        fcntl.flock(lease, fcntl.LOCK_UN)
        lease.close()


if __name__ == '__main__':
    main()
