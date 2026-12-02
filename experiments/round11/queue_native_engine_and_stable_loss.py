"""Bounded GPU0 engine and matched H10 loss checks, then resume M0."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

ROOT = Path(__file__).resolve().parent
B = Path('/opt/qawm-contact')
T = B/'round11/matched-contact-campaign-v5-visual-reference'
GATE = T/'operations/exact-normal-v17-native-and-loss-maintenance.json'
DEADLINE = time.time()+6*3600


def save(**values):
    values.update(epoch=time.time(), deadline_epoch=DEADLINE, queue_pid=os.getpid(),
                  formal=False, A2_training_runs_independently=True)
    for file in [ROOT/'QUEUE_STATUS.json', GATE]:
        tmp = file.with_suffix('.pending')
        tmp.write_text(json.dumps(values, indent=2)+'\n')
        tmp.replace(file)


def main():
    save(phase='waiting_owned_GPU0_checkpoint_handoff')
    lease = (B/'leases/gpu0.lock').open('a+')
    try:
        for name, digest in json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())['files'].items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Frozen numerical check source changed: '+name)
        while time.time() < DEADLINE:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                uuid = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
                apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
                if not any(x.split(',')[0].strip() == uuid for x in apps.splitlines()):
                    break
                fcntl.flock(lease, fcntl.LOCK_UN)
            except BlockingIOError:
                pass
            time.sleep(5)
        else:
            raise RuntimeError('No GPU0 numerical slot in six hours')
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES='0', PYTHONPATH=str(ROOT/'source')+':'+env.get('PYTHONPATH', ''))
        jobs = [dict(name='full-MPPI', backend='canonical-runtime-v17-exact-normal-graph',
            entry='check_full_mppi_exact_projection.py', variant=False),
            dict(name='stable-loss-update', backend='canonical-runtime-v18-stable-RGB-contact-likelihood',
            entry='full_projection_joint_preflight_v5.py', variant=True)]
        outcomes = []
        for job in jobs:
            command = [str(B/'envs/train/bin/python'), '-u', str(B/'round11'/job['backend']/'run_canonical_backend.py'),
                str(ROOT/'source'/job['entry']), '--model-source', str(T/'source'),
                '--runtime', str(B/'round11/integrated-release-v7-margin2'), '--output', str(ROOT/job['name'])]
            if job['variant']:
                command += ['--projection-variant', 'candidate']
            with (ROOT/(job['name']+'.log')).open('ab') as log:
                child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                save(phase='running_'+job['name'], child_pid=child.pid, prior_outcomes=outcomes)
                try:
                    code = child.wait(timeout=1800)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                    code = -124
            outcomes.append(dict(job=job['name'], returncode=code))
            # These are independent admissions. Preserve one failure and still
            # evaluate the other rather than making both results disappear.
            if code == 0 and job['name'] == 'stable-loss-update':
                report = json.loads((ROOT/'stable-loss-update/status.json').read_text())
                if report.get('actual_optimizer_updates') != 1 or len(report.get('evidence', {})) != 18:
                    raise RuntimeError('Stable likelihood needs a real full18-group joint update')
                backend = B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood'
                admission = json.loads((backend/'ADMISSION.json').read_text())
                admission.update(phase='qualified_for_training_continuation', full_joint_update=dict(
                    path=str(ROOT/'stable-loss-update/status.json'),
                    sha256=hashlib.sha256((ROOT/'stable-loss-update/status.json').read_bytes()).hexdigest()),
                    neural_groups=18, actual_development_optimizer_updates=1,
                    matched_phase_boundary_required=True, epoch=time.time())
                temp = backend/'ADMISSION.pending'
                temp.write_text(json.dumps(admission, indent=2)+'\n')
                temp.replace(backend/'ADMISSION.json')
        save(phase='complete', outcomes=outcomes,
             every_requested_check_passed=all(row['returncode'] == 0 for row in outcomes),
             original_M0_checkpoint_may_resume_on_admitted_v17=True)
    except BaseException as error:
        save(phase='failed', error=repr(error), traceback=traceback.format_exc(),
             original_M0_checkpoint_may_resume_on_admitted_v17=True)
        raise
    finally:
        fcntl.flock(lease, fcntl.LOCK_UN)
        lease.close()


if __name__ == '__main__':
    main()
