"""Use GPU1 after the owned A2 block; reuse the identical completed reference."""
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
GATE = T/'operations/normal-projection-v7-maintenance.json'
DEADLINE = time.time()+6*3600


def save(**values):
    values.update(epoch=time.time(), queue_pid=os.getpid(), formal=False,
        deadline_epoch=DEADLINE, actual_GPU_index=1, M0_worker_interrupted=False)
    for path in [ROOT/'QUEUE_STATUS.json', GATE]:
        temp = path.with_suffix('.pending')
        temp.write_text(json.dumps(values, indent=2)+'\n')
        temp.replace(path)


def main():
    save(phase='waiting_owned_A2_block_release')
    lease = (B/'leases/gpu1.lock').open('a+')
    try:
        manifest = json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
        for name, digest in manifest['files'].items():
            p = ROOT/name
            if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
                raise RuntimeError('Frozen v7 input changed: '+name)
        binding = json.loads((ROOT/'REFERENCE_BINDING.json').read_text())
        for name, digest in binding['copied_reference_files'].items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Completed reference evidence changed: '+name)
        if json.loads((ROOT/'reference/status.json').read_text()).get('actual_optimizer_updates') != 1:
            raise RuntimeError('Reuse only the completed full reference update')
        while time.time() < DEADLINE:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                uuid = subprocess.check_output(['nvidia-smi', '-i', '1', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
                apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
                if not any(x.split(',')[0].strip() == uuid for x in apps.splitlines()):
                    break
                fcntl.flock(lease, fcntl.LOCK_UN)
            except BlockingIOError:
                pass
            time.sleep(5)
        else:
            raise RuntimeError('No exclusive numerical GPU1 slot in six hours')
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES='1', PYTHONPATH=str(ROOT/'source')+':'+env.get('PYTHONPATH', ''))
        cmd = [str(B/'envs/train/bin/python'), '-u',
            str(B/'round11/canonical-runtime-v16-inactive-cone-certificate/run_canonical_backend.py'),
            str(ROOT/'source/full_projection_joint_preflight_v5.py'), '--model-source', str(T/'source'),
            '--runtime', str(B/'round11/integrated-release-v7-margin2'), '--output', str(ROOT/'candidate'),
            '--projection-variant', 'candidate']
        with (ROOT/'candidate.log').open('ab') as log:
            child = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            save(phase='actual_full_B4_H10_candidate_update', child_pid=child.pid,
                 reuses_identical_previously_completed_reference=True)
            try:
                code = child.wait(timeout=1800)
            except subprocess.TimeoutExpired:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                raise RuntimeError('Bounded candidate update timed out')
        if code:
            raise RuntimeError('Candidate failed; preserve logs and resume original A2 backend')
        command = [str(B/'envs/train/bin/python'), str(ROOT/'source/compare_projection_joint_v5.py'), str(ROOT)]
        with (ROOT/'comparison.log').open('ab') as log:
            code = subprocess.call(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        if code:
            raise RuntimeError('Full-model comparison failed')
        save(phase='complete', comparison=str(ROOT/'COMPARISON.json'),
             formal_or_training_promotion_automatic=False, native_MPPI_comparison_pending=True)
    except BaseException as error:
        save(phase='failed', error=repr(error), traceback=traceback.format_exc(),
             original_A2_training_may_resume=True)
        raise
    finally:
        fcntl.flock(lease, fcntl.LOCK_UN)
        lease.close()


if __name__ == '__main__':
    main()
