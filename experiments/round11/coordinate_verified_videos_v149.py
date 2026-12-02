"""CPU-only actual-success rendering, with recoverable storage reads."""
from pathlib import Path
import errno
import json
import os
import subprocess
import sys
import time
import traceback

F = Path(__file__).resolve().parent
S = F.parent
TRANSIENT = {errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EBUSY}
JOURNAL = Path('/tmp/qawm-video-coordinator-v149-%s.jsonl' % os.getpid())


def read(path):
    for attempt in range(4):
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        except OSError as error:
            if error.errno not in TRANSIENT or attempt == 3:
                raise
            time.sleep(.2 * (attempt + 1))


def state(**values):
    values.update(pid=os.getpid(), epoch=time.time())
    with JOURNAL.open('a') as stream:
        stream.write(json.dumps(values) + '\n')
    path = F / 'VIDEO_COORDINATOR_V149.json'
    temporary = path.with_suffix('.pending')
    for attempt in range(4):
        try:
            temporary.write_text(json.dumps(values, indent=2))
            temporary.replace(path)
            return
        except OSError as error:
            if error.errno not in TRANSIENT or attempt == 3:
                raise
            time.sleep(.2 * (attempt + 1))


def main():
    children = {}
    deadline = time.time() + 7 * 86400
    while time.time() < deadline:
        try:
            active = read(S / 'ACTIVE_EVALUATION_FAMILY.json')
            if not active:
                time.sleep(15)
                continue
            job = S / 'jobs' / active['development_job']
            assert job.parent == S / 'jobs'
            pending, ready = [], []
            for seed in [2026112101, 2026112102]:
                root = job / ('seed' + str(seed))
                status = read(root / 'status.json') or {}
                if status.get('success') is not True:
                    pending.append(dict(seed=seed, phase=status.get('phase'),
                                        controls=status.get('executed_controls')))
                    continue
                result = read(root / 'visualization-v129/VIDEO_READY.json')
                if result:
                    assert result['sensor_view_order'] == ['fixed_detail', 'wrist']
                    assert result['renderer_version'] == 129
                    assert result['actual_success'] is True
                    assert result['generated_future_RGB'] is False
                    ready.append(dict(seed=seed, receipt=str(root / 'visualization-v129/VIDEO_READY.json')))
                    continue
                key = str(root)
                if key in children:
                    child = children[key]
                    if child.poll() is not None:
                        state(phase='renderer_requires_repair', seed=seed,
                              exit_code=child.returncode, log=str(root / 'video-render-v129.log'))
                        return 2
                else:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
                    with (root / 'video-render-v129.log').open('ab') as log:
                        children[key] = subprocess.Popen(
                            [sys.executable, str(F / 'render_model_visualization_v129.py'),
                             '--episode', str(root)], env=env, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
                pending.append(dict(seed=seed, phase='rendering_actual_success', pid=children[key].pid))
            state(phase='verified_success_video_ready' if ready else 'waiting_actual_success_or_encoding',
                  job=str(job), ready=ready, pending=pending)
            if ready:
                return 0
        except OSError as error:
            values = dict(phase='bounded_cycle_storage_retry', error=repr(error),
                          traceback=traceback.format_exc(), epoch=time.time())
            with JOURNAL.open('a') as stream:
                stream.write(json.dumps(values) + '\n')
            if error.errno not in TRANSIENT:
                raise
        time.sleep(15)
    return 0


if __name__ == '__main__':
    sys.exit(main())
