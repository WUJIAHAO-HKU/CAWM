"""Insert four fixed random co-motion TRAIN episodes between complete SDK jobs.

The current wide-aperture worker finishes normally. Only its coordinator is
temporarily suspended; it is resumed after this finite excitation cohort,
including on errors or termination. No task-directed action is generated.
"""
import json
import os
from pathlib import Path
import runpy
import signal
import time

ROOT = Path(__file__).resolve().parent
WIDE = ROOT.parent/'contact-wide-aperture-train-v1'


def argv(pid):
    path = Path('/proc', str(pid), 'cmdline')
    try:
        return [v.decode() for v in path.read_bytes().split(b'\0') if v]
    except FileNotFoundError:
        return []


def stop_request(sig, frame):
    raise KeyboardInterrupt('Bounded priority collection received signal '+str(sig))


signal.signal(signal.SIGTERM, stop_request)
signal.signal(signal.SIGALRM, stop_request)
signal.alarm(5*3600)
owner = json.loads((WIDE/'COORDINATOR.json').read_text())
pid = owner['pid']
expected = str(WIDE/'coordinator.py')
paused = False
record = dict(phase='checking_owned_collection_coordinator', epoch=time.time(),
    wide_coordinator_pid=pid, wide_status_before=owner,
    current_wide_SDK_worker_interrupted=False, experiments_on_A100_interrupted=False)


def save(**values):
    record.update(values, updated_epoch=time.time())
    temp = ROOT/'PRIORITY_HANDOFF.pending'
    temp.write_text(json.dumps(record, indent=2)+'\n')
    temp.replace(ROOT/'PRIORITY_HANDOFF.json')


try:
    if expected in argv(pid):
        os.kill(pid, signal.SIGSTOP)
        paused = True
    elif owner.get('phase') != 'all_fixed_TRAIN_attempts_finished':
        raise RuntimeError('The expected owned wide-aperture coordinator is missing')
    save(phase='current_wide_worker_finishes_then_contact_motion_cohort', wide_coordinator_paused=paused)
    runpy.run_path(str(ROOT/'coordinator.py'), run_name='__main__')
finally:
    if paused and expected in argv(pid):
        os.kill(pid, signal.SIGCONT)
    signal.alarm(0)
    save(phase='contact_motion_owner_finished_wide_coordinator_resumed', wide_coordinator_resumed=paused)
