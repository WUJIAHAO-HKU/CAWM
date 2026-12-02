"""Retire only the verified owned intermediate developer trial for TRAIN collection.

The interrupted trial remains an incomplete development attempt. Its source,
observations, actions and original endpoint are retained without SR scoring.
"""
import json
import os
from pathlib import Path
import signal
import time

R = Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11')
OLD = R/'intermediate-M0-native-v19-exact-projection'
NEW = R/'contact-wide-aperture-train-v1'
receipt = OLD/'CONTROLLED_RESOURCE_HANDOFF.json'


def command(pid):
    path = Path('/proc', str(pid), 'cmdline')
    return path.read_bytes().split(b'\0') if path.exists() else []


def main():
    if receipt.exists():
        raise RuntimeError('Preserve the existing controlled handoff; inspect rather than repeat')
    status = json.loads((OLD/'seed202610901/status.json').read_text())
    owner = json.loads((NEW/'COORDINATOR.json').read_text())
    pid = status['PID']
    expected = str(OLD/'package/run_diagnostic_native.py').encode()
    if expected not in command(pid):
        raise RuntimeError('The intended owned native worker is no longer live')
    if str(NEW/'coordinator.py').encode() not in command(owner['pid']):
        raise RuntimeError('The frozen new TRAIN collection coordinator is not live')
    if status.get('formal_qualification') is not False:
        raise RuntimeError('This handoff is restricted to the intermediate development attempt')
    record = dict(phase='requesting_graceful_intermediate_development_stop', epoch=time.time(),
        owned_worker_pid=pid, previous_status=status, next_train_owner_pid=owner['pid'],
        reason='Prioritize missing grasp/release RGB dynamics data over a slow H1-only developer rollout with no observed grasp',
        budgeted_controls=300, complete_episode=False, success=None, formal_SR=None,
        partial_attempt_never_counted_as_completed=True, current_training_workers_interrupted=False,
        endpoint_and_source_not_modified=True, inspected_development_frames_remain_excluded_from_training=True)

    def save(**values):
        record.update(values, updated_epoch=time.time())
        p = receipt.with_suffix('.pending')
        p.write_text(json.dumps(record, indent=2)+'\n')
        p.replace(receipt)

    save()
    os.kill(pid, signal.SIGINT)
    deadline = time.time()+90
    while time.time() < deadline:
        argv = command(pid)
        if expected not in argv:
            save(phase='owned_development_worker_exited_collection_may_acquire_lease',
                 SDK_worker_exited=True, developer_attempt_outcome='intentionally_interrupted_for_TRAIN_data_priority')
            print(json.dumps(record), flush=True)
            return
        time.sleep(2)
    # Do not signal an arbitrary GPU process or substitute a partial endpoint.
    save(phase='graceful_stop_still_pending', SDK_worker_exited=False,
         requires_owned_process_reinspection=True)
    raise RuntimeError('Owned worker has not exited after the graceful stop request')


if __name__ == '__main__':
    main()
