"""Follow the active development family and download verified actual-success videos."""
from pathlib import Path
import hashlib
import json
import os
import time
from transfer_public_targets import connection

L = Path(__file__).resolve().parent
S = '/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'


def state(**values):
    values.update(pid=os.getpid(), epoch=time.time())
    path = L / 'VIDEO_DELIVERY_STATUS_V149.json'
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(values, indent=2), encoding='utf-8')
    temporary.replace(path)


def read(sftp, path):
    with sftp.open(path) as stream:
        return json.load(stream)


def main():
    deadline = time.time() + 7 * 86400
    while time.time() < deadline:
        client = None
        try:
            client = connection('219.223.181.7', 25118)
            sftp = client.open_sftp()
            active = read(sftp, S + '/ACTIVE_EVALUATION_FAMILY.json')
            job_name = active['development_job']
            assert Path(job_name).name == job_name and '/' not in job_name
            job = S + '/jobs/' + job_name
            pending = []
            for seed in [2026112101, 2026112102]:
                root = job + '/seed' + str(seed)
                try:
                    trial = read(sftp, root + '/status.json')
                except FileNotFoundError:
                    pending.append(dict(seed=seed, phase='not_started'))
                    continue
                if trial.get('success') is not True:
                    pending.append(dict(seed=seed, phase=trial.get('phase'),
                                        controls=trial.get('executed_controls')))
                    continue
                try:
                    ready = read(sftp, root + '/visualization-v129/VIDEO_READY.json')
                except FileNotFoundError:
                    pending.append(dict(seed=seed, phase='actual_success_waiting_video_encode'))
                    continue
                assert ready['actual_success'] is True and ready['generated_future_RGB'] is False
                assert ready['sensor_view_order'] == ['fixed_detail', 'wrist']
                assert ready['renderer_version'] == 129
                out = L / 'task2-success-model-videos-current' / job_name / ('seed' + str(seed))
                out.mkdir(parents=True, exist_ok=True)
                deliveries = []
                for name in ['dualRGB_GRU_contact_graph.mp4', 'candidate_trajectories_world_model.mp4',
                             'VIDEO_READY.json']:
                    remote = root + '/visualization-v129/' + name
                    destination = out / name
                    temporary = destination.with_suffix(destination.suffix + '.pending')
                    sftp.get(remote, str(temporary))
                    assert temporary.stat().st_size == sftp.stat(remote).st_size
                    digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
                    temporary.replace(destination)
                    deliveries.append(dict(path=str(destination), bytes=destination.stat().st_size,
                                           sha256=digest))
                (out / 'ACTUAL_SUCCESS_STATUS.json').write_text(json.dumps(trial, indent=2), encoding='utf-8')
                state(phase='actual_success_videos_delivered', episode_seed=seed,
                      remote_episode=root, files=deliveries, formal_SR=None)
                return
            state(phase='waiting_actual_success_and_verified_videos', active_job=job_name,
                  pending=pending, formal_SR=None)
        except Exception as error:
            state(phase='retrying_connection_or_delivery', error=repr(error), formal_SR=None)
        finally:
            if client is not None:
                client.close()
        time.sleep(30)
    state(phase='bounded_delivery_wait_expired', formal_SR=None)


if __name__ == '__main__':
    main()
