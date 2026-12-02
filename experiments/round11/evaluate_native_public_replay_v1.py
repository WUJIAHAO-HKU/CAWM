"""Full-model development forecasts against RGB-fitted references on CPU.

Future images are used only by the separate reference fitter/scorer. They
never update the imagined belief. The inspected episode is excluded from
training and final test. No environment reward/contact/pose truth is loaded.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
B = Path('/opt/qawm-contact')
T = B/'round11/matched-contact-campaign-v5-visual-reference'
RUNTIME = B/'round11/integrated-release-v7-margin2'
BACKEND = B/'round11/canonical-runtime-v16-inactive-cone-certificate'


def main():
    import numpy as np
    import torch
    torch.set_num_threads(1)
    started = time.time()
    status = dict(phase='building_public_development_episode', pid=os.getpid(),
        formal=False, GPU_jobs_started=0, optimizer_updates=0,
        observations_ever_training_authorized=False, checkpoint_selection_uses_these_outcomes=False)

    def save(**values):
        status.update(values, epoch=time.time(), elapsed_s=time.time()-started)
        f = ROOT/'status.pending'
        f.write_text(json.dumps(status, indent=2)+'\n')
        f.replace(ROOT/'status.json')

    save()
    try:
        metadata = json.loads((ROOT/'INPUT_BINDINGS.json').read_text())
        source_manifest = T/'source/source-manifest.json'
        if hashlib.sha256(source_manifest.read_bytes()).hexdigest() != metadata['model_source_sha256']:
            raise RuntimeError('Frozen model source differs')
        inputs = ROOT/'observations'
        rows = [torch.load(inputs/('public-observation-%03d.pt'%i), map_location='cpu', weights_only=True)
                for i in range(24)]
        keys = set(rows[0])
        if any(set(row) != keys for row in rows):
            raise RuntimeError('Public observation contract changed inside the retained prefix')
        observations = {key: torch.cat([row[key] for row in rows], 0) for key in keys}
        calls = [json.loads(line) for line in (ROOT/'public-policy-calls.jsonl').read_text().splitlines()]
        calls = [row for row in calls if not row.get('failed') and row['index'] < 23]
        if [row['index'] for row in calls] != list(range(23)):
            raise RuntimeError('Exactly the23 completed controls must match24 public frames')
        actions = torch.tensor([row['action'][0] if isinstance(row['action'][0], list) else row['action'] for row in calls])
        shard = ROOT/'public-development-episode.pt'
        torch.save(dict(observations=observations, actions=actions), shard)
        entry = dict(episode_id='202610901', split='development', shard=shard.name,
            sha256=hashlib.sha256(shard.read_bytes()).hexdigest(), frame_count=24)
        manifest = dict(schema='qawm-native-rgb-episodes-v1', episodes=[entry],
            training_authorized=False, evaluation_only=True, environment_rewards_available=False,
            physical_pose_or_contact_truth_available=False)
        (ROOT/'public-manifest.json').write_text(json.dumps(manifest, indent=2))
        save(phase='independent_current_frame_RGB_fitting')
        command = [sys.executable, str(ROOT/'rgb-fitter/generate_fit_sidecars.py'),
            '--dataset-manifest', str(ROOT/'public-manifest.json'), '--output', str(ROOT/'RGB-reference'),
            '--episode', '202610901', '--known-edge-m', '0.00005']
        with (ROOT/'RGB-fit.log').open('ab') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
        reference = json.loads((ROOT/'RGB-reference/episode-202610901-fit-report.json').read_text())
        sys.path[:0] = [str(T/'source'), str(RUNTIME), str(B/'source-v4-kernel5'), str(BACKEND)]
        from full_model import restore_full_model
        from Mini.contact_physics_v1.native_model.contracts import PublicObservation
        from coupled_friction_completion_candidate import install as install_friction
        from normal_projection_history_candidate import install as install_history
        from consistent_residual_certificate_candidate import install as install_cone
        from joint_contact_velocity_candidate import install as install_jaw
        path = ROOT/'frozen-model.pt'
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata['checkpoint_sha256']:
            raise RuntimeError('Frozen checkpoint changed')
        payload = torch.load(path, map_location='cpu', weights_only=True)
        model = restore_full_model(payload, runtime_path=str(RUNTIME), runtime_sha256=metadata['runtime_sha256'],
                                   device='cpu', backend='tensor').eval()
        install_friction(model)
        install_history(model)
        install_cone(model)
        install_jaw(model)
        parameters = sum(v.numel() for v in model.parameters())
        if parameters != 1098888:
            raise RuntimeError('Full model required for development evaluation')
        selected = [0, 8, 16]
        windows = []
        previous = None
        with torch.no_grad():
            for step in range(max(selected)+1):
                observation = PublicObservation.from_dict(rows[step], model.cfg.image_size)
                previous = model.observe(observation, previous, initial_velocity_is_known_zero=(step == 0))
                if step not in selected:
                    continue
                record = dict(start=step, horizon=5, geometry_valid=previous.geometry_valid.tolist(),
                    velocity_valid=previous.velocity_valid.tolist(),
                    reference_current_frame_valid=reference[step]['accepted'])
                windows.append(record)
                if reference[step]['accepted']:
                    p = np.asarray(reference[step]['position_m'])
                    record['posterior_RGB_reference_error_um'] = float(np.linalg.norm(previous.physical.object_position_m[0].numpy()-p)*1e6)
                save(phase='full_model_CPU_H5_forecast', checkpoint_phase_updates=payload['resume']['phase_updates'],
                     logical_parameters=parameters, windows=windows, current_start=step)
                if not bool(previous.geometry_valid.all() and previous.velocity_valid.all()):
                    record['outcome'] = 'posterior_not_ready'
                    continue
                start = time.perf_counter()
                try:
                    prediction = model.imagine(previous, actions[step:step+5][None])
                except Exception as error:
                    record.update(outcome='forecast_error', error=repr(error))
                    continue
                record.update(offline_CPU_forecast_ms=(time.perf_counter()-start)*1000,
                    step_validity=prediction.step_validity.tolist(),
                    predicted_rewards=prediction.reward.tolist(),
                    predicted_event_probabilities=prediction.event_probability.tolist(), offsets=[])
                for k in range(5):
                    future = step+k+1
                    ref = reference[future]
                    x = prediction.object_position_m[0, k].numpy()
                    row = dict(offset=k+1, physics_valid=bool(prediction.step_validity[0, k]),
                        RGB_reference_valid=ref['accepted'], predicted_position_m=x.tolist())
                    if ref['accepted'] and np.isfinite(x).all():
                        target = np.asarray(ref['position_m'])
                        row['position_error_to_RGB_reference_um'] = float(np.linalg.norm(x-target)*1e6)
                        if reference[step]['accepted']:
                            actual_displacement = target-np.asarray(reference[step]['position_m'])
                            predicted_displacement = x-previous.physical.object_position_m[0].numpy()
                            row['displacement_error_to_RGB_reference_um'] = float(np.linalg.norm(actual_displacement-predicted_displacement)*1e6)
                        camera = observations['camera_to_world'][future].numpy()
                        K = observations['intrinsic'][future].numpy()
                        def project(point):
                            optical = np.einsum('vji,vj->vi', camera[:, :3, :3], point[None]-camera[:, :3, 3])
                            homogeneous = np.einsum('vij,vj->vi', K, optical)
                            return homogeneous[:, :2]/homogeneous[:, 2:]
                        row['COM_reprojection_error_px_by_view'] = np.linalg.norm(project(x)-project(target), axis=-1).tolist()
                    record['offsets'].append(row)
                record['outcome'] = 'forecast_recorded'
                save(phase='between_development_windows', windows=windows)
        values = [row for w in windows for row in w.get('offsets', [])]
        valid = [row for row in values if row['physics_valid'] and row['RGB_reference_valid']
                 and 'position_error_to_RGB_reference_um' in row]
        save(phase='complete', windows=windows, requested_windows=3,
            completed_forecasts=sum(w.get('outcome') == 'forecast_recorded' for w in windows),
            valid_forecast_offsets=sum(row['physics_valid'] for row in values),
            reference_comparable_offsets=len(valid),
            mean_position_error_to_RGB_reference_um=float(np.mean([row['position_error_to_RGB_reference_um'] for row in valid])) if valid else None,
            inference_timing_scope='Offline CPU forecast batch1/H5 only; not native MPC or deployed policy latency',
            all_future_images_used_for_scoring_only=True, native_success_claimed=False)
    except BaseException as error:
        save(phase='failed', error=repr(error), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
