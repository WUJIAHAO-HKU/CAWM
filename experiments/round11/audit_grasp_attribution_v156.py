"""CPU-only attribution on two DEVELOPMENT traces; no test-driven model changes."""
from pathlib import Path
import hashlib
import json
import math
import os
import sys
import time
import traceback
import numpy as np
import torch
from scipy.spatial.transform import Rotation

torch.set_num_threads(1)
F = Path(__file__).resolve().parent
S = F.parent
P = S / 'package-resilient-transport-v147'
sys.path[:0] = [str(S / 'completion-silhouette-v151'), str(P)]
from public_completion_silhouette_geometry_v151 import fit, saturated_component
from public_rgb_pose_fit_v126 import PoseFitConfig, quotient_rotation_distance


def load(path):
    for attempt in range(4):
        try:
            return torch.load(path, map_location='cpu', weights_only=True)
        except OSError as error:
            if error.errno not in [5, 16, 110, 116] or attempt == 3:
                raise
            time.sleep(.2 * (attempt + 1))


def read(path):
    for attempt in range(4):
        try:
            return json.loads(path.read_text())
        except OSError as error:
            if error.errno not in [5, 16, 110, 116] or attempt == 3:
                raise
            time.sleep(.2 * (attempt + 1))


def rotation(q):
    q = np.asarray(q, dtype=float)
    return Rotation.from_quat(np.r_[q[1:], q[0]]).as_matrix()


def stats(values):
    a = np.asarray([v for v in values if v is not None and np.isfinite(v)])
    return dict(n=len(a), median=float(np.median(a)), p95=float(np.quantile(a, .95)),
                maximum=float(a.max())) if len(a) else dict(n=0)


def serialize(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.tolist()
    raise TypeError(type(value).__name__)


def save(output):
    output['epoch'] = time.time()
    temporary = F / 'GRASP_ATTRIBUTION_V156.pending'
    temporary.write_text(json.dumps(output, default=serialize, indent=2))
    temporary.replace(F / 'GRASP_ATTRIBUTION_V156.json')


def main():
    job = S / 'jobs/M0-resilient-transport-v147-development-H10'
    plan = read(job / 'plan.json')
    assert plan['split'] == 'development'
    assert plan['episode_seeds'] == [2026112101, 2026112102]
    checkpoint = Path(plan['checkpoint']['path'])
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert digest == plan['checkpoint']['sha256']
    output = dict(phase='running', pid=os.getpid(), checkpoint_sha256=digest,
                  private_truth_used_only_to_score_saved_predictions=True,
                  actor_planner_encoder_inputs_modified=False, new_model_training_updates=0,
                  independent_test_data_read=False, current_package_modified=False,
                  live_task_success_claim=False, episodes=[])
    cfg = PoseFitConfig(starts=4, max_nfev=50, minimum_convexity=.65,
                        minimum_pixels=48, maximum_aspect=3.5, minimum_visible_corners=3)
    fit_frames = {2026112101: {22, 28, 32, 35, 50, 60, 65, 79, 83},
                  2026112102: {22, 25, 30, 35, 40, 45, 50, 55, 60, 65, 67, 70, 74, 76}}
    for seed in plan['episode_seeds']:
        E = job / ('seed' + str(seed))
        initial = read(E / 'native' / str(seed) / 'private-initial-diagnostic.json')
        result = dict(seed=seed, rows=[], completed_status=read(E / 'status.json'))
        output['episodes'].append(result)
        for path in sorted((E / 'model-visualization').glob('model-*.pt')):
            control = int(path.stem.rsplit('-', 1)[1])
            sample = load(path)
            physical = sample.get('belief', {}).get('physical')
            if not physical:
                continue
            # This independent RGB fit sees only saved public observations.
            fitted = None
            if control in fit_frames[seed]:
                public = load(E / ('public-observation-%03d.pt' % control))
                arrays = public['rgb'][0].numpy().transpose(0, 2, 3, 1)
                fitted = fit(dict(zip(('fixed_detail', 'wrist'), arrays)),
                             public['intrinsic'][0].numpy(), public['camera_to_world'][0].numpy(),
                             50e-6, config=cfg)
            # Reference poses are never passed to the fitting/learned code.
            actual = initial if control == 0 else read(E / 'native' / str(seed) /
                                                       ('private-control-%03d.json' % control))
            old = np.asarray(actual['object_position_m'])
            estimated = physical['object_position_m'][0].numpy()
            observed_rotation = rotation(physical['object_quaternion_wxyz'][0].numpy())
            native_rotation = rotation(actual['object_quaternion_wxyz'])
            record = (sample.get('planner_record') or {}).get('planner', {})
            row = dict(control=control, posterior_position_error_um=float(np.linalg.norm(estimated-old)*1e6),
                       posterior_bias_um=(estimated-old)*1e6,
                       posterior_orientation_error_deg=math.degrees(quotient_rotation_distance(observed_rotation, native_rotation)),
                       native_center_lift_um=float((old[2]-initial['object_position_m'][2])*1e6),
                       native_support_gap_um=actual['support_gap_m']*1e6,
                       native_finger_contact_counts=actual.get('finger_contact_counts'),
                       posterior_contact_probability=physical['contact_probability'][0].tolist(),
                       geometry_valid=sample['belief']['geometry_valid'].tolist(),
                       temporal_RGB_measurement=record.get('temporal_RGB_measurement'),
                       oriented_support_observation=record.get('oriented_support_observation'),
                       contact_consistent_RGB_observer=record.get('contact_consistent_RGB_observer'),
                       error=str(sample.get('error'))[:1800] if sample.get('error') else None)
            if fitted is not None:
                row['independent_RGB_fit'] = dict(accepted=fitted['accepted'], reason=fitted['reason'],
                                                 metrics=fitted['metrics'])
                if fitted['accepted']:
                    row['independent_RGB_fit'].update(
                        position_error_um=float(np.linalg.norm(fitted['position_m']-old)*1e6),
                        orientation_error_deg=math.degrees(quotient_rotation_distance(fitted['rotation_matrix'], native_rotation)),
                        difference_from_deployed_position_um=float(np.linalg.norm(fitted['position_m']-estimated)*1e6))
            sequence = record.get('returned_sequence')
            if sequence:
                actions = torch.tensor(sequence)
                choices = [r for r in sample.get('rollouts', [])
                           if r['actions'].shape == (1,) + actions.shape
                           and torch.allclose(r['actions'][0], actions, atol=1e-7, rtol=0)]
                following_path = E / 'native' / str(seed) / ('private-control-%03d.json' % (control + 1))
                if choices and following_path.exists():
                    selected = choices[-1]
                    following = read(following_path)
                    true_next = np.asarray(following['object_position_m'])
                    predicted = selected['object_position_m'][0, 0].numpy()
                    row.update(executed_action=record.get('first_action'),
                               first_step_prediction_error_um=float(np.linalg.norm(predicted-true_next)*1e6),
                               first_step_motion_error_um=float(np.linalg.norm((predicted-estimated)-(true_next-old))*1e6),
                               predicted_delta_um=(predicted-estimated)*1e6,
                               native_delta_um=(true_next-old)*1e6,
                               prediction_includes_initial_posterior_error=True,
                               prediction_validity=selected.get('step_validity', torch.empty(0)).tolist())
            result['rows'].append(row)
            if control % 10 == 0:
                save(output)
        rows = result['rows']
        result['summary'] = dict(
            frames=len(rows),
            position_error_um=stats([r['posterior_position_error_um'] for r in rows]),
            orientation_error_deg=stats([r['posterior_orientation_error_deg'] for r in rows]),
            prediction_error_um=stats([r.get('first_step_prediction_error_um') for r in rows]),
            motion_error_um=stats([r.get('first_step_motion_error_um') for r in rows]),
            independent_RGB_position_error_um=stats([r['independent_RGB_fit'].get('position_error_um')
                for r in rows if r.get('independent_RGB_fit', {}).get('accepted')]),
            independent_RGB_orientation_error_deg=stats([r['independent_RGB_fit'].get('orientation_error_deg')
                for r in rows if r.get('independent_RGB_fit', {}).get('accepted')]),
            actual_peak_center_lift_um=max(r['native_center_lift_um'] for r in rows),
            first_position_bias_above10um=next((r['control'] for r in rows if r['posterior_position_error_um']>10), None))
        save(output)
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    assert not torch.cuda.is_initialized()
    output.update(phase='complete', checkpoint_unchanged=True, CUDA_started=False,
                  causal_limit='Motion errors still depend on the initial posterior; learned residual versus contact solver needs a controlled same-public-state replay')
    save(output)
    print(json.dumps(dict(phase='complete', summaries=[dict(seed=e['seed'], **e['summary'])
                                                      for e in output['episodes']]), default=serialize))


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        (F / 'GRASP_ATTRIBUTION_ERROR_V156.json').write_text(json.dumps(
            dict(error=repr(error), traceback=traceback.format_exc(), epoch=time.time()), indent=2))
        raise
