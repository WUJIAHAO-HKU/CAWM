"""Fixed-weight CPU observer replay; isolate raw learned outputs from geometry processing."""
from pathlib import Path
from dataclasses import fields, is_dataclass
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
sys.path.insert(0, str(P))
from diagnostic_policy import DiagnosticPolicy
from native_output_io import install as resilient_output
resilient_output(F)


def load(path):
    for attempt in range(4):
        try:
            return torch.load(path, map_location='cpu', weights_only=True)
        except OSError as error:
            if error.errno not in [5, 16, 110, 116] or attempt == 3:
                raise
            time.sleep(.2 * (attempt + 1))


def rotation(q):
    q = np.asarray(q)
    return Rotation.from_quat(np.r_[q[1:], q[0]]).as_matrix()


def serial(value):
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def snapshot(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if is_dataclass(value):
        return {field.name: snapshot(getattr(value, field.name)) for field in fields(value)}
    if value is None:
        return None
    raise TypeError(type(value).__name__)


def save(output):
    output['epoch'] = time.time()
    temporary = F / 'OBSERVER_REPLAY_V157.pending'
    temporary.write_text(json.dumps(output, default=serial, indent=2))
    temporary.replace(F / 'OBSERVER_REPLAY_V157.json')


def main():
    J = S / 'jobs/M0-resilient-transport-v147-development-H10'
    plan = json.loads((J / 'plan.json').read_text())
    assert plan['split'] == 'development'
    checkpoint_sha = hashlib.sha256(Path(plan['checkpoint']['path']).read_bytes()).hexdigest()
    assert checkpoint_sha == plan['checkpoint']['sha256']
    output = dict(phase='loading_fixed_full_model', pid=os.getpid(), rows=[],
                  checkpoint_sha256=checkpoint_sha, actual_optimizer_updates=0,
                  observations_from='development seed2026112102 only',
                  independent_test_data_read=False, current_actor_modified=False,
                  private_values_never_enter_observer_or_network=True,
                  CPU_replica_not_claimed_bitwise_GPU_equivalent=True)
    save(output)
    # Use the complete tensor executor for a CPU replica. The deployed CUDA
    # graph wrapper requires CUDA tensors; equations and NN weights are shared.
    cpu_plan = dict(plan, inference_backend='tensor')
    output['CPU_replica_backend'] = 'tensor'
    output['deployed_backend'] = plan.get('inference_backend')
    policy = DiagnosticPolicy(cpu_plan, device='cpu')
    model = policy.model
    def digest():
        value = hashlib.sha256()
        for name, parameter in model.named_parameters():
            value.update(name.encode())
            value.update(parameter.detach().contiguous().numpy().tobytes())
        return value.hexdigest()
    before = digest()
    output.update(phase='causal_public_RGB_observer_replay',
                  logical_parameters=sum(p.numel() for p in model.parameters()),
                  NN_weights_sha256_before=before)
    from Mini.contact_physics_v1.native_model.model import _keypoint_pixels, _rotation6d_to_quaternion
    from pixel_geometry import triangulate_pixels
    from public_rgb_pose_fit_v126 import quotient_rotation_distance
    original_encode = model.vision.encode
    captures = {}
    def encode(rgb):
        result = original_encode(rgb)
        pixel, _ = _keypoint_pixels(result[1], model.cfg.image_size)
        captures['raw_pixel'] = pixel.detach().clone()
        captures['raw_visibility'] = model.visibility_head(result[0]).sigmoid().detach().clone()
        return result
    model.vision.encode = encode
    hook = model.orientation_head.register_forward_hook(
        lambda module, inputs, value: captures.update(raw_orientation=value.detach().clone()))
    previous = None
    E = J / 'seed2026112102'
    started = time.time()
    for path in sorted(E.glob('public-observation-*.pt')):
        control = int(path.stem.rsplit('-', 1)[1])
        if control > 77:
            break
        if time.time() - started > 1800:
            raise TimeoutError('Bounded CPU observer replay exceeded30minutes')
        public = load(path)
        observation = policy.PublicObservation.from_dict(public, model.cfg.image_size)
        policy._observability.update(observation)
        captures.clear()
        with torch.no_grad():
            current = model.observe(observation, previous, initial_velocity_is_known_zero=control == 0)
            point, _, stereo = triangulate_pixels(
                captures['raw_pixel'], observation.intrinsic, observation.camera_to_world,
                max_reprojection_px=10., return_diagnostics=True)
            rawq = _rotation6d_to_quaternion(captures['raw_orientation'])
        # Independent references are used strictly after public-only forward passes.
        native_path = E / 'native/2026112102' / (
            'private-initial-diagnostic.json' if control == 0 else 'private-control-%03d.json' % control)
        native = json.loads(native_path.read_text())
        actual = np.asarray(native['object_position_m'])
        actual_rotation = rotation(native['object_quaternion_wxyz'])
        posterior = current.physical.object_position_m[0].numpy()
        raw_position = point[0, 0].numpy()
        recorded_path = E / 'model-visualization' / ('model-%03d.pt' % control)
        recorded = load(recorded_path) if recorded_path.exists() else {}
        prior_physical = recorded.get('belief', {}).get('physical', {})
        row = dict(control=control, raw_neural_stereo_valid=bool(stereo['valid'][0, 0]),
                   raw_neural_visibility=captures['raw_visibility'][0, :, 0],
                   raw_neural_position_error_um=float(np.linalg.norm(raw_position-actual)*1e6),
                   deployed_CPU_posterior_error_um=float(np.linalg.norm(posterior-actual)*1e6),
                   postprocessing_position_change_um=(posterior-raw_position)*1e6,
                   raw_orientation_head_error_deg=math.degrees(quotient_rotation_distance(rotation(rawq[0].numpy()), actual_rotation)),
                   posterior_orientation_error_deg=math.degrees(quotient_rotation_distance(rotation(current.physical.object_quaternion_wxyz[0].numpy()), actual_rotation)),
                   geometry_valid=current.geometry_valid, fresh_geometry_valid=current.fresh_geometry_valid,
                   world_prior_used=current.world_prior_used, velocity_valid=current.velocity_valid,
                   temporal_RGB_tracks_accepted=policy._temporal_RGB_tracker.records[-1].get('current_RGB_tracks_accepted'),
                   support_correction=policy._oriented_support['records'][-1],
                   world_prior_extra_rollouts=model.last_world_prior_observation_audit['extra_full_control_rollouts'])
        if prior_physical:
            row['CPU_vs_saved_GPU_position_um'] = float(np.linalg.norm(
                posterior - prior_physical['object_position_m'][0].numpy()) * 1e6)
        output['rows'].append(row)
        if control in [22, 25, 35, 45, 55, 65, 67, 70, 74, 76]:
            torch.save(dict(belief=snapshot(current), public_observation=public,
                            original_checkpoint_sha256=checkpoint_sha, private_reference_included=False),
                       F / ('public-belief-%03d.pt' % control))
        previous = current
        if control % 5 == 0:
            save(output)
    hook.remove()
    model.vision.encode = original_encode
    assert digest() == before
    assert hashlib.sha256(Path(plan['checkpoint']['path']).read_bytes()).hexdigest() == checkpoint_sha
    assert not torch.cuda.is_initialized()
    output.update(phase='complete', NN_weights_sha256_after=digest(), NN_weights_unchanged=True,
                  CUDA_started=False, elapsed_s=time.time()-started)
    save(output)
    print(json.dumps(dict(phase='complete', frames=len(output['rows']), NN_weights_unchanged=True)))


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        (F / 'OBSERVER_REPLAY_ERROR_V157.json').write_text(json.dumps(
            dict(error=repr(error), traceback=traceback.format_exc(), epoch=time.time()), indent=2))
        raise
