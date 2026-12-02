"""Controlled CPU forecasts from public beliefs, with and without RGB pose correction/residual."""
from pathlib import Path
from dataclasses import replace, fields, is_dataclass
import hashlib
import json
import os
import sys
import time
import traceback
import numpy as np
import torch

torch.set_num_threads(1)
F = Path(__file__).resolve().parent
S = F.parent
P = S / 'package-resilient-transport-v147'
sys.path[:0] = [str(P), str(S / 'completion-silhouette-v151')]
from diagnostic_policy import DiagnosticPolicy
from native_output_io import install as output_resilience
output_resilience(F)


def clone(value):
    if torch.is_tensor(value):
        return value.clone()
    if is_dataclass(value):
        return replace(value, **{f.name: clone(getattr(value, f.name)) for f in fields(value)})
    if isinstance(value, dict):
        return {k: clone(v) for k, v in value.items()}
    return value


def save(output):
    output['epoch'] = time.time()
    p = F / 'TRANSITION_COMPONENTS_V161.pending'
    p.write_text(json.dumps(output, indent=2))
    p.replace(F / 'TRANSITION_COMPONENTS_V161.json')


def main():
    J = S / 'jobs/M0-resilient-transport-v147-development-H10'
    plan = json.loads((J / 'plan.json').read_text())
    assert plan['split'] == 'development'
    checkpoint = Path(plan['checkpoint']['path'])
    before_file = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert before_file == plan['checkpoint']['sha256']
    output = dict(pid=os.getpid(), phase='loading_frozen_model', cases=[],
                  checkpoint_sha256=before_file, actor_modified=False,
                  private_reference_never_input=True, actual_optimizer_updates=0,
                  independent_test_data_read=False, CPU_only=True,
                  comparison='Same executed action and fixed weights; initial pose and velocity intervention from consecutive RGB only; residual_on/off',
                  limitations='RGB pose intervention retains the old GRU history; CPU tensor replay is not a deployed GPU action or latency result')
    save(output)
    policy = DiagnosticPolicy(dict(plan, inference_backend='tensor'), device='cpu')
    model = policy.model
    from full_model import _quaternion_yaw
    from continuous_position import BoundedNeedleState
    from estimated_contact_geometry_v12 import calibrated_type
    from world_prior_observer import _process_type
    from public_completion_silhouette_geometry_v151 import fit
    from public_rgb_pose_fit_v126 import PoseFitConfig
    def digest():
        h = hashlib.sha256()
        for name, parameter in model.named_parameters():
            h.update(name.encode())
            h.update(parameter.detach().contiguous().numpy().tobytes())
        return h.hexdigest()
    weights = digest()
    E = J / 'seed2026112102'
    config = PoseFitConfig(starts=4, max_nfev=50, minimum_convexity=.65,
                           minimum_pixels=48, maximum_aspect=3.5, minimum_visible_corners=3)
    for control in [74]:
        sample = torch.load(S / 'observer-replay-v157' / ('public-belief-%03d.pt' % control),
                            map_location='cpu', weights_only=True)
        assert sample['original_checkpoint_sha256'] == before_file and not sample['private_reference_included']
        values = clone(sample['belief'])
        raw_physical = values.pop('physical')
        cls = calibrated_type(BoundedNeedleState) if 'estimated_finger_gap_bias_m' in raw_physical else BoundedNeedleState
        values['physical'] = cls(**raw_physical)
        raw = _process_type()(**values)
        public = sample['public_observation']
        o = policy.PublicObservation.from_dict(public, model.cfg.image_size)
        policy._observability.update(o)
        images = public['rgb'][0].numpy().transpose(0, 2, 3, 1)
        fitted = fit(dict(zip(('fixed_detail', 'wrist'), images)), public['intrinsic'][0].numpy(),
                     public['camera_to_world'][0].numpy(), 50e-6, config=config)
        if not fitted['accepted']:
            output['cases'].append(dict(control=control, phase='RGB_fit_rejected', reason=fitted['reason']))
            save(output)
            continue
        following_public = torch.load(E / ('public-observation-%03d.pt' % (control + 1)),
                                      map_location='cpu', weights_only=True)
        action = following_public['previous_action'].reshape(1, 1, 5)
        corrected = clone(raw)
        q = torch.as_tensor(fitted['quaternion_wxyz'], dtype=raw.hidden.dtype)[None]
        position = torch.as_tensor(fitted['position_m'], dtype=raw.hidden.dtype)[None]
        corrected.physical = replace(corrected.physical, object_position_m=position,
                                     object_quaternion_wxyz=q, object_yaw_rad=_quaternion_yaw(q))
        prior_public = torch.load(E / ('public-observation-%03d.pt' % (control - 1)), map_location='cpu', weights_only=True)
        prior_images = prior_public['rgb'][0].numpy().transpose(0, 2, 3, 1)
        prior_fit = fit(dict(zip(('fixed_detail', 'wrist'), prior_images)),
            prior_public['intrinsic'][0].numpy(), prior_public['camera_to_world'][0].numpy(),
            50e-6, config=config, previous_rotation=fitted['rotation_matrix'])
        if not prior_fit['accepted']:
            output['cases'].append(dict(control=control, phase='previous_RGB_fit_rejected', reason=prior_fit['reason']))
            save(output)
            continue
        from scipy.spatial.transform import Rotation
        public_velocity = (fitted['position_m'] - prior_fit['position_m']) / model.cfg.dt_s
        public_omega = Rotation.from_matrix(fitted['rotation_matrix'] @ prior_fit['rotation_matrix'].T).as_rotvec() / model.cfg.dt_s
        corrected.physical = replace(corrected.physical,
            object_velocity_m_s=torch.as_tensor(public_velocity, dtype=raw.hidden.dtype)[None],
            object_angular_velocity_rad_s=torch.as_tensor(public_omega, dtype=raw.hidden.dtype)[None])
        with torch.no_grad():
            _, _, spatial = model.vision.encode(o.rgb)
            _, _, anchors = model._raw_graph(corrected.physical, corrected.object_confidence)
            nv = model.node_roi_project(model._roi_visual(spatial, anchors, o))
            ev = model.edge_roi_project(model._roi_visual(spatial, (anchors[:, :1] + anchors[:, 1:]) * .5, o))
            nodes, edges = model._graph_visual(corrected.physical, corrected.object_confidence, nv, ev, corrected.hidden)
            logits = model._events(corrected.hidden, nodes, edges)
            gaps, _, _ = model.physics.gaps_and_normals(corrected.physical)
            corrected.physical = replace(corrected.physical, contact_probability=
                logits[..., 0].sigmoid() * torch.exp(-gaps.abs() / model.cfg.contact_gate_m) * corrected.object_confidence)
            nodes, edges = model._graph_visual(corrected.physical, corrected.object_confidence, nv, ev, corrected.hidden)
            corrected = replace(corrected, node_visual=nv, edge_visual=ev, graph_nodes=nodes, graph_edges=edges, event_logits=logits)
        case = dict(control=control, action=action[0, 0].tolist(), initial_velocity_unchanged=False,
                    robot_state_and_GRU_history_unchanged=True, graph_recomputed_with_same_frozen_weights=True,
                    RGB_pose_fit_metrics=fitted['metrics'], previous_RGB_fit_metrics=prior_fit['metrics'], public_velocity_m_s=public_velocity.tolist(), public_omega_rad_s=public_omega.tolist(), forecasts=[])
        output['cases'].append(case)
        predictions = []
        for label, belief in [('original_public_belief', raw), ('RGB_pose_velocity_corrected_belief', corrected)]:
            for mode in ['hybrid', 'residual_off']:
                output.update(phase='computing_full_H1', current_control=control,
                              current_initial_state=label, current_mode=mode)
                save(output)
                started = time.monotonic()
                with torch.no_grad():
                    prediction = model.imagine(clone(belief), action, mode=mode)
                result = dict(initial_state=label, mode=mode, CPU_compute_wall_s=time.monotonic() - started,
                              prediction_position_m=prediction.object_position_m[0, 0].tolist(),
                              step_validity=prediction.step_validity.tolist(),
                              last_physical_feasibility=model.physics.last_physics_feasible.tolist(),
                              residual_impulse_norm_Ns=float(prediction.residual_impulse.norm()))
                case['forecasts'].append(result)
                predictions.append((result, prediction.object_position_m[0, 0].numpy().copy()))
                save(output)
        # Read independent references only after all public-state forecasts.
        current_reference = json.loads((E / 'native/2026112102' / ('private-control-%03d.json' % control)).read_text())
        next_reference = json.loads((E / 'native/2026112102' / ('private-control-%03d.json' % (control + 1))).read_text())
        case['original_initial_position_error_um'] = float(np.linalg.norm(raw.physical.object_position_m[0].numpy() - current_reference['object_position_m']) * 1e6)
        case['RGB_initial_position_error_um'] = float(np.linalg.norm(position[0].numpy() - current_reference['object_position_m']) * 1e6)
        for result, predicted in predictions:
            result['independent_next_position_error_um'] = float(np.linalg.norm(predicted-next_reference['object_position_m']) * 1e6)
        save(output)
    assert digest() == weights and hashlib.sha256(checkpoint.read_bytes()).hexdigest() == before_file
    assert not torch.cuda.is_initialized()
    output.update(phase='complete', NN_weights_sha256=weights, NN_weights_unchanged=True, CUDA_started=False)
    save(output)
    print(json.dumps(dict(phase='complete', cases=len(output['cases']), weights_unchanged=True)))


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        (F / 'TRANSITION_COMPONENTS_ERROR_V161.json').write_text(json.dumps(
            dict(error=repr(error), traceback=traceback.format_exc(), epoch=time.time()), indent=2))
        raise
