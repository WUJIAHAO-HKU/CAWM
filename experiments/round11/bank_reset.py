"""Declared TRAIN reset from an existing physical equilibrium; no action teacher."""
import json
from pathlib import Path
import numpy as np


def initialize_training_reset(env, entry, geometry, check_buffers, initial_audit, out):
    import torch
    from scipy.spatial.transform import Rotation
    out = Path(out)
    spec = entry['training_reset']
    bank_path = Path(spec['equilibrium_bank'])
    bank = torch.load(bank_path, map_location='cpu', weights_only=True)
    if entry['split'] != 'train' or not bank.get('initialization_only'):
        raise ValueError('Only explicitly declared training initialization is permitted')
    delta = np.asarray(spec['hand_offset_m'], dtype=float)
    env.reset(seed=entry['episode_seed'], hand_offset_m=delta,
              aperture_m=53.2e-6, object_offset_xy_m=[0., 0.])
    if env.physics_ticks:
        raise RuntimeError('Equilibrium assignment must precede physics')
    joints = env.robot.data.joint_pos.clone()
    joints[0, env.finger_ids] = bank['finger_joint_position_m'].to(joints) * env.u
    env.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
    env.robot.write_data_to_sim()
    env.robot.update(env.cfg.dt)
    pinch = env.robot.data.body_pos_w[0, env.pinch_id].detach().cpu().numpy() / env.u
    quat = env.robot.data.body_quat_w[0, env.pinch_id].detach().cpu().numpy()
    rotation = Rotation.from_quat(np.roll(quat, -1))
    relative = bank['cube_position_in_pinch_m'].numpy()
    object_rotation = rotation * Rotation.from_matrix(bank['cube_rotation_in_pinch'].numpy())
    object_quat = np.roll(object_rotation.as_quat(), 1)
    state = torch.zeros((1, 13), device=env.device)
    state[0, :3] = torch.as_tensor((pinch + rotation.apply(relative)) * env.u, device=env.device)
    state[0, 3:7] = torch.as_tensor(object_quat, device=env.device)
    env.ball.write_root_state_to_sim(state)
    env.ball.reset()
    env.ball.write_data_to_sim()
    env.ball.update(env.cfg.dt)
    env.commanded_aperture_m = float(env.cfg.closed_aperture_m)
    before = geometry.snapshot('equilibrium_reset_before_physics')
    (out / 'private-reset-before-physics.json').write_text(json.dumps(before, indent=2))
    report = dict(episode_id=entry['episode_seed'], training_only=True,
                  stratum=spec['stratum'], initialization_only=True,
                  no_postsettle_pose_correction=True, action_trajectory_demo=False,
                  nominal_pick_success=False, actual_initialization_ticks=0)
    # Actual contacts may exist in the physical equilibrium. Keep the existing
    # full-rate CAD tolerance; never declare these frames collision-free.
    def valid(row):
        return min(row['actual_outer_CAD_gap_m']) >= -1e-7 and row['support_plane_gap_m'] >= -1e-7
    if not valid(before):
        raise RuntimeError('Equilibrium reset exceeds original physical tolerance')
    with (out / 'private-reset-relaxation.jsonl').open('w') as stream:
        for tick in range(400):
            env._physics_tick(np.zeros(5))
            buffers = check_buffers(env)
            row = geometry.snapshot('equilibrium_reset_relaxation')
            stream.write(json.dumps(dict(tick=tick + 1, after=row, contact_buffers=buffers)) + '\n')
            if not valid(row):
                raise RuntimeError('Equilibrium relaxation failed original physical QA')
    env.render()
    report.update(actual_initialization_ticks=400, admitted=True,
                  velocity_from_native_telemetry_not_zeroed=True)
    (out / 'training-reset-admission.json').write_text(json.dumps(report, indent=2))
    return report
