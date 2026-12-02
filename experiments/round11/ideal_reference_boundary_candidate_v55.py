"""Unqualified engineering candidate for the already declared ideal arm servo.

Arm FK is refreshed after reference writes and the commanded arm reference is
projected at each physics boundary. Finger and object states are never written.
Pre-projection errors remain evidence; projection cannot qualify an unstable
contact step by concealing its error. Do not use for paper trials before replay.
"""
import types
import numpy as np
import torch


def install(env):
    if env.cfg.arm_servo_mode != 'ideal-reference':
        raise RuntimeError('This candidate applies only to the declared ideal arm servo')
    original_tick = env._physics_tick
    original_force = env._apply_adhesion_wrenches
    audit = dict(candidate='ideal-reference-boundary-v55', admitted_for_evaluation=False,
                 physics_steps=0, peak_pre_projection_arm_joint_error_rad=0.,
                 peak_pre_projection_arm_position_error_m=0.,
                 finger_or_object_state_writes=0, task_state_used_for_actions=False)

    def force(self):
        # The original tick has just written the previous reference q/qdot.
        # Refresh link kinematics before any geometry-dependent external force.
        self.sim.physics_sim_view.update_articulations_kinematic()
        self.robot.update(0.)
        return original_force()

    def tick(self, action):
        original_tick(action)
        reference = torch.as_tensor(self.virtual_joints[None], device=self.device,
                                    dtype=self.robot.data.joint_pos.dtype)
        actual = self.robot.data.joint_pos[:, self.arm_ids]
        error = float((actual - reference).abs().max())
        position = self.robot.data.body_pos_w[0, self.pinch_id].detach().cpu().numpy() / self.u
        position_error = float(np.linalg.norm(position - self.commanded_position_m))
        audit['physics_steps'] += 1
        audit['peak_pre_projection_arm_joint_error_rad'] = max(
            audit['peak_pre_projection_arm_joint_error_rad'], error)
        audit['peak_pre_projection_arm_position_error_m'] = max(
            audit['peak_pre_projection_arm_position_error_m'], position_error)
        # This is an unconditional ideal-reference arm operation, with no
        # object/success signal. The free fingers and cube retain their states.
        self.robot.write_joint_state_to_sim(reference,
            torch.as_tensor(self.last_arm_velocity[None], device=self.device,
                            dtype=self.robot.data.joint_vel.dtype), joint_ids=self.arm_ids)
        self.sim.physics_sim_view.update_articulations_kinematic()
        self.robot.update(0.)

    env._apply_adhesion_wrenches = types.MethodType(force, env)
    env._physics_tick = types.MethodType(tick, env)
    return audit
