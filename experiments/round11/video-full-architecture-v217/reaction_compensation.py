"""Ideal adhesive-wrench feedforward for the isolated scripted demonstration.

The position controller supplies an equal-and-opposite actuator wrench against
the known adhesive load on the tool. All original collision shapes, physical
finger joints and dynamic cube remain active. No pose is imposed on the cube.
This assumes perfect load knowledge and is NOT the learned-policy evaluation.
"""
import json
def install(env,output):
    import torch
    original=env.robot.set_external_force_and_torque
    def compensated(force,torque,**kwargs):
        env._adhesive_reaction_control=dict(
            adhesive_force_on_robot_N=(force/env.force_units).detach().cpu().tolist(),
            adhesive_torque_on_robot_Nm=(torque/env.torque_units).detach().cpu().tolist(),
            actuator_force_N=(-force/env.force_units).detach().cpu().tolist(),
            actuator_torque_Nm=(-torque/env.torque_units).detach().cpu().tolist())
        # Load + ideal feedforward compensation; contact impulses remain native.
        return original(force-force,torque-torque,**kwargs)
    env.robot.set_external_force_and_torque=compensated
    output.write_text(json.dumps(dict(
        scope='SCRIPTED DEMONSTRATION ONLY',
        controller='Ideal known-adhesive-wrench feedforward compensation',
        tool_contact_and_finger_dynamics='Original collision geometry and physical joints retained',
        cube_dynamics='Original gravity, contact, friction and adhesion retained',
        object_pose_overwrites_after_reset=False,
        assumptions=['Exact simulator adhesive load available to the scripted actuator controller'],
        formal_evaluation_compatible=False),indent=2))
