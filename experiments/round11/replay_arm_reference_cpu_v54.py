"""Replay the failed native command interval in the unchanged arm IK, CPU only.

The simulator telemetry is diagnostic evidence, never a policy input or a new
demonstration. No Isaac/GPU worker, training tensor, or saved trial is changed.
"""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent


def main():
    saved = json.loads((HERE / 'IK_IMPLEMENTATION_SOURCE_V53.json').read_text(encoding='utf8'))
    chain = json.loads((HERE / 'KINEMATICS_CHAIN_CPU_V54.json').read_text(encoding='utf8'))
    evidence = json.loads((HERE / 'SERVO_FAILURE_DETAILS_V54.json').read_text(encoding='utf8'))
    assert chain['ok'] is True
    # Loading only the unchanged numerical class avoids importing the USD SDK.
    source = saved['kinematics'].replace('from pxr import Usd, UsdPhysics\n', '')
    namespace = {}
    exec(compile(source, '<unchanged-native-arm-kinematics>', 'exec'), namespace)
    kin = namespace['NeedleKinematics'].__new__(namespace['NeedleKinematics'])
    kin.chain = [(np.asarray(a), np.asarray(b)) for a, b in chain['chain']]
    before, after = evidence['rows'][-2:]
    q = np.asarray(before['arm_joint_positions_rad'])
    initial, _ = kin.forward(q)
    # These broad finite bounds are inactive throughout the command interval.
    # The replay concerns local numerical tracking, not a joint-limit test.
    limits = np.tile([-10., 10.], (7, 1))
    target0 = np.asarray(before['commanded_position_m'])
    target1 = np.asarray(after['commanded_position_m'])
    action = json.loads((HERE / 'SENSOR_IK_FAILURE_DETAILS_V53.json').read_text(encoding='utf8'))['public_calls'][-1]['action']
    yaw_delta = action[3] * chain['config']['max_yaw_speed_rad_s'] / chain['config']['control_hz']
    dt = 1. / chain['config']['physics_hz']
    substeps = chain['config']['physics_hz'] // chain['config']['control_hz']
    errors, velocity = [], []
    for i in range(1, substeps + 1):
        fraction = i / substeps
        rotation = Rotation.from_rotvec([0., 0., fraction * yaw_delta]).as_matrix() @ initial[:3, :3]
        xyzw = Rotation.from_matrix(rotation).as_quat()
        old = q.copy()
        q = kin.solve(q, target0 + fraction * (target1 - target0),
                      np.roll(xyzw, 1), chain['config']['robot_scale'], limits)
        pose, _ = kin.forward(q)
        errors.append(float(np.linalg.norm(pose[:3, 3] - (target0 + fraction * (target1 - target0)))))
        velocity.append(float(np.max(np.abs(q - old)) / dt))
    result = dict(
        schema='qawm-native-local-reference-replay-cpu-v54',
        engineering_diagnostic_only=True, GPU_started=False, optimizer_updates=0,
        original_failure_step=after['step'], native_replay_executed=False,
        initial_measured_to_FK_error_m=float(np.linalg.norm(initial[:3, 3] - before['actual_pinch_position_m'])),
        requested_translation_norm_m=float(np.linalg.norm(target1 - target0)),
        actual_failed_native_tracking_error_m=after['arm_tracking_error_m'],
        last_native_reference_velocity_max_rad_s=float(np.max(np.abs(after['arm_reference_velocity_rad_s']))),
        local_IK_replay_max_tracking_error_m=max(errors),
        local_IK_replay_max_reference_velocity_rad_s=max(velocity),
        local_IK_replay_final_joints_rad=q.tolist(),
        bounds_inactive=bool(np.max(np.abs(q)) < 9.),
        conclusion='Native dynamic articulation tracking failed despite a bounded local IK reference; do not replace IK or weaken the sensor gate on this evidence.',
        remaining='A native replay under the shared GPU lease must establish the contact/servo cause and validate any correction before matched evaluation.',
    )
    assert max(errors) < 1e-7 and max(velocity) < 1.
    (HERE / 'ARM_REFERENCE_CPU_REPLAY_V54.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
