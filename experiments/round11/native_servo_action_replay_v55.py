"""Replay saved learned actions for native execution diagnosis, never SR/data."""
from pathlib import Path
import argparse, fcntl, hashlib, json, os, sys, time, traceback


def atomic(path, value):
    path = Path(path); temp = path.with_suffix('.pending')
    temp.write_text(json.dumps(value, indent=2) + '\n'); temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--actions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['baseline', 'boundary-reference'], required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    plan = json.loads(args.plan.read_text())
    fd = int(os.environ['QAWM_DEVELOPMENT_LEASE_FD'])
    actual, expected = os.fstat(fd), os.stat(plan['native_queue_lock'])
    assert (actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino)
    lease = os.fdopen(fd, 'a+', closefd=False)
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = dict(phase='initializing', pid=os.getpid(), mode=args.mode,
                  engineering_only=True, formal_SR=None, optimizer_updates=0,
                  actions_sha256=hashlib.sha256(args.actions.read_bytes()).hexdigest())
    def save(**kw):
        status.update(kw, epoch=time.time()); atomic(args.output / 'STATUS.json', status)
    bridge = None
    try:
        sys.path.insert(0, plan['development_source']['path'])
        from diagnostic_policy import verify_source, verify_file, import_file
        for name in ['development_source', 'model_source', 'runtime', 'framework']:
            verify_source(plan[name])
        sys.path[:0] = [plan[k]['path'] for k in ['model_source', 'framework', 'runtime']]
        import torch
        torch.set_num_threads(1)
        payload = torch.load(verify_file(plan['checkpoint']), map_location='cpu', weights_only=True)
        cfg = payload['config']; del payload
        module = import_file('native_servo_replay_bridge', plan['native_bridge'])
        bridge = module.create_bridge(plan=dict(plan, _outer_device_lease_held=True,
            _model_config=cfg), output=args.output / 'native')
        from static_native_properties_v1 import install as static_properties
        static_properties(bridge)
        # Match the active runner: unchanged 600 Hz native physics, 10 Hz audit.
        bridge.env._physics_tick = bridge._tick
        import dataclasses
        bridge.env.cfg = dataclasses.replace(bridge.env.cfg, physics_rate_contact_audit=False)
        candidate = None
        if args.mode == 'boundary-reference':
            from ideal_reference_boundary_candidate_v55 import install
            candidate = install(bridge.env)
        saved = json.loads(args.actions.read_text())
        bridge.reset(saved['seed'])
        maximum = 0.; first_bad = None
        with (args.output / 'REPLAY_ROWS.jsonl').open('w') as stream:
            for index, action in enumerate(saved['actions'], 1):
                row = bridge.env.step(action)
                observation = bridge.adapter.observe(bridge.env)
                sensor = bridge.verify_public_sensor(observation)
                error = row['arm_tracking_error_m']; maximum = max(maximum, error)
                valid = bool(error <= 2e-6 and sensor['passed'])
                if not valid and first_bad is None: first_bad = index
                # Truth is diagnostic output only, never affects the actions.
                record = dict(control=index, requested_action=action, sensor=sensor,
                    arm_tracking_error_m=error, arm_joint_positions_rad=row['arm_joint_positions_rad'],
                    arm_reference_velocity_rad_s=row['arm_reference_velocity_rad_s'],
                    finger_joint_positions_m=row['finger_joint_positions_m'],
                    finger_joint_velocities_m_s=row['finger_joint_velocities_m_s'],
                    object_position_m=row.get('ball_position_m', row.get('object_position_m')),
                    candidate=None if candidate is None else dict(candidate))
                stream.write(json.dumps(record)+'\n'); stream.flush()
                save(phase='replaying_saved_learned_actions', controls=index,
                     maximum_arm_tracking_error_m=maximum, first_invalid_control=first_bad,
                     candidate=candidate)
        # A boundary correction must not conceal instability inside a step.
        internally_stable = candidate is None or (
            candidate['peak_pre_projection_arm_position_error_m'] <= 2e-6 and
            candidate['peak_pre_projection_arm_joint_error_rad'] <= .01)
        save(phase='complete_engineering_replay', all_controls_tracking_valid=first_bad is None,
             internally_stable=internally_stable, admitted_for_evaluation=False,
             scientific_change_and_matched_protocol_review_required=True)
    except BaseException as exc:
        save(phase='replay_failed', error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        if bridge is not None: bridge.close()


if __name__ == '__main__':
    main()
