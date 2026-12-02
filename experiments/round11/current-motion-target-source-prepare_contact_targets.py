"""Prepare public RGB targets as each whole clean training episode completes.

Simulator diagnostics are read only in the isolated scalar-reward function.
They never generate a pose, contact, attachment label, or policy observation.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent
COHORT = Path(os.environ.get('QAWM_CONTACT_COHORT', str(ROOT.parent / 'contact-equilibrium-random-v2')))
FITTER = ROOT / 'rgb-fitter'
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    for attempt in range(6):
        temporary=path.with_name('.'+path.name+'.'+str(os.getpid())+'.'+uuid.uuid4().hex+'.tmp')
        try:
            temporary.write_text(json.dumps(value, indent=2) + '\n')
            temporary.replace(path)
            return
        except OSError:
            if attempt==5:raise
            time.sleep(2)


def visual_attachment(raw, reports, output):
    """A weak any-finger attachment cue, never a per-finger contact truth label."""
    import numpy as np
    import torch
    n = len(reports)
    target = torch.zeros(n - 1)
    mask = torch.zeros(n - 1, dtype=torch.bool)
    confidence = torch.zeros(n - 1)
    obs = raw['observations']
    for end in range(3, n):
        history = reports[end - 3:end + 1]
        if not all(row.get('accepted') for row in history):
            continue
        positions = np.asarray([row['position_m'] for row in history])
        fingertips = obs['finger_tip_m'][end - 3:end + 1].double().numpy()
        hand = fingertips.mean(1)
        optical = obs['camera_to_world'][end, :, :3, :3].double().numpy().transpose(0, 2, 1) @ (
            positions[-1][None] - obs['camera_to_world'][end, :, :3, 3].double().numpy())[..., None]
        k = obs['intrinsic'][end].double().numpy()
        pixel_noise = max(1., max(float(row['metrics']['boundary_rms_px']) for row in history))
        uncertainty = max(float((optical[:, 2, 0] / k[:, 0, 0]).max()), 1e-9) * pixel_noise
        displacement = np.linalg.norm(positions[-1] - positions[0])
        relative = positions - hand
        relative_drift = np.linalg.norm(relative - relative[0], axis=1).max()
        # Near-gripper geometry from RGB-fitted centre and permitted telemetry.
        # Symmetric fingers remain ambiguous: supervise only the ANY-finger bag.
        width = np.linalg.norm(fingertips[-1, 1] - fingertips[-1, 0])
        near = np.linalg.norm(relative[-1]) < 50e-6 + 3 * uncertainty and width < 80e-6
        if displacement > 6 * uncertainty and relative_drift <= 3 * uncertainty and near:
            target[end - 1] = .9
            mask[end - 1] = True
            confidence[end - 1] = .5
    torch.save(dict(attachment_target=target, attachment_mask=mask,
                    attachment_confidence=confidence), output)
    return dict(positive_windows=int(mask.sum()), semantics='weak temporal visual co-motion with ANY finger; no physical contact/adhesion coefficient truth',
                uncertainty_rule='four causal RGB fits; displacement>6sigma, relative drift<=3sigma; ambiguous finger identity retained')


def scalar_feedback(attempt, raw, output):
    """Trusted environment feedback: export scalar rewards only."""
    import numpy as np
    import torch
    from environment_feedback import RewardSpec, EnvironmentRewardState, ScalarRewardTracker
    contract = json.loads((ROOT / 'reward_contract.json').read_text())
    if sha(ROOT / 'environment_feedback.py') != contract['source_sha256']:
        raise RuntimeError('Environment reward implementation changed')
    endpoints = {}
    with (attempt / 'private-full-rate-geometric-QA.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            endpoints[int(row['control'])] = row['after']
    rows = [json.loads(line) for line in (attempt / 'isolated-collection-diagnostics.jsonl').read_text().splitlines()][:len(raw['actions'])]
    def environment_state(snapshot):
        state = snapshot['actual_post_state_for_completed_calls']
        native = snapshot['native_contact_samples']
        return EnvironmentRewardState(tuple(state['object_position_m']), tuple(state['object_velocity_m_s']),
                                      tuple(state['object_omega_rad_s']), float(snapshot['support_plane_gap_m']),
                                      min(snapshot['actual_outer_CAD_gap_m']), tuple(int(row['count']) for row in native),
                                      (0., 0.), True)
    # Initial state comes from actual settling, not an invented stationary pose.
    with (attempt / 'private-reset-relaxation.jsonl').open() as stream:
        for line in stream:
            initial = json.loads(line)['after']
    previous = environment_state(initial)
    declared = np.asarray(rows[0]['diagnostic']['reset_history']['declared_source_m'])
    goal = declared + np.asarray([150e-6, 0., 0.])
    goal[2] = rows[0]['diagnostic']['support_top_z_m'] + 25e-6
    tracker = ScalarRewardTracker(source_position_m=tuple(declared), goal_position_m=tuple(goal),
                                  spec=RewardSpec(**contract['spec']))
    tracker.peak_height_m = previous.object_position_m[2]
    values = []
    for index, row in enumerate(rows):
        snapshot = endpoints[index + 1]
        current = environment_state(snapshot)
        adhesion = row['diagnostic']['adhesion_audit']['pair_magnitudes_n']
        current = EnvironmentRewardState(**dict(current.__dict__, finger_adhesion_magnitudes_n=(adhesion['left_finger'], adhesion['right_finger'])))
        values.append([tracker.transition(previous, current, raw['actions'][index].tolist())])
        previous = current
    torch.save(dict(rewards=torch.tensor(values, dtype=torch.float32)), output)


def process(seed):
    import torch
    import shutil
    attempt = COHORT / 'attempts' / str(seed)
    original_manifest = attempt / 'dataset/manifest.json'
    original = json.loads(original_manifest.read_text())
    if not original.get('episodes'):
        raise RuntimeError('No committed physically valid random-exploration prefix')
    item = original['episodes'][0]
    raw_path = original_manifest.parent / item['shard']
    raw_check = torch.load(raw_path, map_location='cpu', weights_only=True)
    count = len(raw_check['actions'])
    if count < 4:
        raise RuntimeError('Insufficient safe transitions for burn-in3 + H1; never pad H5/H10 windows')
    quality = json.loads((attempt / 'dataset/transition-quality-mask.json').read_text())
    if not all(quality['episodes'][0]['transition_allowed']) or len(quality['episodes'][0]['transition_allowed']) != count:
        raise RuntimeError('Committed prefix has an unverified transition')
    # A later failed control does not invalidate earlier independently checked
    # random transitions. Version this world-model replay admission explicitly;
    # retain the original failure, denominator and unsafe endpoint unchanged.
    # These are dynamics examples, never successful/privileged action demos.
    curated = COHORT / 'safe-window-replay' / str(seed)
    curated.mkdir(parents=True, exist_ok=True)
    public_copy = curated / item['shard']
    if not public_copy.exists():
        os.link(raw_path, public_copy)
    source = dict(original, training_authorized=True,
                  allowed_training_stage='world_model_valid_random_transitions_only',
                  raw_collection_outcome=json.loads((attempt / 'STATUS.json').read_text())['status'],
                  original_manifest_sha256=sha(original_manifest), original_failure_retained=True,
                  successful_action_demonstration=False, nominal_task_success=None,
                  admission='Only committed full-rate-QA-passed random transitions; no window crosses the failed control')
    source['episodes'] = [dict(item, raw_action_count=count, original_attempt_action_count=item.get('raw_action_count'),
                              first_disallowed_transition_zero_based=None, original_disallowed_transition=item.get('first_disallowed_transition_zero_based'))]
    manifest = curated / 'manifest.json'
    save(manifest, source)
    source = json.loads(manifest.read_text())
    entry = source['episodes'][0]
    expected_frames = count + 1
    if source.get('training_authorized') is not True or entry['frame_count'] != expected_frames:
        raise RuntimeError('Committed public tensor length differs from replay admission')
    out = COHORT / 'targets' / str(seed)
    out.parent.mkdir(exist_ok=True)
    if not (out / 'manifest.json').exists():
        command = [sys.executable, '-u', str(FITTER / 'generate_fit_sidecars.py'), '--dataset-manifest', str(manifest),
                   '--output', str(out), '--episode', str(seed), '--known-edge-m', '0.00005']
        with (out.parent / (str(seed) + '-fit.log')).open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=3600)
    fit = json.loads((out / 'manifest.json').read_text())
    for name in ('full_native_condition_sha256', 'camera_condition_sha256'):
        fit[name] = source[name]
    save(out / 'manifest.json', fit)
    record = fit['episodes'][0]
    raw = torch.load(manifest.parent / entry['shard'], map_location='cpu', weights_only=True)
    reports = json.loads((out / record['report']).read_text())
    attachment = visual_attachment(raw, reports, out / 'visual-attachment.pt')
    scalar_feedback(attempt, raw, out / 'scalar-rewards.pt')
    save(out / 'TARGETS_READY.json', dict(episode_id=str(seed), frames=expected_frames, safe_transitions=expected_frames - 1,
                                        fitted_frames=record['accepted'], visual_attachment=attachment,
                                        public_training_shard=str(manifest.parent / entry['shard']),
                                        labels_manifest_sha256=sha(out / 'manifest.json'),
                                        reward_tensor_fields=['rewards'], private_state_or_contact_labels_exported=False))


if __name__ == '__main__':
    import fcntl
    owner_lock = (COHORT / '.target-preparation.lock').open('a+')
    try:
        fcntl.flock(owner_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Target preparation already has an owner')
    deadline = time.time() + 48 * 3600
    pending = set(json.loads((COHORT / 'COLLECTION_PROTOCOL.json').read_text())['training_ids'])
    history = []
    for seed in list(pending):
        if (COHORT/'targets'/str(seed)/'TARGETS_READY.json').exists():
            pending.remove(seed)
            history.append(dict(seed=seed,phase='targets_ready_previous_owner'))
    while pending and time.time() < deadline:
        for seed in sorted(pending):
            path = COHORT / 'attempts' / str(seed) / 'STATUS.json'
            if not path.exists():
                continue
            state = json.loads(path.read_text())
            if state.get('status') in ('complete', 'QA_stopped') and state.get('safe_transitions', 0) >= 4:
                try:
                    process(seed)
                    history.append(dict(seed=seed, phase='targets_ready'))
                except Exception as error:
                    history.append(dict(seed=seed, phase='target_preparation_failed', error=repr(error)))
                pending.remove(seed)
            elif state.get('status') in ('error', 'QA_stopped'):
                history.append(dict(seed=seed, phase='collection_failed_preserved'))
                pending.remove(seed)
        save(COHORT / 'TARGET_PREPARATION_STATUS.json', dict(pending=sorted(pending), history=history,
                                                          phase='running' if pending else 'complete', epoch=time.time()))
        if pending:
            time.sleep(15)
