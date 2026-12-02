"""Freeze four random motion-excitation TRAIN episodes under the adopted scene."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import time


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


R = Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11')
P = Path('/opt/data/private/qawm_assembly')
old = R/'contact-margin2-train-v6'
out = R/'contact-motion-excitation-train-v1'
new_seeds = set(range(2026112001, 2026112005))
for catalogue in R.glob('*/reset-catalogue.json'):
    previous = json.loads(catalogue.read_text())
    old_seeds = {row.get('episode_seed') for row in previous.get('entries', [])}
    if new_seeds & old_seeds:
        raise RuntimeError('New TRAIN seed overlaps an existing catalogue: '+str(catalogue))
out.mkdir(exist_ok=False)
names = ['scene-config.json', 'sensor-contract.json', 'declared-native-proxy.json',
    'physical-parent-full-condition.json', 'reset_initialization.py', 'atomic_public_commit.py',
    'unit_scale_audit.py', 'full_native_condition.py', 'phase_geometry_qa.py',
    'declared-robot-colliders.json', 'condition_public.py', 'training_runner.py']
for name in names:
    shutil.copy2(old/name, out/name)
for name in ['source', 'private_geometry']:
    shutil.copytree(old/name, out/name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
cfg = json.loads((out/'scene-config.json').read_text())
if abs(cfg['ball_radius_m']*2-50e-6) > 1e-12 or abs(cfg['support_cube_size_m']-350e-6) > 1e-12:
    raise RuntimeError('Only the current user-adopted 50/350um geometry is authorized')
parent_catalogue = json.loads((old/'reset-catalogue.json').read_text())
entries = []
for i in range(4):
    kind = i % 2
    row = json.loads(json.dumps(parent_catalogue['entries'][kind]))
    seed = 2026112001+i
    row.update(episode_seed=seed, reset_group='contact-motion-excitation-v1-'+str(seed),
               action_standard_deviation=[.08, .08, .30, .04, .025])
    entries.append(row)
(out/'reset-catalogue.json').write_text(json.dumps(dict(schema='qawm-wide-aperture-TRAIN-reset-v1', entries=entries), indent=2))
runner = (out/'training_runner.py').read_text()
replacements = {
    "cat=json.loads((a.root/'reset-catalogue.json').read_text());entry=": "steps=int(json.loads((a.root/'COLLECTION_PROTOCOL.json').read_text())['control_steps']);cat=json.loads((a.root/'reset-catalogue.json').read_text());entry=",
    'NativeArmObservationAdapter(episode_steps=17)': 'NativeArmObservationAdapter(episode_steps=steps+1)',
    'target_transitions=16)': 'target_transitions=steps)',
    'for step in range(16):': 'for step in range(steps):',
    'writer.next_step==16)': 'writer.next_step==steps)',
    'requested_observations=17,': 'requested_observations=steps+1,',
}
for before, after in replacements.items():
    if runner.count(before) != 1:
        raise RuntimeError('Ambiguous collection runner anchor: '+before)
    runner = runner.replace(before, after, 1)
compile(runner, str(out/'training_runner.py'), 'exec')
(out/'training_runner.py').write_text(runner)
protocol = dict(schema='qawm-contact-motion-excitation-TRAIN-v1', user_adopted_scene_date='2026-11-01',
    cube_edge_m=50e-6, support_edge_m=350e-6, same_support_target_offset_m=[150e-6, 0., 0.],
    training_ids=[x['episode_seed'] for x in entries], training_only=True,
    control_steps=32, observations_per_episode=33, control_period_s=.1, physics_hz=4000,
    parent_collection_protocol_sha256=sha(old/'COLLECTION_PROTOCOL.json'),
    physical_condition_sha256=json.loads((out/'physical-parent-full-condition.json').read_text())['full_condition_sha256'],
    camera_contract_sha256=sha(out/'sensor-contract.json'),
    action_distribution='Seeded zero-mean correlated Gaussian; held four controls; fixed predeclared covariance independent of images, contact or outcomes',
    aperture_standard_deviation=.025, translation_standard_deviation=[.08, .08, .30], yaw_standard_deviation=.04,
    rationale='Collect resolvable causal object-tool co-motion using larger zero-mean vertical excitation while keeping the original small aperture noise and physical force limits',
    endpoint_diagnostics_used_for_policy=False, simulator_contact_training_labels=False,
    labels='RGB fits and conservative causal co-motion only; unknown contact and slip stay masked',
    rewards='Existing declared environment scalar feedback; no hidden geometry exported',
    physical_limits_and_original_CAD_QA_unchanged=True, scripted_action_demonstrations=False,
    target_successful_episodes=None, every_fixed_seed_attempt_retained=True,
    current_frozen_training_dataset_modified=False, nominal_evaluation_reset_changed=False,
    followup_training='Separate versioned matched M0/A2 continuation only after new shard and label QA')
(out/'COLLECTION_PROTOCOL.json').write_text(json.dumps(protocol, indent=2)+'\n')
shutil.copy2(R/'operations/collect_wide_aperture_owner_v1.py', out/'coordinator.py')
target = out/'target-source'
target.mkdir()
for name in ['prepare_contact_targets.py', 'environment_feedback.py', 'reward_contract.json']:
    shutil.copy2(R/'operations'/name, target/name)
shutil.copytree(R/'operations/rgb-fitter', target/'rgb-fitter', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
prep = (target/'prepare_contact_targets.py').read_text()
if prep.count('deadline = time.time() + 12 * 3600') != 1:
    raise RuntimeError('Ambiguous target preparation deadline')
prep = prep.replace('deadline = time.time() + 12 * 3600', 'deadline = time.time() + 48 * 3600', 1)
(target/'prepare_contact_targets.py').write_text(prep)
shell = '''#!/usr/bin/env bash
set -euo pipefail
P=/opt/data/private/qawm_assembly
cd "$P"
source scripts/local_runtime.sh
source scripts/activate_graphics.sh
export LD_LIBRARY_PATH="$P/Mini/training/graphics:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$P:$P/Mini:$P/src"
export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec "$P/envs/isaac-glibc235/bin/python" -u "'''+str(out)+'''/training_runner.py" --root "'''+str(out)+'''" --project "$P" --episode "$1"
'''
(out/'run-one.sh').write_text(shell)
subprocess.run(['bash', '-n', str(out/'run-one.sh')], check=True)
target_shell = '''#!/usr/bin/env bash
set -euo pipefail
P=/opt/data/private/qawm_assembly
cd "$P"
source scripts/local_runtime.sh
export LD_LIBRARY_PATH="$P/Mini/training/graphics:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$P:$P/Mini:$P/src"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export QAWM_CONTACT_COHORT="'''+str(out)+'''"
exec "$P/envs/isaac-glibc235/bin/python" -u "'''+str(out)+'''/target-source/prepare_contact_targets.py"
'''
(out/'run-targets.sh').write_text(target_shell)
subprocess.run(['bash', '-n', str(out/'run-targets.sh')], check=True)
for f in out.rglob('*.py'):
    compile(f.read_text(), str(f), 'exec')
shutil.copy2(R/'operations/run_contact_motion_priority.py', out/'priority-wrapper.py')
files = {str(f.relative_to(out)): sha(f) for f in out.rglob('*') if f.is_file()}
(out/'SOURCE_MANIFEST.json').write_text(json.dumps(dict(files=files), indent=2)+'\n')
process = subprocess.Popen(['python3', '-u', str(out/'priority-wrapper.py')],
    stdout=(out/'coordinator.log').open('ab'), stderr=subprocess.STDOUT, start_new_session=True)
record = dict(phase='frozen_and_queued_behind_existing_native_work', owner_pid=process.pid,
    root=str(out), actual_new_episodes=0, actual_new_TRAIN_updates=0,
    protocol_sha256=sha(out/'COLLECTION_PROTOCOL.json'), source_manifest_sha256=sha(out/'SOURCE_MANIFEST.json'),
    current_training_or_native_job_interrupted=False, epoch=time.time())
(out/'DEPLOY_RECEIPT.json').write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record), flush=True)
