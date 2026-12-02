"""Version a contact-rich random-exploration cohort without changing old runs."""
from pathlib import Path
import hashlib
import json
import shutil

project = Path('/opt/data/private/qawm_assembly')
campaign = project / 'Mini/new_data/contact_physics_v1/campaign-20261029-v2'
parent = campaign / 'round9/contact-rich-train-v3'
out = campaign / 'round11/contact-equilibrium-random-v1'
if out.exists():
    raise RuntimeError('Preserve existing collection directory')
out.mkdir(parents=True)
for p in parent.iterdir():
    if p.is_file() and (p.suffix in ('.py', '.json', '.sh') or p.name == 'README.md'):
        shutil.copy2(p, out / p.name)
for name in ('source', 'private_geometry'):
    shutil.copytree(parent / name, out / name)
shutil.copy2(Path(__file__).with_name('bank_reset.py'), out / 'reset_initialization.py')
bank = campaign / 'round9/preloaded-static-bank-v1/bank-attempt-2026101220/PRIVATE_RESET_BANK.pt'
assert bank.is_file()
entries = []
for i, (stratum, offset) in enumerate((('source_contact', [0., 0., 0.]),
                                      ('airborne_contact', [0., 0., 20e-6]),
                                      ('target_pre_release', [150e-6, 0., 5e-6]),
                                      ('source_contact_repeat', [0., 0., 0.]))):
    seed = 2026111101 + i
    entries.append(dict(episode_seed=seed, split='train', reset_group='equilibrium-contact-v1-' + str(seed),
                        training_reset=dict(stratum=stratum, hand_offset_m=offset, equilibrium_bank=str(bank))))
(out / 'reset-catalogue.json').write_text(json.dumps(dict(schema='qawm-train-equilibrium-reset-v1', entries=entries), indent=2))
runner = out / 'training_runner.py'
s = runner.read_text()
s = s.replace('episode_steps=17', 'episode_steps=33').replace('target_transitions=16', 'target_transitions=32')
s = s.replace('range(16)', 'range(32)').replace('writer.next_step==16', 'writer.next_step==32')
s = s.replace('requested_observations=17', 'requested_observations=33')
# Keep unprojected random aperture commands; the existing public static
# operating envelope remains responsible for CAD/actuator command limits.
runner.write_text(s)
protocol = dict(schema='qawm-contact-equilibrium-collection-v1', training_ids=[e['episode_seed'] for e in entries],
                observations_per_episode=33, source_episodes=4, random_policy='seeded correlated zero-mean Gaussian; held four controls',
                reset_is_curriculum_not_nominal_task=True, scripted_action_demonstrations=False,
                physics_camera_geometry_and_mass_unchanged=True,
                existing_equilibrium_bank_sha256=hashlib.sha256(bank.read_bytes()).hexdigest(),
                training_split_only=True, all_failures_retained=True, nominal_task_SR=None,
                labels='public RGB only; contact truth retained in isolated diagnostics')
(out / 'COLLECTION_PROTOCOL.json').write_text(json.dumps(protocol, indent=2))
files={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*')
       if p.is_file() and p.name != 'SOURCE_MANIFEST.json' and '__pycache__' not in p.parts}
(out / 'SOURCE_MANIFEST.json').write_text(json.dumps(dict(schema='qawm-contact-random-cohort-source-v1', files=files), indent=2))
print(out)
