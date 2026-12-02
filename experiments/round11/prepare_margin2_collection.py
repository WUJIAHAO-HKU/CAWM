"""Freeze a separate numerical regime after the common-action impact check.

No current training dataset is mutated. These new TRAIN groups use the same
camera geometry, forces, friction, masses, controller gains and timestep; the
contact-generation margin is2um and the original0.1um QA bound remains active.
"""
from pathlib import Path
import hashlib,json,shutil

R=Path(__file__).resolve().parent.parent
diagnostic=R/'impact-contact-margin-diagnostic-v1/margin-1'
attempt=diagnostic/'attempts/2026111201'
status=json.loads((attempt/'STATUS.json').read_text())
if status.get('status')!='complete' or status.get('safe_transitions')!=4:
    raise RuntimeError('Do not collect under a numerically unverified impact configuration')
measured=json.loads((attempt/'full-condition.json').read_text())
physical=measured['full_condition_sha256']
out=R/'contact-margin2-train-v6';out.mkdir(exist_ok=False)
old=R/'contact-equilibrium-random-v4'
for p in old.iterdir():
    if p.is_file() and p.suffix in ('.py','.json','.sh') and not p.name.startswith(('SOURCE_','TARGET_')):
        shutil.copy2(p,out/p.name)
for name in ('source','private_geometry'):shutil.copytree(diagnostic/name,out/name)
envelope=out/'source/contact_physics_v1/operating_envelope.py'
text=envelope.read_text();assert 'APERTURE_FLOOR_M=52.508729e-6' in text
envelope.write_text(text.replace('APERTURE_FLOOR_M=52.508729e-6','APERTURE_FLOOR_M=50.508729e-6'))
shutil.copy2(diagnostic/'scene-config.json',out/'scene-config.json')
parent=dict(schema='qawm-full-native-condition-v1',full_condition_sha256=physical,
            settings=measured['actual_settings'],numerical_regime='2um_contact_generation_margin',
            compared_original_condition=json.loads((old/'physical-parent-full-condition.json').read_text())['full_condition_sha256'])
(out/'physical-parent-full-condition.json').write_text(json.dumps(parent,indent=2))
sensor=json.loads((old/'sensor-contract.json').read_text())
old_sensor_sha=hashlib.sha256((old/'sensor-contract.json').read_bytes()).hexdigest()
sensor['physical_parent_full_condition_sha256']=physical
sensor['unchanged_camera_geometry_from_contract_sha256']=old_sensor_sha
(out/'sensor-contract.json').write_text(json.dumps(sensor,indent=2))
bank=R.parent/'round9/preloaded-static-bank-v1/bank-attempt-2026101220/PRIVATE_RESET_BANK.pt'
cfg=json.loads((out/'scene-config.json').read_text())
entries=[]
for i in range(8):
    kind=i%4;strong=kind<2
    offset=[0.,0.,20e-6] if kind==0 else [150e-6,0.,20e-6] if kind==1 else [150e-6,0.,5e-6] if kind==2 else [0.,0.,0.]
    stratum=('airborne_loaded_contact','target_airborne_loaded_contact','target_release_exploration','source_contact_exploration')[kind]
    seed=2026111401+i
    entries.append(dict(episode_seed=seed,split='train',reset_group='margin2-random-v6-'+str(seed),
        action_standard_deviation=[.08,.08,.08,.08,.02] if strong else [.12,.12,.12,.12,.20],
        training_reset=dict(stratum=stratum,hand_offset_m=offset,equilibrium_bank=str(bank),
            initial_commanded_aperture_m=cfg['closed_aperture_m']-(2e-6 if strong else 0.))))
(out/'reset-catalogue.json').write_text(json.dumps(dict(schema='qawm-training-curriculum-margin2-v5',entries=entries),indent=2))
p=out/'reset_initialization.py';s=p.read_text()
s=s.replace("env.commanded_aperture_m = float(env.cfg.closed_aperture_m)",
            "env.commanded_aperture_m = float(spec.get('initial_commanded_aperture_m',env.cfg.closed_aperture_m))")
p.write_text(s)
p=out/'training_runner.py';s=p.read_text()
s=s.replace("if physical!='a029561d56524fa8c1d85ba27eda13ffeec05dc4b650356f64674167d7148da8'",
            "if physical!="+repr(physical))
s=s.replace('rng.normal(0.,.25,5)',"rng.normal(0.,np.asarray(entry['action_standard_deviation']),5)")
p.write_text(s)
protocol=dict(schema='qawm-contact-margin2-training-v6',training_ids=[e['episode_seed'] for e in entries],
    training_only=True,source_episodes=8,observations_per_episode=17,physical_condition_sha256=physical,
    random_policy='Seeded correlated zero-mean Gaussian, held four controls; fixed per-stratum covariance, no contact/state-based action selection',
    initial_preload='Declared initial actuator command and physically checked settling, no postsettle pose correction',
    original_tolerances_and_force_limits_preserved=True,modified_contact_generation_margin_m=2e-6,
    unchanged_friction_anchor_threshold_m=2.5e-6,unchanged_adhesion_range_m=.5e-6,
    declared_command_aperture_floor_m=50.508729e-6,
    command_domain_amendment='2um extra commanded preload within original physical joint stroke and30nN effort cap; actual fingers still obey native contacts, with no pose correction',
    unchanged_camera_geometry_from_contract_sha256=old_sensor_sha,
    separate_from_running_frozen_v3_dataset=True,formal_task_success_claimed=False,
    successful_action_demonstrations=False,all_failed_attempts_retained=True)
(out/'COLLECTION_PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
files={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*')
       if p.is_file() and p.name!='SOURCE_MANIFEST.json' and '__pycache__' not in p.parts}
(out/'SOURCE_MANIFEST.json').write_text(json.dumps(dict(files=files),indent=2))
launcher=(R/'operations/run_contact_collection_v4.sh').read_text().replace('contact-equilibrium-random-v4','contact-margin2-train-v6')
launcher=launcher.replace('2026111130 2026111131 2026111132',' '.join(str(e['episode_seed']) for e in entries))
(R/'operations/run_contact_margin2_v6.sh').write_text(launcher)
print(out)
