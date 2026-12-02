"""Create the predeclared independent prediction/qualification acquisitions."""
from pathlib import Path
import hashlib
import json
import py_compile
import shutil
import numpy as np

R=Path(__file__).resolve().parent.parent
BASE=R/'contact-margin2-train-v6'
NOMINAL=R/'nominal-margin2-train-v1'
OUT=R/'independent-margin2-cohort-v1'
OUT.mkdir(exist_ok=False)
for name in ['atomic_public_commit.py','unit_scale_audit.py','full_native_condition.py','phase_geometry_qa.py',
             'scene-config.json','sensor-contract.json','declared-native-proxy.json',
             'physical-parent-full-condition.json','declared-robot-colliders.json']:
    shutil.copy2(BASE/name,OUT/name)
for name in ['source','private_geometry']:
    shutil.copytree(BASE/name,OUT/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))

bank=R.parent/'round9/preloaded-static-bank-v1/bank-attempt-2026101220/PRIVATE_RESET_BANK.pt'
entries=[]
for split,seeds in [('validation',range(2026111501,2026111505)),('prediction_test',range(2026111601,2026111609))]:
    for i,seed in enumerate(seeds):
        rng=np.random.default_rng(seed);kind=i%4
        if kind==0:
            kwargs=dict(object_offset_xy_m=rng.uniform(-15e-6,15e-6,2).tolist(),
                hand_offset_m=[*rng.uniform(-10e-6,10e-6,2).tolist(),float(rng.uniform(20e-6,80e-6))],
                aperture_m=float(rng.uniform(80e-6,140e-6)))
            reset=dict(stratum='nominal_ungrasped',reset_kwargs=kwargs)
            std=[.2]*5
        else:
            offset=[float(rng.uniform(-5e-6,5e-6))+(150e-6 if kind>=2 else 0.),
                    float(rng.uniform(-5e-6,5e-6)),float(rng.uniform(18e-6,22e-6) if kind<3 else rng.uniform(4e-6,6e-6))]
            strong=kind<3
            reset=dict(stratum=('source_held_prediction','target_held_prediction','target_release_prediction')[kind-1],
                hand_offset_m=offset,equilibrium_bank=str(bank),
                initial_commanded_aperture_m=50.508729e-6 if strong else 52.508729e-6)
            std=[.08,.08,.08,.08,.02] if strong else [.12,.12,.12,.12,.2]
        entries.append(dict(episode_seed=seed,split=split,reset_group=split+'-margin2-'+str(seed),
            training_reset=reset,action_standard_deviation=std))
(OUT/'reset-catalogue.json').write_text(json.dumps(dict(schema='qawm-independent-prediction-reset-v1',entries=entries),indent=2))

held=(BASE/'reset_initialization.py').read_text()
held=held.replace('def initialize_training_reset(', 'def _held(')
assert "entry['split'] != 'train'" in held
held=held.replace("entry['split'] != 'train'","entry['split'] not in ('validation','prediction_test')")
held=held.replace('training_only=True','training_only=False, prediction_evaluation_only=True')
nominal=(NOMINAL/'reset_initialization.py').read_text()
nominal=nominal.replace('def initialize_training_reset(', 'def _nominal(')
assert "entry['split']!='train'" in nominal
nominal=nominal.replace("entry['split']!='train'","entry['split'] not in ('validation','prediction_test')")
nominal=nominal.replace('training_only=True','training_only=False,prediction_evaluation_only=True')
reset=held+'\n\n'+nominal+'''\n\ndef initialize_training_reset(env,entry,geometry,check_buffers,initial_audit,out):
    if entry['split'] not in ('validation','prediction_test'):
        raise ValueError('Reserved independent evaluation resets only')
    function=_nominal if entry['training_reset']['stratum']=='nominal_ungrasped' else _held
    return function(env,entry,geometry,check_buffers,initial_audit,out)
'''
(OUT/'reset_initialization.py').write_text(reset)

runner=(BASE/'training_runner.py').read_text()
replacements=[
    ('training_allowed=True','training_allowed=False'),
    ("if entry['split']!='train':raise ValueError('Independent new TRAIN curriculum only')",
     "if entry['split'] not in ('validation','prediction_test'):raise ValueError('Reserved independent prediction acquisition only')"),
    ('training_authorized=bool(failure is None and writer.next_step==16)','training_authorized=False'),
    ("allowed_training_stage='new_training_curriculum_only_if_whole_episode_clean'", "allowed_training_stage='none_reserved_evaluation'"),
    ('training_reset_catalogue_sha256=', 'evaluation_reset_catalogue_sha256=')]
for before,after in replacements:
    assert before in runner,before
    runner=runner.replace(before,after)
(OUT/'evaluation_collector.py').write_text(runner)

protocol=dict(schema='qawm-independent-margin2-prediction-v1',reserved_ids=[e['episode_seed'] for e in entries],
    training_ids=[],training_authorized=False,qualification_ids=list(range(2026111501,2026111505)),
    prediction_test_ids=list(range(2026111601,2026111609)),
    scope='Observed-history and H1/H5/H10 prediction qualification/test. Held resets do not count as nominal pick-place SR.',
    physical_condition_sha256='7ec8f4cefdb991423d0cd9cb6c3955edf2f9df72ff353f73d54e891c5abe67d0',
    shared_camera_and_material_parameters_with_training=True,
    all_literal_resets_frozen_before_predictions=True,all_assigned_failures_retained=True,
    no_resampling=True,random_exploration_only=True,private_truth_to_policy=False,
    nominal_final_SR_seeds=list(range(2026111701,2026111829)),nominal_final_SR_collected=False,
    prediction_outputs_not_inspected_before_checkpoint_and_configuration_freeze=True)
(OUT/'COLLECTION_PROTOCOL.json').write_text(json.dumps(protocol,indent=2))

ops=R/'operations'
targets=(ops/'prepare_contact_targets.py').read_text()
for before,after in [
    ("'safe-window-replay'","'evaluation-public-prefix'"),
    ('training_authorized=True','training_authorized=False'),
    ("allowed_training_stage='world_model_valid_random_transitions_only'","allowed_training_stage='none_reserved_evaluation'"),
    ("source.get('training_authorized') is not True","source.get('training_authorized') is not False"),
    ('public_training_shard=', 'public_evaluation_shard='),
    ("['training_ids']","['reserved_ids']"),
    ('TARGETS_READY.json','EVALUATION_TARGETS_READY.json')]:
    assert before in targets,before
    targets=targets.replace(before,after)
(ops/'prepare_independent_targets.py').write_text(targets)
for p in [OUT/'reset_initialization.py',OUT/'evaluation_collector.py',ops/'prepare_independent_targets.py']:
    py_compile.compile(str(p),doraise=True)
files={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*')
       if p.is_file() and '__pycache__' not in p.parts}
(OUT/'SOURCE_MANIFEST.json').write_text(json.dumps(dict(files=files),indent=2))
launcher=(ops/'run_nominal_margin2_v1.sh').read_text()
launcher=launcher.replace('nominal-margin2-train-v1','independent-margin2-cohort-v1')
launcher=launcher.replace('training_runner.py','evaluation_collector.py')
launcher=launcher.replace(' '.join(str(s) for s in range(2026111411,2026111415)),
                          ' '.join(str(e['episode_seed']) for e in entries))
(ops/'run_independent_margin2_v1.sh').write_text(launcher)
print(OUT)
