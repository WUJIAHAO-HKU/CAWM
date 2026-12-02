"""Instantiate128nominal, ungrasped final resets before their task outcomes."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
T='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference/phase-H10/campaign'
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/formal-nominal-final-reset-catalogue-v1'

def main():
 a=connection('10.103.9.37',50791);n=connection('219.223.181.7',25118);s=a.open_sftp();d=n.open_sftp()
 try:
  files={}
  for name in ['training_protocol.json','evaluation_protocol.json','contract-manifest.json']:
   with s.open(T+'/'+name,'rb') as f:files[name]=f.read()
  execute(n,'python3 -c '+shlex.quote("from pathlib import Path;p=Path("+repr(D)+");assert not p.exists();p.mkdir();print('prepared')"),timeout=30)
  for name,raw in files.items():
   with d.open(D+'/'+name,'wb') as f:f.write(raw)
  code=r'''from pathlib import Path
import datetime,hashlib,json,numpy as np
R=Path(%r);D=Path(%r);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
training=json.loads((D/'training_protocol.json').read_text());data=training['data']
evaluation=json.loads((D/'evaluation_protocol.json').read_text())
assert training['seeds']==[0,1,2] and evaluation['closed_loop_episodes_per_checkpoint']==128
seeds=list(map(int,data['final_closed_loop_seeds']));assert len(seeds)==len(set(seeds))==128
assert not set(seeds)&set(map(int,data['training']+data['validation_reserved']+data['prediction_test_reserved']+data['development_only']))
independent=R/'independent-margin2-cohort-v1';collection=json.loads((independent/'COLLECTION_PROTOCOL.json').read_text())
assert collection['nominal_final_SR_seeds']==seeds and collection['nominal_final_SR_collected'] is False
for pattern in ['*/attempts/*/STATUS.json','*/seed*/status.json','*/episodes/*/STATUS.json']:
 for path in R.glob(pattern):
  name=path.parent.name;key=name[4:] if name.startswith('seed') else name
  assert not (key.isdigit() and int(key) in seeds),'Final seed already has an outcome:'+str(path)
plan=json.loads((R/'A2-H5-native-development-v1/plan.json').read_text())
scene=Path(plan['native_scene']['path'])/'source/contact_physics_v1/arm_environment.py'
assert 'offset=np.array([0.,0.,300e-6]) if hand_offset_m is None' in scene.read_text()
dist=dict(object_offset_xy_m=[-15e-6,15e-6],relative_hand_xy_m=[-10e-6,10e-6],
          hand_z_offset_m=[250e-6,350e-6],aperture_m=[120e-6,180e-6])
entries=[]
for seed in seeds:
 rng=np.random.Generator(np.random.PCG64(seed))
 obj=rng.uniform(*dist['object_offset_xy_m'],size=2);xy=rng.uniform(*dist['relative_hand_xy_m'],size=2)
 z=float(rng.uniform(*dist['hand_z_offset_m']));opening=float(rng.uniform(*dist['aperture_m']))
 entries.append(dict(split='final_closed_loop',episode_seed=seed,
  reset_kwargs=dict(object_offset_xy_m=obj.tolist(),hand_offset_m=[*xy.tolist(),z],aperture_m=opening)))
catalogue=dict(schema='qawm-formal-nominal-final-reset-catalogue-v1',entries=entries,
 source_training_protocol_sha256=sha(D/'training_protocol.json'),outcomes_seen_before_freeze=False)
(D/'reset-catalogue.json').write_text(json.dumps(catalogue,indent=2)+'\n')
contract=dict(schema='qawm-formal-nominal-final-reset-contract-v1',
 created_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
 parent_campaign_manifest_sha256=sha(D/'contract-manifest.json'),
 source_training_protocol_sha256=sha(D/'training_protocol.json'),source_evaluation_protocol_sha256=sha(D/'evaluation_protocol.json'),
 frozen_existing_prediction_collection_protocol=dict(path=str(independent/'COLLECTION_PROTOCOL.json'),sha256=sha(independent/'COLLECTION_PROTOCOL.json')),
 camera_condition_sha256=plan['sensor_contract']['sha256'],physical_parent_full_condition_sha256=plan['full_native_condition_sha256'],
 source_nominal_reset_implementation=dict(path=str(scene),sha256=sha(scene)),
 catalogue_file='reset-catalogue.json',catalogue_sha256=sha(D/'reset-catalogue.json'),
 scope='Full ungrasped pick-move-place-release-retreat from nominal300um approach with preregistered reset variation.',
 counts=dict(final_closed_loop=128),checkpoint_fitting_seeds=[0,1,2],distributions=dist,
 nominal_reference_hand_z_offset_m=300e-6,
 generation='numpy Generator(PCG64(episode_seed)); objectXY2,relative handXY2,handZ,opening. Stored literals are authoritative.',
 reset_distribution_choice='Frozen before any final outcome; nominal250-350um approach is separate from nearby20-80um developer starts and held-contact prediction resets.',
 cube_initial_orientation='identity,unchanged reset API',target_region='unchanged fixed RGB marker,150um relocation',
 object_offset_semantics='source object and hand base translated together; extra relative hand offsets then applied',
 same_catalogue_for_all_methods_and_fitting_seeds=True,held_initialization_allowed=False,scripted_approach_or_grasp_allowed=False,
 validation_and_prediction='Existing independent contact/held strata retain their original IDs, source and purpose; they are not full-task SR.',
 final_execution='Only after trained checkpoints and all precision/search/configuration choices are frozen. No final-outcome training, calibration or model selection.',
 invalid_or_invisible_resets='Retain assigned failures and reasons; no rejection resampling or best-attempt selection.',
 first_attempt_per_assigned_model_seed='Preserve all failures and restarts; never select a later successful retry as the original result.',
 native_bridge_split_mapping='plan.split final_test -> catalogue.split final_closed_loop',
 controls_per_episode=300,stable_tail_controls=10,physics_hz=4000,control_hz=10,
 outcomes_seen_before_freeze=False,SDK_started=False,test_executed=False,numpy_version=np.__version__)
(D/'reset-contract.json').write_text(json.dumps(contract,indent=2)+'\n')
for entry in entries:
 assert entry['split']=='final_closed_loop' and set(entry['reset_kwargs'])=={'object_offset_xy_m','hand_offset_m','aperture_m'}
 assert entry['reset_kwargs']['hand_offset_m'][2]>=250e-6
 assert entry['reset_kwargs']['aperture_m']>=120e-6
ready=dict(phase='nominal_final128reset_literals_frozen_before_task_outcomes',
 files={p.name:sha(p) for p in D.iterdir() if p.is_file()},final_episode_count=128,
 native_bridge_row_schema_checked=128,held_or_nearby_developer_starts_reused=False,
 actual_initial_physical_QA_not_yet_executed=True,SDK_started=False,training_or_test_started=False)
(D/'READY.json').write_text(json.dumps(ready,indent=2));print(json.dumps(ready))
'''%(R,D)
  result=json.loads(execute(n,'python3 -c '+shlex.quote(code),timeout=45));result['native_root']=D
  (HERE/'FORMAL_NOMINAL_TASK2_RESETS_READY.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
  # Preserve the refused earlier proposal. It produced no catalogue or outcome.
  refused=R+'/formal-reserved-reset-catalogue-v1'
  note=dict(phase='initial_reset_conversion_not_admitted',
    reason='Validation/prediction acquisition already exists and uses declared held/contact reset strata. The nearby developer reset distribution must not replace nominal full-task final starts.',
    original_sources_preserved=True,cat_created=False,new_final_catalogue=D,training_or_test_executed=False)
  with d.open(refused+'/NOT_ADMITTED.json','w') as f:f.write(json.dumps(note,indent=2))
  print(json.dumps(dict(phase=result['phase'],final_episode_count=128,native_root=D,SDK_started=False)))
 finally:s.close();d.close();a.close();n.close()

if __name__=='__main__':main()
