"""Freeze the actual formal campaign seed IDs before any held-out outcomes.

The previous nearby development reset catalogue remains unchanged. This only
instantiates the already declared distribution on the formal reserved IDs.
It starts no simulator, training, action selection or final-test execution.
"""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
T='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference/phase-H10/campaign'
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/formal-reserved-reset-catalogue-v1'

def main():
 a=connection('10.103.9.37',50791);n=connection('219.223.181.7',25118);s=a.open_sftp();d=n.open_sftp()
 try:
  data={}
  for name in ['training_protocol.json','evaluation_protocol.json','contract-manifest.json']:
   with s.open(T+'/'+name,'rb') as f:data[name]=f.read()
  code="from pathlib import Path;p=Path("+repr(D)+");assert not p.exists();p.mkdir();print('prepared')"
  execute(n,'python3 -c '+shlex.quote(code),timeout=30)
  for name,raw in data.items():
   with d.open(D+'/'+name,'wb') as f:f.write(raw)
  code=r'''from pathlib import Path
import datetime,hashlib,json,numpy as np
R=Path(%r);D=Path(%r)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
train=json.loads((D/'training_protocol.json').read_text())['data'];evaluation=json.loads((D/'evaluation_protocol.json').read_text())
plan=json.loads((R/'A2-H5-native-development-v1/plan.json').read_text())
old=json.loads(Path(plan['reset_contract']['path']).read_text())
groups={'validation':list(map(int,train['validation_reserved'])),
        'prediction_test':list(map(int,train['prediction_test_reserved'])),
        'final_closed_loop':list(map(int,train['final_closed_loop_seeds']))}
assert {k:len(v) for k,v in groups.items()}==dict(validation=4,prediction_test=8,final_closed_loop=128)
all_ids=[seed for seeds in groups.values() for seed in seeds]
assert len(set(all_ids))==140
assert not set(all_ids)&set(map(int,train['training']))
assert not set(all_ids)&set(map(int,train['development_only']))
assert not set(all_ids)&{202610711,202610712,202610713,202610714,202610901,202610902}
seen=[]
for pattern in ['*/attempts/*/STATUS.json','*/seed*/status.json','*/episodes/*/STATUS.json']:
 for path in R.glob(pattern):
  name=path.parent.name;key=name[4:] if name.startswith('seed') else name
  if key.isdigit() and int(key) in all_ids:seen.append(str(path))
assert not seen,'Reserved IDs already have observed outcomes:'+str(seen)
dist=old['distributions'];entries=[]
for split,seeds in groups.items():
 for seed in seeds:
  rng=np.random.Generator(np.random.PCG64(seed))
  obj=rng.uniform(*dist['object_offset_xy_m'],size=2)
  hand_xy=rng.uniform(*dist['relative_hand_xy_m'],size=2)
  hand_z=float(rng.uniform(*dist['hand_z_offset_m']))
  aperture=float(rng.uniform(*dist['aperture_m']))
  entries.append(dict(split=split,episode_seed=seed,reset_kwargs=dict(object_offset_xy_m=obj.tolist(),
    hand_offset_m=[*hand_xy.tolist(),hand_z],aperture_m=aperture)))
catalogue=dict(schema='qawm-formal-reserved-reset-catalogue-v1',entries=entries,
 source_training_protocol_sha256=sha(D/'training_protocol.json'),outcomes_seen_before_freeze=False,
 literal_values_authoritative=True,same_catalogue_for_all_models_precisions_and_fitting_seeds=True)
(D/'reset-catalogue.json').write_text(json.dumps(catalogue,indent=2)+'\n')
contract=dict(old)
contract.update(schema='qawm-formal-reserved-reset-contract-v1',
 created_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
 parent_reset_contract_sha256=sha(plan['reset_contract']['path']),parent_native_catalogue_sha256=plan['reset_catalogue']['sha256'],
 source_training_protocol_sha256=sha(D/'training_protocol.json'),source_evaluation_protocol_sha256=sha(D/'evaluation_protocol.json'),
 frozen_float_training_campaign_sha256=sha(D/'contract-manifest.json'),source_training_host='A100:10.103.9.37:50791',
 scope='Formal reserved validation/prediction/final reset IDs. Nearby ungrasped starts with the unchanged declared physical/camera condition. No claim to nominal300um approach or geometry variation.',
 catalogue_file='reset-catalogue.json',catalogue_sha256=sha(D/'reset-catalogue.json'),
 counts={k:len(v) for k,v in groups.items()},seed_groups=groups,numpy_version=np.__version__,
 outcomes_seen_before_freeze=False,reset_outcomes_consulted=False,
 validation_use='Validation only for preregistered qualification/configuration/checkpoint choices; never formal training.',
 prediction_test_use='Untouched prediction test; unknown visual event labels remain unknown.',
 final_test_execution='128 assigned episodes per actual frozen checkpoint, after selection. No training/calibration/selection on these outcomes.',
 invalid_or_invisible_resets='Retain original failures in assigned denominators; no rejection resampling or best-attempt selection.',
 unchanged_evaluation='300controls,last10stable,unchanged task endpoint and all400nativeQA ticks/control; actual budgets recorded per method.',
 excluded_groups='Every original train/development ID and all old inspected nearby pilots; no old namespace is relabelled as fresh.',
 fixed_controls_per_episode=evaluation['fixed_controls_per_episode'],stable_tail_controls=evaluation['stable_tail_controls'])
(D/'reset-contract.json').write_text(json.dumps(contract,indent=2)+'\n')
# Validate the exact native bridge row-lookup interface without importing SDK.
for entry in entries:
 split='final_test' if entry['split']=='final_closed_loop' else entry['split']
 expected='final_closed_loop' if split=='final_test' else split
 matches=[row for row in entries if row['episode_seed']==entry['episode_seed']]
 assert len(matches)==1 and matches[0]['split']==expected
 assert set(entry['reset_kwargs'])=={'hand_offset_m','aperture_m','object_offset_xy_m'}
assert contract['camera_condition_sha256']==plan['sensor_contract']['sha256']
manifest=dict(phase='formal_reserved_literals_frozen_before_outcomes',
 files={p.name:sha(p) for p in D.iterdir() if p.is_file()},groups={k:len(v) for k,v in groups.items()},
 native_bridge_row_interface_checked=140,geometry_or_sensor_condition_changed=False,
 training_or_test_executed=False,SDK_started=False,source_training_protocol_sha256=sha(D/'training_protocol.json'))
(D/'READY.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest))
'''%(R,D)
  result=json.loads(execute(n,'python3 -c '+shlex.quote(code),timeout=45))
  result['native_root']=D
  local=dict(result,source_files={name:hashlib.sha256(raw).hexdigest() for name,raw in data.items()})
  (HERE/'FORMAL_TASK2_RESERVED_RESETS_READY.json').write_text(json.dumps(local,indent=2),encoding='utf-8')
  print(json.dumps(dict(native_root=D,phase=result['phase'],groups=result['groups'],SDK_started=False)))
 finally:s.close();d.close();a.close();n.close()

if __name__=='__main__':main()
