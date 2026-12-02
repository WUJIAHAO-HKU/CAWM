"""Freeze actual newer full-model/ablation weights while their training continues."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent;c=connection('10.103.9.37',50791)
try:
 code=r'''from pathlib import Path
import hashlib,json,shutil,torch,time
torch.set_num_threads(1);D=Path('/opt/qawm-contact/round11/full-task-fixed10-matched-v1')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
rows=[]
for variant in ['M0','A2']:
 source=D/'runs'/variant/'H1/checkpoint.pt';target=D/'exports'/variant/'H1-progress50'
 if (target/'EXPORT.json').exists():rows.append(read(target/'EXPORT.json'));continue
 target.mkdir(parents=True,exist_ok=True);temporary=target/'checkpoint.pending';shutil.copy2(source,temporary)
 p=torch.load(temporary,map_location='cpu',weights_only=True);counts=p['resume']['phase_updates']
 assert counts['H1']>=50 and counts['H5']==counts['H10']==0
 checkpoint=target/'checkpoint.pt';temporary.replace(checkpoint)
 e=dict(schema='qawm-fixed10-trained-progress-export-v1',variant_id=variant,H=1,
  checkpoint=dict(path=str(checkpoint),sha256=sha(checkpoint)),snapshot_sha256=sha(D/'SNAPSHOT10.json'),
  dataset_manifest_sha256=read(D/'DATA_READY.json')['manifests']['dataset']['sha256'],training_episodes=10,
  actual_new_data_phase_updates=counts,logical_parameters=p['training_protocol']['logical_parameters'],
  pretraining_lineage=read(D/'initializers'/variant/'INITIALIZATION.json'),
  full_native_condition_sha256=read(D/'SNAPSHOT10.json')['full_native_condition_sha256'],
  interim_training_progress=True,final_training_stage=False,
  scope='Prospective newer-development checkpoint; actual counters retained; no final test outcome used',epoch=time.time())
 (target/'EXPORT.json').write_text(json.dumps(e,indent=2));rows.append(e)
print(json.dumps(rows))'''
 rows=json.loads(execute(c,'/opt/qawm-contact/envs/train/bin/python -c '+shlex.quote(code),timeout=25))
 (H/'FIXED10_PROGRESS50_EXPORTS.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
 print(json.dumps([dict(variant=r['variant_id'],actual_updates=r['actual_new_data_phase_updates'],checkpoint=r['checkpoint']) for r in rows]))
finally:c.close()
