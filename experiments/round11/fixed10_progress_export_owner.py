"""Freeze the first observed10-update checkpoint, without interrupting training."""
from pathlib import Path
import hashlib,json,os,shutil,time,traceback
D=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
done=set();deadline=time.time()+72*3600
while time.time()<deadline and len(done)<4:
 for variant in ['M0','A2','A3','A1']:
  if variant in done:continue
  source=D/'runs'/variant/'H1';status=source/'status.json'
  if not status.exists():continue
  v=read(status)
  if v.get('phase_updates',{}).get('H1',0)<10:continue
  target=D/'exports'/variant/'H1-progress10';target.mkdir(parents=True,exist_ok=True)
  checkpoint=target/'checkpoint.pt';temporary=target/'checkpoint.pending'
  shutil.copy2(source/'checkpoint.pt',temporary)
  import torch
  torch.set_num_threads(1);p=torch.load(temporary,map_location='cpu',weights_only=True)
  counts=p['resume']['phase_updates'];assert counts['H1']>=10 and counts['H5']==counts['H10']==0
  temporary.replace(checkpoint)
  e=dict(schema='qawm-fixed10-trained-progress-export-v1',variant_id=variant,H=1,
   checkpoint=dict(path=str(checkpoint),sha256=sha(checkpoint)),snapshot_sha256=sha(D/'SNAPSHOT10.json'),
   dataset_manifest_sha256=read(D/'DATA_READY.json')['manifests']['dataset']['sha256'],training_episodes=10,
   actual_new_data_phase_updates=counts,logical_parameters=p['training_protocol']['logical_parameters'],
   pretraining_lineage=read(D/'initializers'/variant/'INITIALIZATION.json'),
   full_native_condition_sha256=read(D/'SNAPSHOT10.json')['full_native_condition_sha256'],
   interim_training_progress=True,final_training_stage=False,
   scope='First observed >=10 actual full-batch updates, exported before any outcomes; final comparison still waits100/100/100',epoch=time.time())
  pending=target/'EXPORT.pending';pending.write_text(json.dumps(e,indent=2));pending.replace(target/'EXPORT.json');done.add(variant)
 (D/'PROGRESS_EXPORT_STATUS.json').write_text(json.dumps(dict(pid=os.getpid(),published=sorted(done),epoch=time.time()),indent=2));time.sleep(2)
