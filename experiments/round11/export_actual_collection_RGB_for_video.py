"""Export only actual TRAIN RGB/action samples for a faithful video replay."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
LOCAL=HERE/'collection-video-20261102';LOCAL.mkdir(exist_ok=True)
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 code=r'''from pathlib import Path
import hashlib,json,os,time
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np,torch
torch.set_num_threads(1)
R=Path(%r);out=R/'collection-video-export-20261102';out.mkdir(exist_ok=True)
jobs=[('contact-wide-aperture-train-v1',2026111902),('contact-motion-excitation-train-v1',2026112004)]
records=[]
for cohort,seed in jobs:
 root=R/cohort/'attempts'/str(seed);manifest=json.loads((root/'dataset/manifest.json').read_text())
 entry=manifest['episodes'][0];assert entry['split']=='train' and entry['episode_id']==str(seed)
 status=json.loads((root/'STATUS.json').read_text());assert status['status']=='complete' and status['actual_actions']==32 and status['committed_frames']==33
 shard=root/'dataset'/entry['shard'];digest=hashlib.sha256(shard.read_bytes()).hexdigest();assert digest==entry['sha256']
 data=torch.load(shard,map_location='cpu',weights_only=True);rgb=data['observations']['rgb'].numpy();actions=data['actions'].numpy()
 assert rgb.dtype==np.uint8 and tuple(rgb.shape)==(33,2,3,512,512) and actions.shape==(32,5)
 p=out/('actual-collection-'+str(seed)+'.npz');assert not p.exists();np.savez_compressed(p,rgb=rgb,actions=actions)
 record=dict(episode_id=seed,cohort=cohort,original_shard=str(shard),original_shard_sha256=digest,split='train',
  original_frames=33,actual_actions=32,control_hz=10,simulation_elapsed_s=3.2,
  cameras=['fixed_detail_global','wrist'],collection_policy=manifest['collection_policy'],
  actual_collection_status=status['status'],complete_successful_pick_place_claimed=False,
  exported_file=str(p),exported_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
  original_RGB_bytes_preserved=True,simulator_placement_or_new_rendering_used=False,new_GPU_jobs_started=0)
 records.append(record)
(out/'EXPORT.json').write_text(json.dumps(dict(schema='qawm-original-TRAIN-RGB-video-export-v1',episodes=records,epoch=time.time()),indent=2))
print(json.dumps(records))
'''%R
 records=json.loads(execute(c,"env CUDA_VISIBLE_DEVICES='' /opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -c "+shlex.quote(code),timeout=60))
 for record in records:
  path=LOCAL/Path(record['exported_file']).name;s.get(record['exported_file'],str(path))
  assert hashlib.sha256(path.read_bytes()).hexdigest()==record['exported_sha256']
 (LOCAL/'sources.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
 print(json.dumps(dict(local=str(LOCAL),episodes=[v['episode_id'] for v in records],source_frames_preserved=True)))
finally:s.close();c.close()
