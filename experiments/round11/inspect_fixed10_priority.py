from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
for host,port,kind in [('10.103.9.37',50791,'a100'),('219.223.181.7',25118,'native')]:
 c=connection(host,port)
 try:
  code=r'''from pathlib import Path
import json,time
kind=KIND
def read(p):
 try:return json.loads(Path(p).read_text())
 except Exception as e:return {'read_error':repr(e)}
result={'kind':kind,'epoch':time.time()}
if kind=='a100':
 B=Path('/opt/qawm-contact/round11');D=B/'full-task-600Hz-snapshot9-stage1-v1';T=B/'matched-contact-campaign-v5-visual-reference'
 result['snapshot9_training']=read(D/'TRAINING_STATUS.json')
 result['snapshot9_live']=read(D/'runs/H1/status.json')
 result['snap9_ids']=[x['episode_id'] for x in read(D/'SNAPSHOT9.json')['episodes']]
 index=read(B/'full-task-RGB-servo-dataset-v3/DATASET_INDEX.json')
 result['train600']=[{k:e.get(k) for k in ['episode_id','collection_ended_epoch','actual_actions','original_RGB_frames','public_shard']} for e in index['episodes'] if e.get('eligible_for_training') and e.get('native_physics_hz')==600]
 result['old_training']={str(p.relative_to(T)):read(p) for p in (T/'runs').glob('*/seed0/H10/status.json')}
 result['campaign_dirs']=[p.name for p in B.iterdir() if p.is_dir() and ('campaign' in p.name or 'formal' in p.name)]
else:
 R=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11')
 D=R/'full-task-60substep-cohort-v3-io-recovery'
 result['collector']=read(D/'STATUS.json')
 result['worker_controls']={str(p.parent.name):read(p) for p in D.glob('worker*/STATUS.json')}
 result['latest_native_dirs']=sorted([dict(name=p.name,mtime=p.stat().st_mtime) for p in R.iterdir() if p.is_dir()],key=lambda x:x['mtime'])[-22:]
 result['owner_source']=(D/'parallel_full_task_collection_owner.py').read_text()
 result['reference_plan']=read(R/'registered-variant-native-factory-v2/base-plan.json')
result['owned_processes']=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  raw=(p/'cmdline').read_bytes();args=raw.replace(bytes([0]),b' ').decode(errors='replace')
  if ('python' in args or 'bash -lc' in args) and ('qawm-contact/round11/' in args or 'campaign-20261029-v2/round11/' in args):result['owned_processes'].append(dict(pid=int(p.name),cmd=args))
 except OSError:pass
print(json.dumps(result))
'''.replace('kind=KIND','kind='+repr(kind))
  value=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=35))
  (H/('FIXED10_PREFLIGHT_'+kind.upper()+'.json')).write_text(json.dumps(value,indent=2),encoding='utf-8')
  if kind=='native':
   value['owner_source']='Saved locally';value['reference_plan']={k:v for k,v in value['reference_plan'].items() if k in ['budget','split','episode_seeds','control_hz','steps','physics','checkpoint','package','reset_catalogue','reset_contract']}
  else:
   value['snapshot9_training']={k:v for k,v in value['snapshot9_training'].items() if k not in ['child_status','child_command']}
   value['old_training']={k:{f:v.get(f) for f in ['pid','phase','phase_updates','actual_optimizer_updates_this_block','complete','elapsed_s']} for k,v in value['old_training'].items()}
   value['snapshot9_live']={k:v for k,v in value['snapshot9_live'].items() if k in ['pid','phase','phase_updates','actual_optimizer_updates_this_block','complete','elapsed_s','error']}
  print(json.dumps(value))
 finally:c.close()
