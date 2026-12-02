from pathlib import Path
import json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
D='/opt/qawm-contact/round11/full-task-fixed10-matched-v1'
c=connection('10.103.9.37',50791);s=c.open_sftp()
try:
 code=r'''from pathlib import Path
import hashlib,json,os,shutil,subprocess,time
B=Path('/opt/qawm-contact');D=Path(DEST);OLD=B/'round11/full-task-600Hz-snapshot9-stage1-v1';T=B/'round11/matched-contact-campaign-v5-visual-reference'
assert not D.exists();D.mkdir();(D/'label-source').mkdir()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
index=B/'round11/full-task-RGB-servo-dataset-v3/DATASET_INDEX.json';source=json.loads(index.read_text())
rows=sorted([e for e in source['episodes'] if e.get('eligible_for_training') and e.get('native_physics_hz')==600],key=lambda e:e['collection_ended_epoch'])[:10]
assert len(rows)==10 and all(e['split']=='train' and not e.get('development_reset_replay') for e in rows)
save(D/'SNAPSHOT10.json',dict(schema='qawm-fixed10-full-task-TRAIN-v1',episodes=rows,source_index_sha256=sha(index),
 source_native_hz=600,control_hz=10,no_further_data_additions=True,validation_development_and_test_excluded=True,epoch=time.time()))
for p in (OLD/'label-source').iterdir():
 if p.is_file():shutil.copy2(p,D/'label-source'/p.name)
shutil.copy2(OLD/'DECLARED_PHYSICAL_CONDITION.json',D/'DECLARED_PHYSICAL_CONDITION.json')
text=(OLD/'build_fulltask_snapshot9_training_data.py').read_text().replace('SNAPSHOT9.json','SNAPSHOT10.json').replace('nine-episode','ten-episode')
assert "training_episode_count=len(entries)" in text or "training_episode_count" in text
(D/'build_fixed10_training_data.py').write_text(text)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
proc=subprocess.Popen([str(B/'envs/train/bin/python'),'-u',str(D/'build_fixed10_training_data.py')],env=env,
 stdout=(D/'data-preparation.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(root=str(D),pid=proc.pid,episode_ids=[e['episode_id'] for e in rows],
 dual_RGB_observation_timestamps=sum(e['original_RGB_frames'] for e in rows),actions=sum(e['actual_actions'] for e in rows),
 fixed_training_episode_count=10,future_collection_not_required=True,epoch=time.time())
save(D/'DATA_PREPARATION_DEPLOY.json',v);print(json.dumps(v))
'''.replace('Path(DEST)','Path('+repr(D)+')')
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30));(H/'FIXED10_DATA_PREPARATION_DEPLOY.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
 for remote,name in [('/opt/qawm-contact/round6/formal-main-campaign-v1/ablation_variants.py','fixed10-ablation-variants.py')]:s.get(remote,str(H/name))
 query=r'''from pathlib import Path
import json
T=Path('/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference')
rows=[]
for p in (T/'runs').glob('*/seed0/*/checkpoint.pt'):
 q=p.parent/'status.json';v=json.loads(q.read_text()) if q.exists() else {}
 rows.append(dict(path=str(p),phase_updates=v.get('phase_updates'),complete=v.get('complete')))
print(json.dumps(rows))'''
 print(execute(c,'python3 -c '+shlex.quote(query),timeout=15))
finally:s.close();c.close()

c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 code=r'''from pathlib import Path
import json,os,signal,time
P=Path('/opt/data/private/qawm_assembly');R=P/'Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11';D=R/'full-task-60substep-cohort-v3-io-recovery'
q=Path('/proc/30613/cmdline');owned=[]
if q.exists() and str(D/'parallel_full_task_collection_owner.py').encode() in q.read_bytes().split(bytes([0])):
 owned.append(dict(pid=30613,cmd=q.read_bytes().replace(bytes([0]),b' ').decode()));os.kill(30613,signal.SIGTERM)
v=dict(schema='fixed10-user-priority-handoff-v1',reason='User freezes10 existing TRAIN trajectories and prioritizes learned-model SR/ablations',
 signalled_owned_actors=owned,all_recordings_preserved=True,stop_further_collection=True,epoch=time.time())
(D/'USER_FIXED10_HANDOFF.json').write_text(json.dumps(v,indent=2))
print(json.dumps(v))
'''
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
 R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
 for remote,name in [(R+'/registered-variant-native-factory-v2/package/diagnostic_policy.py','fixed10-reference-native-policy.py'),
  (R+'/M0-H5-contact-consistent-native-v1/run_diagnostic_episode.py','fixed10-reference-episode.py'),
  (R+'/M0-H5-success-priority-native-v1/plan.json','fixed10-reference-priority-plan.json'),
  (R+'/formal-nominal-final-reset-catalogue-v1/RESET_CONTRACT.json','fixed10-final-reset-contract.json')]:
  try:s.get(remote,str(H/name));print(json.dumps(dict(downloaded=name)))
  except OSError as e:print(json.dumps(dict(missing=remote,error=str(e))))
 query=r'''from pathlib import Path
import json
R=Path(ROOT)
roots=['M0-H5-success-priority-native-v1','M0-H5-contact-consistent-native-v1','formal-nominal-final-reset-catalogue-v1','formal-reserved-reset-catalogue-v1','M0-H5-full-task-recording-native-v1']
print(json.dumps({name:[p.name for p in (R/name).iterdir()] for name in roots}))'''.replace('Path(ROOT)','Path('+repr(R)+')')
 print(execute(c,'python3 -c '+shlex.quote(query),timeout=15))
finally:s.close();c.close()
