"""Freeze9 complete600Hz TRAIN episodes and start their RGB-only preparation."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute,copy
HERE=Path(__file__).resolve().parent
ROOT='/opt/qawm-contact/round11/full-task-600Hz-snapshot9-stage1-v1'
N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
c=connection('10.103.9.37',50791);native=connection('219.223.181.7',25118);s=c.open_sftp();ns=native.open_sftp()
try:
 mkdir(s,ROOT+'/label-source')
 for name in ['build_fulltask_snapshot9_training_data.py','rgb_marker_reference.py']:
  dest=ROOT+('/label-source/' if name=='rgb_marker_reference.py' else '/')+name;s.put(str(HERE/name),dest)
 copy(ns,s,N+'/full-task-RGB-servo-cohort-v3/releases/rgb_teacher_v5.py',ROOT+'/label-source/rgb_teacher_reference.py')
 copy(ns,s,N+'/full-task-RGB-servo-cohort-v3/rgb_pose_fit_reference.py',ROOT+'/label-source/rgb_pose_fit_reference.py')
 copy(ns,s,N+'/full-task-60substep-data-v1/DECLARED_PHYSICAL_CONDITION.json',ROOT+'/DECLARED_PHYSICAL_CONDITION.json')
 code=r'''from pathlib import Path
import hashlib,json,os,signal,shutil,subprocess,time
import torch
torch.set_num_threads(1)
D=Path(DEST);T=Path('/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference');B=Path('/opt/qawm-contact')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
assert not (D/'PREPARATION_DEPLOY.json').exists()
index=B/'round11/full-task-RGB-servo-dataset-v3/DATASET_INDEX.json';source=json.loads(index.read_text())
rows=sorted([e for e in source['episodes'] if e.get('eligible_for_training') and e.get('native_physics_hz')==600],key=lambda e:e['collection_ended_epoch'])[:9]
assert len(rows)==9 and all(e['split']=='train' and e['episode_id']!='202611030001' for e in rows)
condition=json.loads((D/'DECLARED_PHYSICAL_CONDITION.json').read_text())
save(D/'SNAPSHOT9.json',dict(schema='qawm-fixed9-full-task-TRAIN-v1',episodes=rows,full_native_condition_sha256=condition['condition_sha256'],
 source_index_sha256=sha(index),source_native_hz=600,control_hz=10,teacher_or_simulator_pose_not_model_input=True,
 ground_truth_contact_or_pose_training_labels=False,validation_development_4000Hz_and_test_excluded=True,
 subsequent_collection_does_not_mutate_this_snapshot=True,epoch=time.time()))
for src,dest in [(B/'round7/online-rgb-support-cadclip-v5/declared-robot-colliders.json',D/'label-source/declared-robot-colliders.json'),
 (B/'round9/contact-rich-local-fit-v2/generate_weak_events.py',D/'label-source/rgb_event_reference.py')]:shutil.copy2(src,dest)
checkpoint=T/'runs/M0/seed0/H10/checkpoint.pt';warm=D/'initial-full-M0-checkpoint.pt';shutil.copyfile(checkpoint,warm)
p=torch.load(warm,map_location='cpu',weights_only=True)
assert p['architecture']=='qawm-contact-full-neural-visual-graph-state-v5' and p['training_protocol']['variant_id']=='M0'
save(D/'INITIALIZATION.json',dict(initial_checkpoint=str(warm),sha256=sha(warm),source_checkpoint=str(checkpoint),
 architecture=p['architecture'],prior_actual_phase_updates=p['resume']['phase_updates'],
 initialization='Strict full-model weights-only transfer; new optimizer and new-data counters start at0; all model parameters remain trainable',
 old_training_data_scope='Local short trajectories, retained as pretraining lineage',source_model_manifest_sha256=p['training_protocol']['model_source_manifest_sha256']))
owned=[]
for pid in [516056,534655]:
 q=Path('/proc')/str(pid)/'cmdline'
 if q.exists():
  argv=q.read_bytes().split(bytes([0]));valid=(pid==516056 and str(T/'matched_experiment_owner_v13_exact_graph.py').encode() in argv and b'M0' in argv) or (pid==534655 and str(T/'runs/M0/seed0/H10').encode() in argv)
  if valid:owned.append(dict(pid=pid,argv=[x.decode(errors='replace') for x in argv if x]));os.kill(pid,signal.SIGTERM)
save(D/'OLD_M0_PRIORITY_HANDOFF.json',dict(owned_actors=owned,old_checkpoint_preserved=True,new_data_priority=True,A2_interrupted=False,epoch=time.time()))
for actor in owned:
 pid=actor['pid'];deadline=time.time()+15
 while time.time()<deadline and (Path('/proc')/str(pid)/'cmdline').exists():time.sleep(.2)
 q=Path('/proc')/str(pid)/'cmdline'
 if q.exists() and any(x.startswith(str(T).encode()+b'/') for x in q.read_bytes().split(bytes([0]))):os.kill(pid,signal.SIGKILL)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
proc=subprocess.Popen([str(B/'envs/train/bin/python'),'-u',str(D/'build_fulltask_snapshot9_training_data.py')],env=env,
 stdout=(D/'data-preparation.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=proc.pid,root=str(D),frozen_complete_TRAIN_episodes=[r['episode_id'] for r in rows],
 native_hz=600,CPU_label_preparation_started=True,initial_checkpoint_sha256=sha(warm),all_learned_modules_retained=True,
 new_data_training_updates=0,epoch=time.time());save(D/'PREPARATION_DEPLOY.json',v);print(json.dumps(v))
'''.replace('Path(DEST)','Path('+repr(ROOT)+')')
 value=json.loads(execute(c,"env CUDA_VISIBLE_DEVICES='' /opt/qawm-contact/envs/train/bin/python -c "+shlex.quote(code),timeout=60))
 (HERE/'FULLTASK_SNAPSHOT9_PREPARATION_DEPLOY.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps(value))
finally:s.close();ns.close();c.close();native.close()
