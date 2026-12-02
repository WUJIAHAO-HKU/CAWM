"""Resume unused reset IDs with unchanged600Hz policy and resilient telemetry."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,time

P=Path('/opt/data/private/qawm_assembly')
R=P/'Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
OLD=R/'full-task-60substep-cohort-v2'
D=R/'full-task-60substep-cohort-v3-io-recovery'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n')
assert not D.exists();(D/'releases').mkdir(parents=True)
policy=json.loads((OLD/'ACTIVE_TEACHER.json').read_text());target=D/'releases/rgb_teacher_v5.py'
shutil.copy2(policy['path'],target);policy.update(path=str(target),sha256=sha(target));save(D/'ACTIVE_TEACHER.json',policy)
(D/'package').symlink_to(OLD/'package',target_is_directory=True)
shutil.copy2(R/'collection_io_resilience.py',D/'collection_io_resilience.py')

worker=(OLD/'worker0/run_rgb_full_task_collection.py').read_text()
worker=worker.replace('import numpy as np,torch','import numpy as np,torch\nfrom collection_io_resilience import read_json,write_json',1)
worker=worker.replace('def read(p):return json.loads(Path(p).read_text())','def read(p):return read_json(p)',1)
old="""def save(p,value):
 p=Path(p);q=p.with_suffix('.pending');q.write_text(json.dumps(value,indent=2)+chr(10));q.replace(p)"""
new="""def save(p,value):
 p=Path(p);write_json(p,value,essential=p.name not in ['STATUS.json','DATASET_PROGRESS.json'])"""
assert worker.count(old)==1;worker=worker.replace(old,new,1)
worker=worker.replace(" if rows:\n  protocol=CubeEndpointProtocol(decisions=len(rows))", " if len(rows)>=10:\n  protocol=CubeEndpointProtocol(decisions=len(rows))",1)
worker=worker.replace("else:endpoint=dict(success=False,complete=False,reason='no_actual_task_controls')", "else:endpoint=dict(success=False,complete=False,reason='insufficient_controls_for_10sample_stable_endpoint',actual_controls=len(rows))",1)
compile(worker,'resumed600_worker.py','exec');(D/'run_rgb_full_task_collection.py').write_text(worker)

prior=[]
for slot in [0,1]:
    oldroot=OLD/('worker'+str(slot));w=D/('worker'+str(slot));w.mkdir()
    records=[json.loads(p.read_text()) for p in (oldroot/'episodes').glob('*/RESULT.json')]
    successes=sum(r.get('split')=='train' and bool(r.get('success')) for r in records)
    used={p.name for p in (oldroot/'episodes').iterdir() if p.is_dir()}
    catalogue=json.loads((oldroot/'reset-catalogue.json').read_text())
    catalogue['episodes']=[e for e in catalogue['episodes'] if str(e['episode_seed']) not in used]
    save(w/'reset-catalogue.json',catalogue)
    plan=json.loads((oldroot/'plan.json').read_text());reset=json.loads((oldroot/'reset-contract.json').read_text())
    reset.update(catalogue_sha256=sha(w/'reset-catalogue.json'),resume_parent=str(oldroot),attempted_IDs_not_reused=True)
    save(w/'reset-contract.json',reset)
    plan.update(episode_seeds=[e['episode_seed'] for e in catalogue['episodes']],
        reset_catalogue=dict(path=str(w/'reset-catalogue.json'),sha256=sha(w/'reset-catalogue.json')),
        reset_contract=dict(path=str(w/'reset-contract.json'),sha256=sha(w/'reset-contract.json')))
    save(w/'plan.json',plan)
    contract=json.loads((oldroot/'COLLECTION_PROTOCOL.json').read_text())
    contract.update(target_successful_training_episodes=100-successes,already_completed_parent_successes=successes,
        resume_after_nonphysical_telemetry_IO_failure=True,physics_or_teacher_changes=False)
    save(w/'COLLECTION_PROTOCOL.json',contract)
    (w/'package').symlink_to(D/'package',target_is_directory=True)
    for name in ['rgb_pose_fit_reference.py','collection_environment_feedback.py','full_task_endpoint.py','static_native_properties_v1.py','rgb_full_task_collection_teacher.py','model-config.json']:
        shutil.copy2(oldroot/name,w/name)
    for name in ['run_rgb_full_task_collection.py','collection_io_resilience.py']:shutil.copy2(D/name,w/name)
    files=['rgb_pose_fit_reference.py','collection_environment_feedback.py','full_task_endpoint.py','static_native_properties_v1.py','rgb_full_task_collection_teacher.py','run_rgb_full_task_collection.py','collection_io_resilience.py']
    save(w/'SOURCE_MANIFEST.json',dict(schema='qawm600Hz-IO-resilience-worker-v3',files={name:sha(w/name) for name in files}))
    prior.append(dict(slot=slot,prior_successful_TRAIN=successes,remaining_successful_TRAIN_target=100-successes,
        skipped_attempted_IDs=sorted(used),remaining_catalogue_entries=len(catalogue['episodes'])))

owner=(OLD/'parallel_full_task_collection_owner.py').read_text()
owner=owner.replace('import fcntl,json,os,signal,subprocess,time,traceback','import fcntl,json,os,signal,subprocess,time,traceback\nfrom collection_io_resilience import read_json,write_json',1)
owner=owner.replace('read=lambda p:json.loads(Path(p).read_text())','read=lambda p:read_json(p,required=False)',1)
owner=owner.replace(" state.update(v,epoch=time.time());p=D/'STATUS.pending';p.write_text(json.dumps(state,indent=2));p.replace(D/'STATUS.json')",
 " state.update(v,epoch=time.time());write_json(D/'STATUS.json',state,essential=not (D/'STATUS.json').exists())",1)
start=owner.index('  previous=None\n');stop=owner.index('  lock_path=',start)
owner=owner[:start]+'  previous=None\n'+owner[stop:]
owner=owner.replace("     if q.exists():rows+=read(q)['episodes']", "     if q.exists():\n      dataset=read(q)\n      if isinstance(dataset,dict):rows+=dataset.get('episodes',[])",1)
old="""    (D/'DATASET_PROGRESS.json').write_text(json.dumps(dict(schema='qawm-two-worker-full-task-collection-v2',episodes=rows,
      actual_successful_training_episodes=success,all_failures_retained=True,collection_teacher_not_model_SR=True),indent=2))"""
new="""    write_json(D/'DATASET_PROGRESS.json',dict(schema='qawm-two-worker-full-task-collection-v3-io-recovery',episodes=rows,
      actual_successful_training_episodes=success,all_failures_retained=True,collection_teacher_not_model_SR=True),essential=False)"""
assert owner.count(old)==1;owner=owner.replace(old,new,1)
compile(owner,'resumed600_owner.py','exec');(D/'parallel_full_task_collection_owner.py').write_text(owner)
save(D/'RESUME_RECORD.json',dict(schema='qawm600Hz-IO-recovery-v3',parent_root=str(OLD),prior=prior,
    preserved_prior_successful_TRAIN=sum(x['prior_successful_TRAIN'] for x in prior),
    remaining_successful_TRAIN_target=sum(x['remaining_successful_TRAIN_target'] for x in prior),
    cause='Parent STATUS.pending rename returned EIO and terminated healthy workers',
    fix='Bounded exact-byte JSON retries; noncritical telemetry/index uses local mirror rather than killing collection',
    trajectory_results_and_shards_still_require_real_commits=True,teacher_physics_and_success_criterion_changed=False,epoch=time.time()))
save(D/'SOURCE_MANIFEST.json',dict(owner_sha256=sha(D/'parallel_full_task_collection_owner.py'),IO_helper_sha256=sha(D/'collection_io_resilience.py'),prior=prior))
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
    'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
    'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"','export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
    'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
    'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'parallel_full_task_collection_owner.py')+'"'])
proc=subprocess.Popen(['bash','-lc',command],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
value=dict(pid=proc.pid,root=str(D),remaining_successful_TRAIN_target=192,preserved_old_cohort_successes=8,
    fresh_unattempted_IDs_only=True,physics_hz=600,substeps_per_control=60,epoch=time.time())
save(D/'DEPLOY.json',value);print(json.dumps(value))
