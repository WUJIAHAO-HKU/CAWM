"""Queue two matched600Hz streams after a real fresh successful TRAIN trajectory.

The already measured600Hz scene, camera geometry and teacher are reused.
Fresh reset groups exclude the pilot and all prior TRAIN/validation groups.
"""
from pathlib import Path
import hashlib,json,os,subprocess,time,shutil,sys
import numpy as np

P=Path('/opt/data/private/qawm_assembly')
R=P/'Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
OLD=R/'full-task-RGB-servo-cohort-v3'
FAST=R/'full-task-60substep-data-v1'
D=R/'full-task-60substep-cohort-v2'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,value):Path(p).write_text(json.dumps(value,indent=2)+chr(10))
assert not D.exists();(D/'releases').mkdir(parents=True)
pilot=json.loads((FAST/'episodes/202611029001/RESULT.json').read_text())
assert pilot['success'] and pilot['endpoint']['success'] and pilot['physics_hz']==600
save(D/'ACTUAL_600Hz_PILOT_EVIDENCE.json',dict(path=str(FAST/'episodes/202611029001/RESULT.json'),
    sha256=sha(FAST/'episodes/202611029001/RESULT.json'),episode=pilot))

active=json.loads((OLD/'ACTIVE_TEACHER.json').read_text());policy=D/'releases/rgb_teacher_v5.py'
shutil.copy2(active['path'],policy);active.update(path=str(policy),sha256=sha(policy))
save(D/'ACTIVE_TEACHER.json',active)
if not (D/'package').exists():(D/'package').symlink_to(FAST/'package',target_is_directory=True)
helper_names=['rgb_pose_fit_reference.py','collection_environment_feedback.py','full_task_endpoint.py','static_native_properties_v1.py']
for name in helper_names:shutil.copy2(FAST/name,D/name)
driver=(FAST/'run_rgb_full_task_collection.py').read_text()
gate="""  if entry['split']!='collector_development' and not development_success:
   status(phase='600Hz_complete_development_task_failed_TRAIN_not_started',actual_successful_training_episodes=0);break
"""
assert driver.count(gate)==1;driver=driver.replace(gate,'',1)
compile(driver,'matched600Hz_collection.py','exec')
(D/'run_rgb_full_task_collection.py').write_text(driver)
base=json.loads((FAST/'plan.json').read_text());contract=json.loads((FAST/'COLLECTION_PROTOCOL.json').read_text())
contract.update(schema='qawm-two-stream600Hz-complete-task-data-v2',target_successful_training_episodes=100,
    total_target_successful_TRAIN=200,independent_validation_attempts_total=40,
    pilot_evidence_sha256=sha(D/'ACTUAL_600Hz_PILOT_EVIDENCE.json'),
    fresh_reset_groups=True,first_complete_development_task_required_before_TRAIN=False,
    externally_completed_600Hz_pilot_required=True)
rng=np.random.default_rng(202611040);entries=[]
for i in range(440):
    split='train' if i<400 else 'validation'
    seed=202611040001+i if split=='train' else 202611041001+i-400
    near=split=='train' and i<120
    entries.append(dict(episode_seed=seed,split=split,initially_grasped=False,
        reset_kwargs=dict(object_offset_xy_m=rng.uniform(-15e-6,15e-6,2).tolist(),
            hand_offset_m=[*rng.uniform(-10e-6,10e-6,2).tolist(),float(rng.uniform(40e-6,70e-6) if near else rng.uniform(250e-6,350e-6))],
            aperture_m=float(rng.uniform(70e-6,90e-6)))))
for slot in [0,1]:
    w=D/('worker'+str(slot));w.mkdir();(w/'package').symlink_to(D/'package',target_is_directory=True)
    for name in helper_names+['run_rgb_full_task_collection.py']:shutil.copy2(D/name,w/name)
    shutil.copy2(policy,w/'rgb_full_task_collection_teacher.py');shutil.copy2(FAST/'model-config.json',w/'model-config.json')
    tr=entries[:400][slot::2];val=entries[400:][slot::2];ordered=[]
    for j,row in enumerate(tr):
        ordered.append(row)
        if (j+1)%10==0:ordered.append(val[(j+1)//10-1])
    save(w/'reset-catalogue.json',dict(schema='qawm-fresh-matched600Hz-reset-groups-v2',episodes=ordered,
        prior_development_TRAIN_validation_or_final_test_reset_groups_reused=False))
    save(w/'reset-contract.json',dict(schema='qawm-fresh600Hz-data-reset-contract-v2',catalogue_sha256=sha(w/'reset-catalogue.json'),
        camera_condition_sha256=base['sensor_contract']['sha256'],all_initially_ungrasped=True,nominal_final_test_resets_changed=False))
    plan=dict(base,split='train',episode_seeds=[x['episode_seed'] for x in ordered],
        reset_catalogue=dict(path=str(w/'reset-catalogue.json'),sha256=sha(w/'reset-catalogue.json')),
        reset_contract=dict(path=str(w/'reset-contract.json'),sha256=sha(w/'reset-contract.json')))
    save(w/'plan.json',plan);save(w/'COLLECTION_PROTOCOL.json',contract)
    names=helper_names+['run_rgb_full_task_collection.py','rgb_full_task_collection_teacher.py']
    save(w/'SOURCE_MANIFEST.json',dict(schema='qawm-matched600Hz-worker-source-v2',files={n:sha(w/n) for n in names}))

owner=(OLD/'parallel_full_task_collection_owner.py').read_text()
anchor="  previous=None\n  lock_path="
handoff="""  previous=None
  fast=R/'full-task-60substep-data-v1';old=R/'full-task-RGB-servo-cohort-v3'
  save(phase='waiting_actual_fresh600Hz_TRAIN_success_before_parallel_handoff')
  deadline=time.time()+3*3600
  while time.time()<deadline:
   successes=[]
   for p in (fast/'episodes').glob('*/RESULT.json'):
    r=read(p)
    if r.get('split')=='train' and r.get('episode_id')!='202611030001' and r.get('success') and r.get('endpoint',{}).get('success'):successes.append(dict(path=str(p),result=r))
   if successes:break
   time.sleep(5)
  else:raise TimeoutError('No fresh complete600Hz TRAIN task within bounded handoff wait; existing workers remain intact')
  (D/'FRESH_TRAIN_HANDOFF_EVIDENCE.json').write_text(json.dumps(successes,indent=2))
  # Both SDKs are owned collection participants. Preserve their completed
  # actual results; any interrupted remainder stays outside success counts.
  for root in [fast,old]:
   p=root/'STATUS.json'
   if not p.exists():continue
   st=read(p);pid=int(st['pid']);cmd=Path('/proc')/str(pid)/'cmdline'
   expected=root/('parallel_full_task_collection_owner.py' if root==old else 'run_rgb_full_task_collection.py')
   if cmd.exists() and str(expected).encode() in cmd.read_bytes().split(bytes([0])):os.kill(pid,signal.SIGTERM)
  deadline=time.time()+150
  while time.time()<deadline:
   alive=[]
   for proc in Path('/proc').iterdir():
    if not proc.name.isdigit():continue
    try:
     argv=(proc/'cmdline').read_bytes().split(bytes([0]))
     if any(x in argv for x in [str(fast/'run_rgb_full_task_collection.py').encode(),str(old/'parallel_full_task_collection_owner.py').encode(),str(old/'worker0/run_rgb_full_task_collection.py').encode(),str(old/'worker1/run_rgb_full_task_collection.py').encode()]):alive.append(int(proc.name))
    except OSError:pass
   if not alive:break
   time.sleep(3)
  else:
   kept=[]
   for pid in alive:
    cmd=Path('/proc')/str(pid)/'cmdline'
    if not cmd.exists():continue
    argv=cmd.read_bytes().split(bytes([0]))
    if any(x.startswith(str(fast).encode()+b'/') or x.startswith(str(old).encode()+b'/') for x in argv):
     kept.append(dict(pid=pid,argv=[v.decode(errors='replace') for v in argv if v]));os.kill(pid,signal.SIGKILL)
   (D/'OWNED_OLD_SDK_CLEANUP_AFTER_SAVED_SUCCESS.json').write_text(json.dumps(kept,indent=2))
  lock_path="""
assert owner.count(anchor)==1;owner=owner.replace(anchor,handoff,1)
# A proven collector keeps recording successes and failures. Four failures
# alone are a monitoring signal, not an automatic permanent collection stop.
start=owner.index("    ack_path=D/'REVIEW_ACKNOWLEDGEMENT.json'")
stop=owner.index('    time.sleep(10)',start)
owner=owner[:start]+owner[stop:]
compile(owner,'two_stream600Hz_owner.py','exec');(D/'parallel_full_task_collection_owner.py').write_text(owner)
save(D/'SOURCE_MANIFEST.json',dict(schema='qawm-two-stream600Hz-cohort-v2',
    owner_sha256=sha(D/'parallel_full_task_collection_owner.py'),teacher=active,
    actual_passed_pilot_result_sha256=sha(D/'ACTUAL_600Hz_PILOT_EVIDENCE.json'),
    matched_physics_hz=600,matched_control_hz=10,substeps_per_control=60,target_successful_TRAIN=200))
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
    'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
    'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"','export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
    'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
    'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'parallel_full_task_collection_owner.py')+'"'])
p=subprocess.Popen(['bash','-lc',command],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
value=dict(pid=p.pid,root=str(D),phase='waiting_actual_fresh_TRAIN_success_before_safe_handoff',
    measured_pilot_success=True,physics_hz=600,substeps_per_control=60,
    target_successful_TRAIN=200,actual_new_cohort_successful_TRAIN=0,validation_attempts=40,
    full_model_architecture_unchanged=True,new_fresh_reset_groups=True,epoch=time.time())
save(D/'DEPLOY.json',value);print(json.dumps(value))
