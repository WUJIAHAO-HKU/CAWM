"""Run a versioned600Hz/60-substep collection alongside the4000Hz reference.

Run remotely with the existing native interpreter. The model is unchanged.
Only the simulator integration interval changes. Expected physics settings
are configuration expectations; actual runtime readbacks stay separate.
"""
from pathlib import Path
import hashlib,importlib.util,json,os,signal,subprocess,sys,time,shutil

P=Path('/opt/data/private/qawm_assembly')
R=P/'Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
COHORT=R/'full-task-RGB-servo-cohort-v3'
D=R/'full-task-60substep-data-v1'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,value):Path(p).write_text(json.dumps(value,indent=2)+chr(10))
assert not (D/'DEPLOY.json').exists()
D.mkdir(exist_ok=True)

base=json.loads((COHORT/'worker0/plan.json').read_text())
old_scene=Path(base['native_scene']['path']);scene=D/'native-scene'
if not scene.exists():shutil.copytree(old_scene,scene)
cfg=json.loads((scene/'scene-config.json').read_text());cfg['physics_hz']=600
save(scene/'scene-config.json',cfg)
effective_source=old_scene/'source/contact_physics_v1/effective_physics.py'
spec=importlib.util.spec_from_file_location('rate_only_expected_physics',effective_source)
effective=importlib.util.module_from_spec(spec);spec.loader.exec_module(effective)
expected=json.loads((COHORT/'worker1/native/effective-physics.json').read_text())
expected.update(physics_dt_s=1/600,physics_hz=600,
    provenance='Expected configuration derived from4000Hz settings by changing only dt/hz; not a measured600Hz readback')
expected['effective_settings_sha256']=effective.effective_settings_sha256(expected)
save(D/'expected-effective-physics-600Hz.json',expected)
condition=dict(schema='qawm-declared60substep-physical-condition-v1',
    parent4000Hz_condition_sha256=base['full_native_condition_sha256'],
    physics_hz=600,control_hz=10,substeps_per_control=60,
    scene_config_sha256=sha(scene/'scene-config.json'),
    expected_solver_and_timestep_sha256=expected['effective_settings_sha256'],
    CAD_gravity_mass_friction_adhesion_grip_force_and_solver_iterations_unchanged=True,
    numerical_equivalence_to4000Hz_claimed=False)
condition_hash=hashlib.sha256(json.dumps(condition,sort_keys=True,separators=(',',':')).encode()).hexdigest()
save(D/'DECLARED_PHYSICAL_CONDITION.json',dict(condition,condition_sha256=condition_hash))
sensor=json.loads((scene/'sensor-contract.json').read_text())
sensor.update(physical_parent_full_condition_sha256=condition_hash,
    camera_geometry_unchanged_from_4000Hz_sensor_sha256=base['sensor_contract']['sha256'])
save(scene/'sensor-contract.json',sensor)
manifest=json.loads((scene/'source-manifest.json').read_text())
for name in manifest['files']:manifest['files'][name]=sha(scene/name)
manifest.update(schema='qawm-versioned600Hz-native-scene-v1',parent4000Hz_source_manifest_sha256=base['native_scene']['sha256'])
save(scene/'source-manifest.json',manifest)

bridge=Path(base['native_bridge']['path']).read_text()
assert bridge.count("!=(4000,10,3e-8)")==1
bridge=bridge.replace("!=(4000,10,3e-8)","!=(600,10,3e-8)",1)
bridge=bridge.replace("q['ticks']==400","q['ticks']==60")
compile(bridge,'native_bridge_600Hz.py','exec');(D/'native_bridge_600Hz.py').write_text(bridge)

# The registered rendering participant borrows the actual parent-owned group
# lease. Both source/world IDs and the absence of model latency claims remain
# explicit, as in the previous isolated CPU development implementation.
driver=(R/'full-task-CPU-physics-throughput-dev-v1/run_rgb_full_task_collection.py').read_text()
driver=driver.replace("physics_numerical_backend='CPU PhysX; GPU cameras; separate development trial'",
    "physics_numerical_backend='GPU PhysX600Hz;60actual substeps per10Hz control; separate versioned collection'")
driver=driver.replace('bridge.env.physics_ticks-before_ticks!=400','bridge.env.physics_ticks-before_ticks!=60')
driver=driver.replace('Actual4000Hz integration was not retained','Actual600Hz/60-substep integration was not retained')
driver=driver.replace('physics_hz=4000','physics_hz=600').replace('physics_hz=4000','physics_hz=600')
driver=driver.replace('Real physics runs at4000Hz.','Real physics runs at600Hz/60substeps per10Hz control.')
driver=driver.replace('Original tick/force/controller physics retained.','Original force/controller parameters retained; user-directed600Hz timestep.')
driver=driver.replace(' static_properties(bridge)',
    ' static_properties(bridge)\n # SDK installs signal handlers; restore data-first shutdown afterwards.\n signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGALRM,interrupted)',1)
anchor="  if entry['split']=='collector_development' and development_success:continue"
assert driver.count(anchor)==1
driver=driver.replace(anchor,anchor+"\n  if entry['split']!='collector_development' and not development_success:\n   status(phase='600Hz_complete_development_task_failed_TRAIN_not_started',actual_successful_training_episodes=0);break",1)
compile(driver,'run600Hz_collection.py','exec');(D/'run_rgb_full_task_collection.py').write_text(driver)
if not (D/'package').exists():(D/'package').symlink_to(COHORT/'package',target_is_directory=True)
for name in ['rgb_pose_fit_reference.py','collection_environment_feedback.py','full_task_endpoint.py','model-config.json']:
    shutil.copy2(COHORT/'worker0'/name,D/name)
static=(COHORT/'worker0/static_native_properties_v1.py').read_text()
assert static.count('assert env.cfg.physics_hz==4000')==1
static=static.replace('assert env.cfg.physics_hz==4000','assert env.cfg.physics_hz==600',1)
static=static.replace('physics_hz=env.cfg.physics_hz,physical_steps_or_QA_removed=False,',
    'physics_hz=env.cfg.physics_hz,substeps_per_control=60,user_directed_timestep_change=True,')
(D/'static_native_properties_v1.py').write_text(static)
active=json.loads((COHORT/'ACTIVE_TEACHER.json').read_text())
shutil.copy2(active['path'],D/'rgb_full_task_collection_teacher.py')

catalogue=json.loads((COHORT/'worker0/reset-catalogue.json').read_text())
train=[v for v in catalogue['episodes'] if v['split']=='train'];val=[v for v in catalogue['episodes'] if v['split']=='validation']
entries=[dict(train[0],episode_seed=202611029001,split='collector_development')]
for i,row in enumerate(train):
    entries.append(dict(row,episode_seed=202611030001+i,split='train'))
    if (i+1)%10==0:entries.append(dict(val[(i+1)//10-1],episode_seed=202611031001+(i+1)//10-1,split='validation'))
catalogue['episodes']=entries;save(D/'reset-catalogue.json',catalogue)
save(D/'reset-contract.json',dict(schema='qawm-ungrasped600Hz-collection-v1',
    catalogue_sha256=sha(D/'reset-catalogue.json'),camera_condition_sha256=sha(scene/'sensor-contract.json'),
    nominal_final_resets_changed=False,initially_grasped=False,new_disjoint_episode_IDs=True))
plan=dict(base,split='collector_development',decisions=300,full_native_condition_sha256=condition_hash,
    native_scene=dict(path=str(scene),sha256=sha(scene/'source-manifest.json')),
    native_bridge=dict(path=str(D/'native_bridge_600Hz.py'),sha256=sha(D/'native_bridge_600Hz.py')),
    sensor_contract=dict(path=str(scene/'sensor-contract.json'),sha256=sha(scene/'sensor-contract.json')),
    native_physics_reference=dict(path=str(D/'expected-effective-physics-600Hz.json'),sha256=sha(D/'expected-effective-physics-600Hz.json')),
    reset_catalogue=dict(path=str(D/'reset-catalogue.json'),sha256=sha(D/'reset-catalogue.json')),
    reset_contract=dict(path=str(D/'reset-contract.json'),sha256=sha(D/'reset-contract.json')),
    episode_seeds=[v['episode_seed'] for v in entries])
save(D/'plan.json',plan)
contract=json.loads((COHORT/'worker0/COLLECTION_PROTOCOL.json').read_text())
contract.update(schema='qawm600Hz-actual-complete-task-data-v1',source_native_physics_hz=600,
    substeps_per_control=60,source_force_limit_n=3e-8,target_successful_training_episodes=100,
    first_complete_development_task_required_before_TRAIN=True,
    numeric_identity_to4000Hz_not_claimed=True,unchanged_model_architecture=True,
    user_direction='Try60physics steps per10Hz control before120; prioritize actual complete tasks')
save(D/'COLLECTION_PROTOCOL.json',contract)
helpers=['rgb_pose_fit_reference.py','collection_environment_feedback.py','full_task_endpoint.py','static_native_properties_v1.py','run_rgb_full_task_collection.py','rgb_full_task_collection_teacher.py']
save(D/'SOURCE_MANIFEST.json',dict(schema='qawm600Hz-data-source-v1',files={n:sha(D/n) for n in helpers}))
for p in [D/'run_rgb_full_task_collection.py',D/'native_bridge_600Hz.py',D/'static_native_properties_v1.py']:compile(p.read_text(),str(p),'exec')

previous=json.loads((COHORT/'worker0/STATUS.json').read_text());pid=int(previous['pid']);cmd=Path('/proc')/str(pid)/'cmdline'
if cmd.exists() and str(COHORT/'worker0/run_rgb_full_task_collection.py').encode() in cmd.read_bytes().split(bytes([0])):
    save(COHORT/'SIXTY_SUBSTEP_STREAM_HANDOFF.json',dict(owned_pid=pid,previous_state=previous,
        advanced4000Hz_reference_stream_kept=True,reason='User requests60physics steps percontrol; replace slower stream with600Hz',epoch=time.time()))
    os.kill(pid,signal.SIGTERM)
launch=D/'wait_owned_memory_then_launch.py'
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
    'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
    'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"','export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
    'export QAWM_COLLECTION_COHORT_ROOT="'+str(COHORT)+'"','export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2',
    'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'run_rgb_full_task_collection.py')+'"'])
cores=sorted(os.sched_getaffinity(0))[-20:-12]
launch_source="""from pathlib import Path
import json,os,signal,time
D=Path(__file__).resolve().parent
settings=json.loads((D/'LAUNCH_SETTINGS.json').read_text())
pid=settings['old_pid'];expected=settings['old_script'].encode();deadline=time.time()+180
while time.time()<deadline:
 p=Path('/proc')/str(pid)/'cmdline'
 if not p.exists() or expected not in p.read_bytes().split(bytes([0])):break
 time.sleep(3)
else:
 if not Path(settings['old_result']).exists():raise RuntimeError('Prior worker has not committed interrupted data; memory handoff waits')
 p=Path('/proc')/str(pid)/'cmdline'
 if p.exists() and expected in p.read_bytes().split(bytes([0])):os.kill(pid,signal.SIGKILL)
 time.sleep(5)
os.sched_setaffinity(0,set(settings['CPU_affinity']))
os.execv('/bin/bash',['bash','-lc',settings['command']])
"""
compile(launch_source,str(launch),'exec');launch.write_text(launch_source)
save(D/'LAUNCH_SETTINGS.json',dict(old_pid=pid,old_script=str(COHORT/'worker0/run_rgb_full_task_collection.py'),
    old_result=str(COHORT/'worker0/episodes'/str(previous['current_episode'])/'RESULT.json'),CPU_affinity=cores,command=command))
process=subprocess.Popen(['python3','-u',str(launch)],stdout=(D/'worker.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
receipt=dict(pid=process.pid,root=str(D),phase='waiting_saved_lagging_stream_handoff_then600Hz_SDK',
    physics_hz=600,control_hz=10,substeps_per_control=60,declared_physical_condition_sha256=condition_hash,
    advanced4000Hz_stream_kept=True,model_architecture_changed=False,
    actual_successful_complete_tasks=0,target_successful_TRAIN=100,epoch=time.time())
save(D/'DEPLOY.json',receipt);save(COHORT/'REGISTERED60_SUBSTEP_DATA_PARTICIPANT.json',receipt)
print(json.dumps(receipt))
