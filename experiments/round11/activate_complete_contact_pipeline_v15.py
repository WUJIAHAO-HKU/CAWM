"""Replace only waiting handoffs after concrete observer/native admission."""
from pathlib import Path
import hashlib,json,runpy,shlex,subprocess,sys,time
from transfer_public_targets import connection
from transfer_completed_native import execute
from native_implementation_patch_v15 import policy_source,driver_source,calibration_source
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
T='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
 c=connection('219.223.181.7',25118);s=c.open_sftp()
 try:
  code=r'''from pathlib import Path
import hashlib,json
R=Path(%r);D=R/'M0-H5-contact-consistent-native-v1';read=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();bind=lambda p:dict(path=str(p),sha256=sha(p))
batch=read(R/'batched-contact-observer-CPU-v4/STATUS.json')
assert batch['phase']=='B1_equivalence_and_B4_row_isolation_passed',batch.get('error',batch['phase'])
assert batch['B1_frames']==27 and batch['B4_row_comparisons']==44 and all(x['flags_equal'] for x in batch['B4'])
gpu=read(D/'REPLAY.json');assert gpu['phase']=='contact_consistent_full_model_plan_ready_from_original_catalogue'
first=read(D/'FIRST_EXECUTOR_AGREEMENT.json');assert first['phase']=='accepted' and first['max_action_difference']<=5e-6 and first['candidate_and_mean_feasibility_equal']
status=read(D/'seed202610902/status.json');assert status['executed_controls']>=27
inventory=read(D/'seed202610902/hardware-and-parameters.json');assert inventory['parameters']['logical_parameters']==1098888
admission=dict(batch_operator=bind(R/'batched-contact-observer-CPU-v4/STATUS.json'),
 actual_recovered_GPU_plan=bind(D/'REPLAY.json'),actual_first_complete_native_MPPI=bind(D/'FIRST_EXECUTOR_AGREEMENT.json'),
 actual_completed_native_controls=status['executed_controls'],neural_parameters=1098888,
 formal_Task2_SR=None,full_QAT_B4_backward_not_yet_measured=True,
 B1_frames=27,B4_independent_row_comparisons=44,posterior_H1_physics_microbatch=1,effective_training_batch=4)
f=D/'MATCHED_CONTACT_OPERATOR_ADMISSION.json'
if f.exists():
 prior=read(f)
 assert prior['batch_operator']==admission['batch_operator'] and prior['actual_recovered_GPU_plan']==admission['actual_recovered_GPU_plan']
 admission=prior
else:f.write_text(json.dumps(admission,indent=2))
admission['archive']=bind(f);print(json.dumps(admission))
'''%R
  proof=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
  base=json.loads((HERE/'COMPLETED_NATIVE_IMPLEMENTATION_V14_ADMISSION.json').read_text(encoding='utf-8'))
  admission=dict(base,schema='qawm-matched-contact-posterior-completed-teacher-v15',
   actual_native_executed_prefix_controls=proof['actual_completed_native_controls'],matched_contact_operator=proof,
   same_operator_in_native_calibration_float_QAT_and_compared_variants=True,
   full_QAT_B4_backward_not_yet_measured=True,formal_Task2_success_claimed=False)
  admission['implementation_proofs']=dict(base['implementation_proofs'],matched_contact_operator=proof['archive'],
   batched_RGB_operator=proof['batch_operator'],recovered_same_GPU_candidate_bank=proof['actual_recovered_GPU_plan'],
   contact_consistent_native_first_executor=proof['actual_first_complete_native_MPPI'])
  names=['correlated_mppi_candidate.py','feasible_mppi_backtracking.py','visual_observability_robot_domain.py',
   'buffered_native_geometry_qa_v2.py','batched_phase_geometry.py','native_implementation_patch_v13.py','native_implementation_patch_v14.py',
   'native_implementation_patch_v15.py','bind_completed_native_v15.py','completed_teacher_numerical_preflight_v15.py',
   'support_consistent_rgb_geometry_v1.py','visual_task_potential_v1.py','static_native_properties_v1.py','visual-task-formal-mppi.py',
   'batched_temporal_rgb_keypoint_candidate.py','contact_consistent_rgb_observer_v5.py','matched_contact_observer_install.py',
   'inference_static_residual_cache_candidate.py','quiesce_native_CPU_training.py']
  admission['source_files']={name:sha(HERE/name) for name in names}
  template=R+'/intermediate-M0-H5-complete-native-v24-temporal-RGB/package'
  policy=s.open(template+'/diagnostic_policy.py','rb').read().decode()
  driver=s.open(template+'/run_diagnostic_native.py','rb').read().decode()
  calibration=s.open(R+'/adaptive-predictor-H5-complete-v3-extended/evaluate_predictor_substep_candidates.py','rb').read().decode()
  build=HERE/'completed-teacher-v15-source-build';build.mkdir(exist_ok=True)
  for name,text in [('policy-construction-only.py',policy_source(policy)),('driver-construction-only.py',driver_source(driver)),
   ('calibration-construction-only.py',calibration_source(calibration))]:(build/name).write_text(text,encoding='utf-8')
  constructed=runpy.run_path(str(HERE/'transfer_completed_native_v15.py'),run_name='source_construction_only')
  assert 'canonical-runtime-v18-stable-RGB-contact-likelihood' in constructed['source']
  for name in constructed['helpers']:
   if name!='COMPLETED_NATIVE_IMPLEMENTATION_V15_ADMISSION.json':assert (HERE/name).is_file(),name
  admission['source_construction_check']=dict(phase='actual_templates_constructed',GPU_jobs_started=0,optimizer_updates=0,
   expanded_watcher_sha256=hashlib.sha256(constructed['source'].encode()).hexdigest(),
   constructed_files={p.name:sha(p) for p in build.glob('*construction-only.py')})
  (HERE/'COMPLETED_NATIVE_IMPLEMENTATION_V15_ADMISSION.json').write_text(json.dumps(admission,indent=2),encoding='utf-8')
 finally:s.close();c.close()

 # The existing complete-teacher handoff is idle; actual model workers continue.
 old=json.loads((HERE/'COMPLETED_NATIVE_V14_TRANSFER_STATUS.json').read_text(encoding='utf-8'))
 assert old['phase'] in ['awaiting_complete_contact_rich_M0','awaiting_actual_completed_teacher_worker_exit']
 pid=int(old['pid'])
 command=("$taskWatcher=Get-CimInstance Win32_Process -Filter 'ProcessId = "+str(pid)+"';"
  "if ($null -ne $taskWatcher) {if (-not $taskWatcher.CommandLine.Contains('transfer_completed_native_v14.py')) {throw 'Watcher identity changed'};Stop-Process -Id "+str(pid)+" -ErrorAction Stop;}")
 subprocess.run(['powershell','-NoProfile','-Command',command],check=True,timeout=20,creationflags=subprocess.CREATE_NO_WINDOW)
 watcher=subprocess.Popen([sys.executable,'-u',str(HERE/'transfer_completed_native_v15.py')],cwd=str(HERE),
  stdout=(HERE/'completed-native-v15-owner.stdout.log').open('ab'),stderr=(HERE/'completed-native-v15-owner.stderr.log').open('ab'),creationflags=subprocess.CREATE_NO_WINDOW)
 time.sleep(2)
 if watcher.poll() is not None:
  rollback=subprocess.Popen([sys.executable,'-u',str(HERE/'transfer_completed_native_v14.py')],cwd=str(HERE),stdout=(HERE/'completed-native-v14-rollback.log').open('ab'),stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
  raise RuntimeError('New watcher exited; original restored PID='+str(rollback.pid))
 deployed=dict(pid=watcher.pid,previous_watcher_pid=pid,source_sha256=sha(HERE/'transfer_completed_native_v15.py'),
  actual_completed_teacher_required=True,current_training_and_native_workers_unchanged=True,formal_Task2_SR=None,epoch=time.time())
 (HERE/'COMPLETED_TEACHER_WATCHER_V15_DEPLOY.json').write_text(json.dumps(deployed,indent=2),encoding='utf-8')

 a=connection('10.103.9.37',50791)
 try:
  code=r'''from pathlib import Path
import hashlib,json,os,signal,subprocess,time,cv2
T=Path(%r);D=T/'QAT/source-v7-matched-contact-budget-status';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
assert cv2.__version__=='4.11.0'
manifest=read(D/'source-manifest.json')
for name,digest in manifest['files'].items():assert sha(D/name)==digest,name
new=Path(manifest['owner_source']['path']);assert sha(new)==manifest['owner_source']['sha256']
assert not (T/'QAT/seed0/fit/status.json').exists() and not (T/'QAT/seed0/calibration/status.json').exists()
old_status=read(T/'operations/QAT-owner-status.json');assert old_status['phase']=='awaiting_matched_full_M0'
old=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:args=[x.decode() for x in p.read_bytes().split(b'\0') if x]
 except (OSError,UnicodeDecodeError):continue
 if str(T/'qat_owner_v7_visual_geometry_score.py') in args and args[-1]=='QAT':old.append(dict(pid=int(p.parent.name),argv=args))
assert len(old)==1
(T/'operations/QAT-owner-v11-previous.json').write_text(json.dumps(dict(status=old_status,processes=old),indent=2));os.kill(old[0]['pid'],signal.SIGTERM)
deadline=time.time()+30
while time.time()<deadline:
 p=Path('/proc')/str(old[0]['pid'])/'cmdline'
 if not p.exists() or not p.read_bytes():break
 time.sleep(1)
else:raise RuntimeError('Previous waiting QAT owner did not exit')
python='/opt/qawm-contact/envs/train/bin/python';child=subprocess.Popen([python,'-u',str(new),'QAT'],stdout=(T/'operations/QAT-owner-v11.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(2)
if child.poll() is not None:
 rollback=subprocess.Popen([python,'-u',str(T/'qat_owner_v7_visual_geometry_score.py'),'QAT'],stdout=(T/'operations/QAT-owner-v7-rollback.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
 raise RuntimeError('QAT v9 exited; original restored PID='+str(rollback.pid))
value=dict(phase='awaiting_actual_complete_M0_matched_contact_RGB',pid=child.pid,previous_owner=old,
 source=manifest['owner_source'],QAT_source_manifest_sha256=sha(D/'source-manifest.json'),formal_QAT_updates=0,
 actual_teacher_required=dict(grounding=5000,H1=100,H5=100,H10=100),full_architecture_preserved=True,effective_batch=4,
 posterior_H1_physics_microbatch=1,epoch=time.time())
(T/'operations/QAT-owner-v11-deployment.json').write_text(json.dumps(value,indent=2));print(json.dumps(value))
'''%T
  qat=json.loads(execute(a,'env CUDA_VISIBLE_DEVICES=\'\' /opt/qawm-contact/envs/train/bin/python -c '+shlex.quote(code),timeout=45))
 finally:a.close()
 result=dict(native=deployed,QAT=qat,proof=proof,formal_QAT_updates=0,formal_Task2_SR=None)
 (HERE/'MATCHED_CONTACT_PIPELINE_V15_ACTIVATED.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))

if __name__=='__main__':main()
