"""Replace only idle handoff owners after actual native method integration."""
from pathlib import Path
import hashlib,json,runpy,shlex,subprocess,sys,time
from transfer_public_targets import connection
from transfer_completed_native import execute
from native_implementation_patch_v14 import policy_source,driver_source,calibration_source

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly'
R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
T='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        code=r'''from pathlib import Path
import json,hashlib
R=Path(%r);D=R/'intermediate-M0-H5-complete-native-v32-support-consistent-RGB'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
status=read(D/'seed202610902/status.json');qa=read(D/'seed202610902/native/BUFFERED_FULL_RATE_QA.json')
cache=read(D/'seed202610902/native/STATIC_NATIVE_PROPERTIES.json')
first=read(D/'FIRST_EXECUTOR_AGREEMENT.json')
inventory=read(D/'seed202610902/hardware-and-parameters.json')
assert status['executed_controls']>=1 and qa['controls']>=1 and cache['actual_control_boundary_checks']>=1
assert first['phase']=='accepted' and first['max_action_difference']<=5e-6 and first['candidate_and_mean_feasibility_equal']
assert inventory['parameters']['logical_parameters']==1098888
assert qa['actual_retained_physics_ticks_in_control']==400 and qa['QA_subsampling'] is False
assert cache['original_math_unchanged'] is True and cache['live_pose_velocity_contact_or_force_cached'] is False
archive=D/'ACTUAL_NATIVE_INTEGRATION_V14.json'
if not archive.exists():archive.write_text(json.dumps(dict(
 actual_completed_native_controls=status['executed_controls'],actual_native_status=status,
 full_rate_QA=qa,static_property_rechecks=cache,
 first_executor={k:first[k] for k in ['phase','max_action_difference','candidate_and_mean_feasibility_equal']},
 full_neural_parameters=1098888,formal_Task2_success_claimed=False),indent=2))
contact=R/'intermediate-M0-H5-complete-native-v31-visual-task-score/seed202610902/native/BUFFERED_FULL_RATE_QA.json'
prior=read(contact);assert prior['authoritative_contact_reference_frames']>0
plan=read(D/'plan.json')
print(json.dumps(dict(archive=bind(archive),native_plan=bind(D/'plan.json'),first_executor=bind(D/'FIRST_EXECUTOR_AGREEMENT.json'),
 actual_original_contact_reference=bind(contact),current_RGB_replay=bind(R/'support-consistent-RGB-v1/status.json'),
 actual_prefix_controls=status['executed_controls'],contact_reference_frames=prior['authoritative_contact_reference_frames'],
 public_robot_domain=plan['declared_robot_command_domain']['limits'],planner=plan['planner'])))
'''%R
        proof=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
        raw=s.open(proof['planner']['path'],'rb').read();assert hashlib.sha256(raw).hexdigest()==proof['planner']['sha256']
        (HERE/'visual-task-formal-mppi.py').write_bytes(raw)
        base=json.loads((HERE/'COMPLETED_NATIVE_IMPLEMENTATION_V13_ADMISSION.json').read_text(encoding='utf-8'))
        admission=dict(base,schema='qawm-current-RGB-geometry-terminal-task-score-native-v14',
            actual_native_executed_prefix_controls=proof['actual_prefix_controls'],
            authoritative_original_contact_reference_frames=proof['contact_reference_frames'],
            actual_contact_reference_execution_observed=True,formal_Task2_success_claimed=False)
        admission['implementation_proofs']=dict(base['implementation_proofs'],
            actual_current_method_integration=proof['archive'],current_RGB_known_support_replay=proof['current_RGB_replay'],
            actual_original_contact_reference=proof['actual_original_contact_reference'],
            current_native_plan=proof['native_plan'],current_first_full_MPPI=proof['first_executor'])
        admission['measured_public_robot_command_domain']=proof['public_robot_domain']
        names=['correlated_mppi_candidate.py','feasible_mppi_backtracking.py','visual_observability_robot_domain.py',
            'buffered_native_geometry_qa_v2.py','batched_phase_geometry.py','native_implementation_patch_v13.py',
            'native_implementation_patch_v14.py','bind_completed_native_v14.py','completed_teacher_numerical_preflight_v14.py',
            'support_consistent_rgb_geometry_v1.py','visual_task_potential_v1.py','static_native_properties_v1.py','visual-task-formal-mppi.py']
        admission['source_files']={name:sha(HERE/name) for name in names}
        template=R+'/intermediate-M0-H5-complete-native-v24-temporal-RGB/package'
        real_policy=s.open(template+'/diagnostic_policy.py','rb').read().decode()
        real_driver=s.open(template+'/run_diagnostic_native.py','rb').read().decode()
        real_calibration=s.open(R+'/adaptive-predictor-H5-complete-v3-extended/evaluate_predictor_substep_candidates.py','rb').read().decode()
        build=HERE/'completed-teacher-v14-source-build';build.mkdir(exist_ok=True)
        for name,text in [('policy-construction-only.py',policy_source(real_policy)),
            ('driver-construction-only.py',driver_source(real_driver)),('calibration-construction-only.py',calibration_source(real_calibration))]:
            (build/name).write_text(text,encoding='utf-8')
        constructed=runpy.run_path(str(HERE/'transfer_completed_native_v14.py'),run_name='validate_source_only')
        assert 'canonical-runtime-v18-stable-RGB-contact-likelihood' in constructed['source']
        assert 'canonical-runtime-v19-selected-normal-adjoint' not in constructed['source']
        for name in constructed['helpers']:
            if name!='COMPLETED_NATIVE_IMPLEMENTATION_V14_ADMISSION.json':assert (HERE/name).is_file(),name
        admission['source_construction_check']=dict(phase='actual_templates_constructed_no_model_or_GPU_execution',
            modified_checkpoint_counters=False,GPU_jobs_started=0,optimizer_updates=0,
            expanded_watcher_sha256=hashlib.sha256(constructed['source'].encode()).hexdigest(),
            constructed_files={p.name:sha(p) for p in build.glob('*construction-only.py')})
        (HERE/'COMPLETED_NATIVE_IMPLEMENTATION_V14_ADMISSION.json').write_text(json.dumps(admission,indent=2),encoding='utf-8')
    finally:s.close();c.close()

    # Finish all concrete source/proof work before replacing the idle owner.
    old=json.loads((HERE/'COMPLETED_NATIVE_V13_TRANSFER_STATUS.json').read_text(encoding='utf-8'))
    assert old['phase'] in ['awaiting_complete_contact_rich_M0','awaiting_actual_completed_teacher_worker_exit']
    pid=int(old['pid'])
    command=("$taskWatcher=Get-CimInstance Win32_Process -Filter 'ProcessId = "+str(pid)+"';"
        "if ($null -ne $taskWatcher) {if (-not $taskWatcher.CommandLine.Contains('transfer_completed_native_v13.py')) {throw 'Watcher identity changed'};Stop-Process -Id "+str(pid)+" -ErrorAction Stop;}")
    subprocess.run(['powershell','-NoProfile','-Command',command],check=True,timeout=20,creationflags=subprocess.CREATE_NO_WINDOW)
    watcher=subprocess.Popen([sys.executable,'-u',str(HERE/'transfer_completed_native_v14.py')],cwd=str(HERE),
        stdout=(HERE/'completed-native-v14-owner.stdout.log').open('ab'),stderr=(HERE/'completed-native-v14-owner.stderr.log').open('ab'),
        creationflags=subprocess.CREATE_NO_WINDOW)
    time.sleep(2)
    if watcher.poll() is not None:
        rollback=subprocess.Popen([sys.executable,'-u',str(HERE/'transfer_completed_native_v13.py')],cwd=str(HERE),
            stdout=(HERE/'completed-native-v13-rollback.log').open('ab'),stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        raise RuntimeError('New watcher exited; previous watcher restored PID='+str(rollback.pid))
    deployed=dict(phase='matched_visual_geometry_complete_teacher_watcher_active',pid=watcher.pid,previous_watcher_pid=pid,
        watcher_source_sha256=sha(HERE/'transfer_completed_native_v14.py'),actual_complete_teacher_required=True,
        actual_native_full_neural_parameters=1098888,actual_native_prefix_controls=proof['actual_prefix_controls'],
        actual_training_or_active_native_trial_interrupted=False,formal_Task2_SR=None,epoch=time.time())
    (HERE/'COMPLETED_TEACHER_WATCHER_V14_DEPLOY.json').write_text(json.dumps(deployed,indent=2),encoding='utf-8')

    a=connection('10.103.9.37',50791)
    try:
        code=r'''from pathlib import Path
import hashlib,json,os,signal,subprocess,time
T=Path(%r);D=T/'QAT/source-v3-visual-geometry-score';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
manifest=read(D/'source-manifest.json')
for name,digest in manifest['files'].items():assert sha(D/name)==digest,name
new=Path(manifest['owner_source']['path']);assert sha(new)==manifest['owner_source']['sha256']
assert sha(D/'planning_score.py')==%r
assert not (T/'QAT/seed0/fit/status.json').exists() and not (T/'QAT/seed0/calibration/status.json').exists()
old_status=read(T/'operations/QAT-owner-status.json');assert old_status['phase']=='awaiting_matched_full_M0'
old=[]
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:args=[v.decode() for v in p.read_bytes().split(b'\0') if v]
 except (OSError,UnicodeDecodeError):continue
 if str(T/'qat_owner_v6_expanded_H10.py') in args and args[-1]=='QAT':old.append(dict(pid=int(p.parent.name),argv=args))
assert len(old)==1
(T/'operations/QAT-owner-v7-previous.json').write_text(json.dumps(dict(actual_previous_status=old_status,processes=old),indent=2))
os.kill(old[0]['pid'],signal.SIGTERM)
deadline=time.time()+30
while time.time()<deadline and (Path('/proc')/str(old[0]['pid'])/'cmdline').exists():
 if not (Path('/proc')/str(old[0]['pid'])/'cmdline').read_bytes():break
 time.sleep(1)
p=Path('/proc')/str(old[0]['pid'])/'cmdline';assert not p.exists() or not p.read_bytes()
log=T/'operations/QAT-owner-v7.log';python='/opt/qawm-contact/envs/train/bin/python'
child=subprocess.Popen([python,'-u',str(new),'QAT'],stdout=log.open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(2)
if child.poll() is not None:
 rollback=subprocess.Popen([python,'-u',str(T/'qat_owner_v6_expanded_H10.py'),'QAT'],stdout=(T/'operations/QAT-owner-v6-rollback.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
 raise RuntimeError('QAT v7 exited; previous waiting owner restored PID='+str(rollback.pid))
value=dict(phase='awaiting_actual_complete_M0_matched_visual_geometry_score',pid=child.pid,
 previous_owner=old,source=manifest['owner_source'],QAT_source_manifest_sha256=sha(D/'source-manifest.json'),
 formal_QAT_updates=0,actual_teacher_required=dict(grounding=5000,H1=100,H5=100,H10=100),
 full_float_training_or_native_trial_interrupted=False,epoch=time.time())
(T/'operations/QAT-owner-v7-deployment.json').write_text(json.dumps(value,indent=2));print(json.dumps(value))
'''%(T,proof['planner']['sha256'])
        qat=json.loads(execute(a,'python3 -c '+shlex.quote(code),timeout=50))
    finally:a.close()
    result=dict(native=deployed,QAT=qat,formal_QAT_updates=0,formal_Task2_SR=None)
    (HERE/'MATCHED_VISUAL_GEOMETRY_PIPELINE_ACTIVATED.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__':main()
