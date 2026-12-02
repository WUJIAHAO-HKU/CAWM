"""Bind actual contact-reference evidence before replacing the idle watcher."""
from pathlib import Path
import hashlib,json,runpy,shlex,subprocess,sys,time
from transfer_public_targets import connection
from transfer_completed_native import execute
from native_implementation_patch_v13 import policy_source,driver_source

HERE=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        D=R+'/intermediate-M0-H5-complete-native-v30-contact-reference-QA'
        code=r'''from pathlib import Path
import hashlib,json
D=Path(%r);R=D.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
read=lambda p:json.loads(Path(p).read_text())
status=read(D/'seed202610902/status.json')
live=read(D/'seed202610902/native/BUFFERED_FULL_RATE_QA.json')
assert status['executed_controls']>=2 and live['controls']>=2
assert live['passed_shadow_snapshots']==live['actual_shadow_snapshots']>=3
assert live['QA_subsampling'] is False and live['private_diagnostics_to_policy_or_training'] is False
assert live['actual_retained_physics_ticks_in_control']==400
proof=read(D/'FIRST_EXECUTOR_AGREEMENT.json')
assert proof['phase']=='accepted' and proof['max_action_difference']==0
assert proof['candidate_and_mean_feasibility_equal']
fallback=D/'seed202610902/native/202610902/private-contact-reference-fallback.jsonl'
lines=fallback.read_text().splitlines() if fallback.exists() else []
# Only a committed-control prefix is frozen. A concurrently written partial
# line is excluded; every accepted line names the original measured reference.
rows=[]
for line in lines:
 try:row=json.loads(line)
 except json.JSONDecodeError:break
 if row['physics_call']>400*live['controls']:break
 assert row['authoritative_QA']=='original_actual_live_reference_snapshot'
 assert row['full_physics_rate_retained'] is True
 rows.append(row)
archive=D/'COMPLETE_TEACHER_CONTACT_REFERENCE_PREFIX_V13.json'
evidence=dict(actual_source=str(fallback),completed_controls=live['controls'],
 live_QA_receipt=live,original_contact_reference_prefix=rows,
 actual_contact_reference_execution_observed=bool(rows),
 captured_contacts_not_used_as_authoritative_physical_fields=True,
 simulator_truth_to_policy_or_learning_added=False)
if archive.exists():
 previous=read(archive)
 assert previous['completed_controls']>=2
else:archive.write_text(json.dumps(evidence,indent=2)+'\n')
plan=read(D/'plan.json')
value=dict(schema='qawm-original-contact-reference-native-implementation-v13',
 full_model_parameters=1098888,actual_native_executed_prefix_controls=live['controls'],
 authoritative_original_contact_reference_frames=live['authoritative_contact_reference_frames'],
 actual_contact_reference_execution_observed=bool(rows),
 contact_reference_execution_not_inferred_from_empty_contact_prefix=True,
 captured_contact_equivalence_claimed=False,formal_Task2_success_claimed=False,
 measured_public_robot_command_domain=plan['declared_robot_command_domain']['limits'],
 actual_complete_teacher_training_required=dict(grounding=5000,H1=100,H5=100,H10=100),
 actual_teacher_numerical_calibration_and_first_input_comparison_still_required=True,
 same_implementation_required_across_compared_variants=True,
 implementation_proofs=dict(native_plan=bind(D/'plan.json'),
 first_full_MPPI=bind(D/'FIRST_EXECUTOR_AGREEMENT.json'),
 actual_original_contact_reference=bind(archive),
 offline_all800_original_geometry=bind(R/'batched-full-rate-geometry-v5/ADMISSION.json'),
 public_robot_domain_regression=bind(D/'ROBOT_DOMAIN_REGRESSION.json'),
 proposal_probability=bind(R/'correlated-MPPI-candidate-v1/PROBABILITY_TESTS.json'),
 proposal_original_loop=bind(R/'correlated-MPPI-candidate-v1/LOOP_EQUIVALENCE_TESTS.json'),
 re_evaluated_backtracking=bind(R/'feasible-MPPI-backtracking-v1/BACKTRACKING_TESTS.json')),
 simulator_truth_to_policy_or_learning_added=False,training_or_QAT_backend_changed=False)
print(json.dumps(value))
'''%D
        admission=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=45))
        mappings={'correlated_mppi_candidate.py':'correlated_mppi_candidate.py',
            'feasible_mppi_backtracking.py':'feasible_mppi_backtracking.py',
            'visual_observability_robot_domain.py':'visual_observability_mppi.py',
            'buffered_native_geometry_qa_v2.py':'buffered_native_geometry_qa.py',
            'batched_phase_geometry.py':'batched_phase_geometry.py'}
        for local,remote in mappings.items():
            with s.open(D+'/package/'+remote,'rb') as f:raw=f.read()
            if (HERE/local).exists() and (HERE/local).read_bytes()!=raw:
                raise RuntimeError('Measured native helper differs from local version:'+local)
            (HERE/local).write_bytes(raw)
        names=[*mappings,'native_implementation_patch_v13.py','bind_completed_native_v13.py',
            'completed_teacher_numerical_preflight_v13.py']
        admission['source_files']={name:sha(HERE/name) for name in names}
        template=R+'/intermediate-M0-H5-complete-native-v24-temporal-RGB/package'
        with s.open(template+'/diagnostic_policy.py','rb') as f:policy=f.read().decode()
        with s.open(template+'/run_diagnostic_native.py','rb') as f:driver=f.read().decode()
        build=HERE/'completed-teacher-v13-source-build';build.mkdir(exist_ok=True)
        (build/'policy-construction-only.py').write_text(policy_source(policy),encoding='utf-8')
        (build/'driver-construction-only.py').write_text(driver_source(driver),encoding='utf-8')
        source=runpy.run_path(str(HERE/'transfer_completed_native_v13.py'),run_name='validate_source_only')
        expanded=source['source']
        assert 'canonical-runtime-v18-stable-RGB-contact-likelihood' in expanded
        assert 'canonical-runtime-v19-selected-normal-adjoint' not in expanded
        assert 'buffered_native_geometry_qa_v2.py' in expanded
        assert expanded.index('"$QAWM_NATIVE_PYTHON" "$O/bind_completed_native_v13.py"')<expanded.index('"$QAWM_NATIVE_PYTHON" -u "$O/completed_teacher_numerical_preflight_v13.py"')
        admission['source_construction_check']=dict(
            phase='source_constructed_with_actual_template_no_checkpoint_edits',
            real_H5_template_path=template,modified_checkpoint_counters=False,
            GPU_jobs_started=0,optimizer_updates=0,
            expanded_watcher_sha256=hashlib.sha256(expanded.encode()).hexdigest(),
            patched_policy_sha256=sha(build/'policy-construction-only.py'),
            patched_driver_sha256=sha(build/'driver-construction-only.py'))
        (build/'SOURCE_CONSTRUCTION.json').write_text(json.dumps(admission['source_construction_check'],indent=2),encoding='utf-8')
        (HERE/'COMPLETED_NATIVE_IMPLEMENTATION_V13_ADMISSION.json').write_text(json.dumps(admission,indent=2),encoding='utf-8')
        for name in source['helpers']:assert (HERE/name).is_file(),name
    finally:s.close();c.close()
    old=json.loads((HERE/'COMPLETED_NATIVE_V12_TRANSFER_STATUS.json').read_text(encoding='utf-8'))
    if old['phase'] not in ['awaiting_complete_contact_rich_M0','awaiting_actual_completed_teacher_worker_exit']:
        raise RuntimeError('Previous transfer is active; do not interrupt it')
    oldpid=int(old['pid'])
    script=("$taskWatcher=Get-CimInstance Win32_Process -Filter 'ProcessId = "+str(oldpid)+"';"
        "if ($null -ne $taskWatcher) {if (-not $taskWatcher.CommandLine.Contains('transfer_completed_native_v12.py')) {throw 'Watcher identity changed'};"
        "Stop-Process -Id "+str(oldpid)+" -ErrorAction Stop;}")
    subprocess.run(['powershell','-NoProfile','-Command',script],check=True,timeout=20,creationflags=subprocess.CREATE_NO_WINDOW)
    child=subprocess.Popen([sys.executable,'-u',str(HERE/'transfer_completed_native_v13.py')],cwd=str(HERE),
        stdout=(HERE/'completed-native-v13-owner.stdout.log').open('ab'),stderr=(HERE/'completed-native-v13-owner.stderr.log').open('ab'),
        creationflags=subprocess.CREATE_NO_WINDOW)
    time.sleep(2)
    if child.poll() is not None:
        rollback=subprocess.Popen([sys.executable,'-u',str(HERE/'transfer_completed_native_v12.py')],cwd=str(HERE),
            stdout=(HERE/'completed-native-v12-rollback.log').open('ab'),stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW)
        raise RuntimeError('v13 watcher exited; previous owner restored, PID='+str(rollback.pid))
    result=dict(phase='actual_complete_teacher_original_contact_reference_watcher_active',pid=child.pid,
        previous_watcher_pid=oldpid,watcher_source_sha256=sha(HERE/'transfer_completed_native_v13.py'),
        binder_source_sha256=sha(HERE/'bind_completed_native_v13.py'),actual_complete_teacher_required=True,
        future_actual_teacher_numerical_calibration_required=True,backend='v18',
        current_GPU_training_or_native_trial_interrupted=False,formal_SR=None,epoch=time.time())
    (HERE/'COMPLETED_TEACHER_WATCHER_V13_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__':main()
