"""Prepare the complete-teacher handoff concretely before replacing its owner."""
from pathlib import Path
import hashlib,json,os,runpy,shlex,subprocess,sys,time
from transfer_public_targets import connection,read
from transfer_completed_native import execute
from native_implementation_patch_v12 import policy_source,driver_source
HERE=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        D=R+'/intermediate-M0-H5-complete-native-v29-buffered-QA'
        code=r'''from pathlib import Path
import hashlib,json
D=Path(%r);R=D.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
status=json.loads((D/'seed202610902/status.json').read_text())
assert status['executed_controls']>=2
proof=json.loads((D/'FIRST_EXECUTOR_AGREEMENT.json').read_text())
assert proof['phase']=='accepted' and proof['max_action_difference']==0 and proof['candidate_and_mean_feasibility_equal']
live=json.loads((D/'seed202610902/native/BUFFERED_FULL_RATE_QA.json').read_text())
assert live['controls']>=2 and live['passed_shadow_snapshots']>=3 and live['actual_shadow_snapshots']==live['passed_shadow_snapshots']
assert live['QA_subsampling'] is False and live['private_diagnostics_to_policy_or_training'] is False
plan=json.loads((D/'plan.json').read_text())
value=dict(schema='qawm-measured-native-implementation-v12',full_model_parameters=1098888,
 actual_native_executed_prefix_controls=2,formal_Task2_success_claimed=False,
 measured_public_robot_command_domain=plan['declared_robot_command_domain']['limits'],
 same_implementation_required_across_compared_variants=True,
 actual_complete_teacher_training_required=dict(grounding=5000,H1=100,H5=100,H10=100),
 actual_teacher_numerical_calibration_and_first_input_comparison_still_required=True,
 future_live_contact_shadow_checks_required=True,
 implementation_proofs=dict(native_plan=bind(D/'plan.json'),
  first_full_MPPI=bind(D/'FIRST_EXECUTOR_AGREEMENT.json'),
  offline_all800_original_geometry=bind(R/'batched-full-rate-geometry-v5/ADMISSION.json'),
  public_robot_domain_regression=bind(D/'ROBOT_DOMAIN_REGRESSION.json'),
  proposal_probability=bind(R/'correlated-MPPI-candidate-v1/PROBABILITY_TESTS.json'),
  proposal_original_loop=bind(R/'correlated-MPPI-candidate-v1/LOOP_EQUIVALENCE_TESTS.json'),
  re_evaluated_backtracking=bind(R/'feasible-MPPI-backtracking-v1/BACKTRACKING_TESTS.json')),
 simulator_truth_to_policy_or_learning_added=False,training_or_QAT_backend_changed=False)
# Prefix proofs use immutable actual public frames and raw comparison lines,
# not a mutable live status file or an asserted task-success flag.
frames=[D/'seed202610902'/('public-observation-%%03d.pt'%%i) for i in range(3)]
value['actual_public_prefix_frames']=[bind(p) for p in frames]
lines=(D/'seed202610902/native/202610902/private-buffered-shadow-comparisons.jsonl').read_text().splitlines()[:3]
value['first_three_live_shadow_lines_sha256']=hashlib.sha256(('\n'.join(lines)+'\n').encode()).hexdigest()
print(json.dumps(value))
'''%D
        admission=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
        names=['correlated_mppi_candidate.py','feasible_mppi_backtracking.py','buffered_native_geometry_qa.py','batched_phase_geometry.py']
        for name in names:
            raw=s.open(D+'/package/'+name,'rb').read()
            if (HERE/name).exists() and (HERE/name).read_bytes()!=raw:raise RuntimeError('Local helper differs from measured native source:'+name)
            (HERE/name).write_bytes(raw)
        raw=s.open(D+'/package/visual_observability_mppi.py','rb').read()
        (HERE/'visual_observability_robot_domain.py').write_bytes(raw)
        names+=['visual_observability_robot_domain.py','native_implementation_patch_v12.py','bind_completed_native_v12.py',
            'completed_teacher_numerical_preflight_v12.py']
        admission['source_files']={name:sha(HERE/name) for name in names}
        # Source-only construction uses genuine existing template files. It
        # never rewrites a partial checkpoint's counters to mimic completion.
        old=R+'/intermediate-M0-H5-complete-native-v24-temporal-RGB/package'
        policy=s.open(old+'/diagnostic_policy.py','rb').read().decode()
        driver=s.open(old+'/run_diagnostic_native.py','rb').read().decode()
        patched_policy=policy_source(policy);patched_driver=driver_source(driver)
        check=HERE/'completed-teacher-v12-source-build';check.mkdir(exist_ok=True)
        (check/'policy-construction-only.py').write_text(patched_policy,encoding='utf-8')
        (check/'driver-construction-only.py').write_text(patched_driver,encoding='utf-8')
        built=runpy.run_path(str(HERE/'transfer_completed_native_v12.py'),run_name='validate_source_only')
        expanded=built['source']
        assert 'canonical-runtime-v18-stable-RGB-contact-likelihood' in expanded
        assert 'canonical-runtime-v19-selected-normal-adjoint' not in expanded
        assert expanded.index('"$QAWM_NATIVE_PYTHON" "$O/bind_completed_native_v12.py"')<expanded.index('"$QAWM_NATIVE_PYTHON" -u "$O/completed_teacher_numerical_preflight_v12.py"')
        for name in built['helpers']:
            if name!='COMPLETED_NATIVE_IMPLEMENTATION_V12_ADMISSION.json':assert (HERE/name).is_file(),name
        sourcecheck=dict(phase='source_construction_checked_without_model_or_GPU_execution',
            real_H5_template_path=old,modified_checkpoint_counters=False,GPU_jobs_started=0,optimizer_updates=0,
            binder_source_sha256=sha(HERE/'bind_completed_native_v12.py'),
            watcher_source_sha256=sha(HERE/'transfer_completed_native_v12.py'),expanded_watcher_sha256=hashlib.sha256(expanded.encode()).hexdigest(),
            patched_policy_sha256=sha(check/'policy-construction-only.py'),patched_driver_sha256=sha(check/'driver-construction-only.py'))
        (check/'SOURCE_CONSTRUCTION.json').write_text(json.dumps(sourcecheck,indent=2),encoding='utf-8')
        admission['source_construction_check']=sourcecheck
        (HERE/'COMPLETED_NATIVE_IMPLEMENTATION_V12_ADMISSION.json').write_text(json.dumps(admission,indent=2),encoding='utf-8')
        for name in built['helpers']:assert (HERE/name).is_file(),name
    finally:s.close();c.close()
    old=json.loads((HERE/'COMPLETED_NATIVE_V10_TRANSFER_STATUS.json').read_text(encoding='utf-8'))
    if old['phase'] not in ['awaiting_complete_contact_rich_M0','awaiting_actual_completed_teacher_worker_exit']:
        raise RuntimeError('Previous teacher handoff is already active; inspect without interrupting transfer')
    oldpid=int(old['pid'])
    script=("[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new();"
        "$taskWatcher=Get-CimInstance Win32_Process -Filter 'ProcessId = "+str(oldpid)+"';"
        "if ($null -ne $taskWatcher) {if (-not $taskWatcher.CommandLine.Contains('transfer_completed_native_v10.py')) {throw 'Watcher identity changed'};"
        "Stop-Process -Id "+str(oldpid)+" -ErrorAction Stop;};")
    subprocess.run(['powershell','-NoProfile','-Command',script],check=True,timeout=20,creationflags=subprocess.CREATE_NO_WINDOW)
    child=subprocess.Popen([sys.executable,'-u',str(HERE/'transfer_completed_native_v12.py')],cwd=str(HERE),
        stdout=(HERE/'completed-native-v12-owner.stdout.log').open('ab'),stderr=(HERE/'completed-native-v12-owner.stderr.log').open('ab'),
        creationflags=subprocess.CREATE_NO_WINDOW)
    time.sleep(2)
    if child.poll() is not None:
        rollback=subprocess.Popen([sys.executable,'-u',str(HERE/'transfer_completed_native_v10.py')],cwd=str(HERE),
            stdout=(HERE/'completed-native-v10-rollback.log').open('ab'),stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        raise RuntimeError('v12 watcher exited; previous watcher restored, PID='+str(rollback.pid))
    value=dict(phase='actual_complete_teacher_measured_pipeline_watcher_active',pid=child.pid,previous_watcher_pid=oldpid,
        watcher_source_sha256=sha(HERE/'transfer_completed_native_v12.py'),binder_source_sha256=sha(HERE/'bind_completed_native_v12.py'),
        numerical_preflight_source_sha256=sha(HERE/'completed_teacher_numerical_preflight_v12.py'),
        actual_complete_teacher_required=True,backend='v18',current_GPU_training_or_native_trial_interrupted=False,
        future_model_specific_numerical_calibration_required=True,formal_SR=None,epoch=time.time())
    (HERE/'COMPLETED_TEACHER_WATCHER_V12_DEPLOY.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
    print(json.dumps(value))
if __name__=='__main__':main()
