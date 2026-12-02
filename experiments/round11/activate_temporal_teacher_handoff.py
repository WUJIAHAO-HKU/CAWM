"""Promote only measured observer implementation evidence to the teacher pilot.

This does not promote the intermediate weights, formal qualification flags,
success rate, or an approximate integration scheme to the completed teacher.
"""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from transfer_public_targets import connection,read
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'


def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        proof_code=r'''from pathlib import Path
import hashlib,json
R=Path(%r);D=R/'intermediate-M0-H5-complete-native-v24-temporal-RGB';T=R/'temporal-RGB-geometry-candidate-v2'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
status=json.loads((D/'seed202610902/status.json').read_text())
assert status['executed_controls']>=2,'Wait for two actually executed controls'
agreement=json.loads((D/'FIRST_EXECUTOR_AGREEMENT.json').read_text())
assert agreement['phase']=='accepted' and agreement['max_action_difference']==0 and agreement['candidate_and_mean_feasibility_equal']
plan=json.loads((D/'plan.json').read_text())
receipt=json.loads(Path(plan['frozen_training_receipt']['path']).read_text())
assert receipt['logical_parameters']==1098888 and receipt['phase_updates']==dict(grounding=5000,H1=100,H5=100,H10=0)
lines=(D/'seed202610902/public-policy-calls.jsonl').read_text().splitlines()[:2]
calls=[json.loads(line) for line in lines]
assert [call['index'] for call in calls]==[0,1] and not any(call.get('failed') for call in calls)
assert all(call['record']['planner'].get('temporal_RGB_measurement') for call in calls)
source=D/'package/temporal_rgb_keypoint_candidate.py'
assert sha(source)==sha(T/'temporal_rgb_keypoint_candidate.py')
frames=[D/'seed202610902'/('public-observation-%%03d.pt'%%i) for i in range(3)]
assert all(p.exists() for p in frames)
prefix=T/'NATIVE_PREFIX2_INTEGRATION.json'
value=dict(phase='actual_native_current_RGB_observer_integrated',actual_executed_controls=2,
    first_full_MPPI_agreement={k:agreement[k] for k in ['phase','max_action_difference','candidate_and_mean_feasibility_equal']},
    first_full_MPPI_receipt=bind(D/'FIRST_EXECUTOR_AGREEMENT.json'),
    plan=bind(D/'plan.json'),checkpoint=plan['checkpoint'],phase_updates=receipt['phase_updates'],
    full_architecture_parameters=receipt['logical_parameters'],tracking_source=bind(source),
    actual_public_frames=[bind(p) for p in frames],
    first_two_public_call_lines_sha256=hashlib.sha256(('\n'.join(lines)+'\n').encode()).hexdigest(),
    first_two_actions=[call['action'] for call in calls],
    current_RGB_measurements=[call['record']['planner']['temporal_RGB_measurement'] for call in calls],
    formal_Task2_success_claimed=False,scope='Implementation integration evidence only; intermediate complete architecture weights')
if prefix.exists():
 assert json.loads(prefix.read_text())==value,'Preserve immutable prefix proof'
else:prefix.write_text(json.dumps(value,indent=2))
admission=dict(schema='qawm-measured-temporal-RGB-observer-implementation-v2',
    source_sha256=sha(source),measurement_tests=bind(T/'MEASUREMENT_TESTS.json'),
    retained_development_replay=bind(T/'RESULT.json'),native_prefix_integration=bind(prefix),
    no_NN_module_removed=True,all_original_stereo_and_visibility_checks_retained=True,
    current_dual_RGB_only=True,simulator_truth_inputs_or_labels_added=False,
    completed_teacher_budget_required=dict(grounding=5000,H1=100,H5=100,H10=100),
    completed_teacher_actual_first_input_comparison_still_required=True,
    integration_resolution_for_completed_teacher_s=.0005,
    comparison_requirement='Use the same observation estimator for all compared variants before independent test',
    scope='Completed teacher DEVELOPMENT observation implementation; no formal SR qualification')
print(json.dumps(admission))
'''%R
        admission=json.loads(execute(c,'python3 -c '+shlex.quote(proof_code)))
        (HERE/'TEMPORAL_RGB_OBSERVER_ADMISSION.json').write_text(json.dumps(admission,indent=2),encoding='utf-8')
        raw=s.open(R+'/temporal-RGB-geometry-candidate-v2/temporal_rgb_keypoint_candidate.py','rb').read()
        if hashlib.sha256(raw).hexdigest()!=admission['source_sha256']:raise RuntimeError('Measured observer source changed')
        if hashlib.sha256((HERE/'temporal_rgb_keypoint_candidate.py').read_bytes()).hexdigest()!=admission['source_sha256']:
            raise RuntimeError('Local observer helper differs from actual native implementation')
    finally:s.close();c.close()

    old_status=json.loads((HERE/'COMPLETED_NATIVE_V9_TRANSFER_STATUS.json').read_text(encoding='utf-8'))
    old_pid=old_status['pid']
    stop_script=("[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new();"
        "$taskWatcher=Get-CimInstance Win32_Process -Filter 'ProcessId = "+str(int(old_pid))+"';"
        "if ($null -ne $taskWatcher) {"
        "if (-not $taskWatcher.CommandLine.Contains('transfer_completed_native_v9.py')) {throw 'Prior PID is not the owned watcher'};"
        "$taskCommand=$taskWatcher.CommandLine;Stop-Process -Id "+str(int(old_pid))+" -ErrorAction Stop;"
        "@{pid="+str(int(old_pid))+";command=$taskCommand;stopped=$true}|ConvertTo-Json -Compress"
        "} else {@{pid="+str(int(old_pid))+";stopped=$false;already_exited=$true}|ConvertTo-Json -Compress}")
    previous=json.loads(subprocess.check_output(['powershell','-NoProfile','-Command',stop_script],
        creationflags=subprocess.CREATE_NO_WINDOW,timeout=25).decode('utf-8-sig'))
    launch=dict(stdout=(HERE/'completed-native-v10-owner.stdout.log').open('ab'),
        stderr=(HERE/'completed-native-v10-owner.stderr.log').open('ab'),cwd=str(HERE),
        creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    worker=subprocess.Popen([sys.executable,'-u',str(HERE/'transfer_completed_native_v10.py')],**launch)
    time.sleep(2)
    if worker.poll() is not None:
        fallback=subprocess.Popen([sys.executable,'-u',str(HERE/'transfer_completed_native_v9.py')],**launch)
        raise RuntimeError('New watcher exited; restored previous watcher PID '+str(fallback.pid))
    deployed=dict(phase='measured_RGB_observer_completed_teacher_watcher_active',pid=worker.pid,
        previous_owned_watcher_pid=old_pid,previous_command=previous,epoch=time.time(),
        watcher_source_sha256=hashlib.sha256((HERE/'transfer_completed_native_v10.py').read_bytes()).hexdigest(),
        binder_source_sha256=hashlib.sha256((HERE/'bind_completed_native_v10.py').read_bytes()).hexdigest(),
        actual_observer_implementation_evidence=admission,
        formal_training_or_QAT_changed=False,intermediate_teacher_promoted=False,formal_SR=None)
    (HERE/'TEMPORAL_TEACHER_WATCHER_V10_DEPLOY.json').write_text(json.dumps(deployed,indent=2),encoding='utf-8')
    print(json.dumps(dict(pid=worker.pid,previous_owned_watcher_stopped=old_pid,formal_SR=None)))


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
