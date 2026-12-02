"""Activate the explicitly requested public stop and fixed observation protocol."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,os,shutil,signal,subprocess,time,traceback,sys

F=Path(__file__).resolve().parent
S=F.parent
P=S/'package-public-stop-v126'
sys.path.insert(0,str(P))
PY='/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))


def save(path,value):
    path=Path(path);temp=path.with_suffix('.pending');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def proc(pid):
    p=Path('/proc')/str(pid)
    try:
        fields=(p/'stat').read_text().rsplit(')',1)[1].split()
        return dict(cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(),state=fields[0],start_ticks=fields[19])
    except FileNotFoundError:return None


def main():
    if (F/'START.json').exists():print(json.dumps(read(F/'START.json')));return
    proof=read(F/'CPU_QUALIFICATION_COMPLETE.json')
    assert proof['phase']=='complete'
    assert all(read(F/'CPU_PROTOCOL_CHECKS.json')['checks'].values())
    active=read(S/'ACTIVE_EVALUATION_FAMILY.json');old=Path(active['path'])
    assert old==S/'xy10um-v124'
    assert not read(old/'PUBLISHER_STATUS.json').get('published')
    oldbase=read(old/'BASE_PLAN.json');base=dict(oldbase)
    contract=read(old/'CAMPAIGN_CONTRACT.json');test_seeds=contract['test_seeds']
    for path in (S/'jobs').glob('*/ASSIGNED-*.json'):
        assignment=read(path)
        assert assignment.get('seed',assignment.get('episode_seed')) not in test_seeds
    m=read(P/'source-manifest.json')
    for name,digest in m['files'].items():assert sha(P/name)==digest
    package=dict(path=str(P),sha256=sha(P/'source-manifest.json'))
    from public_completion_monitor_v126 import CompletionSettings
    from dataclasses import asdict
    finish=dict(schema='qawm-user-public-completion-fixed1s-v126',epoch=time.time(),
        local_time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        user_instruction='300步作为超时上限；根据双RGB和机器人状态确认放置、撤离；固定1秒稳定观察；所有模型同一规则',
        public_monitor_settings=asdict(CompletionSettings()),maximum_controls_includes_observation=True,
        shared_across_all_models_ablations_and_precision_profiles=True,
        fresh_two_view_RGB_geometry_and_RGB_square_target_only=True,
        declared_CAD_and_public_robot_telemetry_for_conservative_clearance=True,
        no_simulator_truth_or_policy_world_prediction_enters_trigger=True,
        observation_actions='Exactly10zero normalized command increments retain the current standard servo references',
        physical_dynamics_continue_at600Hz_with60substeps_per_control=True,
        no_object_state_writes_or_new_grasp_alignment_release_controller=True,
        observation_window_never_extended_or_restarted_using_private_scores=True,
        incomplete_window_or_no_public_completion_at300_is_failure=True,
        primary_xy_tolerance_m=10e-6,secondary_xy_tolerance_m=5e-6,
        unchanged_private_lift_support_clearance_contact_force_speed_angular_and_drift_thresholds=True,
        policy_inference_timing_excludes_observation_servo_intervals_monitor_time_logged_separately=True,
        model_weights_data_architecture_training_objectives_and_task_MPC_unchanged=True,
        CPU_qualification=bind(F/'CPU_QUALIFICATION_COMPLETE.json'),public_replay=bind(F/'PUBLIC_REPLAY_PROOF.json'),
        old_fixed_horizon_results_remain_separate=True)
    save(F/'PUBLIC_COMPLETION_CONTRACT.json',finish)
    endpoint_protocol=dict(oldbase['endpoint_protocol'],metric_version='cube-lift-place-public-stop-v126-xy10um')
    metric=dict(read(old/'EVALUATION_ENDPOINT_CONTRACT.json'),schema='qawm-primary-xy10um-public-completion-v126',
        epoch=time.time(),primary_protocol=endpoint_protocol,
        public_completion_contract=bind(F/'PUBLIC_COMPLETION_CONTRACT.json'),
        implementation=bind(P/'isolated_endpoint_public_stop_v126.py'),
        previous_fixed300_protocol=bind(old/'EVALUATION_ENDPOINT_CONTRACT.json'),
        fixed300controls_final10stability_lift_support_withdrawal_contact_and_motion_conditions_unchanged=False,
        maximum300_controls_fixed10_observation_and_all_physical_scoring_limits=True,
        frozen_before_any_independent32tests=True)
    save(F/'EVALUATION_ENDPOINT_CONTRACT.json',metric)
    for name in ['final-reset-catalogue.json','final-reset-contract.json','CONSTRAINT_CONTRACT.json','INFERENCE_EXECUTOR_CONTRACT.json']:
        shutil.copy2(old/name,F/name)
    contract.update(parent_contract=bind(old/'CAMPAIGN_CONTRACT.json'),epoch=time.time(),
        endpoint_revision='shared-public-completion-fixed1s-v126',endpoint_metric_contract=bind(F/'EVALUATION_ENDPOINT_CONTRACT.json'),
        public_completion_contract=bind(F/'PUBLIC_COMPLETION_CONTRACT.json'),
        final_results='Frozen H10checkpoint,32fresh paired resets per model; maximum300totalcontrols with public completion followed by exactly10observation controls')
    save(F/'CAMPAIGN_CONTRACT.json',contract)
    base.update(package=package,development_source=package,policy=bind(P/'diagnostic_policy.py'),diagnostic_policy=bind(P/'diagnostic_policy.py'),
        endpoint_evaluator=bind(P/'isolated_endpoint_public_stop_v126.py'),endpoint_protocol=endpoint_protocol,
        endpoint_metric_contract=bind(F/'EVALUATION_ENDPOINT_CONTRACT.json'),
        public_completion_contract=bind(F/'PUBLIC_COMPLETION_CONTRACT.json'),
        fixed10_campaign_contract=bind(F/'CAMPAIGN_CONTRACT.json'),early_success_stop=True,
        declared_tool_static_constraint=bind(F/'CONSTRAINT_CONTRACT.json'),
        inference_executor_contract=bind(F/'INFERENCE_EXECUTOR_CONTRACT.json'))
    # Verify the exact complete M0 still restores and performs its original
    # full physical transition/scoring; no SDK/GPU is started by this check.
    cpu=read(S/'memory-safe-executor-v114/CPU_TEST_PLAN.json')
    for key in ['package','development_source','policy','diagnostic_policy','endpoint_evaluator','endpoint_protocol','endpoint_metric_contract','public_completion_contract','fixed10_campaign_contract','early_success_stop','declared_tool_static_constraint','inference_executor_contract']:
        cpu[key]=base[key]
    save(F/'CPU_TEST_PLAN.json',cpu)
    text=(S/'memory-safe-executor-v114/full_model_cpu_integration.py').read_text().replace('qawm-complete-memory-safe-executor-CPU-v114','qawm-complete-public-stop-CPU-v126')
    (F/'full_model_cpu_integration.py').write_text(text)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TORCH_COMPILE_DISABLE='1')
    with (F/'full-model-cpu.log').open('w') as log:
        check=subprocess.run([PY,str(F/'full_model_cpu_integration.py')],env=env,cwd='/opt/data/private/qawm_assembly',stdout=log,stderr=subprocess.STDOUT,timeout=240)
    if check.returncode:raise RuntimeError((F/'full-model-cpu.log').read_text()[-4500:])
    base['static_constraint_integration_proof']=bind(F/'FULL_MODEL_CPU_INTEGRATION.json');save(F/'BASE_PLAN.json',base)
    pilot_tag='M0-public-stop-v126-development-H10'
    tags={v:v+'-public-stop-xy10-v126-H10' for v in ['M0','A1','A2','A3']}
    protocol=read(old/'PROTOCOL.json');accept=dict(protocol['development_acceptance']);accept.pop('full_controls',None)
    accept.update(maximum_controls=300,observation_controls=10,termination_protocol='public-completion-fixed1s-v126')
    protocol.update(schema='qawm-matched-public-completion-fixed1s-v126',epoch=time.time(),parent_protocol=bind(old/'PROTOCOL.json'),
        source_package=package,development_job=pilot_tag,formal_job_names=tags,success_endpoint=endpoint_protocol,
        endpoint_metric_contract=base['endpoint_metric_contract'],public_completion_contract=base['public_completion_contract'],
        development_acceptance=accept,all_these_test_seeds_unconsumed=True,formal_SR=None,
        old_current_episode_runs_to_completion=False,
        user_authorized_old_development_interruption_for_new_termination_protocol=True,
        old_fixed300results_not_reclassified_as_new_protocol_results=True)
    save(F/'PROTOCOL.json',protocol)
    job=S/'jobs'/pilot_tag;job.mkdir(exist_ok=False);training=S/'jobs/M0-synchronous-H10'
    for name in ['checkpoint.pt','training-receipt.json','export-source.json']:
        if (training/name).exists():shutil.copy2(training/name,job/name)
    plan=dict(base)
    plan.update(variant='M0',deployment_id='M0',split='development',episode_seeds=contract['development_seeds'],
        reset_catalogue=bind(S/'development-reset-catalogue.json'),reset_contract=bind(S/'development-reset-contract.json'),
        checkpoint=bind(job/'checkpoint.pt'),frozen_training_receipt=bind(job/'training-receipt.json'),diagnostic_execution_receipt=bind(job/'training-receipt.json'),
        repaired_training_provenance=read(training/'plan.json')['repaired_training_provenance'],trained_horizon=10,
        interim_training_progress=False,full_training_stage_complete=True,executor_agreement_receipt=str(job/'FIRST_EXECUTOR_AGREEMENT.json'))
    save(job/'DEVELOPMENT_SUPERSEDED.json',dict(schema='qawm-atomic-public-stop-handoff-v126',phase='preparing_common_protocol'))
    save(job/'plan.json',plan)
    # Stop only old owned CPU publication/followup processes. No A100 training
    # process or any other user's GPU work is signalled.
    oldpublisher=read(old/'START.json')['publisher_pid']
    state=proc(oldpublisher)
    if state and state['cmd']:
        assert 'xy10_evaluation_publisher_v124.py' in state['cmd'];os.kill(oldpublisher,signal.SIGTERM)
    follow=read(S/'QAT_FOLLOWUP_STATUS_V93.json');followpid=follow['pid'];followproc=proc(followpid)
    if followproc and followproc['cmd']:
        assert 'native_qat_followup_dynamic_v93.py' in followproc['cmd']
        assert follow['phase'].startswith('waiting_')
        children=(Path('/proc')/str(followpid)/'task'/str(followpid)/'children').read_text().strip()
        assert not children,'Quantized followup has active child';os.kill(followpid,signal.SIGTERM)
    save(old/'PUBLISHER_SUPERSEDED_PUBLIC_STOP_V126.json',dict(epoch=time.time(),reason=finish['user_instruction'],old_publisher_pid=oldpublisher))
    old_owner=read(S/'EVALUATION_STATUS.json');ownerpid=old_owner['pid'];workerpid=old_owner.get('worker_pid')
    ownerproc=proc(ownerpid);workerproc=proc(workerpid)
    assert ownerproc and 'fixed10_native_evaluation_owner_repaired_v5.py' in ownerproc['cmd']
    oldjob=S/'jobs'/old_owner['job']
    save(oldjob/'DEVELOPMENT_SUPERSEDED.json',dict(schema='qawm-user-authorized-public-stop-amendment-v126',epoch=time.time(),
        reason=finish['user_instruction'],all_existing_trace_files_retained=True,no_completed_result_relabelled=True))
    stop_record=dict(epoch=time.time(),user_instruction=finish['user_instruction'],old_owner=old_owner,
        old_owner_process=ownerproc,old_worker_process=workerproc,new_package=package,
        reason='Explicitly superseded fixed300development protocol; preserve interruption separately, then start clean process')
    save(F/'OLD_PROTOCOL_HANDOFF.json',stop_record)
    # The old supervisor has a reviewed bounded finally-clause which closes
    # only its own GPU child before releasing the lease.
    os.kill(ownerpid,signal.SIGTERM)
    until=time.time()+100
    while time.time()<until:
        owner_now=proc(ownerpid);worker_now=proc(workerpid)
        owner_done=owner_now is None or owner_now['state']=='Z'
        worker_done=worker_now is None or worker_now['state']=='Z'
        if owner_done and worker_done:break
        time.sleep(2)
    else:raise RuntimeError('Old owned supervisor did not finish its bounded child cleanup')
    out=oldjob/('seed'+str(old_owner['seed']))
    if not (out/'PAIRED_ATTEMPT.json').exists():
        status=read(out/'status.json')
        save(out/'PAIRED_ATTEMPT.json',dict(episode_seed=old_owner['seed'],success=False,
            outcome='user_authorized_protocol_superseded_development',executed_controls=status.get('executed_controls',0),
            actual_status=status,worker_pid=workerpid,old_fixed_horizon_required=300,
            all_partial_recordings_retained=True,interruption_is_not_new_protocol_success=True,
            new_protocol=bind(F/'PUBLIC_COMPLETION_CONTRACT.json'),formal_SR=None))
    migrated=[]
    for target in list((S/'jobs').glob('M0-PTQ-*-H10'))+list((S/'jobs').glob('M0-QAT-*-H10')):
        assert not list(target.glob('ASSIGNED-*.json'))
        p=read(target/'plan.json');save(target/'PLAN_BEFORE_PUBLIC_STOP_V126.json',p)
        for key in ['package','development_source','policy','diagnostic_policy','endpoint_evaluator','endpoint_protocol','endpoint_metric_contract','public_completion_contract','fixed10_campaign_contract','early_success_stop','declared_tool_static_constraint','inference_executor_contract','static_constraint_integration_proof']:
            p[key]=base[key]
        p.update(reset_catalogue=bind(F/'final-reset-catalogue.json'),reset_contract=bind(F/'final-reset-contract.json'))
        save(target/'plan.json',p);migrated.append(target.name)
    pointer=dict(schema='qawm-active-immutable-evaluation-family-control-v93',path=str(F),package=package,
        static_constraint=base['declared_tool_static_constraint'],development_job=pilot_tag,formal_job_names=tags,
        endpoint_metric_contract=base['endpoint_metric_contract'],public_completion_contract=base['public_completion_contract'],
        primary_xy_tolerance_m=10e-6,secondary_xy_tolerance_m=5e-6,epoch=time.time())
    save(F/'PREVIOUS_ACTIVE_FAMILY.json',active);save(S/'ACTIVE_EVALUATION_FAMILY.json',pointer)
    save(S/'REQUIRED_PHYSICS_PROFILE.json',dict(package=package,formal_test_requires_repaired_training_provenance=True,
        reason='User-authorized shared public completion and fixed1s observation, maximum300controls',protocol=bind(F/'PROTOCOL.json')))
    launch_env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',QAWM_NATIVE_PYTHON=PY,
        PYTHONPATH='/opt/data/private/qawm_assembly:/opt/data/private/qawm_assembly/Mini:/opt/data/private/qawm_assembly/src')
    for name in ['CUDA_VISIBLE_DEVICES','TORCH_COMPILE_DISABLE','QAWM_DEVELOPMENT_LEASE_FD']:launch_env.pop(name,None)
    publisher=subprocess.Popen([PY,'-u',str(F/'public_stop_evaluation_publisher_v126.py')],env=launch_env,cwd=str(F),stdout=(F/'publisher.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
    followup=subprocess.Popen([PY,'-u',str(S/'native_qat_followup_public_stop_v126.py')],env=launch_env,cwd=str(S),stdout=(F/'quant-followup.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
    (job/'DEVELOPMENT_SUPERSEDED.json').unlink()
    owner=subprocess.Popen([PY,'-u',str(S/'fixed10_native_evaluation_owner_public_stop_v126.py')],env=launch_env,cwd=str(S),stdout=(F/'native-owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
    result=dict(epoch=time.time(),publisher_pid=publisher.pid,native_owner_pid=owner.pid,quant_followup_pid=followup.pid,
        active_family=pointer,old_development_interruption_preserved=bind(out/'PAIRED_ATTEMPT.json'),
        actual_complete_M0_CPU_integration=bind(F/'FULL_MODEL_CPU_INTEGRATION.json'),
        public_RGB_trigger_replay=bind(F/'PUBLIC_REPLAY_PROOF.json'),migrated_unassigned_quantized_plans=migrated,
        A100_training_untouched=True,new_native_success_still_pending=True,formal_SR=None)
    save(F/'START.json',result);print(json.dumps(result))


if __name__=='__main__':
    try:main()
    except BaseException as error:
        save(F/'ACTIVATION_ERROR.json',dict(epoch=time.time(),error=repr(error),traceback=traceback.format_exc()))
        raise
