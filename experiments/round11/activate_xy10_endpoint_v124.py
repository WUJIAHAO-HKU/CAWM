"""User-authorized10um Task2 endpoint, frozen before independent evaluation."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,os,shutil,signal,subprocess,time
from dual_xy_endpoint_metrics_v124 import read,sha,bind,save,cpu_check

F=Path(__file__).resolve().parent
S=F.parent


def main():
    if (F/'START.json').exists():
        print(json.dumps(read(F/'START.json')));return
    active=read(S/'ACTIVE_EVALUATION_FAMILY.json')
    old=Path(active['path'])
    assert old==S/'memory-safe-executor-v114','Unreviewed active family'
    assert not read(old/'PUBLISHER_STATUS.json').get('published')
    base=read(old/'BASE_PLAN.json')
    assert base['endpoint_protocol']['xy_tolerance_m']==5e-6
    test_seeds=read(old/'CAMPAIGN_CONTRACT.json')['test_seeds']
    assert len(test_seeds)==32 and len(set(test_seeds))==32
    for p in (S/'jobs').glob('*/ASSIGNED-*.json'):
        row=read(p)
        assert row.get('seed',row.get('episode_seed')) not in test_seeds,'Independent test already consumed'
    cpu_check(base['endpoint_evaluator'],F/'ENDPOINT_CPU_CHECKS.json')
    new_protocol=dict(base['endpoint_protocol'],xy_tolerance_m=10e-6,metric_version='cube-lift-place-v2-xy10um-primary-v124')
    metric=dict(schema='qawm-user-authorized-Task2-xy10um-v124',epoch=time.time(),
        local_time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        user_instruction='把门槛降为10微米吧',
        change='Task2 horizontal target error tolerance5um to10um only',
        primary_protocol=new_protocol,secondary_protocol=base['endpoint_protocol'],
        primary_name='SR@10um',secondary_name='SR@5um',
        implementation=base['endpoint_evaluator'],CPU_checks=bind(F/'ENDPOINT_CPU_CHECKS.json'),
        chosen_after_development_observation=True,frozen_before_any_of_original32_independent_tests=True,
        original_results_and_protocols_preserved=True,
        all_models_ablations_and_quantized_profiles_share_this_endpoint=True,
        fixed300controls_final10stability_lift_support_withdrawal_contact_and_motion_conditions_unchanged=True,
        training_checkpoints_data_objectives_planner_targets_and_actions_unchanged=True,
        all_incomplete_and_failed_attempts_retained=True,
        no_early_success_stop_or_hold=True,not_an_80percent_success_claim=True)
    save(F/'EVALUATION_ENDPOINT_CONTRACT.json',metric)
    contract_binding=bind(F/'EVALUATION_ENDPOINT_CONTRACT.json')
    for name in ['final-reset-catalogue.json','final-reset-contract.json','CONSTRAINT_CONTRACT.json','INFERENCE_EXECUTOR_CONTRACT.json']:
        shutil.copy2(old/name,F/name)
    campaign=read(old/'CAMPAIGN_CONTRACT.json')
    campaign.update(parent_contract=bind(old/'CAMPAIGN_CONTRACT.json'),epoch=time.time(),
        endpoint_revision='Task2-primary-xy10um-secondary-xy5um-v124',endpoint_metric_contract=contract_binding)
    save(F/'CAMPAIGN_CONTRACT.json',campaign)
    base.update(endpoint_protocol=new_protocol,endpoint_metric_contract=contract_binding,
        fixed10_campaign_contract=bind(F/'CAMPAIGN_CONTRACT.json'),
        declared_tool_static_constraint=bind(F/'CONSTRAINT_CONTRACT.json'),
        inference_executor_contract=bind(F/'INFERENCE_EXECUTOR_CONTRACT.json'))
    save(F/'BASE_PLAN.json',base)
    tags={v:v+'-xy10um-v124-H10' for v in ['M0','A1','A2','A3']}
    protocol=read(old/'PROTOCOL.json')
    protocol.update(schema='qawm-matched-primary-xy10um-v124',epoch=time.time(),
        parent_protocol=bind(old/'PROTOCOL.json'),source_package=active['package'],
        success_endpoint=new_protocol,endpoint_metric_contract=contract_binding,
        primary_success_metric='SR@10um',secondary_success_metric='SR@5um',
        development_job=active['development_job'],formal_job_names=tags,
        original_fresh_test_seeds_retained=True,all_these_test_seeds_unconsumed=True,
        all_task_score_training_sensing_budget_endpoint_values_unchanged=False,
        amended_field_only='endpoint_protocol.xy_tolerance_m5e-6to10e-6; metric version and reporting metadata',
        existing_development_trials_finish_under_their_original_plan_then_receive_separate_dual_threshold_sidecars=True,
        no_independent_test_selected_or_repeated_using_evaluation_results=True,formal_SR=None)
    save(F/'PROTOCOL.json',protocol)
    # Stop only this verified CPU publication loop. The assigned GPU episode
    # and the complete scientific deployment package are left running.
    oldstart=read(old/'START.json');pid=oldstart['publisher_pid'];proc=Path('/proc')/str(pid)/'cmdline'
    if proc.exists() and proc.read_bytes():
        assert b'memory_safe_evaluation_publisher_v114.py' in proc.read_bytes()
        os.kill(pid,signal.SIGTERM)
    assert not read(old/'PUBLISHER_STATUS.json').get('published')
    save(old/'PUBLISHER_SUPERSEDED_XY10_V124.json',dict(epoch=time.time(),
        reason='Explicit user10um endpoint amendment; old5um outcomes remain immutable',
        current_GPU_trial_interrupted=False,old_publisher_pid=pid))
    migrated=[]
    for job in list((S/'jobs').glob('M0-PTQ-*-H10'))+list((S/'jobs').glob('M0-QAT-*-H10')):
        assert not list(job.glob('ASSIGNED-*.json'))
        p=read(job/'plan.json');save(job/'PLAN_BEFORE_XY10_V124.json',p)
        p.update(endpoint_protocol=new_protocol,endpoint_metric_contract=contract_binding,
            fixed10_campaign_contract=base['fixed10_campaign_contract'],
            declared_tool_static_constraint=base['declared_tool_static_constraint'],
            inference_executor_contract=base['inference_executor_contract'],
            reset_catalogue=bind(F/'final-reset-catalogue.json'),reset_contract=bind(F/'final-reset-contract.json'))
        save(job/'plan.json',p);migrated.append(job.name)
    pointer=dict(schema='qawm-active-immutable-evaluation-family-control-v93',path=str(F),
        package=active['package'],static_constraint=base['declared_tool_static_constraint'],
        development_job=active['development_job'],formal_job_names=tags,
        endpoint_metric_contract=contract_binding,primary_xy_tolerance_m=10e-6,secondary_xy_tolerance_m=5e-6,epoch=time.time())
    save(F/'PREVIOUS_ACTIVE_FAMILY.json',active)
    save(S/'ACTIVE_EVALUATION_FAMILY.json',pointer)
    save(S/'REQUIRED_PHYSICS_PROFILE.json',dict(package=active['package'],
        formal_test_requires_repaired_training_provenance=True,
        reason='Same complete model/executor with explicitly authorized10um evaluation endpoint',protocol=bind(F/'PROTOCOL.json')))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    child=subprocess.Popen(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(F/'xy10_evaluation_publisher_v124.py')],
        env=env,cwd=str(F),stdout=(F/'publisher.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
    result=dict(epoch=time.time(),publisher_pid=child.pid,active_family=pointer,
        endpoint_metric_contract=contract_binding,migrated_unassigned_quantized_plans=migrated,
        current_GPU_trial_not_modified_or_restarted=True,training_restart_required=False,
        existing5um_outcomes_not_overwritten=True,new_formal_independent_results_still_required=True)
    save(F/'START.json',result);print(json.dumps(result))


if __name__=='__main__':main()
