"""Publish matched 10um tests; retain 5um scores from the exact same executions."""
from pathlib import Path
import json,math,os,shutil,time,traceback
from dual_xy_endpoint_metrics_v124 import read,sha,bind,save,evaluate_attempt

F=Path(__file__).resolve().parent
S=F.parent
VARIANTS=['M0','A1','A2','A3']


def collect():
    contract=bind(F/'EVALUATION_ENDPOINT_CONTRACT.json')
    protocol=read(F/'PROTOCOL.json');pilot=S/'jobs'/protocol['development_job']
    plans={pilot.name:read(pilot/'plan.json')}
    for tag in list(protocol['formal_job_names'].values())+[j.name for j in (S/'jobs').glob('M0-PTQ-*-H10')]+[j.name for j in (S/'jobs').glob('M0-QAT-*-H10')]:
        p=S/'jobs'/tag/'plan.json'
        if p.exists() and read(p).get('endpoint_metric_contract')==contract:
            plans[tag]=read(p)
    # Previous complete development runs are explicitly retrospective reports,
    # never promoted to the independent cohort or silently used as new trials.
    for tag in ['M0-release-pruning-v42-development-H10','M0-precision-executor-v90-development-H10']:
        p=S/'jobs'/tag/'plan.json'
        if p.exists():plans[tag]=read(p)
    summary={}
    for tag,plan in plans.items():
        metrics=[]
        for seed in plan['episode_seeds']:
            value=evaluate_attempt(S/'jobs'/tag,seed,contract)
            if value is not None:
                metrics.append(dict(seed=seed,complete=bool(value['primary_xy10um']['complete']),
                    success_xy10um=value['primary_xy10um']['success'],success_xy5um=value['secondary_xy5um']['success'],
                    executed_controls=value['executed_controls'],original_outcome=value['original_outcome'],
                    primary=value['primary_xy10um'],secondary=value['secondary_xy5um'],
                    sidecar=bind(S/'jobs'/tag/('seed'+str(seed))/'ENDPOINT_XY5_XY10_V124.json')))
        n=len(metrics);s10=sum(x['success_xy10um'] for x in metrics);s5=sum(x['success_xy5um'] for x in metrics)
        summary[tag]=dict(split=plan['split'],planned=len(plan['episode_seeds']),completed_attempts=n,
            successes_xy10um=s10,successes_xy5um=s5,all_attempts_complete=n==len(plan['episode_seeds']),
            SR_xy10um=s10/n if n else None,SR_xy5um=s5/n if n else None,
            formal_SR_xy10um=s10/n if n and n==len(plan['episode_seeds']) and plan['split']=='final_test' else None,
            attempts=metrics)
    save(F/'DUAL_THRESHOLD_RESULTS.json',dict(epoch=time.time(),primary_xy_tolerance_m=10e-6,
        secondary_xy_tolerance_m=5e-6,all_failed_attempts_retained=True,jobs=summary))
    return summary


def cycle():
    protocol=read(F/'PROTOCOL.json');rows=collect();tag=protocol['development_job'];development=rows[tag]
    pilot=S/'jobs'/tag;attempts=development['attempts']
    status=dict(schema='qawm-common-xy10um-publisher-v124',pid=os.getpid(),epoch=time.time(),
        primary_xy_tolerance_m=10e-6,secondary_xy_tolerance_m=5e-6,
        development_complete=len(attempts),development_required=development['planned'],published=[],formal_SR=None)
    if (pilot/'ENGINEERING_REPAIR_REQUIRED.json').exists():
        return dict(status,phase='development_infrastructure_repair_required')
    if len(attempts)!=development['planned']:
        return dict(status,phase='waiting_prespecified_full_development_trials')
    successes=sum(a['success_xy10um'] for a in attempts)
    status['development_successes_xy10um']=successes
    status['development_successes_xy5um']=sum(a['success_xy5um'] for a in attempts)
    if successes<protocol['development_acceptance']['minimum_successes']:
        return dict(status,phase='development_criterion_failed_no_formal_promotion')
    acceptance=F/'DEVELOPMENT_ACCEPTANCE.json'
    if not acceptance.exists():
        save(acceptance,dict(phase='prospective_xy10um_acceptance_passed',epoch=time.time(),
            requirement=protocol['development_acceptance'],attempts=attempts,
            posthoc_reassessment_of_development_explicit=True,independent_test_outcomes_used=False,
            endpoint_metric_contract=bind(F/'EVALUATION_ENDPOINT_CONTRACT.json'),formal_SR=None))
    for variant in VARIANTS:
        src=S/'jobs'/(variant+'-synchronous-H10')
        if not (src/'plan.json').exists():continue
        training=read(src/'plan.json');receipt=read(src/'training-receipt.json')
        if any(receipt['actual_phase_updates'].get('H'+str(h))!=100 for h in [1,5,10]):continue
        if sha(src/'checkpoint.pt')!=training['checkpoint']['sha256']:
            raise RuntimeError('Frozen checkpoint changed')
        tag=protocol['formal_job_names'][variant];target=S/'jobs'/tag
        if (target/'plan.json').exists():
            p=read(target/'plan.json')
            if p['checkpoint']['sha256']!=training['checkpoint']['sha256'] or p['endpoint_protocol']['xy_tolerance_m']!=10e-6:
                raise RuntimeError('Published independent plan differs')
            status['published'].append(tag);continue
        target.mkdir(exist_ok=True)
        for name in ['checkpoint.pt','training-receipt.json','export-source.json']:
            if (src/name).exists():shutil.copy2(src/name,target/name)
        plan=read(F/'BASE_PLAN.json')
        plan.update(variant=variant,deployment_id=variant,checkpoint=bind(target/'checkpoint.pt'),
            frozen_training_receipt=bind(target/'training-receipt.json'),diagnostic_execution_receipt=bind(target/'training-receipt.json'),
            split='final_test',episode_seeds=read(F/'CAMPAIGN_CONTRACT.json')['test_seeds'],
            reset_catalogue=bind(F/'final-reset-catalogue.json'),reset_contract=bind(F/'final-reset-contract.json'),
            executor_agreement_receipt=str(target/'FIRST_EXECUTOR_AGREEMENT.json'),
            repaired_training_provenance=training['repaired_training_provenance'],trained_horizon=10,
            interim_training_progress=False,full_training_stage_complete=True,
            prospective_release_score_development_acceptance=bind(acceptance))
        save(target/'plan.json',plan);status['published'].append(tag)
    status['phase']='accepted_development_publishing_prespecified_final_models'
    return status


if __name__=='__main__':
    deadline=time.time()+7*86400
    while time.time()<deadline:
        try:save(F/'PUBLISHER_STATUS.json',cycle())
        except Exception as error:
            save(F/'PUBLISHER_STATUS.json',dict(pid=os.getpid(),phase='requires_repair',error=repr(error),
                traceback=traceback.format_exc(),epoch=time.time(),formal_SR=None))
        time.sleep(30)
