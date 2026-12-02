"""Publish a completed corrected checkpoint into the existing exclusive queue."""
from pathlib import Path
import argparse,hashlib,json,sys,time

S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
D=S/'rigid-position-v182';P=S/'package-rigid-position-v186'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def bind(p):return dict(path=str(p),sha256=sha(p/'source-manifest.json') if p.is_dir() else sha(p))
def save(p,v):
    p=Path(p);q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--variant',required=True,choices=['M0','A1','A2','A3']);parser.add_argument('--horizon',required=True,type=int,choices=[1,5,10]);parser.add_argument('--split',choices=['development','final_test'],default='development');a=parser.parse_args()
    contract=read(D/'EVALUATION_CONTRACT.json');training=read(D/'TRAINING_PROTOCOL.json')
    job=S/'jobs'/('%s-rigid-position-v186-%s-H%d'%(a.variant,a.split,a.horizon));job.mkdir(exist_ok=True)
    receipt=read(job/'training-receipt.json');assert sha(job/'checkpoint.pt')==receipt['checkpoint_sha256']
    assert receipt['variant_id']==a.variant and receipt['trained_horizon']==a.horizon
    if (job/'plan.json').exists():
        plan=read(job/'plan.json');assert plan['checkpoint']['sha256']==receipt['checkpoint_sha256']
        print(json.dumps(dict(phase='already_bound',job=str(job),plan_sha256=sha(job/'plan.json'))));return
    if a.split=='final_test':
        approval=read(D/'FINAL_RUNTIME_FROZEN.json')
        assert approval['source']==bind(P) and approval['checkpoint_by_variant'][a.variant]==receipt['checkpoint_sha256']
        assert receipt['final_all600']
    original=read(S/'jobs/M0-resilient-transport-v147-H10/plan.json')
    old_package=original['package']['path']
    def relocate(v):
        if isinstance(v,list):return [relocate(x) for x in v]
        if isinstance(v,dict):
            changed={k:relocate(x) for k,x in v.items()}
            if isinstance(changed.get('path'),str) and changed['path'].startswith(str(P)) and 'sha256' in changed:changed=bind(Path(changed['path']))
            return changed
        if isinstance(v,str):return v.replace(old_package,str(P))
        return v
    plan=relocate(original)
    plan.update(variant=a.variant,trained_horizon=a.horizon,split=a.split,
        episode_seeds=contract['development_seeds'] if a.split=='development' else contract['test_seeds'],
        package=bind(P),development_source=bind(P),diagnostic_policy=bind(P/'diagnostic_policy.py'),
        checkpoint=bind(job/'checkpoint.pt'),frozen_training_receipt=bind(job/'training-receipt.json'),
        diagnostic_execution_receipt=bind(job/'training-receipt.json'),fixed10_campaign_contract=bind(D/'EVALUATION_CONTRACT.json'),
        uniform_training_protocol=bind(D/'TRAINING_PROTOCOL.json'),
        position_solver_bindings={n:bind(P/n) for n in ['rotational_position.py','full_support_position.py']},
        position_QP_acceleration=bind(P/'INSTANCE_ADMISSION_V186.json'),
        repaired_training_provenance=receipt['repaired_training_provenance'],
        executor_agreement_receipt=str(job/'executor-agreement-first-plan.json'),
        interim_training_progress=not receipt['final_all600'],intermediate_checkpoint=not receipt['final_all600'],
        full_training_curriculum_completed=receipt['final_all600'],full_training_stage_complete=True,
        deployment_id=job.name,runner_render_enabled=a.split=='development',
        training_scope='Matched fixed10 repaired600 continuation; inherited pretraining and source flags recorded',
        execution_scope='Frozen checkpoint development' if a.split=='development' else 'New32 matched independent final cohort',
        bind_before_execute='Actual completed repaired stage, checkpoint/physics hashes and first-plan reference agreement',
        first_plan_receipt_policy='One receipt per episode directory; no across-seed overwrite')
    for k in ['historical_intermediate_training_export','infrastructure_repair_of','paired_development_comparison']:
        plan.pop(k,None)
    if a.split=='development':
        plan['reset_catalogue']=bind(S/'development-reset-catalogue.json');plan['reset_contract']=bind(S/'development-reset-contract.json')
    else:
        plan['reset_catalogue']=bind(D/'final-reset-catalogue.json');plan['reset_contract']=bind(D/'final-reset-contract.json')
    sys.path.insert(0,str(P))
    from diagnostic_policy import diagnostic_execution_receipt,verify_source
    verify_source(plan['development_source']);readiness=diagnostic_execution_receipt(plan)
    # All staged paths and digests are ready before the job becomes visible.
    save(job/'BOUND_CHECKPOINT.json',dict(checkpoint=plan['checkpoint'],receipt=plan['frozen_training_receipt'],readiness=readiness,source=bind(P),epoch=time.time()))
    save(job/'plan.json',plan)
    # Existing running episode completes with its original plan. Future dispatch
    # moves to the new package; old incomplete cohorts and their results remain.
    if (S/'REQUIRED_PHYSICS_PROFILE.json').exists():
        old=read(S/'REQUIRED_PHYSICS_PROFILE.json')
        archive=D/'PREVIOUS_REQUIRED_PHYSICS_PROFILE.json'
        if not archive.exists():save(archive,old)
    save(S/'REQUIRED_PHYSICS_PROFILE.json',dict(package=bind(P),reason='Checkpoint-bound repaired training and inference; current episode finishes unchanged',epoch=time.time()))
    save(D/'NATIVE_QUEUE_READY.json',dict(job=str(job),plan_sha256=sha(job/'plan.json'),package=bind(P),published=True,SDK_started=False,epoch=time.time()))
    print(json.dumps(dict(phase='frozen_stage_published',job=str(job),plan_sha256=sha(job/'plan.json'),split=a.split,actual_phase_updates=receipt['actual_phase_updates'])))

if __name__=='__main__':main()
