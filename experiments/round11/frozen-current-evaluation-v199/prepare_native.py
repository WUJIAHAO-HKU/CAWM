"""Freeze and publish the current520 M0 study, preserving all600 protocols."""
from pathlib import Path
import hashlib,json,shutil,sys,time

S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
D=S/'frozen-current-evaluation-v199';OLD=S/'package-rigid-position-v186';P=S/'package-frozen-current-v199'
J=S/'jobs/M0-frozen-current-v199-final_test-H10'
EXPECTED_OLD='7f4e5d038dab94c4b77264bda22e9ce95ed083a33af429aa810013c14a4feeea'
COUNTS=dict(grounding=0,H1=200,H5=200,H10=120)

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p):return dict(path=str(p),sha256=sha(p/'source-manifest.json') if p.is_dir() else sha(p))
def save(p,v):
    q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)
def immutable(p,v):
    if p.exists():assert read(p)==v,str(p)
    else:save(p,v)

def main():
    if (D/'PUBLISHED.json').exists():
        print(json.dumps(read(D/'PUBLISHED.json')));return
    assert sha(OLD/'source-manifest.json')==EXPECTED_OLD
    receipt=read(J/'training-receipt.json');freeze=read(D/'FROZEN_TRAINING_EXPORT.json')
    assert receipt['actual_phase_updates']==freeze['actual_phase_updates']==COUNTS
    assert sha(J/'checkpoint.pt')==receipt['checkpoint_sha256']==freeze['checkpoint']['sha256']
    assert sum(COUNTS.values())==520 and not receipt['final_all600']
    old_contract=read(S/'rigid-position-v182/EVALUATION_CONTRACT.json')
    test_seeds=old_contract['test_seeds'];assert len(test_seeds)==32
    assert not set(test_seeds)&set(old_contract['development_seeds'])
    for job in (S/'jobs').iterdir():
        for seed in test_seeds:
            assert not (job/('seed'+str(seed))).exists(),'Fresh cohort already used before checkpoint freeze'
    contract=dict(old_contract)
    contract.update(schema='qawm-frozen-current-M0-independent-evaluation-v199',variants=['M0'],
        frozen_phase_updates=COUNTS,final_checkpoint_required={k:v for k,v in COUNTS.items() if k!='grounding'},
        original600_checkpoint_target=old_contract['final_checkpoint_required'],user_requested_training_stop=True,
        checkpoint=bind(J/'checkpoint.pt'),original_evaluation_contract=bind(S/'rigid-position-v182/EVALUATION_CONTRACT.json'),
        final_SR=None,split_policy='User freezes latest committed520 checkpoint before fresh32 outcomes; no continued training, test-based reselection or repeated attempts.',
        all_methods_same_conditions=True,comparison_scope='Current full M0 standalone result; ablations and QAT deferred by user')
    immutable(D/'EVALUATION_CONTRACT.json',contract)
    if not P.exists():shutil.copytree(OLD,P,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    # Change only the checkpoint/scope guard; retain the entire policy class,
    # same physical executors, all neural modules, MPPI, and task scoring.
    original=(OLD/'diagnostic_policy.py').read_text();start=original.index('def diagnostic_execution_receipt(plan):');end=original.index('\nclass DiagnosticPolicy:',start)
    replacement="def diagnostic_execution_receipt(plan):\n    from frozen_checkpoint_admission_v199 import validate\n    return validate(plan,verify_file,FIXED_BUDGET)\n\n"
    text=original[:start]+replacement+original[end:]
    old_scope="inner.qualification.get('scope')!='development_diagnostic_execution'"
    assert text.count(old_scope)==1
    text=text.replace(old_scope,"inner.qualification.get('scope')!='frozen_current_independent_evaluation_v199'")
    compile(text,str(P/'diagnostic_policy.py'),'exec');(P/'diagnostic_policy.py').write_text(text)
    shutil.copy2(D/'frozen_checkpoint_admission_v199.py',P/'frozen_checkpoint_admission_v199.py')
    # Simulator sidecars are not standalone latency measurements.
    runner=(OLD/'run_diagnostic_native.py').read_text()
    assert runner.count('standalone_deployment_latency_claim=recorder is None')==1
    runner=runner.replace('standalone_deployment_latency_claim=recorder is None','standalone_deployment_latency_claim=False')
    (P/'run_diagnostic_native.py').write_text(runner)
    manifest=read(OLD/'source-manifest.json');manifest['files']={name:sha(P/name) for name in manifest['files']}
    manifest['files']['frozen_checkpoint_admission_v199.py']=sha(P/'frozen_checkpoint_admission_v199.py')
    manifest['user_frozen520_evaluation']=dict(parent_manifest_sha256=EXPECTED_OLD,changed_files=['diagnostic_policy.py','run_diagnostic_native.py','frozen_checkpoint_admission_v199.py'],
        change='Explicit user-current520 receipt/scope validation and truthful simulator-timing metadata only; policy/planning/physics/weights unchanged',actual_phase_updates=COUNTS)
    save(P/'source-manifest.json',manifest)
    original_plan=read(S/'jobs/M0-rigid-position-v186-development-H5/plan.json')
    def relocate(x):
        if isinstance(x,list):return [relocate(v) for v in x]
        if isinstance(x,dict):
            r={k:relocate(v) for k,v in x.items()}
            if isinstance(r.get('path'),str) and r['path'].startswith(str(P)) and 'sha256' in r:r=bind(Path(r['path']))
            return r
        if isinstance(x,str):return x.replace(str(OLD),str(P))
        return x
    plan=relocate(original_plan)
    plan.update(split='final_test',trained_horizon=10,episode_seeds=test_seeds,
        package=bind(P),development_source=bind(P),diagnostic_policy=bind(P/'diagnostic_policy.py'),
        checkpoint=bind(J/'checkpoint.pt'),frozen_training_receipt=bind(J/'training-receipt.json'),
        diagnostic_execution_receipt=bind(J/'training-receipt.json'),fixed10_campaign_contract=bind(D/'EVALUATION_CONTRACT.json'),
        user_frozen_current_checkpoint_contract=bind(D/'FROZEN_TRAINING_EXPORT.json'),
        repaired_training_provenance=receipt['repaired_training_provenance'],
        reset_catalogue=bind(S/'rigid-position-v182/final-reset-catalogue.json'),
        reset_contract=bind(S/'rigid-position-v182/final-reset-contract.json'),
        deployment_id=J.name,executor_agreement_receipt=str(J/'executor-agreement-first-plan.json'),
        full_training_curriculum_completed=False,full_training_stage_complete=False,
        interim_training_progress=False,intermediate_checkpoint=True,user_frozen_current_weights=True,
        training_scope='User-stopped full model at520 actual commits, H1=200 H5=200 H10=120; inherited pretraining retained',
        execution_scope='Frozen current520 full M0 on preregistered32 fresh full-task resets',
        bind_before_execute='Actual user-frozen checkpoint; immutable520 receipt; same full numerical executor and original-first-plan agreement',
        formal_SR_authorized=True,runner_render_enabled=False)
    sys.path.insert(0,str(P));from diagnostic_policy import diagnostic_execution_receipt,verify_source
    verify_source(bind(P));admission=diagnostic_execution_receipt(plan)
    frozen=dict(schema='qawm-user-current520-evaluation-freeze-v199',checkpoint=plan['checkpoint'],receipt=plan['frozen_training_receipt'],
        actual_phase_updates=COUNTS,source=bind(P),reset_catalogue=plan['reset_catalogue'],reset_contract=plan['reset_contract'],
        evaluation_contract=plan['fixed10_campaign_contract'],budget=plan['budget'],horizon_allocator_contract=plan['horizon_allocator_contract'],
        selection='Latest committed checkpoint frozen at user stop request, before fresh32 outcomes',success_rule=plan['public_completion_contract'],
        parent_behavior_unchanged_except_admission_scope_and_timing_label=True,all_raw_outcomes_retained=True)
    immutable(D/'EVALUATION_FROZEN.json',frozen)
    immutable(J/'BOUND_CHECKPOINT.json',dict(checkpoint=plan['checkpoint'],receipt=plan['frozen_training_receipt'],source=bind(P),readiness=admission))
    immutable(J/'plan.json',plan)
    required=S/'REQUIRED_PHYSICS_PROFILE.json'
    if not (D/'PREVIOUS_REQUIRED_PHYSICS_PROFILE.json').exists():shutil.copy2(required,D/'PREVIOUS_REQUIRED_PHYSICS_PROFILE.json')
    save(required,dict(package=bind(P),reason='User freezes current520 full M0 for preregistered independent evaluation; ongoing older development episode finishes unchanged',epoch=time.time()))
    active=S/'ACTIVE_EVALUATION_FAMILY.json'
    if active.exists() and not (D/'PREVIOUS_ACTIVE_EVALUATION_FAMILY.json').exists():shutil.copy2(active,D/'PREVIOUS_ACTIVE_EVALUATION_FAMILY.json')
    save(active,dict(schema='qawm-user-frozen-current520-family-v199',formal_job_names={'M0':J.name},test_seeds=test_seeds,all600_required=False,actual_phase_updates=COUNTS))
    result=dict(phase='frozen520_formal_cohort_published',job=str(J),plan_sha256=sha(J/'plan.json'),package=bind(P),
        actual_phase_updates=COUNTS,assigned_episodes=32,formal_SR=None,SDK_started_by_publisher=False,epoch=time.time())
    save(D/'PUBLISHED.json',result);print(json.dumps(result))

if __name__=='__main__':main()
