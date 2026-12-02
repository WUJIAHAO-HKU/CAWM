"""Freeze the same task/model with an eager-only temporary reference comparison.

The current assigned episode continues. No formal test is published until the
new common package completes its prespecified development trials.
"""
from pathlib import Path
import hashlib,json,os,shutil,signal,subprocess,time

S=Path(__file__).resolve().parent
F=S/'memory-safe-executor-v114'
P=S/'package-memory-safe-executor-v114'
old=S/'precision-executor-v90'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))


def save(p,value):
    p=Path(p);q=p.with_suffix('.pending')
    q.write_text(json.dumps(value,indent=2)+'\n');q.replace(p)


def main():
    assert not P.exists() and not F.exists(), 'Preserve partial preparation'
    active=read(S/'ACTIVE_EVALUATION_FAMILY.json')
    assert active['path']==str(old)
    assert not read(old/'PUBLISHER_STATUS.json').get('published')
    assert not any((S/'jobs').glob('*-precision-executor-v90-H10/ASSIGNED-*.json'))
    oldpackage=Path(active['package']['path'])
    assert sha(oldpackage/'source-manifest.json')==active['package']['sha256']
    F.mkdir();shutil.copytree(oldpackage,P,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(S/'qualified_fused_executor_v114.py',P/'qualified_fused_executor_v114.py')
    code=(P/'diagnostic_policy.py').read_text()
    assert code.count('from qualified_fused_executor_v90 import install')==1
    code=code.replace('from qualified_fused_executor_v90 import install','from qualified_fused_executor_v114 import install')
    compile(code,str(P/'diagnostic_policy.py'),'exec');(P/'diagnostic_policy.py').write_text(code)
    manifest=read(P/'source-manifest.json')
    for name in ['diagnostic_policy.py','qualified_fused_executor_v114.py']:
        manifest['files'][name]=sha(P/name)
    manifest.update(schema='qawm-identical-executor-eager-reference-memory-v114',parent=active['package'],
        extra_reference_graph_pools_removed=True,task_score_NN_physics_and_endpoints_unchanged=True)
    save(P/'source-manifest.json',manifest)
    package=dict(path=str(P),sha256=sha(P/'source-manifest.json'))
    for name in ['CAMPAIGN_CONTRACT.json','PROTOCOL.json','final-reset-catalogue.json','final-reset-contract.json','CONSTRAINT_CONTRACT.json','INFERENCE_EXECUTOR_CONTRACT.json']:
        shutil.copy2(old/name,F/name)
    contract=read(F/'CAMPAIGN_CONTRACT.json')
    contract.update(parent_contract=bind(old/'CAMPAIGN_CONTRACT.json'),execution_revision='eager-reference-memory-v114')
    save(F/'CAMPAIGN_CONTRACT.json',contract)
    executor=read(F/'INFERENCE_EXECUTOR_CONTRACT.json')
    executor.update(parent=bind(old/'INFERENCE_EXECUTOR_CONTRACT.json'),reference_comparison='Same original tensor function evaluated eagerly once per new signature; no duplicate reference CUDA-graph pool',
        fused_function_and_all_physical_equations_unchanged=True,native_memory_improvement_not_yet_measured=True)
    save(F/'INFERENCE_EXECUTOR_CONTRACT.json',executor)
    base=read(old/'BASE_PLAN.json')
    base.update(package=package,development_source=package,policy=bind(P/'diagnostic_policy.py'),diagnostic_policy=bind(P/'diagnostic_policy.py'),
        fixed10_campaign_contract=bind(F/'CAMPAIGN_CONTRACT.json'),declared_tool_static_constraint=bind(F/'CONSTRAINT_CONTRACT.json'),
        inference_executor_contract=bind(F/'INFERENCE_EXECUTOR_CONTRACT.json'))
    cpu=read(old/'CPU_TEST_PLAN.json')
    for key in ['package','development_source','policy','diagnostic_policy','fixed10_campaign_contract','declared_tool_static_constraint','inference_executor_contract']:
        cpu[key]=base[key]
    save(F/'CPU_TEST_PLAN.json',cpu)
    script=(old/'full_model_cpu_integration.py').read_text().replace('qawm-complete-precision-executor-CPU-v90','qawm-complete-memory-safe-executor-CPU-v114')
    (F/'full_model_cpu_integration.py').write_text(script)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TORCH_COMPILE_DISABLE='1')
    with (F/'full-model-cpu.log').open('w') as log:
        result=subprocess.run(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python',str(F/'full_model_cpu_integration.py')],env=env,
            cwd='/opt/data/private/qawm_assembly',stdout=log,stderr=subprocess.STDOUT,timeout=240)
    if result.returncode:
        raise RuntimeError((F/'full-model-cpu.log').read_text()[-4000:])
    base['static_constraint_integration_proof']=bind(F/'FULL_MODEL_CPU_INTEGRATION.json')
    save(F/'BASE_PLAN.json',base)
    pilot_tag='M0-memory-safe-executor-v114-development-H10'
    tags={v:v+'-memory-safe-executor-v114-H10' for v in ['M0','A1','A2','A3']}
    protocol=read(F/'PROTOCOL.json')
    protocol.update(schema='qawm-matched-memory-safe-executor-v114',epoch=time.time(),parent_protocol=bind(old/'PROTOCOL.json'),
        source_package=package,development_job=pilot_tag,formal_job_names=tags,
        integration_proof=base['static_constraint_integration_proof'],numerical_executor_contract=bind(F/'INFERENCE_EXECUTOR_CONTRACT.json'),
        formal_SR=None,all_task_score_training_sensing_budget_endpoint_values_unchanged=True)
    save(F/'PROTOCOL.json',protocol)
    J=S/'jobs'/pilot_tag;J.mkdir();trained=S/'jobs/M0-synchronous-H10'
    for name in ['checkpoint.pt','training-receipt.json','export-source.json']:
        if (trained/name).exists():shutil.copy2(trained/name,J/name)
    pilot=dict(base)
    pilot.update(variant='M0',deployment_id='M0',split='development',episode_seeds=contract['development_seeds'],
        reset_catalogue=bind(S/'development-reset-catalogue.json'),reset_contract=bind(S/'development-reset-contract.json'),
        checkpoint=bind(J/'checkpoint.pt'),frozen_training_receipt=bind(J/'training-receipt.json'),diagnostic_execution_receipt=bind(J/'training-receipt.json'),
        repaired_training_provenance=read(trained/'plan.json')['repaired_training_provenance'],trained_horizon=10,
        interim_training_progress=False,full_training_stage_complete=True,executor_agreement_receipt=str(J/'FIRST_EXECUTOR_AGREEMENT.json'))
    # This extra gate prevents the generic owner from discovering a partial
    # publication before all common quantized-plan bindings have been written.
    save(J/'DEVELOPMENT_SUPERSEDED.json',dict(schema='qawm-prepublication-memory-repair-gate-v114',epoch=time.time()))
    save(J/'plan.json',pilot)
    start=read(old/'START.json');proc=Path('/proc')/str(start['publisher_pid'])/'cmdline'
    if proc.exists() and proc.read_bytes():
        assert b'precision_evaluation_publisher_v90.py' in proc.read_bytes()
        os.kill(start['publisher_pid'],signal.SIGTERM)
    assert not read(old/'PUBLISHER_STATUS.json').get('published')
    save(old/'PUBLISHER_SUPERSEDED_V114.json',dict(epoch=time.time(),reason='First development trial hit CUDA OOM; remove duplicate reference graph pools before any independent test',
        old_assigned_development_trials_unchanged=True))
    migrated=[]
    for target in list((S/'jobs').glob('M0-PTQ-*-H10'))+list((S/'jobs').glob('M0-QAT-*-H10')):
        assert not list(target.glob('ASSIGNED-*.json'))
        q=read(target/'plan.json');save(target/'PLAN_BEFORE_MEMORY_V114.json',q)
        for key in ['package','development_source','policy','diagnostic_policy','fixed10_campaign_contract','declared_tool_static_constraint','inference_executor_contract','static_constraint_integration_proof']:
            q[key]=base[key]
        q.update(reset_catalogue=bind(F/'final-reset-catalogue.json'),reset_contract=bind(F/'final-reset-contract.json'))
        save(target/'plan.json',q);migrated.append(target.name)
    publisher=(S/'precision_evaluation_publisher_v90.py').read_text().replace('precision-executor-v90','memory-safe-executor-v114')
    publisher_path=S/'memory_safe_evaluation_publisher_v114.py';compile(publisher,str(publisher_path),'exec');publisher_path.write_text(publisher)
    pointer=dict(schema='qawm-active-immutable-evaluation-family-control-v93',path=str(F),package=package,
        static_constraint=base['declared_tool_static_constraint'],development_job=pilot_tag,formal_job_names=tags,epoch=time.time())
    save(F/'PREVIOUS_ACTIVE_FAMILY.json',active)
    save(S/'ACTIVE_EVALUATION_FAMILY.json',pointer)
    save(S/'REQUIRED_PHYSICS_PROFILE.json',dict(package=package,formal_test_requires_repaired_training_provenance=True,
        reason='Same complete model and score, eager-only temporary reference removes duplicate CUDA graph pools',protocol=bind(F/'PROTOCOL.json')))
    child=subprocess.Popen(['python3','-u',str(publisher_path)],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),
        cwd=str(S),stdout=(F/'publisher.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
    (J/'DEVELOPMENT_SUPERSEDED.json').unlink()
    out=dict(epoch=time.time(),publisher_pid=child.pid,active_family=pointer,CPU_proof=base['static_constraint_integration_proof'],
        old_assigned_development_trials_interrupted=False,migrated_unassigned_quantized_plans=migrated,formal_SR=None,
        actual_native_memory_and_task_success_still_to_be_measured=True)
    save(F/'START.json',out);print(json.dumps(out))


if __name__=='__main__':
    main()
